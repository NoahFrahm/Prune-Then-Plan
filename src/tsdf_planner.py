import os.path
import cv2
import numpy as np

import matplotlib.pyplot as plt
from skimage import measure
from sklearn.cluster import DBSCAN, KMeans
from scipy import stats
import torch
import habitat_sim
from PIL import Image
from typing import List, Tuple, Optional, Dict, Union
from dataclasses import dataclass, field
import supervision as sv
from matplotlib.patches import Wedge
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

from src.geom import *
from src.habitat import pos_normal_to_habitat, pos_habitat_to_normal
from src.tsdf_base import TSDFPlannerBase
from src.conceptgraph.slam.slam_classes import MapObjectDict
from src.utils import resize_image


def depth_to_turbo_rgb(depth_f32, dmin=0.1, dmax=3.0):
    # depth_f32: float32 depth in meters (Habitat), NaN/inf masked beforehand
    d = np.clip(depth_f32, dmin, dmax)
    d_norm = (d - dmin) / max(1e-6, (dmax - dmin))  # [0,1]
    d_u8 = np.uint8(np.round(d_norm * 255.0))
    rgb = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


@dataclass
class Frontier:
    """Frontier class for frontier-based exploration."""

    position: np.ndarray  # integer position in voxel grid
    orientation: np.ndarray  # directional vector of the frontier in float
    region: np.ndarray  # boolean array of the same shape as the voxel grid, indicating the region of the frontier
    frontier_id: (
        int  # unique id for the frontier to identify its region on the frontier map
    )
    image: str = None  # name of image, not the actual image itself
    depth_image: str = None
    target_detected: bool = False  # whether the target object is detected in the snapshot, only used when generating data
    feature: torch.Tensor = (
        None  # the image feature of the snapshot, not used when generating data
    )
    depth_feature: torch.Tensor = (
        None  # the depht image feature of the snapshot, not used when generating data
    )
    # NOTE: if we want to prefilter frontiers, this information would help
    clipseg_detected_objects: List[str] = field(default_factory=list)
    cooldown_status: int = 0  # field indicating for how many steps the frontier is removed from selection pool
    detected_room: str = None
    alignment_score: float = None

    def __eq__(self, other):
        if not isinstance(other, Frontier):
            raise TypeError("Cannot compare Frontier with non-Frontier object.")
        return np.array_equal(self.region, other.region)


@dataclass
class SceneGraphItem:
    object_id: int
    bbox_center: np.ndarray
    confidence: float
    image: str


@dataclass
class SnapShot:
    image: str
    color: Tuple[float, float, float]
    obs_point: np.ndarray  # integer position in voxel grid
    full_obj_list: Dict[int, float] = field(
        default_factory=dict
    )  # object id to confidence
    cluster: List[int] = field(default_factory=list)
    position: np.ndarray = None
    clipseg_detected_objects: List[str] = field(default_factory=list)
    detected_room: str = None
    alignment_score: float = None

    def __eq__(self, other):
        raise NotImplementedError("Cannot compare SnapShot objects.")


class TSDFPlanner(TSDFPlannerBase):
    """Volumetric TSDF Fusion of RGB-D Images. No GPU mode.

    Add frontier-based exploration and semantic map.
    """

    def __init__(
        self,
        vol_bnds,
        voxel_size,
        floor_height,
        floor_height_offset=0,
        pts_init=None,
        init_clearance=0,
        occupancy_height=0.4,
        vision_height=1.2,
        save_visualization=False,
        room_labels: list = None,
    ):
        super().__init__(
            vol_bnds,
            voxel_size,
            floor_height,
            floor_height_offset,
            pts_init,
            init_clearance,
            save_visualization,
        )

        self.occupancy_height = (
            occupancy_height  # the occupied/navigable map is acquired at this height
        )
        self.vision_height = (
            vision_height  # the visibility map is acquired at this height
        )

        # about navigation
        self.max_point: [Frontier, SnapShot] = (
            None  # the frontier/snapshot the agent chooses
        )
        self.target_point: [np.ndarray] = (
            None  # the corresponding navigable location of max_point. The agent goes to this point to observe the max_point
        )

        self.frontiers: List[Frontier] = []
        self.frontiers_ahead: List[Frontier] = []

        # about frontier allocation
        self.frontier_map = np.zeros(self._vol_dim[:2], dtype=int)
        self.frontier_counter = 1
        self.frontier_map_ahead = np.zeros(self._vol_dim[:2], dtype=int)
        self.frontier_counter_ahead = 1

        # about storing occupancy information on each step
        self.unexplored = None
        self.unoccupied = None
        self.occupied = None
        self.island = None
        self.unexplored_neighbors = None
        self.occupied_map_camera = None

        # storing occupancy information for look ahead
        self.unexplored_ahead = None
        self.unoccupied_ahead = None
        self.occupied_ahead = None
        self.island_ahead = None
        self.unexplored_neighbors_ahead = None
        self.occupied_map_camera_ahead = None

        self.room_labels = room_labels

    def decrement_frontier_cooldown(self):
        for frontier in self.frontiers:
            frontier.cooldown_status = max(frontier.cooldown_status - 1, 0)

    def activate_frontier_cooldown(self, safe_id, cooldown_steps=3):
        for frontier in self.frontiers:
            if frontier.frontier_id != safe_id:
                frontier.cooldown_status = cooldown_steps

    def deactivate_frontier_cooldown(self):
        for frontier in self.frontiers:
            frontier.cooldown_status = 0

    def get_coverage(self):
        explored_voxels = np.sum(self._explore_vol_cpu == 1)
        unexplored_voxels = np.sum(self._explore_vol_cpu == 0)
        return explored_voxels, unexplored_voxels

    def update_frontier_map(
        self,
        pts,
        cfg,
        scene,
        blip_client,
        cnt_step: int,
        question: str,  # might need to tune this a little more instead of using raw question
        save_frontier_image: bool = False,
        eps_frontier_dir=None,
        prompt_img_size: Tuple[int, int] = (320, 320),
        room_detection=False,
    ) -> bool:
        pts_habitat = pts.copy()
        pts = pos_habitat_to_normal(pts)
        cur_point = self.normal2voxel(pts)

        island, unoccupied = self.get_island_around_pts(
            pts, height=self.occupancy_height
        )
        occupied = np.logical_not(unoccupied).astype(int)
        unexplored = (np.sum(self._explore_vol_cpu, axis=-1) == 0).astype(int)
        for point in self.init_points:
            unexplored[point[0], point[1]] = 0
        kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
        unexplored_neighbors = ndimage.convolve(
            unexplored, kernel, mode="constant", cval=0.0
        )
        occupied_map_camera = np.logical_not(
            self.get_island_around_pts(pts, height=self.vision_height)[0]
        )
        self.unexplored = unexplored
        self.unoccupied = unoccupied
        self.occupied = occupied
        self.island = island
        self.unexplored_neighbors = unexplored_neighbors
        self.occupied_map_camera = occupied_map_camera

        # detect and update frontiers
        frontier_areas = np.argwhere(
            island
            & (unexplored_neighbors >= cfg.frontier_area_min)
            & (unexplored_neighbors <= cfg.frontier_area_max)
        )
        frontier_edge_areas = np.argwhere(
            island
            & (unexplored_neighbors >= cfg.frontier_edge_area_min)
            & (unexplored_neighbors <= cfg.frontier_edge_area_max)
        )

        if len(frontier_areas) == 0:
            # this happens when there are stairs on the floor, and the planner cannot handle this situation
            # just skip this question
            logging.error(f"Error in update_frontier_map: frontier area size is 0")
            self.frontiers = []
            return False
        if len(frontier_edge_areas) == 0:
            # this happens rather rarely
            logging.error(f"Error in update_frontier_map: frontier edge area size is 0")
            self.frontiers = []
            return False

        # cluster frontier regions
        db = DBSCAN(eps=cfg.eps, min_samples=2).fit(frontier_areas)
        labels = db.labels_
        # get one point from each cluster
        valid_ft_angles = []
        for label in np.unique(labels):
            if label == -1:
                continue
            cluster = frontier_areas[labels == label]

            # filter out small frontiers
            area = len(cluster)
            if area < cfg.min_frontier_area:
                continue

            # convert the cluster from voxel coordinates to polar angle coordinates
            angle_cluster = np.asarray(
                [
                    np.arctan2(
                        cluster[i, 1] - cur_point[1], cluster[i, 0] - cur_point[0]
                    )
                    for i in range(len(cluster))
                ]
            )  # range from -pi to pi

            # get the range of the angles
            angle_range = get_angle_span(angle_cluster)
            warping_gap = get_warping_gap(
                angle_cluster
            )  # add 2pi to angles that smaller than this to avoid angles crossing -pi/pi line
            if warping_gap is not None:
                angle_cluster[angle_cluster < warping_gap] += 2 * np.pi

            if angle_range > cfg.max_frontier_angle_range_deg * np.pi / 180:
                # cluster again on the angle, ie, split the frontier
                num_clusters = (
                    int(angle_range / (cfg.max_frontier_angle_range_deg * np.pi / 180))
                    + 1
                )
                db_angle = KMeans(n_clusters=num_clusters).fit(angle_cluster[..., None])
                labels_angle = db_angle.labels_
                for label_angle in np.unique(labels_angle):
                    if label_angle == -1:
                        continue
                    ft_angle = np.mean(angle_cluster[labels_angle == label_angle])
                    valid_ft_angles.append(
                        {
                            "angle": (
                                ft_angle - 2 * np.pi if ft_angle > np.pi else ft_angle
                            ),
                            "region": self.get_frontier_region_map(
                                cluster[labels_angle == label_angle]
                            ),
                        }
                    )
            else:
                ft_angle = np.mean(angle_cluster)
                valid_ft_angles.append(
                    {
                        "angle": ft_angle - 2 * np.pi if ft_angle > np.pi else ft_angle,
                        "region": self.get_frontier_region_map(cluster),
                    }
                )

        # remove frontiers that have been changed
        filtered_frontiers = []
        kept_frontier_area = np.zeros_like(self.frontier_map, dtype=bool)
        scale_factor = int(
            (0.1 / self._voxel_size) ** 2
        )  # when counting the number of pixels in the frontier region, we use a default voxel length of 0.1m. Then other voxel lengths should be scaled by this factor
        for frontier in self.frontiers:
            if frontier in filtered_frontiers:
                continue
            IoU_values = np.asarray(
                [IoU(frontier.region, new_ft["region"]) for new_ft in valid_ft_angles]
            )
            pix_diff_values = np.asarray(
                [
                    pix_diff(frontier.region, new_ft["region"])
                    for new_ft in valid_ft_angles
                ]
            )
            frontier_appended = False
            if np.any(
                (
                    (IoU_values > cfg.region_equal_threshold)
                    & (pix_diff_values < 75 * scale_factor)
                )  # ensure that a normal step on a very large region can cause the large region to be considered as changed
                | (
                    pix_diff_values <= 3 * scale_factor
                )  # ensure that a very small region can be considered as unchanged
            ):  # do not update frontier that is too far from the agent:
                # the frontier is not changed (almost)
                filtered_frontiers.append(frontier)
                kept_frontier_area = kept_frontier_area | frontier.region
                frontier_appended = True
                # then remove that new frontier
                ft_idx = np.argmax(IoU_values)
                valid_ft_angles.pop(ft_idx)
            elif (
                np.sum(IoU_values > 0.02) >= 2
                and cfg.region_equal_threshold
                < np.sum(IoU_values[IoU_values > 0.02])
                <= 1
            ):
                # if one old frontier is split into two new frontiers, and their sizes are equal
                # then keep the old frontier
                logging.debug(
                    f"Frontier one split to many: {IoU_values[IoU_values > 0.02]}"
                )
                filtered_frontiers.append(frontier)
                kept_frontier_area = kept_frontier_area | frontier.region
                frontier_appended = True
                # then remove those new frontiers
                ft_ids = list(np.argwhere(IoU_values > 0.02).squeeze())
                ft_ids.sort(reverse=True)
                for ft_idx in ft_ids:
                    valid_ft_angles.pop(ft_idx)
            elif np.sum(IoU_values > 0.02) == 1:
                # if some old frontiers are merged into one new frontier
                ft_idx = np.argmax(IoU_values)
                IoU_with_old_ft = np.asarray(
                    [
                        IoU(valid_ft_angles[ft_idx]["region"], ft.region)
                        for ft in self.frontiers
                    ]
                )
                if (
                    np.sum(IoU_with_old_ft > 0.02) >= 2
                    and cfg.region_equal_threshold
                    < np.sum(IoU_with_old_ft[IoU_with_old_ft > 0.02])
                    <= 1
                ):
                    if (
                        np.sum(valid_ft_angles[ft_idx]["region"])
                        / np.sum(
                            [
                                np.sum(self.frontiers[old_ft_id].region)
                                for old_ft_id in np.argwhere(
                                    IoU_with_old_ft > 0.02
                                ).squeeze()
                            ]
                        )
                        > cfg.region_equal_threshold
                    ):
                        # if the new frontier is merged from two or more old frontiers, and their sizes are equal
                        # then add all the old frontiers
                        logging.debug(
                            f"Frontier many merged to one: {IoU_with_old_ft[IoU_with_old_ft > 0.02]}"
                        )
                        for i in list(np.argwhere(IoU_with_old_ft > 0.02).squeeze()):
                            if self.frontiers[i] not in filtered_frontiers:
                                filtered_frontiers.append(self.frontiers[i])
                                kept_frontier_area = (
                                    kept_frontier_area | self.frontiers[i].region
                                )
                        valid_ft_angles.pop(ft_idx)
                        frontier_appended = True

            if not frontier_appended:
                self.free_frontier(frontier)
                if np.any(IoU_values > 0.8):
                    # the frontier is slightly updated
                    # choose the new frontier that updates the current frontier
                    update_ft_idx = np.argmax(IoU_values)
                    ang = valid_ft_angles[update_ft_idx]["angle"]
                    # if the new frontier has no valid observations
                    if 1 > self._voxel_size * get_collision_distance(
                        occupied_map=occupied_map_camera,
                        pos=cur_point,
                        direction=np.array([np.cos(ang), np.sin(ang)]),
                    ):
                        # create a new frontier with the old image
                        old_img_path = frontier.image
                        old_img_feature = frontier.feature
                        old_cooldown = frontier.cooldown_status
                        old_room = frontier.detected_room
                        filtered_frontiers.append(
                            self.create_frontier(
                                valid_ft_angles[update_ft_idx],
                                frontier_edge_areas=frontier_edge_areas,
                                cur_point=cur_point,
                            )
                        )
                        filtered_frontiers[-1].image = old_img_path
                        filtered_frontiers[
                            -1
                        ].target_detected = frontier.target_detected
                        filtered_frontiers[-1].feature = old_img_feature
                        filtered_frontiers[-1].cooldown_status = old_cooldown
                        filtered_frontiers[-1].detected_room = old_room

                        valid_ft_angles.pop(update_ft_idx)
                        kept_frontier_area = (
                            kept_frontier_area | filtered_frontiers[-1].region
                        )
        self.frontiers = filtered_frontiers

        # create new frontiers and add to frontier list
        for ft_data in valid_ft_angles:
            # exclude the new frontier's region that is already covered by the existing frontiers
            ft_data["region"] = ft_data["region"] & np.logical_not(kept_frontier_area)
            if np.sum(ft_data["region"]) > 0:
                self.frontiers.append(
                    self.create_frontier(
                        ft_data,
                        frontier_edge_areas=frontier_edge_areas,
                        cur_point=cur_point,
                    )
                )

        # Turn to face each frontier point and get rgb image
        for i, frontier in enumerate(self.frontiers):
            frontier_obs = None
            pos_habitat = self.voxel2habitat(frontier.position)
            assert (frontier.image is None and frontier.feature is None) or (
                frontier.image is not None and frontier.feature is not None
            ), f"{frontier.image}, {frontier.feature is None}"
            # Turn to face the frontier point
            if frontier.image is None:
                view_frontier_direction = np.array(
                    [
                        pos_habitat[0] - pts_habitat[0],
                        0.0,
                        pos_habitat[2] - pts_habitat[2],
                    ]
                )
                obs = scene.get_frontier_observation(
                    pts_habitat, view_frontier_direction
                )

                # RGB observation
                frontier_obs = obs["color_sensor"]
                if save_frontier_image:
                    assert os.path.exists(eps_frontier_dir), (
                        f"Error in update_frontier_map: {eps_frontier_dir} does not exist"
                    )
                    plt.imsave(
                        os.path.join(eps_frontier_dir, f"{cnt_step}_{i}.png"),
                        frontier_obs,
                    )
                processed_rgb = resize_image(
                    frontier_obs, prompt_img_size[0], prompt_img_size[1]
                )
                frontier.image = f"{cnt_step}_{i}.png"
                frontier.feature = processed_rgb

                # Depth observation
                frontier_depth_obs = obs["depth_sensor"]
                if save_frontier_image:
                    assert os.path.exists(eps_frontier_dir), (
                        f"Error in update_frontier_map: {eps_frontier_dir} does not exist"
                    )
                    plt.imsave(
                        os.path.join(eps_frontier_dir, f"{cnt_step}_{i}_depth.png"),
                        frontier_depth_obs,
                    )
                turbo_depth = depth_to_turbo_rgb(frontier_depth_obs, dmin=0.1, dmax=5.0)
                processed_depth = resize_image(
                    turbo_depth, prompt_img_size[0], prompt_img_size[1]
                )
                frontier.depth_image = f"{cnt_step}_{i}_depth.png"
                frontier.depth_feature = processed_depth

            if frontier_obs is None:
                frontier_obs = frontier.feature

            if frontier.detected_room is None and room_detection:
                room_detections = blip_client.label_match(
                    frontier_obs, self.room_labels
                )
                detected_room = max(room_detections, key=lambda k: room_detections[k])
                frontier.detected_room = detected_room

            if frontier.alignment_score is None:
                frontier.alignment_score = 1

        return True

    # aggressive
    def update_look_ahead_frontier_map(
        self,
        pts,
        cfg,
        scene,
        blip_client,
        cnt_step: int,
        question: str,  # may tune upstream
        save_frontier_image: bool = False,
        eps_frontier_dir=None,
        prompt_img_size: Tuple[int, int] = (320, 320),
    ) -> bool:
        """
        Drop-in: make look-ahead frontiers *face* LOS-visible unknown (never into walls).
        """
        # ---------- (0) Setup & masks (same as before) ----------
        pts_habitat = pts.copy()
        pts = pos_habitat_to_normal(pts)
        cur_point = self.normal2voxel(pts)

        island, unoccupied = self.get_island_around_pts(
            pts, height=self.occupancy_height, look_ahead=True
        )
        occupied = np.logical_not(unoccupied).astype(int)

        # Use look-ahead volume for unknown
        unexplored = (np.sum(self._explore_vol_mid_cpu, axis=-1) == 0).astype(int)
        base_explored_mask = np.sum(self._explore_vol_cpu, axis=-1) > 0

        for point in self.init_points:
            unexplored[point[0], point[1]] = 0

        kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
        unexplored_neighbors = ndimage.convolve(
            unexplored, kernel, mode="constant", cval=0.0
        )

        # Occupancy at camera/vision height (for ray tests)
        occupied_map_camera = np.logical_not(
            self.get_island_around_pts(pts, height=self.vision_height, look_ahead=True)[
                0
            ]
        )

        # expose for debug (unchanged)
        self.unexplored_ahead = unexplored
        self.unoccupied_ahead = unoccupied
        self.occupied_ahead = occupied
        self.island_ahead = island
        self.unexplored_neighbors_ahead = unexplored_neighbors
        self.occupied_map_camera_ahead = occupied_map_camera

        # ---------- (1) Candidate frontier pixels (unchanged thresholds) ----------
        candidate_frontier = (
            island
            & (unexplored_neighbors >= cfg.frontier_area_min)
            & (unexplored_neighbors <= cfg.frontier_area_max)
            & (~base_explored_mask)
        )
        candidate_frontier_edge = (
            island
            & (unexplored_neighbors >= cfg.frontier_edge_area_min)
            & (unexplored_neighbors <= cfg.frontier_edge_area_max)
            & (~base_explored_mask)
        )

        frontier_areas = np.argwhere(candidate_frontier)
        frontier_edge_areas = np.argwhere(candidate_frontier_edge)
        if len(frontier_areas) == 0:
            logging.error(
                "Error in update_look_ahead_frontier_map: frontier area size is 0"
            )
            self.frontiers_ahead = []
            return False
        if len(frontier_edge_areas) == 0:
            logging.error(
                "Error in update_look_ahead_frontier_map: frontier edge area size is 0"
            )
            self.frontiers_ahead = []
            return False

        # ---------- (2) Cluster frontier regions (unchanged) ----------
        db = DBSCAN(eps=cfg.eps, min_samples=2).fit(frontier_areas)
        labels = db.labels_

        # ---------- (2.1) Unknown-gradient field for normals ----------
        # Build a smoothed "unknown density" image; its gradient points into the unknown
        unk_mask = (unexplored == 1) & (~base_explored_mask)
        unk_sm = ndimage.gaussian_filter(unk_mask.astype(np.float32), sigma=1.0)
        # Sobel gradients (row-major image coords)
        gx = ndimage.sobel(unk_sm, axis=0, mode="reflect")
        gy = ndimage.sobel(unk_sm, axis=1, mode="reflect")
        grad_mag = np.hypot(gx, gy)

        # ---------- (2.2) Helpers for angles and LOS-unknown checks ----------
        voxel = float(self._voxel_size)
        H, W = unexplored.shape

        def wrap(a):
            return (a + np.pi) % (2 * np.pi) - np.pi

        def angle_from_gradient(xy):
            """Angle of gradient at (x,y), pointing into higher unknown density."""
            x, y = int(xy[0]), int(xy[1])
            if x < 0 or y < 0 or x >= H or y >= W or grad_mag[x, y] <= 1e-6:
                return None
            return np.arctan2(gy[x, y], gx[x, y])

        # LOS-Unknown Direction Constraint (hard gate)
        los_free_min_m = getattr(
            cfg, "los_free_min_m", 0.25
        )
        los_unknown_max_m = getattr(
            cfg, "los_unknown_max_m", 4.0
        )
        fan_half_deg = getattr(cfg, "los_fan_half_deg", 25.0)  # pivot fan half-angle
        fan_steps = getattr(cfg, "los_fan_steps", 9)  # odd: includes center

        def first_unknown_along(angle_rad):
            """Return (ok, steps_to_unknown). ok=True iff LOS-Unknown holds."""
            dx, dy = np.cos(angle_rad), np.sin(angle_rad)
            free_min_steps = max(1, int(round(los_free_min_m / voxel)))
            unknown_max_steps = max(
                free_min_steps + 1, int(round(los_unknown_max_m / voxel))
            )
            for t in range(1, unknown_max_steps + 1):
                xi = int(round(cur_point[0] + dx * t))
                yi = int(round(cur_point[1] + dy * t))
                if xi < 0 or yi < 0 or xi >= H or yi >= W:
                    return (False, None)
                if occupied_map_camera[xi, yi]:  # collision before unknown → reject
                    return (False, None)
                if t >= free_min_steps and unk_mask[xi, yi]:
                    return (True, t)  # first unknown in LOS after min-free window
            return (False, None)

        def refine_to_los_unknown(base_angle):
            """Pivot around base_angle to satisfy LOS-Unknown; return best angle or None."""
            half = np.deg2rad(fan_half_deg)
            scan = np.linspace(base_angle - half, base_angle + half, fan_steps)
            # Prefer angles that see unknown sooner (but after the min-free window)
            best = None
            best_t = 1e9
            for a in scan:
                a = wrap(a)
                ok, t = first_unknown_along(a)
                if ok and t < best_t:
                    best, best_t = a, t
            return best

        # ---------- (3) Build final frontier angle+region *with LOS-Unknown gating* ----------
        valid_ft_angles = []
        for label in np.unique(labels):
            if label == -1:
                continue
            cluster = frontier_areas[labels == label]
            if len(cluster) < cfg.min_frontier_area:
                continue

            # Split by wide angular span
            angle_cluster = np.asarray(
                [
                    np.arctan2(
                        cluster[i, 1] - cur_point[1], cluster[i, 0] - cur_point[0]
                    )
                    for i in range(len(cluster))
                ]
            )
            # Heuristic unwrap if needed
            if (np.mean(angle_cluster < -2.5) > 0.1) and (
                np.mean(angle_cluster > 2.5) > 0.1
            ):
                angle_cluster = angle_cluster.copy()
                angle_cluster[angle_cluster < 0.0] += 2 * np.pi

            angle_range = np.max(angle_cluster) - np.min(angle_cluster)

            def emit(mask):
                sub = cluster[mask]
                # (A) pick a base angle from unknown-gradient normals inside this sub-region
                angles = []
                for x, y in sub:
                    a = angle_from_gradient((x, y))
                    if a is not None and grad_mag[x, y] > 0.05:  # drop weak/flat
                        angles.append(a)
                if len(angles) == 0:
                    # fallback: use geometric mean direction to sub-centroid
                    cx, cy = np.mean(sub[:, 0]), np.mean(sub[:, 1])
                    a = np.arctan2(cy - cur_point[1], cx - cur_point[0])
                else:
                    # circular median (robust) → here approximate with mean+wrap
                    s = np.mean(np.sin(angles))
                    c = np.mean(np.cos(angles))
                    a = np.arctan2(s, c)

                # (B) enforce LOS-Unknown gate by local pivot; drop if none pass
                a_star = refine_to_los_unknown(a)
                if a_star is None:
                    return
                region_map = self.get_frontier_region_map(sub, look_ahead=True)
                valid_ft_angles.append({"angle": wrap(a_star), "region": region_map})

            if angle_range > cfg.max_frontier_angle_range_deg * np.pi / 180:
                k = (
                    int(angle_range / (cfg.max_frontier_angle_range_deg * np.pi / 180))
                    + 1
                )
                km = KMeans(n_clusters=k).fit(angle_cluster[..., None])
                for kk in np.unique(km.labels_):
                    mask = km.labels_ == kk
                    if np.any(mask):
                        emit(mask)
            else:
                emit(np.ones_like(angle_cluster, dtype=bool))

        if len(valid_ft_angles) == 0:
            logging.error(
                "Look-ahead: no valid frontier directions after LOS-Unknown gating."
            )
            self.frontiers_ahead = []
            return False

        # ---------- (4) Incremental maintenance vs previous frontiers (unchanged) ----------
        filtered_frontiers = []
        kept_frontier_area = np.zeros_like(self.frontier_map_ahead, dtype=bool)
        scale_factor = int((0.1 / self._voxel_size) ** 2)

        for frontier in getattr(self, "frontiers_ahead", []):
            if frontier in filtered_frontiers:
                continue
            IoU_values = np.asarray(
                [IoU(frontier.region, new_ft["region"]) for new_ft in valid_ft_angles]
            )
            pix_diff_values = np.asarray(
                [
                    pix_diff(frontier.region, new_ft["region"])
                    for new_ft in valid_ft_angles
                ]
            )

            frontier_appended = False
            if np.any(
                (
                    (IoU_values > cfg.region_equal_threshold)
                    & (pix_diff_values < 75 * scale_factor)
                )
                | (pix_diff_values <= 3 * scale_factor)
            ):
                filtered_frontiers.append(frontier)
                kept_frontier_area |= frontier.region
                frontier_appended = True
                ft_idx = int(np.argmax(IoU_values))
                valid_ft_angles.pop(ft_idx)

            elif (
                np.sum(IoU_values > 0.02) >= 2
                and cfg.region_equal_threshold
                < np.sum(IoU_values[IoU_values > 0.02])
                <= 1
            ):
                logging.debug(
                    f"Frontier one split to many: {IoU_values[IoU_values > 0.02]}"
                )
                filtered_frontiers.append(frontier)
                kept_frontier_area |= frontier.region
                frontier_appended = True
                ft_ids = list(np.argwhere(IoU_values > 0.02).squeeze())
                ft_ids.sort(reverse=True)
                for ft_idx in ft_ids:
                    valid_ft_angles.pop(int(ft_idx))

            elif np.sum(IoU_values > 0.02) == 1:
                ft_idx = int(np.argmax(IoU_values))
                IoU_with_old_ft = np.asarray(
                    [
                        IoU(valid_ft_angles[ft_idx]["region"], ft.region)
                        for ft in getattr(self, "frontiers_ahead", [])
                    ]
                )
                if (
                    np.sum(IoU_with_old_ft > 0.02) >= 2
                    and cfg.region_equal_threshold
                    < np.sum(IoU_with_old_ft[IoU_with_old_ft > 0.02])
                    <= 1
                ):
                    if (
                        np.sum(valid_ft_angles[ft_idx]["region"])
                        / np.sum(
                            [
                                np.sum(self.frontiers_ahead[old_ft_id].region)
                                for old_ft_id in np.argwhere(
                                    IoU_with_old_ft > 0.02
                                ).squeeze()
                            ]
                        )
                        > cfg.region_equal_threshold
                    ):
                        logging.debug(
                            f"Frontier many merged to one: {IoU_with_old_ft[IoU_with_old_ft > 0.02]}"
                        )
                        for i in list(np.argwhere(IoU_with_old_ft > 0.02).squeeze()):
                            if self.frontiers_ahead[int(i)] not in filtered_frontiers:
                                filtered_frontiers.append(self.frontiers_ahead[int(i)])
                                kept_frontier_area |= self.frontiers_ahead[
                                    int(i)
                                ].region
                        valid_ft_angles.pop(ft_idx)
                        frontier_appended = True

            if not frontier_appended:
                self.free_frontier(frontier, look_ahead=True)
                if IoU_values.size > 0 and np.any(IoU_values > 0.8):
                    update_ft_idx = int(np.argmax(IoU_values))
                    ang = valid_ft_angles[update_ft_idx]["angle"]
                    if 1 > self._voxel_size * get_collision_distance(
                        occupied_map=occupied_map_camera,
                        pos=cur_point,
                        direction=np.array([np.cos(ang), np.sin(ang)]),
                    ):
                        old_img_path = frontier.image
                        old_img_feature = frontier.feature
                        new_ft = self.create_frontier(
                            valid_ft_angles[update_ft_idx],
                            frontier_edge_areas=frontier_edge_areas,
                            cur_point=cur_point,
                            look_ahead=True,
                        )
                        new_ft.image = old_img_path
                        new_ft.feature = old_img_feature
                        new_ft.target_detected = frontier.target_detected
                        filtered_frontiers.append(new_ft)
                        valid_ft_angles.pop(update_ft_idx)
                        kept_frontier_area |= filtered_frontiers[-1].region

        self.frontiers_ahead = filtered_frontiers

        # ---------- (5) Create remaining new frontiers (unchanged) ----------
        for ft_data in list(valid_ft_angles):
            ft_data["region"] = ft_data["region"] & np.logical_not(kept_frontier_area)
            ft_data["region"] = ft_data["region"] & (~base_explored_mask)
            if np.sum(ft_data["region"]) > 0:
                self.frontiers_ahead.append(
                    self.create_frontier(
                        ft_data,
                        frontier_edge_areas=frontier_edge_areas,
                        cur_point=cur_point,
                        look_ahead=True,
                    )
                )

        # ---------- (6) Images & scoring (unchanged) ----------
        for i, frontier in enumerate(self.frontiers_ahead):
            frontier_obs = None
            pos_habitat = self.voxel2habitat(frontier.position)
            assert (frontier.image is None and frontier.feature is None) or (
                frontier.image is not None and frontier.feature is not None
            ), f"{frontier.image}, {frontier.feature is None}"

            if frontier.image is None:
                view_frontier_direction = np.array(
                    [
                        pos_habitat[0] - pts_habitat[0],
                        0.0,
                        pos_habitat[2] - pts_habitat[2],
                    ]
                )
                obs = scene.get_frontier_observation(
                    pts_habitat, view_frontier_direction
                )
                frontier_obs = obs["color_sensor"]

                if save_frontier_image:
                    assert os.path.exists(eps_frontier_dir), (
                        f"Error in update_frontier_map: {eps_frontier_dir} does not exist"
                    )
                    plt.imsave(
                        os.path.join(eps_frontier_dir, f"{cnt_step}_{i}.png"),
                        frontier_obs,
                    )

                processed_rgb = resize_image(
                    frontier_obs, prompt_img_size[0], prompt_img_size[1]
                )
                frontier.image = f"{cnt_step}_{i}.png"
                frontier.feature = processed_rgb

            if frontier_obs is None:
                frontier_obs = frontier.feature

            if frontier.detected_room is None and cfg.room_based_prefilter:
                room_detections = blip_client.label_match(
                    frontier_obs, self.room_labels
                )
                frontier.detected_room = max(
                    room_detections, key=lambda k: room_detections[k]
                )

            if frontier.alignment_score is None:
                frontier.alignment_score = 1

        return True

    # For aggressive look ahead frontiers
    def _binary_medoid(self, coords: np.ndarray) -> np.ndarray:
        """Return integer (row, col) medoid of a set of coordinates."""
        if len(coords) == 0:
            return None
        d2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
        idx = np.argmin(np.sum(d2, axis=1))
        return coords[idx]

    def _poisson_downsample(
        self, coords: np.ndarray, min_vox_dist: float
    ) -> np.ndarray:
        """
        Greedy farthest-point subsample of (row,col) coords to enforce spacing ~min_vox_dist voxels.
        """
        if len(coords) == 0:
            return coords
        keep = []
        taken = np.zeros(len(coords), dtype=bool)
        min2 = min_vox_dist**2
        for i in range(len(coords)):
            if taken[i]:
                continue
            keep.append(coords[i])
            # mark all near points as taken
            d2 = np.sum((coords - coords[i]) ** 2, axis=1)
            taken |= d2 <= min2
        return np.asarray(keep)

    def _frontier_dir_from_unknown(
        self, region_bool: np.ndarray, center_rc: np.ndarray, look_ahead: bool
    ) -> np.ndarray:
        """
        Estimate orientation that points into unknown near the center, then refine by visibility.
        """
        # vote toward local unknown around the center window
        H, W = region_bool.shape
        y, x = center_rc
        win = 3
        ys = np.clip(np.arange(y - win, y + win + 1), 0, H - 1)
        xs = np.clip(np.arange(x - win, x + win + 1), 0, W - 1)
        Y, X = np.meshgrid(ys, xs, indexing="ij")

        unexplored2d = (
            (np.sum(self._explore_vol_mid_cpu, axis=-1) == 0)
            if look_ahead
            else (np.sum(self._explore_vol_cpu, axis=-1) == 0)
        )
        unk = unexplored2d[Y, X]
        if np.any(unk):
            vecs = np.stack([Y[unk] - y, X[unk] - x], axis=-1).astype(float)
            if len(vecs) > 0:
                v = np.mean(vecs, axis=0)
                n = np.linalg.norm(v)
                dir_rc = v / (n + 1e-9)
            else:
                dir_rc = np.array([0.0, 1.0])
        else:
            dir_rc = np.array([0.0, 1.0])

        # refine by visibility map
        occupied_cam2d = np.logical_not(
            self.get_island_around_pts(
                np.array([0.0, 0.0, self.min_height_voxel]) * 0 + self._vol_origin,
                height=self.vision_height,
                look_ahead=look_ahead,
            )[0]
        )
        # small fan, short computation
        best_dir = dir_rc
        best_d = -1.0
        for a in np.linspace(-np.deg2rad(45), np.deg2rad(45), 7):
            ca, sa = np.cos(a), np.sin(a)
            rot = np.array(
                [ca * dir_rc[0] - sa * dir_rc[1], sa * dir_rc[0] + ca * dir_rc[1]]
            )
            # convert (row,col) -> (x,y) as expected by get_collision_distance
            d = get_collision_distance(
                occupied_map=occupied_cam2d,
                pos=np.array([center_rc[0], center_rc[1]], dtype=float),
                direction=np.array([rot[1], rot[0]], dtype=float),
            )
            if d > best_d:
                best_d = d
                best_dir = rot

        n = np.linalg.norm(best_dir)
        return best_dir / (n + 1e-9)

    def set_next_navigation_point(
        self,
        choice: Union[SnapShot, Frontier],
        pts,
        objects: MapObjectDict[int, Dict],
        cfg,
        pathfinder,
        random_position=False,
        observe_snapshot=True,
    ) -> bool:
        if self.max_point is not None or self.target_point is not None:
            # if the next point is already set
            logging.error(
                f"Error in set_next_navigation_point: the next point is already set: {self.max_point}, {self.target_point}"
            )
            return False
        pts = pos_habitat_to_normal(pts)
        cur_point = self.normal2voxel(pts)
        self.max_point = choice

        if isinstance(choice, SnapShot):
            obj_centers = [objects[obj_id]["bbox"].center for obj_id in choice.cluster]
            obj_centers = [self.habitat2voxel(center)[:2] for center in obj_centers]
            obj_centers = list(
                set([tuple(center) for center in obj_centers])
            )  # remove duplicates
            obj_centers = np.asarray(obj_centers)
            snapshot_center = np.mean(obj_centers, axis=0)
            choice.position = snapshot_center

            if not observe_snapshot:
                # if the agent does not need to observe the snapshot, then the target point is the snapshot center
                target_point = snapshot_center
                self.target_point = get_nearest_true_point(
                    target_point, self.unoccupied
                )
                return True

            if len(obj_centers) == 1:
                target_point = snapshot_center
                if not random_position:
                    # the target navigation point is deterministic
                    target_navigable_point = get_proper_observe_point(
                        target_point,
                        self.unoccupied,
                        cur_point=cur_point,
                        dist=cfg.final_observe_distance / self._voxel_size,
                    )
                else:
                    target_navigable_point = get_random_observe_point(
                        target_point,
                        self.unoccupied,
                        min_dist=cfg.final_observe_distance / self._voxel_size,
                        max_dist=(cfg.final_observe_distance + 1.5) / self._voxel_size,
                    )
                if target_navigable_point is None:
                    # this is usually because the target object is too far, so its surroundings are not detected as unoccupied
                    # so we just temporarily use pathfinder to find a navigable point around it
                    target_point_normal = (
                        target_point * self._voxel_size + self._vol_origin[:2]
                    )
                    target_point_normal = np.append(target_point_normal, pts[-1])
                    target_point_habitat = pos_normal_to_habitat(target_point_normal)

                    target_navigable_point_habitat = (
                        get_proper_observe_point_with_pathfinder(
                            target_point_habitat, pathfinder, height=pts[-1]
                        )
                    )
                    if target_navigable_point_habitat is None:
                        logging.error(
                            f"Error in set_next_navigation_point: cannot find a proper navigable point around the target object"
                        )
                        return False

                    target_navigable_point = self.habitat2voxel(
                        target_navigable_point_habitat
                    )[:2]
                self.target_point = target_navigable_point
                return True
            else:
                if not random_position:
                    target_point = get_proper_snapshot_observation_point(
                        obj_centers=obj_centers,
                        snapshot_observation_point=choice.obs_point,
                        unoccupied_map=self.unoccupied,
                        min_obs_dist=cfg.final_observe_distance / self._voxel_size - 1,
                        max_obs_dist=cfg.final_observe_distance / self._voxel_size + 1,
                    )
                else:
                    target_point = get_random_snapshot_observation_point(
                        obj_centers=obj_centers,
                        snapshot_observation_point=choice.obs_point,
                        unoccupied_map=self.unoccupied,
                        min_obs_dist=cfg.final_observe_distance / self._voxel_size - 1,
                        max_obs_dist=cfg.final_observe_distance / self._voxel_size + 1,
                    )
                if target_point is None:
                    logging.error(
                        f"Error in set_next_navigation_point: cannot find a proper observation point for the snapshot"
                    )
                    return False

                self.target_point = target_point
                return True
        elif isinstance(choice, Frontier):
            # find the direction into unexplored
            ft_direction = self.max_point.orientation

            # find an unoccupied point between the agent and the frontier
            next_point = np.array(self.max_point.position, dtype=float)
            try_count = 0
            while (
                not self.check_within_bnds(next_point.astype(int))
                or self.occupied[int(next_point[0]), int(next_point[1])]
                or not self.island[int(next_point[0]), int(next_point[1])]
            ):
                next_point -= ft_direction
                try_count += 1
                if try_count > 1000:
                    logging.error(
                        f"Error in set_next_navigation_point: cannot find a proper next point"
                    )
                    return False

            self.target_point = next_point.astype(int)
            return True
        else:
            logging.error(
                f"Error in find_next_pose_with_path: wrong choice type: {type(choice)}"
            )
            return False

    def get_frontier_distances(
        self,
        pts,
        pathfinder,
        ids=None,
    ):
        # ensure position in voxel space
        pts = pos_habitat_to_normal(pts)
        cur_point = self.normal2voxel(pts)

        # find distances to all frontiers
        distances_and_ids = []
        for frontier in self.frontiers:
            target_point = frontier.position
            dist, _ = self.get_distance(
                cur_point[:2], target_point, height=pts[2], pathfinder=pathfinder
            )
            distances_and_ids.append((dist, frontier.frontier_id))
        return distances_and_ids

    def get_frontier_positions_world(self, frontier_id=None):
        frontier_positions, frontier_positions_habitat = [], []
        for frontier in self.frontiers:
            if frontier_id is not None and frontier.frontier_id != frontier_id:
                continue

            voxel_coords = frontier.position
            vox_coords = np.array(
                [[voxel_coords[0], voxel_coords[1]]], dtype=np.float32
            )
            frontier_position = self.vox2world(
                self._vol_origin, vox_coords, self._voxel_size
            ).tolist()[0]
            frontier_pts = frontier_position + [
                0.0
            ]  # we default z to zero since we care for xy position only
            frontier_positions.append(frontier_pts)

            # NOTE: we need to apply this transform to get the correct coordinate space
            rotated_points = pos_normal_to_habitat(frontier_pts).tolist()
            frontier_positions_habitat.append(rotated_points)
        return frontier_positions, frontier_positions_habitat

    def get_frontier_to_ahead_frontier_distances(
        self, frontier, pathfinder, height=1.5
    ):
        cur_position = frontier.position
        distances = []
        for i, ahead_frontier in enumerate(self.frontiers_ahead):
            target_point = ahead_frontier.position
            dist, _ = self.get_distance(
                cur_position, target_point, height=height, pathfinder=pathfinder
            )
            distances.append((i, dist))

        return distances

    def get_frontier_by_id(self, f_id):
        for frontier in self.frontiers:
            if frontier.frontier_id == f_id:
                return frontier

    def _render_navigation_overlay(
        self, pts, angle, objects, snapshots, overlay_clip=False, show_look_ahead=False
    ):
        """Render map + frontiers (regular + lookahead). Returns a Matplotlib Figure or None."""

        # --- canvas sizing ---
        h, w = self._tsdf_vol_cpu.shape[:2]
        fig_h = 8 * h / w
        arr_scale = 0.1 / self._voxel_size  # unit scale for arrows, etc.

        fig, ax1 = plt.subplots(figsize=(8, fig_h))

        # --- base raster (free/occupied/explored) ---
        ft_map = np.zeros((h, w, 3), dtype=np.uint8) + np.asarray(
            [[[255, 255, 255]]], dtype=np.uint8
        )

        # current free/occupied at a tall slice (for visualization)
        _, unoccupied_high = self.get_island_around_pts(pts, height=1.8)
        obstacle_map = self.get_obstacle_map(height=1.8)
        kernel_size = int(0.3 / self._voxel_size)
        kernel = np.ones((kernel_size, kernel_size))
        obstacle_map_convolved = ndimage.convolve(
            obstacle_map.astype(float), kernel, mode="constant", cval=0.0
        )

        # color the base map
        ft_map[unoccupied_high > 0] = [200, 200, 200]  # free (tall) space
        ft_map[(self.unexplored == 0) & (unoccupied_high > 0)] = [
            194,
            246,
            198,
        ]  # explored & free
        ft_map[
            (obstacle_map_convolved > 0) & (obstacle_map_convolved < kernel_size**2 / 2)
        ] = [100, 100, 100]
        ft_map[(obstacle_map_convolved >= kernel_size**2 / 2)] = [0, 0, 0]
        ax1.imshow(ft_map)
        ax1.axis("off")

        # --- optional object-score heat overlay (unchanged) ---
        if (
            hasattr(self, "_object_score_avg")
            and isinstance(self._object_score_avg, np.ndarray)
            and self._object_score_avg.ndim == 3
            and overlay_clip
        ):
            vol = self._object_score_avg.astype(np.float32)
            Hm, Wm = ft_map.shape[:2]
            if vol.shape[0] == Hm and vol.shape[1] == Wm:
                heat2d_raw = np.nanmax(vol, axis=2)
            elif vol.shape[0] == Wm and vol.shape[1] == Hm:
                heat2d_raw = np.nanmax(vol.transpose(1, 0, 2), axis=2)
            else:
                heat2d_raw = np.nanmax(vol, axis=2)
                zoom_y = Hm / float(heat2d_raw.shape[0])
                zoom_x = Wm / float(heat2d_raw.shape[1])
                heat2d_raw = ndimage.zoom(heat2d_raw, (zoom_y, zoom_x), order=1)

            heat2d = heat2d_raw.astype(np.float32)
            explored_mask = self.unexplored == 0
            free_mask = unoccupied_high > 0
            occupied_mask = ~free_mask

            valid = np.isfinite(heat2d)
            if np.any(valid):
                vmin, vmax = np.nanmin(heat2d[valid]), np.nanmax(heat2d[valid])
            else:
                vmin, vmax = 0.0, 1.0
            heat_norm = (heat2d - vmin) / (max(vmax - vmin, 1e-8))
            heat_norm = np.nan_to_num(np.clip(heat_norm, 0.0, 1.0))

            im_heat = ax1.imshow(
                heat_norm,
                cmap="inferno",
                vmin=0.0,
                vmax=1.0,
                alpha=np.where(
                    occupied_mask, 0.15, np.where(explored_mask & free_mask, 0.65, 0.25)
                ),
            )
            cbar = fig.colorbar(im_heat, ax=ax1, fraction=0.046, pad=0.04)
            cbar.set_label("Object score (0–1)")

        # --- lookahead region overlay (translucent blue) ---
        if show_look_ahead:
            _, unoccupied_high_ahead = self.get_island_around_pts(
                pts, height=1.8, look_ahead=True
            )
            lookahead_mask = unoccupied_high_ahead > 0

            # Use an RGBA image so the per-pixel alpha works reliably with imshow.
            overlay = np.zeros((h, w, 4), dtype=float)
            overlay[..., :3] = np.array([0.20, 0.45, 1.00])  # blue tint
            overlay[..., 3] = 0.28 * lookahead_mask.astype(float)
            ax1.imshow(overlay)

        # --- agent marker + heading ---
        cur_point = self.normal2voxel(pos_habitat_to_normal(pts))
        agent_orientation = self.rad2vector(angle)
        ax1.scatter(
            cur_point[1],
            cur_point[0],
            c=(23 / 255, 188 / 255, 243 / 255),
            s=400,
            label="current",
        )
        ax1.plot(
            [cur_point[1], cur_point[1] + agent_orientation[1] * 5 * arr_scale],
            [cur_point[0], cur_point[0] + agent_orientation[0] * 5 * arr_scale],
            color="black",
            linewidth=5 * arr_scale,
        )

        # --- snapshot wedges (unchanged) ---
        for key, snapshot in snapshots.items():
            obs_point = snapshot.obs_point[:2]
            obj_points = [
                self.habitat2voxel(objects[obj_id]["bbox"].center)[:2]
                for obj_id in snapshot.cluster
            ]
            obj_center = np.mean(obj_points, axis=0)
            obj_angles = [
                np.degrees(np.arctan2(p[0] - obs_point[0], p[1] - obs_point[1]))
                for p in obj_points
            ]
            obj_angles = [a if a > 0 else a + 360 for a in obj_angles]
            if max(obj_angles) - min(obj_angles) > 180:
                obj_angles = [a - 360 if a > 180 else a for a in obj_angles]
            radius = np.linalg.norm(obj_points - obs_point, axis=1).max()
            wedge = Wedge(  # Matplotlib wedge patch.
                center=(obs_point[1], obs_point[0]),
                r=radius,
                theta1=min(obj_angles) - 5,
                theta2=max(obj_angles) + 5,
                color=snapshot.color,
                alpha=0.3,
            )
            ax1.add_patch(wedge)

        # --- draw frontiers (regular = magenta; lookahead = orange) ---
        def _draw_frontier_arrow(frontier, color, highlight=False):
            normal = frontier.orientation
            dx, dy = normal * 10 * arr_scale
            arrow = FancyArrowPatch(  # Fancy arrow patch for styled arrows.
                posA=(frontier.position[1], frontier.position[0]),
                posB=(frontier.position[1] + dy, frontier.position[0] + dx),
                arrowstyle=f"Simple, tail_width={0.5}, head_width={5}, head_length={5}",
                linewidth=3,
                color=color,
                mutation_scale=1,
            )
            if highlight:
                arrow.set_path_effects(
                    [pe.Stroke(linewidth=5, foreground="red"), pe.Normal()]
                )
            ax1.scatter(
                frontier.position[1], frontier.position[0], color=color, s=30, alpha=1
            )
            ax1.add_patch(arrow)

        # regular frontiers (magenta)
        for ft in getattr(self, "frontiers", []):
            _draw_frontier_arrow(
                ft, color="m", highlight=(getattr(self, "max_point", None) == ft)
            )

        # lookahead frontiers (orange)
        if show_look_ahead:
            for ft in getattr(self, "frontiers_ahead", []):
                _draw_frontier_arrow(ft, color="#ff7f0e", highlight=False)

        # --- legend (lightweight) ---
        legend_elems = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                label="Frontier",
                markerfacecolor="m",
                markersize=8,
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                label="Frontier (lookahead)",
                markerfacecolor="#ff7f0e",
                markersize=8,
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                label="Lookahead free region",
                markerfacecolor="#3a73ff",
                alpha=0.6,
                markersize=8,
            ),
        ]
        ax1.legend(handles=legend_elems, loc="lower right", frameon=True)

        return fig

    def agent_step(
        self,
        pts,
        angle,
        objects: MapObjectDict[int, Dict],
        snapshots: Dict[str, SnapShot],
        pathfinder,
        cfg,
        path_points=None,
        save_visualization=True,
    ):
        if self.max_point is None or self.target_point is None:
            logging.error(
                f"Error in agent_step: max_point or next_point is None: {self.max_point}, {self.target_point}"
            )
            return (None,)
        # check the distance to next navigation point
        # if the target navigation point is too far
        # then just go to a point between the current point and the target point
        pts = pos_habitat_to_normal(pts)
        cur_point = self.normal2voxel(pts)
        max_dist_from_cur = (
            cfg.max_dist_from_cur_phase_1
            if isinstance(self.max_point, Frontier)
            else cfg.max_dist_from_cur_phase_2
        )  # in phase 2, the step size should be smaller
        dist, path_to_target = self.get_distance(
            cur_point[:2], self.target_point, height=pts[2], pathfinder=pathfinder
        )

        if dist > max_dist_from_cur:
            target_arrived = False
            if path_to_target is not None:
                # drop the y value of the path to avoid errors when calculating seg_length
                path_to_target = [np.asarray([p[0], 0.0, p[2]]) for p in path_to_target]
                # if the pathfinder find a path, then just walk along the path for max_dist_from_cur distance
                dist_to_travel = max_dist_from_cur
                next_point = None
                for i in range(len(path_to_target) - 1):
                    seg_length = np.linalg.norm(
                        path_to_target[i + 1] - path_to_target[i]
                    )
                    if seg_length < dist_to_travel:
                        dist_to_travel -= seg_length
                    else:
                        # find the point on the segment according to the length ratio
                        next_point_habitat = (
                            path_to_target[i]
                            + (path_to_target[i + 1] - path_to_target[i])
                            * dist_to_travel
                            / seg_length
                        )
                        next_point = self.normal2voxel(
                            pos_habitat_to_normal(next_point_habitat)
                        )[:2]
                        break
                if next_point is None:
                    # this is a very rare case that, the sum of the segment lengths is smaller than the dist returned by the pathfinder
                    # and meanwhile the max_dist_from_cur larger than the sum of the segment lengths
                    # resulting that the previous code cannot find a proper point in the middle of the path
                    # in this case, just go to the target point
                    next_point = self.target_point.copy()
                    target_arrived = True
            else:
                # if the pathfinder cannot find a path, then just go to a point between the current point and the target point
                logging.info(
                    f"pathfinder cannot find a path from {cur_point[:2]} to {self.target_point}, just go to a point between them"
                )
                walk_dir = self.target_point - cur_point[:2]
                walk_dir = walk_dir / np.linalg.norm(walk_dir)
                next_point = (
                    cur_point[:2] + walk_dir * max_dist_from_cur / self._voxel_size
                )
                # ensure next point is valid, otherwise go backward a bit
                try_count = 0
                while (
                    not self.check_within_bnds(next_point)
                    or not self.island[
                        int(np.round(next_point[0])), int(np.round(next_point[1]))
                    ]
                    or self.occupied[
                        int(np.round(next_point[0])), int(np.round(next_point[1]))
                    ]
                ):
                    next_point -= walk_dir
                    try_count += 1
                    if try_count > 1000:
                        logging.error(
                            f"Error in agent_step: cannot find a proper next point"
                        )
                        return (None,)
                next_point = np.round(next_point).astype(int)
        else:
            target_arrived = True
            next_point = self.target_point.copy()

        next_point_old = next_point.copy()
        next_point = adjust_navigation_point(
            next_point,
            self.occupied,
            voxel_size=self._voxel_size,
            max_adjust_distance=0.1,
        )

        # determine the direction
        if target_arrived:  # if the next arriving position is the target point
            if isinstance(self.max_point, Frontier):
                # direction = self.rad2vector(angle)  # if the target is a frontier, then the agent's orientation does not change
                direction = (
                    self.target_point - cur_point[:2]
                )  # if the target is a frontier, then the agent should face the target point
            else:
                direction = (
                    self.max_point.position - cur_point[:2]
                )  # if the target is an object, then the agent should face the object
        else:  # the agent is still on the way to the target point
            direction = next_point - cur_point[:2]
        if (
            np.linalg.norm(direction) < 1e-6
        ):  # this is a rare case that next point is the same as the current point
            # usually this is a problem in the pathfinder
            logging.warning(
                f"Warning in agent_step: next point is the same as the current point when determining the direction"
            )
            direction = self.rad2vector(angle)
        direction = direction / np.linalg.norm(direction)

        fig = None
        if save_visualization:
            h, w = self._tsdf_vol_cpu.shape[:2]
            h = 8 * h / w
            arr_scale = 0.1 / self._voxel_size  # unit length is 1 at voxel_size=0.1m

            fig, ax1 = plt.subplots(figsize=(8, h))

            # ----- Base map -----
            ft_map = np.zeros(
                (self._tsdf_vol_cpu.shape[0], self._tsdf_vol_cpu.shape[1], 3),
                dtype=np.uint8,
            ) + np.asarray([[[255, 255, 255]]], dtype=np.uint8)

            _, unoccupied_high = self.get_island_around_pts(pts, height=1.8)
            obstacle_map = self.get_obstacle_map(height=1.8)

            kernel_size = int(0.3 / self._voxel_size)
            kernel = np.ones((kernel_size, kernel_size))
            obstacle_map_convolved = ndimage.convolve(
                obstacle_map.astype(float), kernel, mode="constant", cval=0.0
            )

            ft_map[unoccupied_high > 0] = [200, 200, 200]
            ft_map[(self.unexplored == 0) & (unoccupied_high > 0)] = [194, 246, 198]
            ft_map[
                (obstacle_map_convolved > 0)
                & (obstacle_map_convolved < kernel_size**2 / 2)
            ] = [100, 100, 100]
            ft_map[(obstacle_map_convolved >= kernel_size**2 / 2)] = [0, 0, 0]

            ax1.imshow(ft_map)  # keep default origin='upper' to match (x=col, y=row)
            ax1.axis("off")

            # ----- Look-ahead explored overlay -----
            # Show cells explored in _explore_vol_mid_cpu that are NOT already explored in _explore_vol_cpu
            # this also improves the contrast on the map visuals which helps show the agent path more clearly
            try:
                if hasattr(self, "_explore_vol_mid_cpu") and isinstance(
                    self._explore_vol_mid_cpu, np.ndarray
                ):
                    explored_std_2d = (
                        np.sum(self._explore_vol_cpu, axis=-1) > 0
                    )  # shape (H, W)
                    explored_mid_2d = np.sum(self._explore_vol_mid_cpu, axis=-1) > 0

                    lookahead_only = explored_mid_2d & (~explored_std_2d)

                    if np.any(lookahead_only):
                        overlay_rgba = np.zeros(
                            (ft_map.shape[0], ft_map.shape[1], 4), dtype=float
                        )
                        # blue-ish color
                        overlay_rgba[..., 0] = 0.10
                        overlay_rgba[..., 1] = 0.60
                        overlay_rgba[..., 2] = 1.00
                        overlay_rgba[..., 3] = lookahead_only.astype(float) * 0.35
                        ax1.imshow(overlay_rgba, interpolation="nearest")
            except Exception as e:
                pass

            # Agent pose
            agent_orientation = self.rad2vector(angle)
            ax1.scatter(
                cur_point[1],
                cur_point[0],
                c=(23 / 255, 188 / 255, 243 / 255),
                s=400,
                label="current",
            )
            end_x, end_y = (
                cur_point[1] + agent_orientation[1] * 5 * arr_scale,
                cur_point[0] + agent_orientation[0] * 5 * arr_scale,
            )
            ax1.plot(
                [cur_point[1], end_x],
                [cur_point[0], end_y],
                color="black",
                linewidth=5 * arr_scale,
            )

            # Snapshot wedges
            for key, snapshot in snapshots.items():
                obs_point = snapshot.obs_point[:2]
                obj_points = [
                    self.habitat2voxel(objects[obj_id]["bbox"].center)[:2]
                    for obj_id in snapshot.cluster
                ]
                obj_center = np.mean(obj_points, axis=0)
                view_direction = obj_center - obs_point
                center_angle = (
                    np.arctan2(view_direction[0], view_direction[1]) * 180 / np.pi
                )

                obj_angles = [
                    np.arctan2(obj_point[0] - obs_point[0], obj_point[1] - obs_point[1])
                    * 180
                    / np.pi
                    for obj_point in obj_points
                ]
                obj_angles = [a if a > 0 else a + 360 for a in obj_angles]
                if max(obj_angles) - min(obj_angles) > 180:
                    obj_angles = [a - 360 if a > 180 else a for a in obj_angles]

                radius = np.linalg.norm(obj_points - obs_point, axis=1).max()
                wedge = Wedge(
                    center=(obs_point[1], obs_point[0]),
                    r=radius,
                    theta1=min(obj_angles) - 5,
                    theta2=max(obj_angles) + 5,
                    color=snapshot.color,
                    alpha=0.3,
                )

                if (
                    isinstance(self.max_point, SnapShot)
                    and snapshot.image == self.max_point.image
                ):
                    edge_width = 7
                    wedge_edge = Wedge(
                        center=(obs_point[1], obs_point[0]),
                        r=radius,
                        theta1=min(obj_angles) - 5,
                        theta2=max(obj_angles) + 5,
                        facecolor="none",
                        edgecolor="red",
                        linewidth=edge_width,
                    )
                    ax1.add_patch(wedge_edge)

                ax1.add_patch(wedge)
                for obj_id in snapshot.cluster:
                    obj_vox = self.habitat2voxel(objects[obj_id]["bbox"].center)
                    ax1.scatter(obj_vox[1], obj_vox[0], color=snapshot.color, s=30)

            if isinstance(self.max_point, SnapShot):
                for obj_id in self.max_point.cluster:
                    obj_vox = self.habitat2voxel(objects[obj_id]["bbox"].center)
                    ax1.scatter(obj_vox[1], obj_vox[0], color="r", s=30)

            # Regular frontiers (magenta)
            for frontier in self.frontiers:
                ax1.scatter(
                    frontier.position[1], frontier.position[0], color="m", s=30, alpha=1
                )
                normal = frontier.orientation
                dx, dy = normal * 10 * arr_scale
                arrow = FancyArrowPatch(
                    posA=(frontier.position[1], frontier.position[0]),
                    posB=(frontier.position[1] + dy, frontier.position[0] + dx),
                    arrowstyle=f"Simple, tail_width={0.5}, head_width={5}, head_length={5}",
                    linewidth=3,
                    color="m",
                    mutation_scale=1,
                )
                if isinstance(self.max_point, Frontier) and frontier == self.max_point:
                    ax1.scatter(
                        frontier.position[1],
                        frontier.position[0],
                        color="r",
                        s=30,
                        alpha=1,
                    )
                    arrow.set_path_effects(
                        [pe.Stroke(linewidth=5, foreground="red"), pe.Normal()]
                    )
                ax1.add_patch(arrow)

            # Look-ahead frontiers (cyan)
            if hasattr(self, "frontiers_ahead") and self.frontiers_ahead:
                for frontier in self.frontiers_ahead:
                    ax1.scatter(
                        frontier.position[1],
                        frontier.position[0],
                        color="c",
                        s=30,
                        alpha=1,
                    )
                    normal = frontier.orientation
                    dx, dy = normal * 10 * arr_scale
                    arrow = FancyArrowPatch(
                        posA=(frontier.position[1], frontier.position[0]),
                        posB=(frontier.position[1] + dy, frontier.position[0] + dx),
                        arrowstyle=f"Simple, tail_width={0.5}, head_width={5}, head_length={5}",
                        linewidth=3,
                        color="c",
                        mutation_scale=1,
                    )
                    ax1.add_patch(arrow)

        # Convert back to world coordinates
        next_point_normal = next_point * self._voxel_size + self._vol_origin[:2]

        # Find the yaw angle again
        next_yaw = np.arctan2(direction[1], direction[0]) - np.pi / 2

        if path_points is not None:
            updated_path_points = self.update_path_points(
                path_points, next_point_normal
            )
        else:
            updated_path_points = None

        # set the surrounding points of the next point as explored
        unoccupied_coords = np.argwhere(self.unoccupied)
        dists_unoccupied = np.linalg.norm(unoccupied_coords - next_point, axis=1)
        near_coords = unoccupied_coords[
            dists_unoccupied < cfg.surrounding_explored_radius / self._voxel_size
        ]
        self._explore_vol_cpu[near_coords[:, 0], near_coords[:, 1], :] = 1

        if target_arrived:
            self.max_point = None
            self.target_point = None

        return (
            self.normal2habitat(next_point_normal),
            next_yaw,
            next_point,
            fig,
            updated_path_points,
            target_arrived,
        )

    def get_island_around_pts(self, pts, fill_dim=0.4, height=0.4, look_ahead=False):
        """Find the empty space around the point (x,y,z) in the world frame"""
        # Convert to voxel coordinates
        cur_point = self.normal2voxel(pts)

        # Check if the height voxel is occupied
        height_voxel = int(height / self._voxel_size) + self.min_height_voxel
        unoccupied = np.logical_and(
            self._tsdf_vol_cpu[:, :, height_voxel] > 0, self._tsdf_vol_cpu[:, :, 0] < 0
        )  # check there is ground below

        for point in self.init_points:
            unoccupied[point[0], point[1]] = 1

        # Find the connected component closest to the current location is, if the current location is not free
        # this is a heuristic to determine reachable space, although not perfect
        islands = measure.label(unoccupied, connectivity=1)
        if unoccupied[cur_point[0], cur_point[1]] == 1:
            islands_ind = islands[cur_point[0], cur_point[1]]  # use current one
        else:
            # find the closest one - tbh, this should not happen, but it happens when the robot cannot see the space immediately in front of it because of camera height and fov
            y, x = np.ogrid[: unoccupied.shape[0], : unoccupied.shape[1]]
            dist_all = np.sqrt((x - cur_point[1]) ** 2 + (y - cur_point[0]) ** 2)
            dist_all[islands == islands[cur_point[0], cur_point[1]]] = np.inf
            island_coords = np.unravel_index(np.argmin(dist_all), dist_all.shape)
            islands_ind = islands[island_coords[0], island_coords[1]]
        island = islands == islands_ind

        assert (islands == 0).sum() == (unoccupied == 0).sum(), (
            f"{(islands == 0).sum()} != {(unoccupied == 0).sum()}"
        )

        # also we need to include the island of all existing frontiers when calculating island at the same height as frontier
        if abs(height - self.occupancy_height) < 1e-3:
            for frontier in self.frontiers_ahead if look_ahead else self.frontiers:
                frontier_inds = islands[frontier.region]
                # get the most common index
                mode_result = stats.mode(frontier_inds, axis=None)
                frontier_ind = mode_result.mode
                if frontier_ind != 0:
                    island = island | (islands == frontier_ind)

        return island, unoccupied

    def get_frontier_region_map(self, frontier_coordinates, look_ahead=False):
        # frontier_coordinates: [N, 2] ndarray of the coordinates covered by the frontier in voxel space
        region_map = np.zeros_like(
            self.frontier_map_ahead if look_ahead else self.frontier_map, dtype=bool
        )
        for coord in frontier_coordinates:
            region_map[coord[0], coord[1]] = True
        return region_map

    def create_frontier(
        self, ft_data: dict, frontier_edge_areas, cur_point, look_ahead=False
    ) -> Frontier:
        ft_direction = np.array([np.cos(ft_data["angle"]), np.sin(ft_data["angle"])])

        kernel = np.array(
            [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ]
        )
        frontier_edge = ndimage.convolve(
            ft_data["region"].astype(int), kernel, mode="constant", cval=0
        )

        frontier_edge_areas_filtered = np.asarray(
            [p for p in frontier_edge_areas if 2 <= frontier_edge[p[0], p[1]] <= 12]
        )
        if len(frontier_edge_areas_filtered) > 0:
            frontier_edge_areas = frontier_edge_areas_filtered

        all_directions = frontier_edge_areas - cur_point[:2]
        all_direction_norm = np.linalg.norm(all_directions, axis=1, keepdims=True)
        all_direction_norm = np.where(
            all_direction_norm == 0, np.inf, all_direction_norm
        )
        all_directions = all_directions / all_direction_norm

        # the center is the closest point in the edge areas from current point that have close cosine angles
        cos_sim_rank = np.argsort(-np.dot(all_directions, ft_direction))
        center_candidates = np.asarray(
            [frontier_edge_areas[idx] for idx in cos_sim_rank[:5]]
        )
        center = center_candidates[
            np.argmin(np.linalg.norm(center_candidates - cur_point[:2], axis=1))
        ]
        center = adjust_navigation_point(
            center,
            self.occupied_ahead if look_ahead else self.occupied,
            max_dist=0.5,
            max_adjust_distance=0.3,
            voxel_size=self._voxel_size,
        )

        region = ft_data["region"]

        # allocate an id for the frontier
        if look_ahead:
            frontier_id = self.frontier_counter_ahead
            self.frontier_map_ahead[region] = frontier_id
            self.frontier_counter_ahead += 1
        else:
            frontier_id = self.frontier_counter
            self.frontier_map[region] = frontier_id
            self.frontier_counter += 1

        return Frontier(
            position=center,
            orientation=ft_direction,
            region=region,
            frontier_id=frontier_id,
        )

    def free_frontier(self, frontier: Frontier, look_ahead=False):
        if look_ahead:
            self.frontier_map_ahead[self.frontier_map_ahead == frontier.frontier_id] = 0
        else:
            self.frontier_map[self.frontier_map == frontier.frontier_id] = 0
