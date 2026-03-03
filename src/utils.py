import numpy as np
from PIL import Image
import habitat_sim
from habitat_sim.utils.common import quat_to_angle_axis, quat_from_coeffs
import quaternion

import torch
import torch.nn.functional as F


def depth_to_normals(depth, fx: float, fy: float, device) -> np.ndarray:
    # Add missing channel dimension if needed
    d = torch.as_tensor(depth, dtype=torch.float32, device=device)
    if d.ndim == 2:
        d = d.unsqueeze(0).unsqueeze(0)  # (B,1,H,W)

    sobel = torch.tensor(
        [
            [[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]],
            [[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]],
            [[[0, 0, 0], [0, 0, 0], [0, 0, 0]]],
        ],
        dtype=d.dtype,
        device=device,
    )

    # Get gradients from depth map
    grads = F.conv2d(d, sobel, padding=1)  # (B,3,H,W)
    dz_dy, dz_dx = grads[:, 0], grads[:, 1]  # split channels
    inv_z = d.clamp(min=1e-6).reciprocal()  # 1/z

    # Create focal length scaled normals
    n_x = -dz_dx * fx * inv_z  # fx with dx
    n_y = -dz_dy * fy * inv_z  # fy with dy
    n_z = torch.ones_like(n_x)
    normals = torch.cat([n_x, n_y, n_z], dim=1)  # (B,3,H,W)
    normals = F.normalize(normals, dim=1, eps=1e-6).nan_to_num_(0.0)

    # Convert to 255 range RGB image
    first = normals[0]
    img = (
        ((first.permute(1, 2, 0).cpu().numpy() + 1) * 0.5 * 255)
        .clip(0, 255)
        .astype(np.uint8)
    )  # (H,W,3)

    return img


def resize_image(image, target_h, target_w):
    # image: np.array, h, w, c
    image = Image.fromarray(image)
    image = image.resize((target_w, target_h))
    return np.array(image)


def rgba2rgb(rgba, background=(255, 255, 255)):
    row, col, ch = rgba.shape

    if ch == 3:
        return rgba

    assert ch == 4, "RGBA image has 4 channels."

    rgb = np.zeros((row, col, 3), dtype="float32")
    r, g, b, a = rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2], rgba[:, :, 3]

    a = np.asarray(a, dtype="float32") / 255.0

    R, G, B = background

    rgb[:, :, 0] = r * a + (1.0 - a) * R
    rgb[:, :, 1] = g * a + (1.0 - a) * G
    rgb[:, :, 2] = b * a + (1.0 - a) * B

    return np.asarray(rgb, dtype="uint8")


def get_pts_angle_aeqa(init_pts, init_quat):
    pts = np.asarray(init_pts)

    init_quat = quaternion.quaternion(*init_quat)
    angle, axis = quat_to_angle_axis(init_quat)
    angle = angle * axis[1] / np.abs(axis[1])

    return pts, angle


def get_pts_angle_goatbench(init_pos, init_rot):
    pts = np.asarray(init_pos)

    init_quat = quat_from_coeffs(init_rot)
    angle, axis = quat_to_angle_axis(init_quat)
    angle = angle * axis[1] / np.abs(axis[1])

    return pts, angle


def calc_agent_subtask_distance(curr_pts, viewpoints, pathfinder):
    # calculate the distance to the nearest view point
    all_distances = []
    for viewpoint in viewpoints:
        path = habitat_sim.ShortestPath()
        path.requested_start = curr_pts
        path.requested_end = viewpoint
        found_path = pathfinder.find_path(path)
        if not found_path:
            all_distances.append(np.inf)
        else:
            all_distances.append(path.geodesic_distance)
    return min(all_distances)
