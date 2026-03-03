import logging
from typing import Tuple, Optional, Union
import random

from src.eval_utils_gpt_aeqa import explore_step
from src.tsdf_planner import TSDFPlanner, SnapShot, Frontier
from src.scene_aeqa import Scene
from src.logger_aeqa import Logger


def query_vlm_for_response(
    question: str,
    scene: Scene,
    tsdf_planner: TSDFPlanner,
    rgb_egocentric_views: list,
    logger: Logger,
    question_id,
    question_category,
    step_number: int,
    cfg,
    frontier_distances: list = None,
    frontier_distances_to_target: list = None,
    depth_egocentric_views: list = None,
    norm_egocentric_views: list = None,
    verbose: bool = False,
    relevant_rooms=[],
) -> Optional[Tuple[Union[SnapShot, Frontier], str, int]]:
    # prepare input for vlm
    step_dict = {}

    # prepare snapshots
    object_id_to_name = {
        obj_id: obj["class_name"] for obj_id, obj in scene.objects.items()
    }
    step_dict["obj_map"] = object_id_to_name
    step_dict["snapshot_objects"] = {}
    step_dict["snapshot_imgs"] = {}
    step_dict["clip_snapshot_objects"] = {}

    # we can query these later to get additional modalities
    step_dict["depth_snapshot_imgs"] = {}
    step_dict["norm_snapshot_imgs"] = {}

    # use this to track alignment scores
    step_dict["alignment_scores"] = {}
    step_dict["detected_room"] = {}

    for rgb_id, snapshot in scene.snapshots.items():
        step_dict["snapshot_objects"][rgb_id] = snapshot.cluster
        step_dict["clip_snapshot_objects"][rgb_id] = snapshot.clipseg_detected_objects

        step_dict["alignment_scores"][rgb_id] = snapshot.alignment_score
        step_dict["detected_room"][rgb_id] = snapshot.detected_room

        step_dict["snapshot_imgs"][rgb_id] = scene.all_observations[rgb_id]

        depth_id = rgb_id.replace(".png", "_depth.png")
        step_dict["depth_snapshot_imgs"][depth_id] = scene.all_observations[depth_id]

        norm_id = rgb_id.replace(".png", "_norm.png")
        step_dict["norm_snapshot_imgs"][norm_id] = scene.all_observations[norm_id]

    # prepare frontier
    valid_frontiers = [f for f in tsdf_planner.frontiers if f.cooldown_status == 0]
    if len(valid_frontiers) == 0:
        tsdf_planner.deactivate_frontier_cooldown()
        valid_frontiers = [f for f in tsdf_planner.frontiers if f.cooldown_status == 0]

    step_dict.update(
        {
            "frontier_imgs": [f.feature for f in valid_frontiers],
            "frontier_depth_imgs": [f.depth_feature for f in valid_frontiers],
            "frontier_rooms": [f.detected_room for f in valid_frontiers],
            "frontier_img_paths": [
                f.image for f in valid_frontiers
            ],
            "frontier_alignment_scores": [
                f.alignment_score for f in valid_frontiers
            ],
            "frontier_ids": [f.frontier_id for f in valid_frontiers],
        }
    )
    frontier_positions, frontier_positions_habitat_rotated = (
        tsdf_planner.get_frontier_positions_world()
    )

    # prepare egocentric views
    if cfg.egocentric_views:
        step_dict["egocentric_views"] = rgb_egocentric_views
        step_dict["depth_egocentric_views"] = depth_egocentric_views
        step_dict["norm_egocentric_views"] = norm_egocentric_views
        step_dict["use_egocentric_views"] = True

    # prepare question
    step_dict["question"] = question
    step_dict["question_category"] = question_category
    step_dict["relevant_rooms"] = relevant_rooms

    # query vlm
    processed_response, step_info = explore_step(
        step_dict,
        cfg,
        step_number,
        frontier_distances=frontier_distances,
        verbose=verbose,
    )
    tsdf_planner.decrement_frontier_cooldown()

    outputs = processed_response.final_response
    snapshot_id_mapping = processed_response.snapshot_id_mapping
    frontier_id_mapping = processed_response.frontier_id_mapping
    reason = processed_response.final_reason
    n_filtered_snapshots = processed_response.num_snapshots
    decision = processed_response.final_decision
    prediction_set_size = processed_response.prediction_set_size

    logging.info(f"Prediction set size {prediction_set_size}")

    # step_save_data
    step_info["agent_position"] = scene.agent.state.position.tolist()
    step_info["frontier_positions"] = frontier_positions
    step_info["frontier_positions_habitat_rotated"] = frontier_positions_habitat_rotated
    explored_voxels, unexplored_voxels = tsdf_planner.get_coverage()
    step_info["explored_voxels"] = int(explored_voxels)
    step_info["unexplored_voxels"] = int(unexplored_voxels)

    logger.log_question_step_info(question_id, step_number, step_info)

    if outputs is None:
        logging.error(f"explore_step failed and returned None")
        return None
    logging.info(f"Response: [{outputs}]\nReason: [{reason}]")

    if decision is not None:
        logging.info(f"Decision: [{decision}]")

    # parse returned results
    try:
        target_type, target_index = outputs.split(" ")[0], outputs.split(" ")[1]
        logging.info(f"Prediction: {target_type}, {target_index}")
    except:
        logging.info(f"Wrong output format, failed!")
        return None

    if target_type not in ["snapshot", "frontier"]:
        logging.info(f"Wrong target type: {target_type}, failed!")
        return None

    if target_type == "snapshot":
        if int(target_index) < 0 or int(target_index) >= len(snapshot_id_mapping):
            logging.info(
                f"Target index can not match real objects: {target_index}, failed!"
            )
            return None
        target_index = snapshot_id_mapping[int(target_index)]
        logging.info(f"The index of target snapshot {target_index}")

        # get the target snapshot
        if target_index < 0 or target_index >= len(scene.snapshots):
            logging.info(
                f"Predicted snapshot target index out of range: {target_index}, failed!"
            )
            return None

        pred_target_snapshot = list(scene.snapshots.values())[target_index]
        logging.info(
            "Pred_target_class: "
            + str(
                " ".join(
                    [
                        object_id_to_name[obj_id]
                        for obj_id in pred_target_snapshot.cluster
                    ]
                )
            )
        )
        logging.info(f"Next choice Snapshot of {pred_target_snapshot.image}")

        return (
            pred_target_snapshot,
            reason,
            n_filtered_snapshots,
            prediction_set_size,
            target_type,
        )
    else:  # target_type == "frontier"
        if cfg.closest_frontier_baseline:  # go to closest frontier
            min_dist, min_dist_f_id = min(
                frontier_distances, key=lambda pair: pair[0]
            )  # pair is (distance, frontier_id), so pair[0] is distance
            pred_target_frontier = tsdf_planner.get_frontier_by_id(min_dist_f_id)
            target_point = pred_target_frontier.position
            reason = "this is the closest frontier"

            logging.info(
                f"Using closest frontier only, closest frontier is {min_dist} meters away"
            )
        elif (
            cfg.oracle
        ):  # go to frontier closest to target point (Express Bench dataset only)
            if frontier_distances_to_target is None:
                logging.info(
                    f"Distances from frontier(s) to target point could not be computed"
                )
                return None

            min_dist, min_dist_f_id = min(
                frontier_distances_to_target, key=lambda pair: pair[0]
            )  # pair is (distance, frontier_id), so pair[0] is distance
            pred_target_frontier = tsdf_planner.get_frontier_by_id(min_dist_f_id)
            target_point = pred_target_frontier.position
            reason = "this is the closest frontier to the target point"
            step_info["selected_frontier_position"] = target_point.tolist()

            logging.info(
                f"Closest frontier to target point is frontier {min_dist_f_id} at {min_dist} meters away"
            )
        elif cfg.random_frontier:  # random frontier selection
            pred_target_frontier = random.choice(tsdf_planner.frontiers)
            target_point = pred_target_frontier.position
            reason = "random frontier selection"

            logging.info(
                f"Using random frontier only, selected frontier at {target_point}"
            )
        else:  # VLM guided exploration
            target_index = int(target_index)
            print("target_index", target_index)

            # Error handling in case of VLM hallucination
            if target_index < 0 or target_index > len(frontier_id_mapping):
                logging.info(
                    f"Next choice Frontier index {target_index} exceeds possible options, defaulting to last element"
                )
                target_index = -1

            if cfg.dynamic_exploration_mode_swapping and prediction_set_size > 1:
                min_dist_original, min_dist_f_id_original = min(
                    frontier_distances, key=lambda pair: pair[0]
                )  # pair is (distance, frontier_id), so pair[0] is distance

                filtered_distances = [
                    (dist, f_id)
                    for dist, f_id in frontier_distances
                    if f_id in frontier_id_mapping
                ]
                min_dist, min_dist_f_id = min(
                    filtered_distances, key=lambda pair: pair[0]
                )

                pred_target_frontier = tsdf_planner.get_frontier_by_id(min_dist_f_id)
                target_point = pred_target_frontier.position

                if min_dist_f_id_original != min_dist_f_id:
                    logging.info(
                        f"Behavior changed, would have picked {min_dist_f_id_original} but instead chose {min_dist_f_id}"
                    )
                    step_info["before_filter_closest_frontier"] = min_dist_f_id_original
                    step_info["after_filter_closest_frontier"] = min_dist_f_id
                else:
                    step_info["before_filter_closest_frontier"] = min_dist_f_id_original
                    step_info["after_filter_closest_frontier"] = min_dist_f_id_original

                step_info["selected_frontier_position"] = target_point.tolist()

                logging.info(f"Closest frontier is {min_dist} meters away")
            else:  # we use the VLM selected frontier
                selected_frontier_id = frontier_id_mapping[target_index]
                pred_target_frontier = tsdf_planner.get_frontier_by_id(
                    selected_frontier_id
                )
                target_point = pred_target_frontier.position
                step_info["selected_frontier_position"] = target_point.tolist()
                logging.info(f"Next choice: Frontier at {target_point}")

        frontier_position, frontier_position_habitat_rotated = (
            tsdf_planner.get_frontier_positions_world(
                frontier_id=pred_target_frontier.frontier_id
            )
        )
        step_info["selected_frontier_position"] = frontier_position
        step_info["selected_frontier_position_habitat_rotated"] = (
            frontier_position_habitat_rotated
        )

        logger.log_question_step_info(question_id, step_number, step_info)

        return (
            pred_target_frontier,
            reason,
            n_filtered_snapshots,
            prediction_set_size,
            target_type,
        )
