import os, sys, warnings

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HABITAT_SIM_LOG"] = "quiet"

os.environ["MAGNUM_LOG"] = "quiet"
warnings.filterwarnings("ignore", category=FutureWarning)

DISK = "./downloaded_models"
os.environ["HF_HOME"] = DISK
os.environ["TORCH_HOME"] = f"{DISK}/torch"

import argparse
from omegaconf import OmegaConf
import random
import numpy as np
import torch
import types
import time
import json
import logging
import matplotlib.pyplot as plt

import open_clip
from ultralytics import SAM, YOLOWorld

from src.habitat import pose_habitat_to_tsdf
from src.geom import get_cam_intr, get_scene_bnds
from src.tsdf_planner import TSDFPlanner, Frontier, SnapShot
from src.scene_aeqa import Scene
from src.utils import resize_image, get_pts_angle_aeqa, depth_to_normals
from src.query_vlm_aeqa import query_vlm_for_response
from src.logger_aeqa import Logger
from src.const import *

from models.model_registry import *
from models.Qwen.Qwen_local import *

if not hasattr(torch, "compiler"):
    torch.compiler = types.SimpleNamespace()

if not hasattr(torch.compiler, "is_compiling"):
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "is_compiling"):
        torch.compiler.is_compiling = torch._dynamo.is_compiling
    else:
        torch.compiler.is_compiling = lambda: False


def load_local_vlm(cfg):
    if cfg.use_Qwen_32B:
        loader = get_qwen_2_5_VL_32B
    else:
        loader = get_qwen_2_5_VL_7B

    model, processor = loader()
    return model, processor


def main(cfg, start_ratio=0.0, end_ratio=1.0):
    # load the default concept graph config
    cfg_cg = OmegaConf.load(cfg.concept_graph_config_path)
    OmegaConf.resolve(cfg_cg)

    img_height = cfg.img_height
    img_width = cfg.img_width
    cam_intr = get_cam_intr(cfg.hfov, img_height, img_width)
    fx, fy = cam_intr[0, 0], cam_intr[1, 1]

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    # Load dataset
    questions_list = json.load(open(cfg.questions_list_path, "r"))
    total_questions = len(questions_list)
    # sort the data according to the question id
    questions_list = sorted(questions_list, key=lambda x: x["question_id"])
    logging.info(f"Total number of questions: {total_questions}")
    # only process a subset of the questions
    questions_list = questions_list[
        int(start_ratio * total_questions) : int(end_ratio * total_questions)
    ]
    logging.info(f"number of questions after splitting: {len(questions_list)}")
    logging.info(f"question path: {cfg.questions_list_path}")

    # load eCDF for prediction set building
    _ = get_Holm_Bonferroni_eCDF(eCDF_path=cfg.holm_bonferroni_eCDF)
    logging.info(f"Load eCDF successful!")

    # load detection and segmentation models
    detection_model = YOLOWorld(f"downloaded_models/{cfg.yolo_model_name}")
    logging.info(f"Load YOLO model {cfg.yolo_model_name} successful!")

    sam_predictor = SAM(f"downloaded_models/{cfg.sam_model_name}")  # UltraLytics SAM
    logging.info(f"Load SAM model {cfg.sam_model_name} successful!")

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32",
        "laion2b_s34b_b79k",  # "ViT-H-14", "laion2b_s32b_b79k"
    )
    clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
    logging.info(f"Load CLIP model successful!")

    blip_client = None

    if cfg.use_remote_vlm:
        if qwen_api_server_check(port=cfg.vlm_server_port, host_name=cfg.host_name):
            logging.info("Connected to inference server.")
        else:
            logging.info("Warning: Inference server not reachable")
            cfg.use_remote_vlm = False
            logging.info("INFO: UPDATE use_remote_vlm == False")
            _, _ = load_local_vlm(cfg)

    else:
        _, _ = load_local_vlm(cfg)

    # Initialize the logger
    logger = Logger(
        cfg.output_dir,
        start_ratio,
        end_ratio,
        len(questions_list),
        voxel_size=cfg.tsdf_grid_size,
    )

    # Run all questions
    for question_idx, question_data in enumerate(questions_list):
        question_id = question_data["question_id"]
        scene_id = question_data["episode_history"]

        target_information = question_data.get("extra_property", {})
        target_position = target_information.get("position", None)
        if target_position is not None:
            target_position = np.array(target_position)

        if question_id in logger.success_list or question_id in logger.fail_list:
            logging.info(f"Question {question_id} already processed")
            continue
        if any([invalid_scene_id in scene_id for invalid_scene_id in INVALID_SCENE_ID]):
            logging.info(f"Skip invalid scene {scene_id}")
            continue
        logging.info(f"\n========\nIndex: {question_idx} Scene: {scene_id}")

        question = question_data["question"]
        question_category = question_data.get("category", None)
        answer = question_data["answer"]
        pts, angle = get_pts_angle_aeqa(
            question_data["position"], question_data["rotation"]
        )

        # question dissection with VLM
        additional_relevant_objects = []
        relevant_rooms = []

        # load scene
        try:
            del scene
        except:
            pass
        scene = Scene(
            scene_id,
            cfg,
            cfg_cg,
            detection_model,
            sam_predictor,
            clip_model,
            clip_preprocess,
            clip_tokenizer,
            blip_client,
            additional_relevant_objects,
        )

        # initialize the TSDF
        tsdf_planner = TSDFPlanner(
            vol_bnds=get_scene_bnds(scene.pathfinder, floor_height=pts[1])[0],
            voxel_size=cfg.tsdf_grid_size,
            floor_height=pts[1],
            floor_height_offset=0,
            pts_init=pts,
            init_clearance=cfg.init_clearance * 2,
            save_visualization=cfg.save_visualization,
            room_labels=OmegaConf.to_object(cfg.room_labels),
        )

        (
            episode_dir,
            eps_chosen_snapshot_dir,
            eps_frontier_dir,
            eps_snapshot_dir,
            eps_snapshot_annotated_dir,
        ) = logger.init_episode(
            question_id=question_id,
            init_pts_voxel=tsdf_planner.habitat2voxel(pts)[:2],
        )

        logging.info(f"\n\nQuestion id {question_id} initialization successful!")

        # run steps
        task_success = False
        cnt_step = -1
        gpt_answer = None
        n_filtered_snapshots = 0
        while cnt_step < cfg.num_step - 1:
            cnt_step += 1
            logging.info(f"\n== step: {cnt_step}")

            # (1) Observe the surroundings, update the scene graph and occupancy map
            # Determine the viewing angles for the current step
            if cnt_step == 0:
                angle_increment = cfg.extra_view_angle_deg_phase_2 * np.pi / 180
                total_views = 1 + cfg.extra_view_phase_2
            else:
                angle_increment = cfg.extra_view_angle_deg_phase_1 * np.pi / 180
                total_views = 1 + cfg.extra_view_phase_1
            all_angles = [
                angle + angle_increment * (i - total_views // 2)
                for i in range(total_views)
            ]
            # Let the main viewing angle be the last one to avoid potential overwriting problems
            main_angle = all_angles.pop(total_views // 2)
            all_angles.append(main_angle)

            rgb_egocentric_views = []
            depth_egocentric_views = []
            norm_egocentric_views = []
            all_added_obj_ids = []  # Record all the objects that are newly added in this step
            for view_idx, ang in enumerate(all_angles):
                # For each view
                obs, cam_pose = scene.get_observation(pts, ang)
                rgb = obs["color_sensor"]
                depth = obs["depth_sensor"]
                norm = obs.get("norm_sensor", None)

                obs_file_name = f"{cnt_step}-view_{view_idx}.png"
                with torch.no_grad():
                    # Concept graph pipeline update
                    annotated_rgb, added_obj_ids, _, clipseg_im = (
                        scene.update_scene_graph(
                            image_rgb=rgb[..., :3],
                            depth=depth,
                            intrinsics=cam_intr,
                            cam_pos=cam_pose,
                            pts=pts,
                            pts_voxel=tsdf_planner.habitat2voxel(pts),
                            img_path=obs_file_name,
                            frame_idx=cnt_step * total_views + view_idx,
                            question=question,
                            target_obj_mask=None,
                        )
                    )

                    resized_rgb = resize_image(rgb, cfg.prompt_h, cfg.prompt_w)
                    scene.all_observations[obs_file_name] = resized_rgb
                    rgb_egocentric_views.append(resized_rgb)

                    # added for additional modalities
                    if depth is not None:
                        resized_depth = resize_image(depth, cfg.prompt_h, cfg.prompt_w)
                        depth_obs_file_name = obs_file_name.replace(
                            ".png", "_depth.png"
                        )
                        scene.all_observations[depth_obs_file_name] = resized_depth
                        depth_egocentric_views.append(resized_depth)

                        # compute normals from depths
                        surface_normals = depth_to_normals(
                            depth, fx, fy, sam_predictor.device
                        )
                        resized_norm = resize_image(
                            surface_normals, cfg.prompt_h, cfg.prompt_w
                        )
                        norm_obs_file_name = obs_file_name.replace(".png", "_norm.png")
                        scene.all_observations[norm_obs_file_name] = resized_norm
                        norm_egocentric_views.append(resized_norm)

                    # Updates to scene graph, only RGB dependent
                    if cfg.save_visualization:
                        plt.imsave(
                            os.path.join(eps_snapshot_annotated_dir, obs_file_name),
                            annotated_rgb,
                        )
                    # else:
                    plt.imsave(os.path.join(eps_snapshot_dir, obs_file_name), rgb)

                    all_added_obj_ids += added_obj_ids

                # Clean up or merge redundant objects periodically
                scene.periodic_cleanup_objects(
                    frame_idx=cnt_step * total_views + view_idx, pts=pts
                )

                # Update depth map, occupancy map
                tsdf_planner.integrate(
                    color_im=rgb,
                    depth_im=depth,
                    clip_im=clipseg_im,
                    cam_intr=cam_intr,
                    cam_pose=pose_habitat_to_tsdf(cam_pose),
                    obs_weight=1.0,
                    margin_h=int(cfg.margin_h_ratio * img_height),
                    margin_w=int(cfg.margin_w_ratio * img_width),
                    explored_depth=cfg.explored_depth,
                )

            # (2) Update Memory Snapshots with hierarchical clustering
            # Choose all the newly added objects as well as the objects nearby as the cluster targets
            all_added_obj_ids = [
                obj_id for obj_id in all_added_obj_ids if obj_id in scene.objects
            ]
            for obj_id, obj in scene.objects.items():
                if (
                    np.linalg.norm(obj["bbox"].center[[0, 2]] - pts[[0, 2]])
                    < cfg.scene_graph.obj_include_dist + 0.5
                ):
                    all_added_obj_ids.append(obj_id)

            # NOTE: update snapshots purely with RGB
            scene.update_snapshots(
                obj_ids=set(all_added_obj_ids), min_detection=cfg.min_detection
            )
            logging.info(
                f"Step {cnt_step}, update snapshots, {len(scene.objects)} objects, {len(scene.snapshots)} snapshots"
            )

            # (3a) Update the Frontier Snapshots
            update_success = tsdf_planner.update_frontier_map(
                pts=pts,
                cfg=cfg.planner,
                scene=scene,
                blip_client=blip_client,
                cnt_step=cnt_step,
                question=question,
                save_frontier_image=cfg.save_visualization,
                eps_frontier_dir=eps_frontier_dir,
                prompt_img_size=(cfg.prompt_h, cfg.prompt_w),
                room_detection=cfg.room_based_prefilter,
            )
            if not update_success:
                logging.info("Warning! Update frontier map failed!")
                if cnt_step == 0:  # if the first step fails, we should stop
                    logging.info(
                        f"Question id {question_id} invalid: update_frontier_map failed!"
                    )
                    break

            # (3b) Update the look ahead Frontiers
            if cfg.look_ahead_frontiers:
                update_success = tsdf_planner.update_look_ahead_frontier_map(
                    pts=pts,
                    cfg=cfg.planner,
                    scene=scene,
                    blip_client=blip_client,
                    cnt_step=cnt_step,
                    question=question,
                    save_frontier_image=cfg.save_visualization,
                    eps_frontier_dir=eps_frontier_dir,
                    prompt_img_size=(cfg.prompt_h, cfg.prompt_w),
                )
                if not update_success:
                    logging.info("Warning! Update look ahead frontier map failed!")
                    if cnt_step == 0:  # if the first step fails, we should stop
                        logging.info(
                            f"Question id {question_id} invalid: update_look_ahead_frontier_map failed!"
                        )
                        break

            # (4) Choose the next navigation point by querying the VLM
            if cfg.choose_every_step:
                # if we choose to query vlm every step, we clear the target point every step
                if (
                    tsdf_planner.max_point is not None
                    and type(tsdf_planner.max_point) == Frontier
                ):
                    if not cfg.dynamic_commit_strategy:
                        # reset target point to allow the model to choose again
                        tsdf_planner.max_point = None
                        tsdf_planner.target_point = None

            if cfg.dynamic_commit_strategy and type(tsdf_planner.max_point) == SnapShot:
                logging.info(
                    "Dynamic commit: ignore new choice; continue to selected SnapShot"
                )

            if (
                (tsdf_planner.max_point is None and tsdf_planner.target_point is None)
                or (cfg.dynamic_commit_strategy and cfg.choose_every_step)
            ) and (not type(tsdf_planner.max_point) == SnapShot):
                # prepare frontier distances
                frontier_distances = tsdf_planner.get_frontier_distances(
                    pts, scene.pathfinder
                )

                # # # Compute distance to target for each frontier
                frontier_distances_to_target = None
                if target_position is not None:
                    frontier_distances_to_target = tsdf_planner.get_frontier_distances(
                        target_position, scene.pathfinder
                    )

                # query the VLM for the next navigation point, and the reason for the choice
                vlm_response = query_vlm_for_response(
                    question=question,
                    question_category=question_category,
                    scene=scene,
                    tsdf_planner=tsdf_planner,
                    rgb_egocentric_views=rgb_egocentric_views,
                    depth_egocentric_views=depth_egocentric_views,  # new depth modality
                    norm_egocentric_views=norm_egocentric_views,  # new norm modality
                    frontier_distances=frontier_distances,  # distances to frontiers
                    frontier_distances_to_target=frontier_distances_to_target,  # distances from frontiers to target
                    relevant_rooms=relevant_rooms,
                    logger=logger,
                    question_id=question_id,
                    step_number=cnt_step,
                    cfg=cfg,
                    verbose=True,
                )

                if vlm_response is None:
                    logging.info(
                        f"Question id {question_id} invalid: query_vlm_for_response failed!"
                    )
                    break

                (
                    max_point_choice,
                    gpt_answer,
                    n_filtered_snapshots,
                    step_prediction_set_size,
                    target_type,
                ) = vlm_response
                logging.info(f"Target type: {target_type}")

                # Decide what exploration state we currently have
                have_active = not (
                    tsdf_planner.max_point is None and tsdf_planner.target_point is None
                )
                change_choice = step_prediction_set_size == 1

                logging.info(f"Max point type is: {type(tsdf_planner.max_point)}")
                logging.info(f"Target point type is: {target_type}")

                # we are open to change if in dynamic commit heading to frontier and we recieve some new frontier option with set size 1
                if (
                    cfg.dynamic_commit_strategy
                    and have_active
                    and target_type != "snapshot"
                    and not change_choice
                ):
                    logging.info(
                        f"Dynamic commit: ignore new choice continue to committed Frontier (set size={step_prediction_set_size})"
                    )
                else:
                    if cfg.dynamic_commit_strategy and target_type != "snapshot":
                        logging.info(
                            f"Dynamic commit: overwrite Frontier with new choice (set size {step_prediction_set_size})"
                        )
                    else:
                        logging.info(
                            f"Dynamic commit: overwrite Frontier with snapshot choice"
                        )

                    # No active target OR dynamic commit disabled -> set a fresh target now
                    tsdf_planner.max_point = None
                    tsdf_planner.target_point = None
                    update_success = tsdf_planner.set_next_navigation_point(
                        choice=max_point_choice,
                        pts=pts,
                        objects=scene.objects,
                        cfg=cfg.planner,
                        pathfinder=scene.pathfinder,
                        random_position=False,
                    )
                    if not update_success:
                        logging.info(
                            f"Question {question_id}: set_next_navigation_point failed!"
                        )
                        break

            # (5) Agent navigate to the target point for one step
            return_values = tsdf_planner.agent_step(
                pts=pts,
                angle=angle,
                objects=scene.objects,
                snapshots=scene.snapshots,
                pathfinder=scene.pathfinder,
                cfg=cfg.planner,
                path_points=None,
                save_visualization=cfg.save_visualization,
            )
            if return_values[0] is None:
                logging.info(f"Question id {question_id} invalid: agent_step failed!")
                break

            # update agent's position and rotation
            pts, angle, pts_voxel, fig, _, target_arrived = return_values
            logger.log_step(pts_voxel=pts_voxel)
            logging.info(f"Current position: {pts}, {logger.explore_dist:.3f}")

            # sanity check about objects, scene graph, snapshots, ...
            scene.sanity_check(cfg=cfg)

            if cfg.save_visualization:
                # save the top-down visualization
                logger.save_topdown_visualization(
                    cnt_step=cnt_step,
                    fig=fig,
                )
                # save the visualization of vlm's choice at each step
                logger.save_frontier_visualization(
                    cnt_step=cnt_step,
                    tsdf_planner=tsdf_planner,
                    max_point_choice=max_point_choice,
                    global_caption=f"{question}\n{answer}",
                )

            # (6) Check if the agent has arrived at the target to finish the question
            if type(max_point_choice) == SnapShot and target_arrived:
                # when the target is a snapshot, and the agent arrives at the target
                # we consider the question is finished and save the chosen target snapshot
                snapshot_filename = max_point_choice.image.split(".")[0]
                os.system(
                    f"cp {os.path.join(eps_snapshot_dir, max_point_choice.image)} {os.path.join(eps_chosen_snapshot_dir, f'snapshot_{snapshot_filename}.png')}"
                )

                task_success = True
                logging.info(
                    f"Question id {question_id} finished after arriving at target!"
                )
                break

        logger.log_episode_result(
            success=task_success,
            question_id=question_id,
            explore_dist=logger.explore_dist,
            gpt_answer=gpt_answer,
            n_filtered_snapshots=n_filtered_snapshots,
            n_total_snapshots=len(scene.snapshots),
            n_total_frames=len(scene.frames),
        )

        logging.info(f"Scene graph of question {question_id}:")
        logging.info(f"Question: {question}")
        logging.info(f"Answer: {answer}")
        logging.info(f"Prediction: {gpt_answer}")
        scene.print_scene_graph()

        # update the saved results after each episode
        logger.save_results()

        if not cfg.save_visualization:
            # clear up the stored images to save memory
            os.system(f"rm -r {episode_dir}")

    logger.save_results()
    # aggregate the results from different splits into a single file
    logger.aggregate_results()

    logging.info(f"All scenes finish")


if __name__ == "__main__":
    # Get config path
    parser = argparse.ArgumentParser()
    parser.add_argument("-cf", "--cfg_file", help="cfg file path", default="", type=str)
    parser.add_argument("--start_ratio", help="start ratio", default=0.0, type=float)
    parser.add_argument("--end_ratio", help="end ratio", default=1.0, type=float)
    args = parser.parse_args()
    cli_cfg = OmegaConf.load(args.cfg_file)

    # Defaults
    defaults = OmegaConf.create(
        {
            "multimodal": False,  # whether to include depth and norm sensors
            "cooldown_period": 0,  # after every n steps, we can re-prompt the VLM with these frontiers
            # General input settings
            "look_ahead_frontiers": False,  # whether to compute look-ahead frontiers for decision making
            "generate_look_ahead": False,  # whether to use ground truth sensor render at look ahead (if not generating as a baseline)
            "look_ahead_explore": False,  # whether to use look-ahead frontiers for exploration (if false, VLM choose a frontier)
            "use_depth": False,  # if depth inputs should be provided in addition to RGB
            "use_dissection_classes": False,  # If we should add more class labels to open vocab set based on VLM question dissection
            "split_explore_answer": False,  # independently choose to answer or explore
            "time_explore_step": False,  # if we should time the explore step function
            # Good defaults
            "room_labels": [
                "kitchen",
                "bedroom",
                "living room",
                "bathroom",
                "dining room",
                "office",
                "hallway",
                "garage",
                "porch",
                "patio",
                "laundry room",
            ],
            "save_run_data": True,  # if we should save detailed json output with step info
            # VLM spinning up settings
            "host_name": "localhost",
            "vlm_server_port": 12182,
            "blip_server_port": 3000,  # the port for the BLIP2 inference server
            "use_remote_vlm": False,
            "use_Qwen_32B": False,
            # pre-filtering methods (snapshots)
            "snapshot_clip_and_object": False,
            "clip_diff_keep_max": 1,  # how many extra snapshots to keep that are not covered by objects
            "snapshot_clip_only": False,  # whether to use only CLIP to filter memory snapshots
            "snapshot_room_only": False,  # filter snapshots based on room
            "snapshot_object_only": True,
            "prefilter_blip_fallback": False,  # if we get no snapshots and frontiers use blip score to get topk
            "room_based_prefilter": False,  # if we need room info at any point and should run blip detector for this
            # prompt styles
            "affordance_prompting": False,  # whether to use the frontier distance prompting strategy
            "exit_prompting": False,  # whether to use the leave stay prompting strategy
            "tuning": False,  # whether to use the tuning version of the exit prompting strategy
            "lean_prompt": False,  # if we should use the much shorter version of explore prompt
            "use_original_prompt": False,  # use original prompt with no modifications?
            "snapshot_only_final_answers": False,  # for final answers to come from prompts with no frontiers
            # Exploration methods
            "closest_frontier_baseline": False,  # Always pick the closest frontier
            "oracle": False,  # if we should run evaluation in the oracle setting, requires target point to be known
            "clip_only_explore": False,  # make frontier choices only based on BLIP2 alignment
            "dynamic_exploration_mode_swapping": False,  # if we should fallback to 'traditional' planner when set size too large
            "dynamic_commit_strategy": False,  # commit to frontier choice when set size 1, on our way there ignore others unless set size 1, dynamic swapping from traditional planner to VLM
            "prune_then_dist_vlm": False,  # let VLM + dist in prompt choose after prune
            "random_frontier": False,  # choose a random frontier from the prediction set
            # Conformal settings
            "filter_by_prediction_set": True,  # if we should limit frontier options to the prediction set
            "calibration_threshold": None,  # threshold for conformal prediction (frontiers)
            "confidence_only_choice": False,  # if we should pick with raw confidence values
            "cdf_calibration_threshold": None,  # threshold for cumulative confidence of frontiers in prediction set
            "action_confidence_mass_threshold": None,  # the total amount of confidence mass needed on snapshots to answer
            # holm-bonferroni settings
            "holm_bonferroni_eCDF": None,  # calibration data fitted eCDF
            "holm_bonferroni_alpha": None,
            "dynamic_alpha_mapping": False,  # if we should try to use category specific alphas
            "alpha_mapping": {
                "Object": None,
                "Existence": None,
                "Attribute": None,
                "Location": None,
                "State": None,
                "Counting": None,
                "knowledge": None,
            },
            # DKW Settings
            "DKW_alpha": None,  # how confident we want to be that...
            "DKW_beta": None,  # we get x% of the null hypothesis data
        }
    )

    cfg = OmegaConf.merge(defaults, cli_cfg)
    OmegaConf.resolve(cfg)

    # Set up logging
    cfg.output_dir = os.path.join(cfg.output_parent_dir, cfg.exp_name)
    if not os.path.exists(cfg.output_dir):
        os.makedirs(cfg.output_dir, exist_ok=True)  # recursive
    logging_path = os.path.join(
        str(cfg.output_dir), f"log_{args.start_ratio:.2f}_{args.end_ratio:.2f}.log"
    )

    os.system(f"cp {args.cfg_file} {cfg.output_dir}")

    class ElapsedTimeFormatter(logging.Formatter):
        def __init__(self, fmt=None, datefmt=None):
            super().__init__(fmt, datefmt)
            self.start_time = time.time()

        def formatTime(self, record, datefmt=None):
            elapsed_seconds = record.created - self.start_time
            hours, remainder = divmod(elapsed_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}"

    # Set up the logging format
    formatter = ElapsedTimeFormatter(fmt="%(asctime)s - %(message)s")

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(logging_path, mode="w"),
            logging.StreamHandler(),
        ],
    )

    # Set the custom formatter
    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)

    # run
    logging.info(f"***** Running {cfg.exp_name} *****")
    main(cfg, args.start_ratio, args.end_ratio)
