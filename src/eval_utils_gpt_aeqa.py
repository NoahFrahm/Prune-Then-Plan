from openai import OpenAI
from PIL import Image
import time
import base64
from io import BytesIO
from typing import Optional
import logging

from functools import partial

from src.const import *
from src.build_ECDF import get_conf_p_values, holm_bonferroni
from models.Qwen.Qwen_local import *
from models.model_registry import get_Holm_Bonferroni_eCDF

from src.tsdf_planner import depth_to_turbo_rgb
from enum import Enum
from typing import List, Optional
from dataclasses import dataclass, field


client = OpenAI(
    base_url=END_POINT,
    api_key=OPENAI_KEY,
)


class PromptType(Enum):
    DEFAULT = "Default"
    LEAVE_STAY = "Leave Stay"
    CONFIDENCE = "Confidence"
    REASON = "Reason"
    DISTANCE = "Distance"


class ReasonType(Enum):
    FRONTIER = "Frontier"
    SNAPSHOT = "Snapshot"


class ActionType(Enum):
    ANSWER = "Answer"
    EXPLORE = "Explore"


@dataclass
class EvalResult:
    # DEFAULT/LEAVE_STAY
    final_response: str = None  # "snapshot 3" | "frontier 1"
    final_reason: str = None
    final_decision: str = None  # "leave" | "stay" | None
    num_snapshots: int = 0

    # CONFIDENCE
    choice_type: str = None  # same as final_response
    choice_type_class: ReasonType = None
    choice_number: int = None
    confidence_values: List[float] = None

    snapshot_id_mapping: List[int] = field(default_factory=list)
    frontier_id_mapping: List[int] = field(default_factory=list)
    prediction_set_size: Optional[int] = None


class VLMResponseParseFailure(Exception):
    pass


NUMBERS_TO_WORDS = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    14: "fourteen",
    15: "fifteen",
    16: "sixteen",
    17: "seventeen",
    18: "eighteen",
    19: "nineteen",
    20: "twenty",
    21: "twenty-one",
    22: "twenty-two",
    23: "twenty-three",
    24: "twenty-four",
    25: "twenty-five",
    26: "twenty-six",
}

MAX_IMAGES = 26  # A–Z choice alphabet limit


def format_content(contents):
    formated_content = []
    for c in contents:
        formated_content.append({"type": "text", "text": c[0]})
        if len(c) == 2:
            formated_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{c[1]}",
                        "detail": "high",
                    },
                }
            )
    return formated_content


def call_openai_api(
    sys_prompt,
    content,
    port=12182,
    multiple_choice=False,
    remote_server=False,
    host_name="localhost",
    use_32B=False,
) -> Optional[str]:
    if remote_server:
        return call_qwen_api_server(
            sys_prompt,
            content,
            port=port,
            host_name=host_name,
            mc=multiple_choice,
        )
    else:
        return call_qwen_api(sys_prompt, content, mc=multiple_choice, use_32B=use_32B)


# encode tensor images to base64 format
def encode_tensor2base64(img):
    img = Image.fromarray(img)
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.read()).decode("utf-8")
    return img_base64


def format_question(step):
    question = step["question"]
    image_goal = None
    if "task_type" in step and step["task_type"] == "image":
        with open(step["image"], "rb") as image_file:
            image_goal = base64.b64encode(image_file.read()).decode("utf-8")

    return question, image_goal


def get_step_info(step, cfg, verbose=False):
    # 1 get question data
    question, image_goal = format_question(step)

    # 2 get step information(egocentric, frontier, snapshot)
    # 2.1 get egocentric views
    egocentric_imgs = []
    if step.get("use_egocentric_views", False):
        for egocentric_view in step["egocentric_views"]:
            egocentric_imgs.append(encode_tensor2base64(egocentric_view))

    # 2.2 get frontiers
    frontier_imgs = []
    for frontier in step["frontier_imgs"]:
        frontier_imgs.append(encode_tensor2base64(frontier))

    frontier_depth_imgs = []
    try:
        for depth_frontier in step["frontier_depth_imgs"]:
            frontier_depth_imgs.append(encode_tensor2base64(depth_frontier))
    except Exception as e:
        print(e)

    frontier_img_paths = [image_path for image_path in step["frontier_img_paths"]]
    frontier_alignment_scores = [
        a_score for a_score in step["frontier_alignment_scores"]
    ]
    frontier_rooms = [room for room in step["frontier_rooms"]]
    frontier_keep_ids = step["frontier_ids"]

    # 2.3 get snapshots
    snapshot_imgs, snapshot_alignment_scores = [], []
    snapshot_classes, clip_snapshot_classes = [], []
    snapshot_img_paths = []
    room_types = []
    obj_map = step["obj_map"]
    seen_classes, clip_seen_classes = set(), set()
    for i, rgb_id in enumerate(step["snapshot_imgs"].keys()):
        snapshot_img = step["snapshot_imgs"][rgb_id]
        snapshot_imgs.append(encode_tensor2base64(snapshot_img))
        snapshot_class = [obj_map[int(sid)] for sid in step["snapshot_objects"][rgb_id]]
        clip_snapshot_class = step["clip_snapshot_objects"][rgb_id]
        room_type = step["detected_room"][rgb_id]
        snapshot_img_paths.append(
            rgb_id
        )

        # remove duplicates
        snapshot_class = sorted(list(set(snapshot_class)))
        seen_classes.update(snapshot_class)
        snapshot_classes.append(snapshot_class)
        snapshot_alignment_scores.append(step["alignment_scores"][rgb_id])

        clip_snapshot_class = sorted(list(set(clip_snapshot_class)))
        clip_seen_classes.update(clip_snapshot_class)
        clip_snapshot_classes.append(clip_snapshot_class)

        room_types.append(room_type)

    # 2.4 get depth and norm images
    depth_snapshot_imgs = []
    for i, depth_id in enumerate(step["depth_snapshot_imgs"].keys()):
        snapshot_img = step["depth_snapshot_imgs"][depth_id]
        turbo_depth = depth_to_turbo_rgb(snapshot_img, dmin=0.1, dmax=5.0)
        depth_snapshot_imgs.append(encode_tensor2base64(turbo_depth))

    norm_snapshot_imgs = []
    for i, norm_id in enumerate(step["norm_snapshot_imgs"].keys()):
        snapshot_img = step["norm_snapshot_imgs"][norm_id]
        norm_snapshot_imgs.append(snapshot_img)

    # 3 prefiltering, note that we need the obj_id_mapping
    relevant_rooms = step["relevant_rooms"]
    keep_index = list(range(len(snapshot_imgs)))

    if step.get("use_prefiltering") is True:
        n_prev_snapshot = len(snapshot_imgs)
        snapshot_classes_backup = snapshot_classes
        keep_room_index = []
        clip_keep_index = []
        object_keep_index = []

        # Grab topk snapshots based on clip score
        clip_keep_index = clip_prefiltering(
            snapshot_alignment_scores, step["top_k_categories"], verbose
        )

        # Grab most relevant snapshots based on object presence
        snapshot_classes_object_filtered, object_keep_index = vlm_prefiltering(
            question,
            snapshot_classes,
            seen_classes,
            clip_snapshot_classes,
            clip_seen_classes,
            cfg,
            step["top_k_categories"],
            image_goal,
            verbose,
        )

        # grab all snapshots in relevant rooms
        if len(relevant_rooms) > 0:
            keep_room_index = room_prefiltering(room_types, relevant_rooms)

        # handle these sets of filtered indices under desired strategy
        if cfg.snapshot_clip_and_object:  # Object + BLIP topk
            object_set, clip_set = set(object_keep_index), set(clip_keep_index)
            intersection_of_object_and_clip = list(object_set & clip_set)
            blip_snapshots_not_in_objects = list(clip_set - object_set)
            filtered_ordered_index = [
                i for i in clip_keep_index if i in blip_snapshots_not_in_objects
            ]
            keep_index = (
                intersection_of_object_and_clip
                + filtered_ordered_index[: cfg.clip_diff_keep_max]
            )
        elif cfg.snapshot_clip_only:  # BLIP topk
            keep_index = clip_keep_index
        else:  # Object only
            keep_index = object_keep_index

        # If we filter out all memory snapshots and have no frontiers select memory snapshots with clip score as a fallback
        if (
            cfg.prefilter_blip_fallback
            and len(keep_index) == 0
            and len(frontier_keep_ids) == 0
        ):
            if verbose:
                logging.info(
                    f"Falling back to blip prefilter due to insufficient snapshots after prefiltering: {len(keep_index)}"
                )
            keep_index = clip_prefiltering(snapshot_alignment_scores, verbose=verbose)

        # Filter snapshot classes
        snapshot_classes = [snapshot_classes_backup[i] for i in keep_index]

        # Filter memory snapshots
        snapshot_imgs = [snapshot_imgs[i] for i in keep_index]
        snapshot_img_paths = [snapshot_img_paths[i] for i in keep_index]
        snapshot_alignment_scores = [snapshot_alignment_scores[i] for i in keep_index]

        # Filter additional modalities
        depth_snapshot_imgs = [depth_snapshot_imgs[i] for i in keep_index]
        norm_snapshot_imgs = [norm_snapshot_imgs[i] for i in keep_index]

        if verbose:
            logging.info(
                f"Prefiltering snapshot: {n_prev_snapshot} -> {len(snapshot_imgs)}"
            )

    return (
        question,
        image_goal,
        egocentric_imgs,
        frontier_imgs,
        frontier_img_paths,
        frontier_depth_imgs,
        frontier_rooms,
        frontier_alignment_scores,
        snapshot_imgs,
        snapshot_img_paths,
        snapshot_alignment_scores,
        depth_snapshot_imgs,
        norm_snapshot_imgs,
        snapshot_classes,
        keep_index,
        frontier_keep_ids,
    )

def format_explore_prompt(
    question,
    egocentric_imgs,
    frontier_imgs,
    snapshot_imgs,
    snapshot_classes,
    depth_snapshot_imgs=None,
    depth_frontier_imgs=None,
    egocentric_view=False,
    use_snapshot_class=True,
    image_goal=None,
    use_original_prompt=False,
    frontier_distances=None,
):
    """
    Depth handling:
      - If depth images are provided, each candidate shows RGB then Depth.
      - Recommend pseudo-colored depth (e.g., Turbo; warm=near, cool=far) with a consistent scale across items.
    """
    num_frontiers = len(frontier_imgs)
    num_snapshots = len(snapshot_imgs)

    sys_prompt = "Task: You are an agent in an indoor scene tasked with answering questions by observing the surroundings and exploring the environment. To answer the question, you are required to choose either a Snapshot as the answer or a Frontier to further explore.\n"
    sys_prompt += "Definitions:\n"
    sys_prompt += "Snapshot: A focused observation of several objects. Choosing a Snapshot means that this snapshot image contains enough information for you to answer the question. "
    sys_prompt += "If you choose a Snapshot, you need to directly give an answer to the question. If you don't have enough information to give an answer, then don't choose a Snapshot.\n"
    sys_prompt += "Frontier: An observation of an unexplored region that could potentially lead to new information for answering the question. Selecting a frontier means that you will further explore that direction. "
    sys_prompt += "If you choose a Frontier, you need to explain why you would like to choose that direction to explore.\n"

    # Depth legend (added only if any depth is present)
    has_depth_snap = depth_snapshot_imgs is not None and len(depth_snapshot_imgs) > 0
    has_depth_front = depth_frontier_imgs is not None and len(depth_frontier_imgs) > 0
    if has_depth_snap or has_depth_front:
        sys_prompt += "Depth maps are pseudo-colored: warm = nearer, cool = farther. Depth scales are consistent across all candidates. Use depth for geometry/openness; use RGB for identity.\n"

    content = []

    # question
    text = f"Question: {question}"
    if image_goal is not None:
        content.append((text, image_goal))
        content.append(("\n",))
    else:
        content.append((text + "\n",))

    text = "Select the Frontier/Snapshot that would help find the answer of the question.\n"
    content.append((text,))

    # egocentric view
    if egocentric_view:
        text = (
            "The following is the egocentric view of the agent in forward direction: "
        )
        content.append((text, egocentric_imgs[-1]))
        content.append(("\n",))

    # snapshot images
    if use_original_prompt:
        text = "The followings are all the snapshots that you can choose (followed with contained object classes)\n"
    else:
        text = f"The following are the {NUMBERS_TO_WORDS[min(len(snapshot_imgs), MAX_IMAGES - num_frontiers)]} snapshots that you can choose from (followed with contained object classes)\n"
    text += "Please note that the contained classes may not be accurate (wrong classes/missing classes) due to the limitation of the object detection model. "
    text += "So you still need to utilize the images to make decisions.\n"
    content.append((text,))

    if len(snapshot_imgs) == 0:
        content.append(("No Snapshot is available\n",))
    else:
        max_snapshot_images = MAX_IMAGES - len(frontier_imgs)
        snapshot_limit = min(len(snapshot_imgs), max_snapshot_images)
        for i in range(snapshot_limit):
            content.append((f"Snapshot {i} ", snapshot_imgs[i]))

            if use_snapshot_class:
                text = ", ".join(snapshot_classes[i])
                content.append((text,))

            # Depth (if provided for this index)
            if (
                has_depth_snap
                and i < len(depth_snapshot_imgs)
                and depth_snapshot_imgs[i] is not None
            ):
                content.append((f" Snapshot {i} (Depth) ", depth_snapshot_imgs[i]))

            content.append(("\n",))

    # frontier images
    if use_original_prompt:
        text = "The followings are all the Frontiers that you can explore: \n"
    elif frontier_distances is not None:
        text = "The followings are all the Frontiers that you can explore (followed by their distance in meters)\n: \n"
    else:
        text = f"The following are the {NUMBERS_TO_WORDS[min(MAX_IMAGES - len(snapshot_imgs), num_frontiers)]} Frontiers that you can explore: \n"
    content.append((text,))
    if len(frontier_imgs) == 0:
        content.append(("No Frontier is available\n",))
    else:
        for i in range(len(frontier_imgs)):
            if frontier_distances is not None:
                content.append(
                    (
                        f"Frontier {i} (Distance: {frontier_distances[i]:.2f} m) ",
                        frontier_imgs[i],
                    )
                )
            else:
                content.append((f"Frontier {i} ", frontier_imgs[i]))

            # Depth (if provided for this index)
            if (
                has_depth_front
                and i < len(depth_frontier_imgs)
                and depth_frontier_imgs[i] is not None
            ):
                content.append((f"Frontier {i} (Depth) ", depth_frontier_imgs[i]))

            content.append(("\n",))

    # answer format
    text = "Please provide your answer in the following format: 'Snapshot i\n[Answer]' or 'Frontier i\n[Reason]', where i is the index of the snapshot or frontier you choose. "
    text += "For example, if you choose the first snapshot, you can return 'Snapshot 0\nThe fruit bowl is on the kitchen counter.'. "

    if use_original_prompt:
        text += "If you choose the second frontier, you can return 'Frontier 1\nI see a door that may lead to the living room.'.\n"
        text += "Note that if you choose a snapshot to answer the question, (1) you should give a direct answer that can be understood by others. Don't mention words like 'snapshot', 'on the left of the image', etc; "
        text += "(2) you can also utilize other snapshots, frontiers and egocentric views to gather more information, but you should always choose one most relevant snapshot to answer the question.\n"
    else:
        text += "If you choose the first frontier, you can return 'Frontier 0\nI see a door that may lead to the living room.'.\n"
        text += "Note that if you choose a snapshot to answer the question, you should give a direct answer that can be understood by others. Don't mention words like 'snapshot', 'on the left of the image', etc; "
        text += "you can also utilize other snapshots, frontiers and egocentric views to gather more information, but you should always choose one most relevant snapshot to answer the question.\n"
        text += "Do not provide a frontier number or snapshot number that exceeds the provided frontier or snapshot numbers, assume zero indexing.\n"

    content.append((text,))

    return sys_prompt, content

def format_explore_prompt_lean(
    question,
    egocentric_imgs,
    frontier_imgs,
    snapshot_imgs,
    snapshot_classes,
    depth_snapshot_imgs=None,
    depth_frontier_imgs=None,
    egocentric_view=False,
    use_snapshot_class=True,
    image_goal=None,
):
    """
    Builds a concise prompt for VLM exploration.
    Depth maps: pseudo-colored (warm=near, cool=far). Scale is consistent across items.
    """

    num_frontiers = len(frontier_imgs)
    num_snapshots = len(snapshot_imgs)

    sys_prompt = "Task: You are an agent answering a question by choosing ONE option:\n"
    sys_prompt += (
        "- Snapshot: pick if the image shows enough info to directly answer.\n"
    )
    sys_prompt += (
        "- Frontier: pick if exploring that region could reveal needed info.\n"
    )

    if (depth_snapshot_imgs and len(depth_snapshot_imgs) > 0) or (
        depth_frontier_imgs and len(depth_frontier_imgs) > 0
    ):
        sys_prompt += "Depth maps are included (warm=near, cool=far). Use depth for layout/openness, RGB for content.\n"

    content = []

    # question
    text = f"Question: {question}"
    if image_goal is not None:
        content.append((text, image_goal))
    else:
        content.append((text,))
    content.append(("\n",))

    # egocentric view
    if egocentric_view:
        content.append(("Egocentric view:", egocentric_imgs[-1]))
        content.append(("\n",))

    # snapshots
    if num_snapshots > 0:
        content.append(("Snapshots (indices start at 0):\n",))
        max_snapshot_images = MAX_IMAGES - num_frontiers
        snapshot_limit = min(num_snapshots, max_snapshot_images)
        for i in range(snapshot_limit):
            content.append((f"Snapshot {i} ", snapshot_imgs[i]))
            if use_snapshot_class:
                content.append((", ".join(snapshot_classes[i]),))
            if (
                depth_snapshot_imgs
                and i < len(depth_snapshot_imgs)
                and depth_snapshot_imgs[i] is not None
            ):
                content.append((f" Snapshot {i} (Depth) ", depth_snapshot_imgs[i]))
            content.append(("\n",))
    else:
        content.append(("No Snapshots available\n",))

    # frontiers
    if num_frontiers > 0:
        content.append(("Frontiers:\n",))
        for i in range(num_frontiers):
            content.append((f"Frontier {i} ", frontier_imgs[i]))
            if (
                depth_frontier_imgs
                and i < len(depth_frontier_imgs)
                and depth_frontier_imgs[i] is not None
            ):
                content.append((f"Frontier {i} (Depth) ", depth_frontier_imgs[i]))
            content.append(("\n",))
    else:
        content.append(("No Frontiers available\n",))

    # answer format
    text = "Answer format:\n"
    text += "- Snapshot i\n[Direct answer]\n"
    text += "- Frontier i\n[Reason]\n"
    text += "Examples:\n"
    text += "Snapshot 0\\nThe fruit bowl is on the counter.\n"
    text += "Frontier 1\\nThere is a door that may lead to the living room.\n"
    text += "Notes:\n"
    text += "- If you choose a snapshot, give a clear and concise, human-readable answer (no references to 'snapshot' or image positions).\n"
    text += "- Always choose the single most relevant frontier or snapshot option.\n"

    content.append((text,))

    return sys_prompt, content


def format_explore_prompt_adaptive(
    question,
    egocentric_imgs,
    frontier_imgs,
    snapshot_imgs,
    snapshot_classes,
    depth_snapshot_imgs=None,
    depth_frontier_imgs=None,
    egocentric_view=False,
    use_snapshot_class=True,
    image_goal=None,
    use_original_prompt=False,
):
    """
    Depth handling:
      - If depth images are provided, each candidate shows RGB then Depth.
      - Recommend pseudo-colored depth (e.g., Turbo; warm=near, cool=far) with a consistent scale across items.
    """
    num_frontiers = len(frontier_imgs)
    num_snapshots = len(snapshot_imgs)
    if num_frontiers > 0 and num_snapshots > 0:
        raise Exception("one type needs to have no samples for this prompt formatting")
    no_frontiers = num_frontiers == 0
    no_snapshots = num_snapshots == 0

    if no_frontiers:
        sys_prompt = "Task: You are an agent in an indoor scene tasked with answering questions by observing the surroundings and exploring the environment. To answer the question, you are required to choose a Snapshot as the answer.\n"
    else:
        sys_prompt = "Task: You are an agent in an indoor scene tasked with answering questions by observing the surroundings and exploring the environment. To answer the question, you are required to choose a Frontier to further explore as the answer.\n"

    sys_prompt += "Definitions:\n"
    if no_frontiers:
        sys_prompt += "Snapshot: A focused observation of several objects. Choosing a Snapshot means that this snapshot image contains enough information for you to answer the question. "
        sys_prompt += "If you choose a Snapshot, you need to directly give an answer to the question.\n"
    else:
        sys_prompt += "Frontier: An observation of an unexplored region that could potentially lead to new information for answering the question. Selecting a frontier means that you will further explore that direction. "
        sys_prompt += "If you choose a Frontier, you need to explain why you would like to choose that direction to explore.\n"

    # Depth legend (added only if any depth is present)
    has_depth_snap = depth_snapshot_imgs is not None and len(depth_snapshot_imgs) > 0
    has_depth_front = depth_frontier_imgs is not None and len(depth_frontier_imgs) > 0
    if has_depth_snap or has_depth_front:
        sys_prompt += "Depth maps are pseudo-colored: warm = nearer, cool = farther. Depth scales are consistent across all candidates. Use depth for geometry/openness; use RGB for identity.\n"

    content = []

    # first is the question
    text = f"Question: {question}"
    if image_goal is not None:
        content.append((text, image_goal))
        content.append(("\n",))
    else:
        content.append((text + "\n",))

    if no_frontiers:
        text = "Select the Snapshot that would help find the answer of the question.\n"
    else:
        text = "Select the Frontier that would help find the answer of the question.\n"
    content.append((text,))

    # add egocentric view
    if egocentric_view:
        text = (
            "The following is the egocentric view of the agent in forward direction: "
        )
        content.append((text, egocentric_imgs[-1]))
        content.append(("\n",))

    # here is the snapshot images
    if no_frontiers:
        if use_original_prompt:
            text = "The followings are all the snapshots that you can choose (followed with contained object classes)\n"
        else:
            text = f"The following are the {NUMBERS_TO_WORDS[min(len(snapshot_imgs), MAX_IMAGES - num_frontiers)]} snapshots that you can choose from (followed with contained object classes)\n"
        text += "Please note that the contained classes may not be accurate (wrong classes/missing classes) due to the limitation of the object detection model. "
        text += "So you still need to utilize the images to make decisions.\n"
        content.append((text,))

        if len(snapshot_imgs) == 0:
            content.append(("No Snapshot is available\n",))
        else:
            max_snapshot_images = MAX_IMAGES - len(frontier_imgs)
            snapshot_limit = min(len(snapshot_imgs), max_snapshot_images)
            for i in range(snapshot_limit):
                content.append((f"Snapshot {i} ", snapshot_imgs[i]))

                if use_snapshot_class:
                    text = ", ".join(snapshot_classes[i])
                    content.append((text,))

                # Depth (if provided for this index)
                if (
                    has_depth_snap
                    and i < len(depth_snapshot_imgs)
                    and depth_snapshot_imgs[i] is not None
                ):
                    content.append((f" Snapshot {i} (Depth) ", depth_snapshot_imgs[i]))

                content.append(("\n",))
    else:
        # here is the frontier images
        if use_original_prompt:
            text = "The following are all the Frontiers that you can explore: \n"
        else:
            text = f"The following are the {NUMBERS_TO_WORDS[min(len(snapshot_imgs), MAX_IMAGES - num_frontiers)]} Frontiers that you can explore: \n"
        content.append((text,))
        if len(frontier_imgs) == 0:
            content.append(("No Frontier is available\n",))
        else:
            for i in range(len(frontier_imgs)):
                content.append((f"Frontier {i} ", frontier_imgs[i]))

                # Depth (if provided for this index)
                if (
                    has_depth_front
                    and i < len(depth_frontier_imgs)
                    and depth_frontier_imgs[i] is not None
                ):
                    content.append((f"Frontier {i} (Depth) ", depth_frontier_imgs[i]))

                content.append(("\n",))

    # here is the format of the answer
    if no_frontiers:
        text = "Please provide your answer in the following format: 'Snapshot i\n[Answer]', where i is the index of the snapshot you choose. "
        text += "For example, if you choose the first snapshot, you can return 'Snapshot 0\nThe fruit bowl is on the kitchen counter.'. "
        if use_original_prompt:
            text += "Note that if you choose a snapshot to answer the question, (1) you should give a direct answer that can be understood by others. Don't mention words like 'snapshot', 'on the left of the image', etc; "
            text += "(2) you can also utilize other snapshots, and egocentric views to gather more information, but you should always choose one most relevant snapshot to answer the question.\n"
        else:
            text += "Note that if you choose a snapshot to answer the question, you should give a direct answer that can be understood by others. Don't mention words like 'snapshot', 'on the left of the image', etc; "
            text += "you can also utilize other snapshots, and egocentric views to gather more information, but you should always choose one most relevant snapshot to answer the question.\n"
    else:
        text = "Please provide your answer in the following format: 'Frontier i\n[Reason]', where i is the index of the frontier you choose. "
        text += "For example, If you choose the second frontier, you can return 'Frontier 1\nI see a door that may lead to the living room.'.\n"
        text += "Note that if you choose a frontier you can also utilize other frontiers and egocentric views to gather more information, but you should always choose one most relevant frontier to answer.\n"

    if not use_original_prompt:
        text += "Do not provide a frontier number or snapshot number that exceeds the provided frontier or snapshot numbers, assume zero indexing.\n"
    content.append((text,))

    return sys_prompt, content


def format_explore_prompt_mc(
    question,
    egocentric_imgs,
    frontier_imgs,
    snapshot_imgs,
    snapshot_classes,
    depth_snapshot_imgs=None,
    depth_frontier_imgs=None,
    egocentric_view=False,
    use_snapshot_class=True,
    image_goal=None,
    get_calibration_prompt=True,
):
    sys_prompt = "Task: You are an agent in an indoor scene tasked with answering questions by observing the surroundings and exploring the environment. To answer the question, you are required to choose either (a) pick a Snapshot that already contains enough information to answer the question, or (b) pick a Frontier to explore next.\n"
    sys_prompt += "Definitions:\n"
    sys_prompt += "Snapshot: A focused observation of several objects. Choosing a Snapshot means that this snapshot image contains enough information for you to answer the question. "
    sys_prompt += "Frontier: An observation of an unexplored region that could potentially lead to new information for answering the question. Selecting a frontier means that you will further explore that direction. "
    sys_prompt += "Rules:\n"
    sys_prompt += "1) I will list all candidates as Choices A..Z (Snapshots first, then Frontiers).\n"
    sys_prompt += "2) FIRST, output exactly one character (A..Z) and nothing else.\n"
    sys_prompt += "3) AFTER you output the single character, you will be asked to provide either:\n"
    sys_prompt += "   - if a Snapshot: a direct answer on the next line (no meta words like 'snapshot').\n"
    sys_prompt += "   - if a Frontier: a brief reason on the next line for exploring that direction.\n"

    # Build the unified choice list and the display content
    # Choice order: snapshots then frontiers
    choices = []
    content = []
    calibration_prompt_content = []

    # first is the question
    text = f"Question: {question}"
    if image_goal is not None:
        content.append((text, image_goal))
        content.append(("\n",))

        calibration_prompt_content.append((text, image_goal))
        calibration_prompt_content.append(("\n",))
    else:
        content.append((text + "\n",))

        calibration_prompt_content.append((text + "\n",))

    text = "Select the Frontier/Snapshot that would help find the answer of the question.\n"
    content.append((text,))

    calibration_prompt_content.append((text,))

    # add egocentric view
    if egocentric_view:
        text = (
            "The following is the egocentric view of the agent in forward direction: "
        )
        content.append((text, egocentric_imgs[-1]))
        content.append(("\n",))

    # here is the snapshot images
    text = "The followings are all the snapshots that you can choose (followed with contained object classes)\n"
    text += "Please note that the contained classes may not be accurate (wrong classes/missing classes) due to the limitation of the object detection model. "
    text += "So you still need to utilize the images to make decisions.\n"
    content.append((text,))

    calibration_prompt_content.append((text,))
    calibration_prompt_content.append(("No Snapshot is available\n",))
    if len(snapshot_imgs) == 0:
        content.append(("No Snapshot is available\n",))
    else:
        max_snapshot_images = MAX_IMAGES - len(frontier_imgs)
        snapshot_limit = min(len(snapshot_imgs), max_snapshot_images)
        for i in range(snapshot_limit):
            label = chr(ord("A") + len(choices))
            choices.append(("Snapshot", i, label))
            line = f"Choice {label} = Snapshot {i}"
            content.append((line, snapshot_imgs[i]))
            if use_snapshot_class:
                text = ", ".join(snapshot_classes[i])
                content.append((text,))
            content.append(("\n",))

    # here is the frontier images
    text = "The followings are all the Frontiers that you can explore: \n"
    content.append((text,))
    calibration_prompt_content.append((text,))
    calibration_prompt_content.append(("No Frontier is available\n",))
    if len(frontier_imgs) == 0:
        content.append(("No Frontier is available\n",))
    else:
        for i in range(len(frontier_imgs)):
            label = chr(ord("A") + len(choices))
            choices.append(("Frontier", i, label))
            line = f"Choice {label} = Frontier {i}"
            content.append((line, frontier_imgs[i]))
            content.append(("\n",))

    last_letter = chr(ord("A") + len(choices) - 1)

    # here is the format of the answer
    text = f"Respond with EXACTLY ONE character from the set shown above (A..Z) and nothing else."
    content.append((text,))
    calibration_prompt_content.append((text,))

    if get_calibration_prompt:
        return sys_prompt, content, calibration_prompt_content

    return sys_prompt, content


# Prefiltering helpers for memory/frontiers
def format_prefiltering_prompt(question, class_list, top_k=10, image_goal=None):
    content = []
    sys_prompt = "You are an AI agent in a 3D indoor scene.\n"
    prompt = "Your goal is to answer questions about the scene through exploration.\n"
    prompt += "To efficiently solve the problem, you should first rank objects in the scene based on their importance.\n"
    prompt += "These are the rules for the task.\n"
    prompt += "1. Read through the whole object list.\n"
    prompt += "2. Rank objects in the list based on how well they can help your exploration given the question.\n"
    prompt += f"3. Reprint the name of all objects that may help your exploration given the question. "
    prompt += "4. Do not print any object not included in the list or include any additional information in your response.\n"
    content.append((prompt,))
    # ------------------format an example-------------------------
    prompt = "Here is an example of selecting helpful objects:\n"
    prompt += "Question: What can I use to watch my favorite shows and movies?\n"
    prompt += (
        "Following is a list of objects that you can choose, each object one line\n"
    )
    prompt += "painting\nspeaker\nbox\ncabinet\nlamp\ntv\nbook rack\nsofa\noven\nbed\ncurtain\n"
    prompt += "Answer: tv\nspeaker\nsofa\nbed\n"
    content.append((prompt,))
    # ------------------Task to solve----------------------------
    prompt = f"Following is the concrete content of the task and you should retrieve helpful objects in order:\n"
    prompt += f"Question: {question}"
    if image_goal is not None:
        content.append((prompt, image_goal))
        content.append(("\n",))
    else:
        content.append((prompt + "\n",))
    prompt = (
        "Following is a list of objects that you can choose, each object one line\n"
    )
    for i, cls in enumerate(class_list):
        prompt += f"{cls}\n"
    prompt += "Answer: "
    content.append((prompt,))
    return sys_prompt, content


def get_prefiltering_classes(question, seen_classes, cfg, top_k=10, image_goal=None):
    prefiltering_sys, prefiltering_content = format_prefiltering_prompt(
        question, sorted(list(seen_classes)), top_k=top_k, image_goal=image_goal
    )

    message = ""
    for c in prefiltering_content:
        message += c[0]
        if len(c) == 2:
            message += f": image {c[1][:10]}..."

    response = call_openai_api(
        prefiltering_sys,
        prefiltering_content,
        port=cfg.vlm_server_port,
        multiple_choice=False,
        remote_server=cfg.use_remote_vlm,
        host_name=cfg.host_name,
        use_32B=cfg.use_Qwen_32B,
    )

    if response is None:
        return []

    # parse the response and return the top_k objects
    selected_classes = response.strip().split("\n")
    selected_classes = [cls.strip() for cls in selected_classes]
    selected_classes = [cls for cls in selected_classes if cls in seen_classes]
    selected_classes = selected_classes[:top_k]

    return selected_classes


def vlm_prefiltering(
    question,
    snapshot_classes,
    seen_classes,
    clip_snapshot_classes,
    clip_seen_classes,
    cfg,
    top_k=10,
    image_goal=None,
    verbose=False,
):
    clip_and_yolo_seen = seen_classes | clip_seen_classes
    selected_classes = get_prefiltering_classes(
        question, clip_and_yolo_seen, cfg, top_k, image_goal
    )

    if verbose:
        logging.info(f"Prefiltering potential classes: {clip_and_yolo_seen}")
        logging.info(f"Prefiltering selected classes: {selected_classes}")

    # NOTE: snapshot_classes is a list of lists and is used as a proxy for snapshots
    keep_index = [
        i
        for i in range(len(snapshot_classes))
        if len(
            set(snapshot_classes[i] + clip_snapshot_classes[i]) & set(selected_classes)
        )
        > 0
    ]

    snapshot_classes = [
        snapshot_classes[i] + clip_snapshot_classes[i] for i in keep_index
    ]
    snapshot_classes = [
        sorted(list(set(s_cls) & set(selected_classes))) for s_cls in snapshot_classes
    ]

    return snapshot_classes, keep_index


def room_prefiltering(room_classes, relevant_rooms, verbose=False):
    if verbose:
        logging.info(f"Prefiltering snapshots by seen rooms: {room_classes}")

    # only want to know what rooms are relevant
    keep_index = [
        i
        for i in range(len(room_classes))
        if len(set(room_classes) & set(relevant_rooms)) > 0
    ]

    return keep_index


def clip_prefiltering(alignment_scores, image_limit=5, verbose=False):
    zipped = list(zip(alignment_scores, range(len(alignment_scores))))
    keep_index = [idx for _, idx in sorted(zipped)[-image_limit:]]

    if verbose:
        logging.info(
            f"Prefiltering potential matches down to at most {image_limit} images"
        )
        logging.info(f"Prefiltering down to {len(keep_index)} images")

    return keep_index


# Core method for decision making
def explore_step(step, cfg, step_number, frontier_distances=None, verbose=False):
    if cfg.time_explore_step:
        explore_step_start_time = time.perf_counter()

    step["use_prefiltering"] = cfg.prefiltering
    step["top_k_categories"] = cfg.top_k_categories
    (
        question,
        image_goal,
        egocentric_imgs,
        frontier_imgs,
        frontier_img_paths,
        frontier_depth_imgs,
        frontier_rooms,
        frontier_alignment_scores,
        snapshot_imgs,
        snapshot_img_paths,
        snapshot_alignment_scores,
        depth_snapshot_imgs,
        norm_snapshot_imgs,
        snapshot_classes,
        snapshot_id_mapping,
        frontier_id_mapping,
    ) = get_step_info(step, cfg, verbose)

    frontier_distances_parsed = [
        f[0] for f in frontier_distances
    ]
    prepare_prompt_partial = partial(
        prepare_prompt,
        step=step,
        question=question,
        egocentric_imgs=egocentric_imgs,
        frontier_imgs=frontier_imgs,
        frontier_rooms=frontier_rooms,
        snapshot_imgs=snapshot_imgs,
        snapshot_classes=snapshot_classes,
        depth_snapshot_imgs=depth_snapshot_imgs,
        frontier_depth_imgs=frontier_depth_imgs,
        image_goal=image_goal,
        cfg=cfg,
        frontier_distances=None,
        verbose=verbose,
    )

    confidence_values = None
    prediction_set_size = len(frontier_imgs)
    parsed_answer = EvalResult(
        num_snapshots=len(snapshot_imgs)
    )

    # We first need to get the VLM confidence for each answer choice
    sys_prompt, content, prompt_type = prepare_prompt_partial(
        get_confidence_scores=True
    )
    confidence_parsed_answer = evaluate_prompt(
        sys_prompt,
        content,
        snapshot_imgs,
        frontier_imgs,
        snapshot_id_mapping,
        frontier_id_mapping,
        cfg,
        prompt_type=prompt_type,
    )

    confidence_values = confidence_parsed_answer.confidence_values
    max_length_images = len(snapshot_img_paths) + len(frontier_img_paths)
    confidence_values = confidence_values[:max_length_images]
    if cfg.confidence_only_choice:  # just choose directly with argmax of logit
        n = len(snapshot_img_paths)
        gi, gv = max(enumerate(confidence_values), key=lambda x: x[1])
        is_frontier = gi >= n
        snapshot_i = None if is_frontier else gi
        frontier_i = (gi - n) if is_frontier else None

        if is_frontier:
            frontier_id_mapping = [frontier_id_mapping[frontier_i]]
            frontier_imgs = [frontier_imgs[frontier_i]]
            frontier_rooms = [frontier_rooms[frontier_i]]
            final_frontier_paths = [step["frontier_img_paths"][frontier_i]]
            frontier_distances_parsed = [frontier_distances_parsed[frontier_i]]
            snapshot_imgs = []
        else:
            snapshot_imgs = [snapshot_imgs[snapshot_i]]
            snapshot_classes = [snapshot_classes[snapshot_i]]
            depth_snapshot_imgs = (
                [depth_snapshot_imgs[snapshot_i]] if depth_snapshot_imgs else None
            )
            frontier_imgs = []

    prediction_set = "no prediction set made"
    prefilter_frontier_count = len(frontier_imgs)
    prefilter_memory_count = len(snapshot_imgs)
    if cfg.holm_bonferroni_eCDF is not None and cfg.holm_bonferroni_alpha is not None:
        # get the alpha for this question type
        filtering_alpha = cfg.holm_bonferroni_alpha
        if cfg.dynamic_alpha_mapping:  # override alpha if we want dynamic approach
            question_category = step.get("question_category", None)
            if question_category is not None:
                fetched_alpha = cfg.alpha_mapping.get(question_category, None)
                if fetched_alpha is None:
                    logging.info(
                        f"No question category alpha found for {question_category} defaulting to static alpha {cfg.holm_bonferroni_alpha}"
                    )
                else:
                    filtering_alpha = fetched_alpha
                    logging.info(
                        f"For question category: {question_category} using alpha: {fetched_alpha}"
                    )
            else:
                logging.info("No question category found using default alpha")

        logging.info(f"Using Holm-Bonferroni to filter frontiers")
        keep_indices, reject_indices = build_holm_bonferroni_prediction_set(
            confidence_parsed_answer.confidence_values,
            prefilter_frontier_count,
            prefilter_memory_count,
            alpha=filtering_alpha,
        )
        prediction_set = keep_indices
        prediction_set_size = len(prediction_set)

        # If desired, prefilter frontiers based on this set
        if cfg.filter_by_prediction_set:
            frontier_id_mapping = [
                frontier_id_mapping[keep_index] for keep_index in prediction_set
            ]
            frontier_imgs = [frontier_imgs[keep_index] for keep_index in prediction_set]
            frontier_rooms = [
                frontier_rooms[keep_index] for keep_index in prediction_set
            ]
            final_frontier_paths = [
                step["frontier_img_paths"][keep_index] for keep_index in prediction_set
            ]
            frontier_distances_parsed = [
                frontier_distances_parsed[keep_index] for keep_index in prediction_set
            ]

    sys_prompt, content, prompt_type = prepare_prompt(
        step=step,
        question=question,
        egocentric_imgs=egocentric_imgs,
        frontier_imgs=frontier_imgs,
        frontier_rooms=frontier_rooms,
        snapshot_imgs=snapshot_imgs,
        snapshot_classes=snapshot_classes,
        depth_snapshot_imgs=depth_snapshot_imgs,
        frontier_depth_imgs=frontier_depth_imgs,
        image_goal=image_goal,
        cfg=cfg,
        frontier_distances=frontier_distances_parsed
        if cfg.prune_then_dist_vlm
        else None,
        verbose=verbose,
    )

    regular_parsed_answer = evaluate_prompt(
        sys_prompt,
        content,
        snapshot_imgs,
        frontier_imgs,
        snapshot_id_mapping,
        frontier_id_mapping,
        cfg,
        prompt_type=prompt_type,
    )

    if regular_parsed_answer is None:
        pass
    else:
        parsed_answer = regular_parsed_answer
        target_type, target_index = (
            regular_parsed_answer.final_response.split(" ")[0],
            regular_parsed_answer.final_response.split(" ")[1],
        )
        if (
            target_type == "snapshot" or step_number == 49
        ) and cfg.snapshot_only_final_answers:
            sys_prompt, content, prompt_type = prepare_prompt_partial(
                frontier_depth_imgs=[],
                frontier_imgs=[],
                frontier_rooms=[],
                snapshot_imgs=snapshot_imgs,
            )
            regular_parsed_answer_lean = evaluate_prompt(
                sys_prompt,
                content,
                snapshot_imgs,
                [],
                snapshot_id_mapping,
                frontier_id_mapping,
                cfg,
                prompt_type=prompt_type,
            )
            if regular_parsed_answer_lean:
                parsed_answer = regular_parsed_answer_lean

    if cfg.time_explore_step:
        explore_step_time_total = time.perf_counter() - explore_step_start_time
    else:
        explore_step_time_total = None

    parsed_answer.prediction_set_size = prediction_set_size
    step_info = {
        "confidence_values": confidence_values,
        "rgb_memory_snapshot_paths": snapshot_img_paths,
        "snapshot_img_classes": snapshot_classes,
        "memory_snapshot_blip_alignment_scores": snapshot_alignment_scores,
        "rgb_frontier_snapshot_paths": frontier_img_paths,
        "frontier_snapshot_blip_alignment_scores": frontier_alignment_scores,
        "prediction_set_size": len(prediction_set)
        if cfg.calibration_threshold is not None
        else 0,
        "prediction_set": prediction_set,
        "all_memory_snapshot_blip_alignments": step["alignment_scores"],
        "exlore_step_time_taken": explore_step_time_total,
    }

    return parsed_answer, step_info


# Helper methods for VLM calling and response handling
def evaluate_prompt(
    sys_prompt,
    content,
    snapshot_imgs,
    frontier_imgs,
    snapshot_id_mapping,
    frontier_id_mapping,
    cfg,
    prompt_type=PromptType.DEFAULT,
) -> EvalResult:
    retry_bound = 3
    for _ in range(retry_bound):
        full_response = call_openai_api(
            sys_prompt,
            content,
            port=cfg.vlm_server_port,
            multiple_choice=prompt_type == PromptType.CONFIDENCE,
            remote_server=cfg.use_remote_vlm,
            host_name=cfg.host_name,
            use_32B=cfg.use_Qwen_32B,
        )

        if full_response is None:
            print("call_openai_api returns None, retrying")
            continue

        logging.info(f"Full response: {full_response}, Prompt type: {prompt_type}")
        try:
            processed_response = process_vlm_response(
                cfg, full_response, len(snapshot_imgs), len(frontier_imgs), prompt_type
            )
            processed_response.snapshot_id_mapping = snapshot_id_mapping
            processed_response.frontier_id_mapping = frontier_id_mapping
            return processed_response
        except VLMResponseParseFailure as e:
            print(e)
            continue
        except Exception as e:
            print("Error handling VLM response")
            print(e)
            continue

    return None


def prepare_prompt(
    step,
    question,
    egocentric_imgs,
    frontier_imgs,
    frontier_rooms,
    snapshot_imgs,
    snapshot_classes,
    depth_snapshot_imgs,
    frontier_depth_imgs,
    image_goal,
    cfg,
    answer_only=False,
    explore_only=False,
    get_confidence_scores=False,
    get_reason_info=None,
    frontier_distances=None,
    verbose=False,
):
    prompt_type = PromptType.DEFAULT
    if get_confidence_scores:
        sys_prompt, regular_content, calibration_prompt_content = (
            format_explore_prompt_mc(
                question,
                egocentric_imgs,
                frontier_imgs,
                snapshot_imgs,
                snapshot_classes,
                depth_snapshot_imgs=depth_snapshot_imgs if cfg.use_depth else None,
                depth_frontier_imgs=frontier_depth_imgs if cfg.use_depth else None,
                egocentric_view=step.get("use_egocentric_views", False),
                use_snapshot_class=True,
                image_goal=image_goal,
                get_calibration_prompt=True,
            )
        )
        content = (regular_content, calibration_prompt_content)
        prompt_type = PromptType.CONFIDENCE
    elif cfg.lean_prompt:
        sys_prompt, content = format_explore_prompt_lean(
            question,
            egocentric_imgs,
            frontier_imgs,
            snapshot_imgs,
            snapshot_classes,
            depth_snapshot_imgs=depth_snapshot_imgs if cfg.use_depth else None,
            depth_frontier_imgs=frontier_depth_imgs if cfg.use_depth else None,
            egocentric_view=step.get("use_egocentric_views", False),
            use_snapshot_class=True,
            image_goal=image_goal,
        )
        prompt_type = PromptType.DEFAULT
    else:
        if len(frontier_imgs) == 0 or len(snapshot_imgs) == 0:
            logging.info(
                f"Switching to adaptive prompt: number of frontiers: {len(frontier_imgs)}, number of snapshots: {len(snapshot_imgs)},"
            )
            sys_prompt, content = format_explore_prompt_adaptive(
                question,
                egocentric_imgs,
                frontier_imgs,
                snapshot_imgs,
                snapshot_classes,
                depth_snapshot_imgs=depth_snapshot_imgs if cfg.use_depth else None,
                depth_frontier_imgs=frontier_depth_imgs if cfg.use_depth else None,
                egocentric_view=step.get("use_egocentric_views", False),
                use_snapshot_class=True,
                image_goal=image_goal,
                use_original_prompt=cfg.use_original_prompt,
            )
        else:
            if frontier_distances is not None:
                sys_prompt, content = format_explore_prompt(
                    question,
                    egocentric_imgs,
                    frontier_imgs,
                    snapshot_imgs,
                    snapshot_classes,
                    depth_snapshot_imgs=depth_snapshot_imgs if cfg.use_depth else None,
                    depth_frontier_imgs=frontier_depth_imgs if cfg.use_depth else None,
                    egocentric_view=step.get("use_egocentric_views", False),
                    use_snapshot_class=True,
                    image_goal=image_goal,
                    frontier_distances=frontier_distances,
                )
                prompt_type = PromptType.DISTANCE
            else:
                sys_prompt, content = format_explore_prompt(
                    question,
                    egocentric_imgs,
                    frontier_imgs,
                    snapshot_imgs,
                    snapshot_classes,
                    depth_snapshot_imgs=depth_snapshot_imgs if cfg.use_depth else None,
                    depth_frontier_imgs=frontier_depth_imgs if cfg.use_depth else None,
                    egocentric_view=step.get("use_egocentric_views", False),
                    use_snapshot_class=True,
                    image_goal=image_goal,
                    use_original_prompt=cfg.use_original_prompt,
                )
                prompt_type = PromptType.DEFAULT

    if verbose:
        logging.info(f"Input prompt:")
        message = sys_prompt
        if prompt_type == PromptType.CONFIDENCE:
            content_main = content[0]
        else:
            content_main = content

        for c in content_main:
            message += c[0]
            if len(c) == 2:
                message += f"[{c[1][:10]}...]"
        logging.info(message)

    return sys_prompt, content, prompt_type


def process_vlm_response(
    cfg,
    full_response,
    number_of_snapshots,
    number_of_frontiers,
    prompt_type=PromptType.DEFAULT,
):
    final_result = EvalResult(num_snapshots=number_of_snapshots)

    if prompt_type == PromptType.DEFAULT or prompt_type == PromptType.DISTANCE:
        if "\n" in full_response:
            full_response = full_response.split("\n")
            response, reason = full_response[0], full_response[-1]
            response, reason = response.strip(), reason.strip()
        else:
            response = full_response
            reason = ""
        response = response.lower()

        try:
            choice_type, choice_id = response.split(" ")
        except Exception as e:
            logging.info(f"Error in splitting response: {response}")
            print(f"Error in splitting response: {response}")
            print(e)
            raise VLMResponseParseFailure("answer parse error")

        response_valid = False
        if (
            choice_type == "snapshot"
            and choice_id.isdigit()
            and 0 <= int(choice_id) < number_of_snapshots
        ):
            response_valid = True
        elif (
            choice_type == "frontier"
            and choice_id.isdigit()
            and 0 <= int(choice_id) < number_of_frontiers
        ):
            response_valid = True

        if not response_valid:
            logging.info(
                f"Next choice {choice_type} index {int(choice_id)} exceeds possible options, defaulting to last element"
            )
            target_index = -1
            if choice_type == "snapshot":
                last_option = number_of_snapshots - 1
            else:
                last_option = number_of_frontiers - 1  # choice_type == 'frontier'
            response = choice_type + " " + str(last_option)
            response_valid = True

        if response_valid:
            final_result.final_response = response
            final_result.final_reason = reason

        final_result.num_snapshots = number_of_snapshots

        if response is None or reason is None:
            raise VLMResponseParseFailure("could not get reason or response")
    elif prompt_type == PromptType.CONFIDENCE:
        probs = full_response["probs"]
        choice_index = full_response["labels"].index(full_response["pred"])
        if choice_index <= number_of_snapshots - 1:
            selection_number = choice_index
            choice_type = f"snapshot {selection_number}"
            choice_type_class = ReasonType.SNAPSHOT
        elif choice_index >= number_of_snapshots:
            selection_number = choice_index - number_of_snapshots
            choice_type = f"frontier {selection_number}"
            choice_type_class = ReasonType.FRONTIER

        final_result.final_response = choice_type
        final_result.choice_type_class = choice_type_class
        final_result.choice_number = selection_number
        final_result.confidence_values = probs

    return final_result


# Prediction set builder
def build_holm_bonferroni_prediction_set(
    conf_values, number_of_frontiers, number_of_memory_snapshots, alpha=0.2
):
    if number_of_frontiers == 0:
        return [], []

    ecdf_r1v2_loaded = get_Holm_Bonferroni_eCDF()
    frontier_ids = []
    memory_confidence_values, frontier_confidence_values = [], []
    memory_snapshot_limit = min(
        number_of_memory_snapshots, MAX_IMAGES - number_of_frontiers
    )
    total_images = number_of_frontiers + number_of_memory_snapshots

    for i in range(0, min(total_images, MAX_IMAGES)):
        if i < memory_snapshot_limit:
            continue
        else:
            frontier_confidence_values.append(conf_values[i])
            frontier_ids.append(max(i - memory_snapshot_limit, 0))

    if len(frontier_confidence_values) == 1:
        return [frontier_ids[0]], []

    result = get_conf_p_values(
        frontier_confidence_values,
        ecdf_r1v2_loaded,
        ecdf_r1v2_loaded,
        id_mapping=frontier_ids,
    )
    if result is None:
        raise
    p_values, scores, normalized_confidence_values = result

    if len(p_values) == 1: # we always keep top choice
        kept_indices, rejected_indices = [p_values[0][1]], []
    elif len(p_values) > 1:
        kept_indices, rejected_indices = holm_bonferroni(p_values[1:], alpha=alpha)
        kept_indices.append(p_values[0][1])
    else:
        raise Exception("invalid input set")

    if len(rejected_indices) == 0:
        logging.info(f"Frontier filtering led to no removals")
    else:
        logging.info(f"Frontier filtering removed {len(rejected_indices)} frontiers")

    return kept_indices, rejected_indices
