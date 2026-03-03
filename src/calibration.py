import argparse
import os, sys
import json
from omegaconf import OmegaConf
from tqdm import tqdm
from PIL import Image
import io, base64
from copy import deepcopy
from enum import Enum
from typing import List, Optional
from dataclasses import dataclass
from models.Qwen.Qwen_local import call_qwen_api_server
from .build_ECDF import build_ecdf
from pathlib import Path
import hashlib


def h(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class ReasonType(Enum):
    FRONTIER = "Frontier"
    SNAPSHOT = "Snapshot"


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

    prediction_set_size: Optional[int] = None


def image_to_base64(path):
    img = Image.open(path).convert("RGB").resize((360, 360))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def base64_png_to_pil(b64_str: str) -> Image.Image:
    data = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(data))


def format_explore_prompt_mc(
    question, snapshot_imgs, snapshot_classes, frontier_imgs, egocentric_view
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

    choices = []
    content = []
    calibration_prompt_content = []

    text = f"Question: {question}"
    content.append((text + "\n",))
    calibration_prompt_content.append((text + "\n",))

    text = "Select the Frontier/Snapshot that would help find the answer of the question.\n"
    content.append((text,))
    calibration_prompt_content.append((text,))

    text = "The following is the egocentric view of the agent in forward direction: "
    content.append((text, egocentric_view))
    content.append(("\n",))

    text = "The followings are all the snapshots that you can choose (followed with contained object classes)\n"
    text += "Please note that the contained classes may not be accurate (wrong classes/missing classes) due to the limitation of the object detection model. "
    text += "So you still need to utilize the images to make decisions.\n"
    content.append((text,))
    calibration_prompt_content.append((text,))
    calibration_prompt_content.append(("No Snapshot is available\n",))

    if len(snapshot_imgs) == 0:
        content.append(("No Snapshot is available\n",))
    else:
        max_snapshot_images = 26 - len(frontier_imgs)
        snapshot_limit = min(len(snapshot_imgs), max_snapshot_images)
        for i in range(snapshot_limit):
            label = chr(ord("A") + len(choices))
            choices.append(("Snapshot", i, label))
            line = f"Choice {label} = Snapshot {i}"
            content.append((line, snapshot_imgs[i]))
            text = ", ".join(snapshot_classes[i])
            content.append((text,))
            content.append(("\n",))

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
    text = f"Respond with EXACTLY ONE character from the set shown above (A..Z) and nothing else."
    content.append((text,))
    calibration_prompt_content.append((text,))
    content = (content, calibration_prompt_content)
    return sys_prompt, content


def evaluate_prompt(sys_prompt, content):
    retry_bound = 3
    for _ in range(retry_bound):
        full_response = call_qwen_api_server(
            sys_prompt,
            content,
            port=cfg.vlm_port,
            host_name=cfg.vlm_host_name,
            mc=True,
        )
        if full_response is None:
            print("call_openai_api returns None, retrying")
            continue
        probs = full_response["probs"]
        return probs
    return None


def main(cfg):
    results_path = cfg.calibration_trajectories_dir

    question_dict = json.load(open(cfg.questions_list_path, "r"))
    question_dict = {x["question_id"]: x for x in question_dict}

    question_step_info = json.load(open(cfg.question_step_info_path, "r"))
    calibration_json = deepcopy(question_step_info)
    for question_id in tqdm(question_step_info.keys()):
        question_data = question_step_info[question_id]
        steps = question_data.keys()
        steps = [int(x) for x in steps]
        for step in steps:
            step_info = question_data[str(step)]
            frontier_imgs = [
                image_to_base64(os.path.join(results_path, question_id, "frontier", x))
                for x in step_info["rgb_frontier_snapshot_paths"]
            ]
            snapshot_imgs = [
                image_to_base64(os.path.join(results_path, question_id, "snapshot", x))
                for x in step_info["rgb_memory_snapshot_paths"]
            ]
            snapshot_classes = step_info["snapshot_img_classes"]
            folder = Path(os.path.join(results_path, question_id, "snapshot"))
            egocentric_images = sorted(
                folder.glob(f"{str(step)}-view_*.png"),
                key=lambda p: int(p.stem.split("_")[-1]),
            )
            egocentric_view = image_to_base64(egocentric_images[-1])
            sys_prompt, content = format_explore_prompt_mc(
                question_dict[question_id]["question"],
                snapshot_imgs,
                snapshot_classes,
                frontier_imgs,
                egocentric_view,
            )
            confidence_scores = evaluate_prompt(sys_prompt, content)

            if confidence_scores is not None:
                calibration_json[question_id][str(step)]["confidence_values"] = (
                    confidence_scores
                )
            else:
                print("No confidence score received.", question_id, step)
                sys.exit()

    build_ecdf(calibration_json, cfg.output_dir, cfg.output_name, cfg.noise)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-cf", "--cfg_file", help="cfg file path", default="", type=str)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.cfg_file)
    OmegaConf.resolve(cfg)
    main(cfg)
