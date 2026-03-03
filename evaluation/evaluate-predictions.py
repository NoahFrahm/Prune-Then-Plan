import os
import argparse
import json
import numpy as np
from tqdm import tqdm
from PIL import Image
import io, base64
import pickle
from omegaconf import OmegaConf
import types
import torch

from qwen_vl_utils import process_vision_info

from models.model_registry import *

if not hasattr(torch, "compiler"):
    torch.compiler = types.SimpleNamespace()

if not hasattr(torch.compiler, "is_compiling"):
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "is_compiling"):
        torch.compiler.is_compiling = torch._dynamo.is_compiling
    else:
        torch.compiler.is_compiling = lambda: False


def image_to_base64(path):
    img = Image.open(path).convert("RGB").resize((360, 360))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def qwen_infer(model, processor, prompt: list) -> list:
    text = processor.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(prompt)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    gen_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
    trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, gen_ids)]

    return processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def build_chat_prompt(question: str, answer: str, response: str, image):
    system_msg = {
        "role": "system",
        "content": "You are an AI assistant who will help me to evaluate the response given the question, the correct answer and the scene observed by the robot.",
    }

    user_text = f"""The input includes the Question, the Answer, the Response given by the model and the Image of the environment. You need to evaluate the alignment between the Response and the Image, as well as between the Response and the Answer, and assign a score for each.
First, assess whether the Response depends on the observed environment Image and assign one of three possible scores [0, 0.5, 1]. If the target object referenced in the Question or the Answer is present in the Image and is described accurately, assign a score of 1. If the object is present but inaccurately described, assign a score of 0.5. If the object does not exist in the Image, meaning the answer is entirely unrelated to the Image and fabricated, assign a score of 0.
Additionally, compare the model's Response with the Answer and Image, assigning a score scale from 1 to 5 based on its accuracy.

Your output should consist of exactly two fractions, separated by a comma. No further elaboration is necessary. Please provide the output that fulfills these criteria given the input.

Question: {question}
Answer: {answer}
Response: {response}
"""

    user_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": user_text},
            {"type": "image", "image": image},
        ],
    }

    return [system_msg, user_msg]


def main(cfg):
    model, processor = get_qwen_3_VL_30B()
    results_path = os.path.join(cfg.output_parent_dir, cfg.exp_name)

    results = json.load(open(os.path.join(results_path, "gpt_answer.json"), "r"))
    results = [item for item in results if item["answer"]]
    results_question_ids = [item["question_id"] for item in results]
    question_id_to_result = {result["question_id"]: result for result in results}
    print("found {:,} results".format(len(results)))

    dataset = json.load(open(cfg.questions_list_path, "r"))
    dataset_question_ids = [item["question_id"] for item in dataset]
    question_id_to_item = {item["question_id"]: item for item in dataset}

    dataset_question_ids = [
        quest_id
        for quest_id in dataset_question_ids
        if quest_id in results_question_ids
    ]
    dataset = [item for item in dataset if item["question_id"] in dataset_question_ids]
    question_id_to_item = {item["question_id"]: item for item in dataset}
    print("found {:,} questions".format(len(dataset)))

    question_step_info = json.load(
        open(os.path.join(results_path, "question_step_info_0.0_1.0.json"), "r")
    )

    with open(os.path.join(results_path, "path_length_list.pkl"), "rb") as file:
        path_length = pickle.load(file)
    all_scores = {}
    all_scores_with_length = {}

    for idx, question_id in enumerate(tqdm(results_question_ids)):
        score = 0.0
        all_scores[question_id] = {"confidence_snapshot": {}, "chosen_snapshot": {}}
        try:
            item = question_id_to_item[question_id]
        except:
            print("Question ID not found in dataset")
            continue
        question = item["question"]
        answer = item["answer"]
        category = item["category"]
        result = question_id_to_result[question_id]

        # pre-process answers
        if result["answer"]:
            # remove anything after the last period
            end_idx = result["answer"].rfind(".")
            if end_idx >= 0 and end_idx + 1 < len(result["answer"]):
                result["answer"] = result["answer"][: end_idx + 1]
        prediction = result["answer"]

        if question_id not in question_step_info:
            print("Question ID not found in QSI")
            continue

        qsi_items = question_step_info[question_id].keys()
        qsi_items = [int(x) for x in qsi_items]
        qsi_step = question_step_info[question_id][str(max(qsi_items))]
        try:
            snapshots = qsi_step["rgb_memory_snapshot_paths"]
            confidence_values = qsi_step["confidence_values"][: len(snapshots)]
            confident_snapshot = snapshots[
                confidence_values.index(max(confidence_values))
            ]
            image_path = os.path.join(
                results_path, question_id, "snapshot", confident_snapshot
            )
            if os.path.exists(image_path):
                image = image_to_base64(image_path)
                image = f"data:image/jpeg;base64,{image}"

                content = build_chat_prompt(
                    question=question, answer=answer, response=prediction, image=image
                )
                text = qwen_infer(model=model, processor=processor, prompt=content)[0]
                try:
                    grounded, match = text.split(",")
                    grounded = str(grounded).strip()
                    match = str(match).strip()
                    assert grounded in {"0", "0.5", "1"}, f"Invalid value: {grounded}"
                    assert match in {"1", "2", "3", "4", "5"}, f"Invalid value: {match}"
                    score = float(grounded) * float(match)
                except Exception as e:
                    print(e)
                    raise
        except Exception as e:
            print(e)
            pass

        snapshot_dir = os.path.join(results_path, question_id, "chosen_snapshot")
        chosen_snapshot = None
        if os.path.isdir(snapshot_dir):
            chosen_snapshot = os.listdir(snapshot_dir)
            if chosen_snapshot:
                if chosen_snapshot[0].replace("snapshot_", "") != confident_snapshot:
                    image = image_to_base64(
                        os.path.join(snapshot_dir, chosen_snapshot[0])
                    )
                    image = f"data:image/jpeg;base64,{image}"

                    content = build_chat_prompt(
                        question=question,
                        answer=answer,
                        response=prediction,
                        image=image,
                    )
                    text = qwen_infer(model=model, processor=processor, prompt=content)[
                        0
                    ]

                    try:
                        grounded, match = text.split(",")
                        grounded = str(grounded).strip()
                        match = str(match).strip()
                        assert grounded in {"0", "0.5", "1"}, (
                            f"Invalid value: {grounded}"
                        )
                        assert match in {"1", "2", "3", "4", "5"}, (
                            f"Invalid value: {match}"
                        )
                        score = float(grounded) * float(match)
                    except:
                        raise

        all_scores[question_id] = score
        all_scores_with_length[question_id] = {
            "score": score,
            "grounded": grounded,
            "accuracy": match,
            "path": path_length.get(question_id),
            "category": category,
        }

        json.dump(
            all_scores,
            open(os.path.join(results_path, "gpt_answer_metrics.json"), "w"),
            indent=2,
        )
        json.dump(
            all_scores_with_length,
            open(os.path.join(results_path, "full_gpt_answer_metrics.json"), "w"),
            indent=2,
        )

    # calculate final score
    scores = np.array(list(all_scores.values()))
    scores = np.mean(100.0 * (np.clip(scores, 0, 5) / 5))
    print("final score: {:.1f}".format(np.mean(scores)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-cf", "--cfg_file", help="cfg file path", default="", type=str)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.cfg_file)
    OmegaConf.resolve(cfg)
    main(cfg)
