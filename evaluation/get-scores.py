import json
import numpy as np
import pickle
import os
import argparse
from omegaconf import OmegaConf
from tabulate import tabulate
from evaluation.summary_metrics import get_metrics


def spl(path_length, gt_path_length):
    return gt_path_length / max(gt_path_length, path_length)


def main(cfg):
    data_path = os.path.join(cfg.output_parent_dir, cfg.exp_name)
    path_length_name = "path_length_list.pkl"
    path_length_path = os.path.join(data_path, path_length_name)
    question_id_list = list(
        json.load(
            open(os.path.join(data_path, "question_step_info_0.0_1.0.json"), "r")
        ).keys()
    )

    gt_path = cfg.questions_list_path
    pred_path = os.path.join(data_path, "gpt_answer_metrics.json")

    gt_path_length_path = "data/gt_path_length.json"

    with open(gt_path_length_path, "rb") as f:
        gt_path_length_map = json.load(f)
    with open(path_length_path, "rb") as f:
        path_length_map = pickle.load(f)

    baseline_path_length_map = {k: float("inf") for k, v in gt_path_length_map.items()}

    separate_spl = {}
    separate_scores = {}
    gt = json.load(open(gt_path))
    pred = json.load(open(pred_path))

    for question_id in question_id_list:
        question = [q for q in gt if q["question_id"] == question_id][0]
        gt_path_length = gt_path_length_map[question_id]

        try:
            path_length = path_length_map[question_id]
        except:
            path_length = baseline_path_length_map[question_id]

        if question_id in pred:
            score = pred[question_id]
        else:
            score = 0.0

        category = question["category"]
        if category not in separate_scores:
            separate_scores[category] = []
        if category not in separate_spl:
            separate_spl[category] = []
        separate_scores[category].append(score)
        separate_spl[category].append(spl(path_length, gt_path_length))

    total_scores = []
    total_spl = []

    for category, scores in separate_scores.items():
        spl_coeffs = separate_spl[category]
        total_scores.extend(scores)
        scores = np.array(scores)
        spl_scores = np.array(spl_coeffs)
        scores = 100.0 * (scores) / 5.0
        spl_scores = scores * spl_coeffs
        total_spl.extend(spl_scores)
        scores = np.mean(scores)
        spl_scores = np.mean(spl_scores)

    total_scores = np.array(total_scores)
    total_scores = 100.0 * (total_scores) / 5.0

    total_scores = np.mean(total_scores)
    total_spl = np.mean(np.array(total_spl))

    order = sorted(list(set([x["category"] for x in gt])))
    key_map = {k.lower(): k for k in separate_scores.keys()}

    llm_match_vals = []
    spl_vals = []

    for cat in order:
        cat_key = cat.lower()
        if cat_key in key_map:
            scores = np.array(separate_scores[key_map[cat_key]])
            spl_coeffs = np.array(separate_spl[key_map[cat_key]])
            scores = 100.0 * (scores) / 5.0
            spl_scores = scores * spl_coeffs
            llm_match_vals.append(f"{np.mean(scores):.2f}")
            spl_vals.append(f"{np.mean(spl_scores):.2f}")
        else:
            llm_match_vals.append("NA")
            spl_vals.append("NA")

    llm_match_vals.append(f"{total_scores:.2f}")
    spl_vals.append(f"{total_spl:.2f}")

    exp_name = cfg.exp_name

    headers = ["Experiment", "Metric"] + order + ["Overall"]
    rows = [
        [exp_name, "LLM Match"] + llm_match_vals,
        [exp_name, "SPL"] + spl_vals,
    ]
    print(
        tabulate(
            rows, headers=headers, tablefmt="grid", stralign="center", numalign="center"
        )
    )
    get_metrics(os.path.join(data_path, "question_step_info_0.0_1.0.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-cf", "--cfg_file", help="cfg file path", default="", type=str)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.cfg_file)
    OmegaConf.resolve(cfg)
    main(cfg)
