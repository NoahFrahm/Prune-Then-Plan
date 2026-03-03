import os
import pickle
import random
import numpy as np
from math import isfinite
from collections import Counter


# Data getters
def filter_annotations_frontiers(data):
    final_data = []
    total_empty_steps = 0
    total_steps = 0
    insufficient_annotation_steps = 0
    for question_id, steps in data.items():
        for step_number, step_info in steps.items():
            total_steps += 1

            annotations = step_info.get("annotator_labels", None)
            if annotations is None:
                total_empty_steps += 1
                continue

            # we keep if any good or non bad choices and at least one label (take first annotation for now)
            annotation = annotations[0]
            total_frontiers = len(step_info.get("rgb_frontier_snapshot_paths", []))
            bad_frontiers = annotation.get("bad_choices", [])
            good_frontiers = annotation.get("good_choices", [])

            if (
                len(bad_frontiers) + len(good_frontiers) == 0
                or total_frontiers == len(bad_frontiers)
                or total_frontiers == 1
            ):
                insufficient_annotation_steps += 1
                continue

            # we build a tuple for each frontier (confidence, label (good/bad/none), (qid, step))
            confidence_values = step_info.get("confidence_values", [])
            total_memory_snapshots = len(step_info.get("rgb_memory_snapshot_paths", []))
            max_memory_snapshots = min(total_memory_snapshots, 26 - total_frontiers)
            total_frame_limit = min(total_frontiers + total_memory_snapshots, 26)
            step_frontier_tuple_data = []

            for i, confidence_value in enumerate(confidence_values):
                if i >= total_frame_limit:
                    break
                if i < max_memory_snapshots:
                    continue

                label = "none"
                if i - max_memory_snapshots in good_frontiers:
                    label = "good"
                elif i - max_memory_snapshots in bad_frontiers:
                    label = "bad"

                step_frontier_tuple_data.append(
                    (confidence_value, label, (question_id, step_number))
                )

            final_data.append(step_frontier_tuple_data)

    print("total empty steps:", total_empty_steps)
    print("total steps:", total_steps)
    print(
        "insufficient steps:", insufficient_annotation_steps
    )  # steps with no good/bad choices or only one frontier

    return final_data


def clean_data(frontier_calibration_data, separate_step_data=False):
    calib_steps = []
    good_count, bad_count = 0, 0
    for step_data in frontier_calibration_data:
        # map labels to 0 and 1
        remapped_labels, remapped_confidence, remapped_steps = [], [], []
        for confidence, label, (question_id, step_number) in step_data:
            if label == "none":
                continue

            if label == "bad":
                bad_count += 1
            elif label == "good":
                good_count += 1

            new_label = label
            remapped_labels.append(new_label)
            remapped_confidence.append(confidence)
            remapped_steps.append(int(step_number))

        # normalize confidence values within step
        step_remapped_data = zip(
            remapped_confidence,
            remapped_labels,
            [question_id for _ in range(len(remapped_labels))],
            remapped_steps,
        )
        if separate_step_data:
            calib_steps.extend(step_remapped_data)
        else:
            calib_steps.append(list(step_remapped_data))

    print("Good:", good_count, "Bad:", bad_count)
    return calib_steps


# Building eCDF and applying holm-bonferroni style pruning
class ECDF:
    def __init__(self, data, null_hypothesis, tail="left") -> None:
        self.tail = tail
        self.null_label = null_hypothesis
        self.full_data = data
        self.eCDF_data_bad = np.array(
            [score for score, label, qid, step in data if label == "bad"]
        )
        self.eCDF_data_good = np.array(
            [score for score, label, qid, step in data if label == "good"]
        )

        step_item_ids = [qid for _, _, qid, step in data]
        step_counts_dict = Counter(step_item_ids)
        self.average_step_choices = sum(step_counts_dict.values()) / len(
            step_counts_dict
        )

        if null_hypothesis == "bad":
            self.fit_data = np.sort(self.eCDF_data_bad)
        else:
            self.fit_data = np.sort(self.eCDF_data_good)
        self.n_data_points = len(self.fit_data)

    def get_p_value(self, x):
        data = self.fit_data
        n = self.n_data_points

        if self.tail == "left":
            le = np.searchsorted(data, x, side="right")
            return (1.0 + le) / (1.0 + n)
        else:
            ge = n - np.searchsorted(data, x, side="right")
            return (1.0 + ge) / (1.0 + n)


def compute_ratio_scores(calib_data):
    r1v2, r1v3p, r1v2p = [], [], []
    for step in calib_data:
        # unpack confidences and labels
        confidence_values = np.array([c for c, _, _, _ in step])
        labels = [str(l).strip().lower() for _, l, _, _ in step]
        qids = [qid for _, _, qid, _ in step]
        step_number = [step_number for _, _, _, step_number in step]

        # normalize to shares and sort desc by share
        normalized_confidence_values = normalize_confidence_values(
            confidence_values
        )
        pairs = sorted(
            zip(normalized_confidence_values, labels, qids, step_number),
            key=lambda x: x[0],
            reverse=True,
        )
        number_of_options = len(pairs)

        if number_of_options < 2:
            continue
        top_confidence = float(pairs[0][0])

        # rank-2 contributes to R1vR2 if it matches the null
        r1v2.append(
            (pairs[1][0] / top_confidence, pairs[1][1], pairs[1][2], pairs[1][3])
        )
        r1v2p.append(
            (pairs[1][0] / top_confidence, pairs[1][1], pairs[1][2], pairs[1][3])
        )

        # ranks >=3 each contribute to R1vR3+ if they match the null
        if number_of_options >= 3:
            for score, label, qid, step_num in pairs[2:]:
                r1v2p.append((score / top_confidence, label, qid, step_num))
                r1v3p.append((score / top_confidence, label, qid, step_num))

    return r1v2, r1v3p, r1v2p


def normalize_confidence_values(confidence_values):
    normalized = np.array(confidence_values) / np.sum(confidence_values)
    return normalized


def get_conf_p_values(
    confidence_values, eCDF_1v2, eCDF_1v3p, id_mapping=None, hypothesis="bad"
):
    normalized_values = normalize_confidence_values(confidence_values)
    value_ids = (
        [i for i in range(len(normalized_values))] if id_mapping is None else id_mapping
    )
    id_attached_values = zip(normalized_values, value_ids)

    sorted_confidence_values = sorted(
        id_attached_values, key=lambda x: x[0], reverse=True
    )
    total_choices = len(sorted_confidence_values)

    # if only one choice just return all
    if total_choices == 1:
        return None
    top_confidence = sorted_confidence_values[0][0]

    # build the scores and then get p-values if we have at least 2 elements
    scores = [1.0]
    p_values = [(1.0 if hypothesis == "good" else 0.0, sorted_confidence_values[0][1])]
    rank1_v_rank2_score = sorted_confidence_values[1][0] / top_confidence
    scores.append(rank1_v_rank2_score)
    rank1_v_rank2_p_val = eCDF_1v2.get_p_value(rank1_v_rank2_score)
    p_values.append((rank1_v_rank2_p_val, sorted_confidence_values[1][1]))

    # get p-values for all remaining elements
    if total_choices >= 3:
        for score, element_index in sorted_confidence_values[2:]:
            rank1_v_rank3p_score = score / top_confidence
            scores.append(rank1_v_rank3p_score)
            rank1_v_rank3p_p_val = eCDF_1v3p.get_p_value(rank1_v_rank3p_score)
            p_values.append((rank1_v_rank3p_p_val, element_index))

    return p_values, scores, normalized_values


def holm_bonferroni(p_vals, alpha=0.5):
    """
    Holm-Bonferroni.
    Input:
      p_vals: list of (p_value, item_index) for the hypotheses you are actually testing.
              DO NOT include the top-confidence item here if it's always kept.
      alpha : family-wise error rate target.
    Returns:
      kept_indices     : indices whose nulls are REJECTED  (-> keep item in a keep-test)
      rejected_indices : indices whose nulls are NOT rejected (-> drop item in a keep-test)
    Notes:
      - Sorts by p ascending; thresholds are alpha/(m - i + 1).
      - First failure stops further rejections.
      - Invalid/NaN/outsiders are coerced to 1.0 (conservative).
    """

    # Clean and clamp p-values conservatively
    cleaned = []
    for p, idx in p_vals:
        try:
            p = float(p)
        except Exception:
            p = 1.0
        if not isfinite(p) or p < 0.0 or p > 1.0:
            p = 1.0
        cleaned.append((p, idx))

    # Step-down
    pairs = sorted(cleaned, key=lambda t: (t[0], t[1]))  # stable tie-break by index
    m, k = len(pairs), 0
    for i, (p, _) in enumerate(pairs, start=1):
        rejection_threshold = alpha / (m - i + 1)
        print("rejection threshold", rejection_threshold)
        if p <= rejection_threshold:
            k = i
        else:
            break

    kept_indices = [idx for (_, idx) in pairs[:k]]  # null rejected
    rejected_indices = [idx for (_, idx) in pairs[k:]]  # null not rejected
    return kept_indices, rejected_indices


# Load and save model
def save_ecdf(ecdf, path: str) -> None:
    """Save the already-fitted ECDF object as-is."""
    try:
        with open(path, "wb") as f:
            pickle.dump(ecdf, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Saved ECDF to {path}")
    except:
        raise Exception(f"Failed to save ECDF to {path}")


def load_ecdf(path: str):
    """Load a previously saved ECDF object."""
    with open(path, "rb") as f:
        return pickle.load(f)


def verify_ecdf_roundtrip(ecdf, path: str) -> bool:
    """
    Load and compare key attributes. Returns True if identical.
    (Also safe if class gains extra attributes later.)
    """
    loaded = load_ecdf(path)
    same_type = type(ecdf) is type(loaded)
    same_null = getattr(ecdf, "null_label", None) == getattr(loaded, "null_label", None)
    same_tail = getattr(ecdf, "tail", None) == getattr(loaded, "tail", None)
    same_fit = np.array_equal(
        getattr(ecdf, "fit_data", None), getattr(loaded, "fit_data", None)
    )
    return bool(same_type and same_null and same_tail and same_fit)


def build_ecdf(calibration_json, output_path, output_name, noise_percentage):
    # load args
    output_path = os.path.abspath(output_path)
    ecdf_name = output_name
    suffix = f"_noise_{noise_percentage}" if noise_percentage > 0 else ""
    calibration_eCDF_save_path = os.path.join(
        output_path,
        f"{ecdf_name}{suffix}.pkl",
    )

    # prepare data
    frontier_calibration_data = filter_annotations_frontiers(calibration_json)
    calib_steps = clean_data(frontier_calibration_data)

    # Overview
    total_labeled = 0
    for step_cur in calib_steps:
        total_labeled += len(step_cur)
    print("total labeled steps:", total_labeled)

    # Build eCDF distributions
    _, _, eCDF_1v2p_data = compute_ratio_scores(calib_steps)

    # Apply noise to data (as needed)
    if noise_percentage > 0:
        print(f"applying noise to eCDF_1v2p data of {noise_percentage} percent")
        total_data_points = len(eCDF_1v2p_data)
        num_noisy_points = int((noise_percentage / 100.0) * total_data_points)
        noisy_indices = random.sample(range(total_data_points), num_noisy_points)
        for idx in noisy_indices:
            original_score, label, qid, step = eCDF_1v2p_data[idx]
            new_label = "good" if label == "bad" else "bad"
            eCDF_1v2p_data[idx] = (original_score, new_label, qid, step)

    eCDF_1v2p = ECDF(eCDF_1v2p_data, null_hypothesis="bad", tail="right")
    save_ecdf(eCDF_1v2p, calibration_eCDF_save_path)

    # quick safety check
    assert verify_ecdf_roundtrip(eCDF_1v2p, calibration_eCDF_save_path)
