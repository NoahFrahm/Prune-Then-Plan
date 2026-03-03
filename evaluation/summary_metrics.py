import os
import json
import pickle
import argparse
import numpy as np
from collections import defaultdict


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Process data from an input path and write results to an output path."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to input data (file or directory).",
    )
    return parser.parse_args(argv)


def get_all_data(data_path):
    try:
        with open(data_path) as json_file:
            data = json.load(json_file)
        return data
    except Exception as e:
        print(e)
        print(f"Error reading in data from {data_path}")


def prepare_fine_eqa_data(results_pkl):
    with open(results_pkl, "rb") as f:
        loaded_object = pickle.load(f)

    print("Object successfully loaded from pickle file:")

    mapping = {}
    for question in loaded_object:
        step_info = {}
        qid = question["question_ind"]

        steps = question["path"]

        for step_num in steps.keys():
            step_number = int(step_num.split("_")[-1])
            cur_pts = steps[step_num]["pts"]

            if step_number == 0:
                cur_explored = 0
            else:
                cur_explored = question["explored_voxels"][step_number - 1]

            step_info[str(step_number)] = {
                "agent_position": cur_pts,
                "explored_voxels": cur_explored,
                "unexplored_voxels": 0,
            }
        mapping[qid] = step_info

    return mapping


def get_oscillations_data(data):
    """
    Returns the total number of steps that contain the same set of frontier options (oscillations)
    """

    oscillation_steps, total_steps = 0, 0
    for question_id, steps in data.items():
        considered_sets = []
        previous_frontiers = None
        for step_number, step_info in steps.items():
            total_steps += 1
            frontier_paths_set = set(step_info["rgb_frontier_snapshot_paths"])
            if previous_frontiers is None:
                previous_frontiers = frontier_paths_set
                continue
            if (
                previous_frontiers is not None
                and frontier_paths_set == previous_frontiers
            ):
                considered_sets.append(frontier_paths_set)
                oscillation_steps += 1
            previous_frontiers = frontier_paths_set
    return oscillation_steps, total_steps


def compute_curvature(positions, plane="xz"):
    """
    Compute turning angles between successive steps of a trajectory.

    Parameters:
        positions : array-like, shape (N, 3)
            Sequence of (x, y, z) positions.
        plane : str, optional
            Plane on which to compute headings ('xy', 'xz', or 'yz').
            Default is 'xy'.

    Returns:
        angles_rad : ndarray, shape (N-2,)
            Signed change in heading (in radians) between each pair of steps.
            Positive values indicate left turns; negative values indicate right turns.
        abs_angles_deg : ndarray, shape (N-2,)
            Absolute turning angles (in degrees).
    """

    pos = np.array(positions, dtype=float)
    if plane == "xy":
        coords = pos[:, :2]
    elif plane == "xz":
        coords = pos[:, [0, 2]]
    elif plane == "yz":
        coords = pos[:, 1:]
    else:
        raise ValueError("plane must be one of 'xy', 'xz', or 'yz'.")

    # Compute headings (angles of step vectors in chosen plane)
    step_vecs = np.diff(coords, axis=0)
    headings = np.arctan2(step_vecs[:, 1], step_vecs[:, 0])

    # Compute changes in headings, wrap to [-pi, pi] for signed angles
    d_headings = np.diff(headings)
    d_headings = (d_headings + np.pi) % (2 * np.pi) - np.pi
    abs_angles_deg = np.degrees(np.abs(d_headings))

    return d_headings, abs_angles_deg


def compute_total_path_straightness(data, norm_factor=500000):
    path_straightness = []
    seen_voxels_vs_path_length = []
    for question_id, steps in data.items():
        agent_postions = []
        coverage_voxels = []
        for step_number, step_info in steps.items():
            cur_agent_position = step_info["agent_position"]
            agent_postions.append(cur_agent_position)

            try:
                cur_explored_voxels = step_info["explored_voxels"] / norm_factor
            except:
                cur_explored_voxels = 0

            coverage_voxels.append(cur_explored_voxels)

        d_headings, abs_angles_deg = compute_curvature(agent_postions, plane="xz")
        step_lengths = [i for i in range(len(coverage_voxels))]

        seen_voxels_vs_path_length.extend(list(zip(coverage_voxels, step_lengths)))

        if len(abs_angles_deg) == 0:
            continue
        path_straightness.append(abs_angles_deg.mean())

    average_straightness = np.mean(path_straightness)

    return average_straightness, path_straightness, seen_voxels_vs_path_length


def prep_coverage_data(data, clip_to_unit=True):
    buckets = defaultdict(list)
    for seen_voxels, step in data:
        buckets[int(step)].append(float(seen_voxels))

    steps = sorted(buckets.keys())
    mean_y, lower_y, upper_y, counts = [], [], [], []

    for s in steps:
        vals = np.asarray(buckets[s], dtype=float)
        m = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        lo = m - 2.0 * std
        hi = m + 2.0 * std
        if clip_to_unit:
            lo = max(0.0, lo)
            hi = min(1.0, hi)
        mean_y.append(m)
        lower_y.append(lo)
        upper_y.append(hi)
        counts.append(len(vals))

    return steps, mean_y, lower_y, upper_y, counts


def get_auc(
    data,
    label="Method A",
):
    x1, y1, _, _, _ = prep_coverage_data(data)
    data_auc = np.trapz(y1, x1) / (x1[-1] - x1[0])
    return data_auc


def calc_distance(data_path, extension):
    step_distance = []
    if extension == ".json":
        question_step_info = json.load(open(data_path, "r"))
        for question_id in question_step_info.keys():
            qsi_steps = question_step_info[question_id].keys()
            qsi_steps = [int(x) for x in qsi_steps]
            for i in range(len(qsi_steps) - 1):  # Skip last step
                current_selected = question_step_info[question_id][str(i)][
                    "selected_frontier_position"
                ][0][:-1]  # Current step selected frontier (remove z coordinate)
                next_selected = question_step_info[question_id][str(i + 1)].get(
                    "selected_frontier_position"
                )  # Next step select frontier if exists
                if next_selected:
                    next_selected = next_selected[0][:-1]
                    distance = np.linalg.norm(
                        np.array(next_selected) - np.array(current_selected)
                    )
                    step_distance.append(distance)

    if extension == ".pkl":
        question_step_info = pickle.load(open(data_path, "rb"))
        for question_id in question_step_info.keys():
            paths = list(question_step_info[question_id]["path"].keys())
            for i in range(len(paths) - 1):
                current = list(question_step_info[question_id]["path"][paths[i]]["pts"])
                next = list(
                    question_step_info[question_id]["path"][paths[i + 1]]["pts"]
                )
                distance = np.linalg.norm(np.array(next) - np.array(current))
                if distance > 0.0:
                    step_distance.append(distance)

    return step_distance


def get_metrics(data_path: str):
    data_path = os.path.abspath(data_path)

    _, extension = os.path.splitext(data_path)
    if extension == ".pkl":
        print("Detected .pkl file using FineEQA format")
        all_step_data = prepare_fine_eqa_data(data_path)
    elif extension == ".json":
        print("Detected .json file using 3D-Mem format")
        all_step_data = get_all_data(data_path)
    else:
        print(f"Error: {extension} file extension not recognized")
        return

    oscillation_steps, total_steps = get_oscillations_data(all_step_data)
    straightness_value, _, data = compute_total_path_straightness(all_step_data)
    method_auc = get_auc(data)

    step_distance = calc_distance(data_path, extension)

    print(
        f"Oscillation rate: {oscillation_steps}/{total_steps} = {oscillation_steps / total_steps:.4f}"
    )
    print(f"Path straightness: {straightness_value:.4f}")
    print(f"Coverage AUC: {method_auc:.4f}")
    print(
        f"Total Distance: {sum(step_distance):.3f}, Avg Distance: {np.mean(step_distance):.3f}"
    )


def main(argv=None):
    args = parse_args(argv)
    get_metrics(args.data_path)


if __name__ == "__main__":
    main()
