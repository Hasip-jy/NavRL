"""Paired geometric ROS2-style tests; no ROS or Isaac physics is simulated.

Uses Block-O2/NavRL_replication's evaluator, with raw per-seed results added.
"""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from policy_ros2_style_compare import init_policy, rollout
from policy_trace_compare import run_trace


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return clean(value.item())
    return value


def evaluate_scene(task):
    entry, scene, parameters, seed_start, seeds, frames = task
    torch.set_num_threads(1)
    device = torch.device("cpu")
    label, checkpoint = entry.split("=", 1)
    policy = init_policy(device, checkpoint)
    static, dynamic, layout, route = parameters
    group = []
    for seed in range(seed_start, seed_start + seeds):
        result = rollout(policy, device, seed, frames, static, dynamic, layout, route, False)
        group.append({"policy": label, "scene": scene, "seed": seed, **result})
    summary = {"policy": label, "scene": scene, "episodes": len(group)}
    for status in ("reached", "static_collision", "dynamic_collision", "timeout"):
        summary[status] = sum(r["status"] == status for r in group)
    summary["mean_path_length"] = sum(r["path_len"] for r in group) / len(group)
    summary["mean_final_distance"] = sum(r["final_dist"] for r in group) / len(group)
    traces = []
    if scene == "path_crossing":
        trace_seeds = [14, 15] + sorted({r["seed"] for r in group if r["status"] != "reached"} - {14, 15})[:5]
        for seed in trace_seeds:
            trace, *_ = run_trace(label, policy, device, seed, frames, False)
            traces.extend({"seed": seed, **r} for r in trace)
    return group, summary, traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    scenes = {
        "path_crossing": (0, 3, "path-crossing", "corridor"),
        "head_on": (0, 3, "head-on", "corridor"),
        "static": (10, 0, "side-crossing", "random"),
        "mixed": (10, 3, "side-crossing", "random"),
    }
    rows, summaries, identities = [], [], []
    trace_rows = []
    for entry in args.policy:
        label, checkpoint = entry.split("=", 1)
        model = Path(checkpoint).resolve()
        identities.append({"label": label, "path": str(model),
                           "sha256": hashlib.sha256(model.read_bytes()).hexdigest()})
    tasks = [(entry, scene, parameters, args.seed_start, args.seeds, args.frames)
             for entry in args.policy for scene, parameters in scenes.items()]
    # Independent processes keep each scene's seeds isolated and retain evaluator semantics.
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for group, summary, traces in pool.map(evaluate_scene, tasks):
            rows.extend(group)
            summaries.append(summary)
            trace_rows.extend(traces)
            print(json.dumps(summary), flush=True)
    for name, data in (("episodes.csv", rows), ("summary.csv", summaries), ("traces.csv", trace_rows)):
        if data:
            fields = list(dict.fromkeys(k for row in data for k in row))
            with (destination / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(clean(data))
    protocol = {"mode": "geometric_ros2_style_no_safety_shield", "dt": 0.1,
                "goal_threshold_m": 1.0, "robot_radius_m": 0.3,
                "frames": args.frames, "seed_start": args.seed_start,
                "seeds": args.seeds, "models": identities, "scenes": scenes,
                "warning": "Not Isaac physics or real ROS2; all tests use the same evaluator."}
    (destination / "protocol.json").write_text(json.dumps(clean(protocol), indent=2))
    (destination / "summary.json").write_text(json.dumps(clean(summaries), indent=2))
    print("EVALUATION_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
