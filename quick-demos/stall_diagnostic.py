"""Stall diagnostic: measure low-speed lingering near dynamic obstacles per episode.

Replays policy_ros2_style_compare.rollout() (no safety shield, same dynamics) but also records,
per frame, the horizontal centre distance to the nearest dynamic obstacle and the commanded speed.
Stall frame = nearest dynamic centre distance < STOP_DISTANCE and speed < STOP_SPEED, i.e. the same
condition used by the dynamic_stop_penalty reward (1.2 m, 0.2 m/s).
"""
import argparse
import csv
import json
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import policy_ros2_style_compare as P

STOP_DISTANCE = 1.2
STOP_SPEED = 0.2

SCENES = {
    "path_crossing": (0, 3, "path-crossing", "corridor"),
    "head_on": (0, 3, "head-on", "corridor"),
    "static": (10, 0, "side-crossing", "random"),
    "mixed": (10, 3, "side-crossing", "random"),
    # harder dynamic scenes: 5 dynamic obstacles (the density used by policy_trace_compare.run_trace)
    "path_crossing_5dyn": (0, 5, "path-crossing", "corridor"),
    "head_on_5dyn": (0, 5, "head-on", "corridor"),
}


def centre_distance(pos, dynamic_obstacles):
    if not dynamic_obstacles:
        return float("inf")
    return min(float(np.linalg.norm(pos[:2] - o["pos"][:2])) for o in dynamic_obstacles)


def episode(policy, device, seed, frames, static_grid_div, dynamic_count, layout, route):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    obstacles = P.generate_obstacles_grid(static_grid_div, P.OBSTACLE_REGION_MIN, P.OBSTACLE_REGION_MAX,
                                          P.MIN_RADIUS, P.MAX_RADIUS)
    if route == "corridor":
        start = np.array([0.0, -12.0])
        goal_xy = np.array([0.0, 12.0])
    else:
        start = P.sample_free_point(obstacles)
        goal_xy = P.sample_free_point(obstacles)
        while np.linalg.norm(goal_xy - start) < 12.0:
            goal_xy = P.sample_free_point(obstacles)
    pos = np.array([start[0], start[1], 0.0])
    goal = np.array([goal_xy[0], goal_xy[1], 0.0])
    vel = np.zeros(3)
    target_dir = goal - pos
    dyn = P.make_dynamic_obstacles(seed, dynamic_count, pos, goal, layout)
    status, frame_count = "timeout", frames
    near = stall = low_speed = run = max_run = 0
    for frame in range(frames):
        distance = np.linalg.norm(goal - pos)
        if distance <= 1.0:
            status, frame_count = "reached", frame
            break
        if P.min_static_clearance(pos, obstacles) <= P.ROBOT_RADIUS:
            status, frame_count = "static_collision", frame
            break
        if P.min_dynamic_clearance(pos, dyn) <= P.ROBOT_RADIUS:
            status, frame_count = "dynamic_collision", frame
            break
        action, _ = P.get_action(policy, pos, vel, goal, target_dir, obstacles, dyn, device)
        if 1.0 < distance <= 3.0:
            norm = np.linalg.norm(action)
            if norm > 0:
                action = action / norm
        speed = float(np.linalg.norm(action[:2]))
        is_near = centre_distance(pos, dyn) < STOP_DISTANCE
        if speed < STOP_SPEED:
            low_speed += 1
        if is_near:
            near += 1
        if is_near and speed < STOP_SPEED:
            stall += 1
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
        pos = pos + action * P.DT
        vel = action.copy()
        P.update_dynamic_obstacles(dyn)
    return {"status": status, "steps": frame_count, "final_dist": float(np.linalg.norm(goal - pos)),
            "near_frames": near, "stall_frames": stall, "max_stall_run": max_run,
            "low_speed_frames": low_speed}


def evaluate(task):
    entry, scene, seed_start, seeds, frames = task
    torch.set_num_threads(1)
    device = torch.device("cpu")
    label, checkpoint = entry.split("=", 1)
    policy = P.init_policy(device, checkpoint)
    static, dynamic, layout, route = SCENES[scene]
    return [{"policy": label, "scene": scene, "seed": s,
             **episode(policy, device, s, frames, static, dynamic, layout, route)}
            for s in range(seed_start, seed_start + seeds)]


def summarize(rows):
    out = []
    keys = list(dict.fromkeys((r["policy"], r["scene"]) for r in rows))
    for policy, scene in keys:
        g = [r for r in rows if r["policy"] == policy and r["scene"] == scene]
        n = len(g)
        item = {"policy": policy, "scene": scene, "episodes": n}
        for s in ("reached", "static_collision", "dynamic_collision", "timeout"):
            item[s] = sum(r["status"] == s for r in g)
        item["near_frames_mean"] = round(sum(r["near_frames"] for r in g) / n, 2)
        item["stall_frames_mean"] = round(sum(r["stall_frames"] for r in g) / n, 2)
        item["episodes_with_stall_ge10"] = sum(r["max_stall_run"] >= 10 for r in g)
        item["max_stall_run_max"] = max(r["max_stall_run"] for r in g)
        item["low_speed_frames_mean"] = round(sum(r["low_speed_frames"] for r in g) / n, 2)
        fails = [r for r in g if r["status"] != "reached"]
        item["failed_with_stall_ge10"] = sum(r["max_stall_run"] >= 10 for r in fails)
        out.append(item)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--seed-start", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--scenes", default=",".join(SCENES))
    args = ap.parse_args()
    dest = Path(args.output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    scenes = args.scenes.split(",")
    tasks = [(e, sc, args.seed_start, args.seeds, args.frames) for e in args.policy for sc in scenes]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for part in pool.map(evaluate, tasks):
            rows.extend(part)
            print(part[0]["policy"], part[0]["scene"], "done", flush=True)
    for name, data in (("episodes.csv", rows), ("summary.csv", summarize(rows))):
        with (dest / name).open("w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (dest / "protocol.json").write_text(json.dumps({
        "stop_distance_m": STOP_DISTANCE, "stop_speed_mps": STOP_SPEED, "frames": args.frames,
        "seed_start": args.seed_start, "seeds": args.seeds, "scenes": SCENES,
        "policies": args.policy, "note": "centre distance to nearest dynamic obstacle, same as reward"}, indent=2))
    print("STALL_DIAGNOSTIC_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
