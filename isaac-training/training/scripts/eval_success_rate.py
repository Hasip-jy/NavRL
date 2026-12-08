#!/usr/bin/env python3
"""Deterministic, video-free NavRL evaluation for one obstacle density.

Runs exactly one first episode in each vector environment and writes both
per-episode CSV data and a machine-readable JSON summary.  Success means the
drone entered the environment's 0.5 m goal region before its first collision,
timeout, or other termination.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir


SCRIPT_DIR = Path(__file__).resolve().parent
CFG_DIR = SCRIPT_DIR.parent / "cfg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--obstacles", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--static-obstacles", type=int, default=350)
    parser.add_argument("--max-steps", type=int, default=2200)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def first_true(mask: torch.Tensor) -> torch.Tensor:
    """Return first true index per row, or T when no element is true."""
    steps = mask.shape[1]
    indices = torch.arange(steps, device=mask.device).expand_as(mask)
    sentinel = torch.full_like(indices, steps)
    return torch.where(mask, indices, sentinel).min(dim=1).values


def gather_at(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    values = tensor.squeeze(-1)
    safe_indices = indices.clamp(max=values.shape[1] - 1)
    return values.gather(1, safe_indices.unsqueeze(1)).squeeze(1)


def main() -> int:
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")
    if args.obstacles <= 0:
        raise ValueError("--obstacles must be positive")

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    overrides = [
        "headless=True",
        f"device={args.device}",
        f"seed={args.seed}",
        f"env.num_envs={args.episodes}",
        f"env.num_obstacles={args.static_obstacles}",
        f"env.max_episode_length={args.max_steps}",
        f"env_dyn.num_obstacles={args.obstacles}",
        "wandb.mode=disabled",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(CFG_DIR)):
        cfg = compose(config_name="train_curriculum", overrides=overrides)
    print(
        f"[eval] config ready: obstacles={args.obstacles} episodes={args.episodes} "
        f"seed={args.seed} max_steps={args.max_steps}",
        flush=True,
    )

    # Isaac Sim must be initialized before importing environment extensions.
    from omni.isaac.kit import SimulationApp

    sim_app = SimulationApp({"headless": True, "anti_aliasing": 0})
    print("[eval] SimulationApp ready", flush=True)
    transformed_env = None
    started = time.time()
    try:
        from omni_drones.controllers import LeePositionController
        from omni_drones.utils.torchrl.transforms import VelController
        from torchrl.envs.transforms import Compose, TransformedEnv
        from torchrl.envs.utils import ExplorationType, set_exploration_type

        from env import NavigationEnv
        from ppo import PPO

        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        base_env = NavigationEnv(cfg)
        controller = LeePositionController(9.81, base_env.drone.params).to(cfg.device)
        transformed_env = TransformedEnv(
            base_env,
            Compose(VelController(controller, yaw_control=False)),
        )
        transformed_env.eval()
        transformed_env.set_seed(args.seed)
        print("[eval] environment ready", flush=True)

        policy = PPO(
            cfg.algo,
            transformed_env.observation_spec,
            transformed_env.action_spec,
            cfg.device,
        )
        state = torch.load(str(checkpoint), map_location=cfg.device)
        if isinstance(state, dict) and "policy" in state:
            state = state["policy"]
        policy.load_state_dict(state, strict=True)
        print(f"[eval] checkpoint loaded: {checkpoint}", flush=True)

        transformed_env.reset()
        with torch.inference_mode(), set_exploration_type(ExplorationType.MEAN):
            trajectories = transformed_env.rollout(
                max_steps=args.max_steps + 1,
                policy=policy,
                auto_reset=True,
                break_when_any_done=False,
                return_contiguous=False,
            )
        print(f"[eval] rollout complete: batch_size={tuple(trajectories.batch_size)}", flush=True)

        done = trajectories.get(("next", "done")).squeeze(-1).bool()
        stats = trajectories.get(("next", "stats"))
        reached = stats.get("reach_goal").squeeze(-1).bool()
        collided = stats.get("collision").squeeze(-1).bool()
        truncated = stats.get("truncated").squeeze(-1).bool()

        first_done = first_true(done)
        first_reach = first_true(reached)
        first_collision = first_true(collided)
        first_timeout = first_true(truncated)
        rollout_steps = done.shape[1]

        completed = first_done < rollout_steps
        success = completed & (first_reach < first_collision) & (first_reach < first_timeout)
        collision_failure = completed & ~success & (first_collision <= first_timeout)
        timeout_failure = completed & ~success & ~collision_failure & (first_timeout < rollout_steps)
        other_termination = completed & ~success & ~collision_failure & ~timeout_failure
        incomplete = ~completed

        outcome_step = torch.where(success, first_reach, first_done)
        terminal_return = gather_at(stats.get("return"), first_done)
        terminal_episode_len = gather_at(stats.get("episode_len"), first_done)

        dt = float(cfg.sim.dt) * int(cfg.sim.substeps)
        rows = []
        for index in range(args.episodes):
            rows.append(
                {
                    "episode_id": index,
                    "scenario_id": f"{args.seed}:{index}",
                    "seed_base": args.seed,
                    "vector_env_index": index,
                    "dynamic_obstacles": args.obstacles,
                    "static_obstacles": args.static_obstacles,
                    "success": int(success[index].item()),
                    "collision_failure": int(collision_failure[index].item()),
                    "timeout_failure": int(timeout_failure[index].item()),
                    "other_termination": int(other_termination[index].item()),
                    "incomplete": int(incomplete[index].item()),
                    "steps_to_outcome": int(outcome_step[index].item()) + 1,
                    "seconds_to_outcome": (int(outcome_step[index].item()) + 1) * dt,
                    "terminal_episode_len": float(terminal_episode_len[index].item()),
                    "terminal_return": float(terminal_return[index].item()),
                }
            )

        successes = int(success.sum().item())
        collision_failures = int(collision_failure.sum().item())
        timeout_failures = int(timeout_failure.sum().item())
        other_terminations = int(other_termination.sum().item())
        incompletes = int(incomplete.sum().item())
        ci_low, ci_high = wilson_interval(successes, args.episodes)
        elapsed = time.time() - started

        stem = f"obstacles_{args.obstacles}_n{args.episodes}_seed{args.seed}"
        csv_path = output_dir / f"{stem}_episodes.csv"
        json_path = output_dir / f"{stem}_summary.json"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        summary = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "dynamic_obstacles": args.obstacles,
            "static_obstacles": args.static_obstacles,
            "episodes": args.episodes,
            "seed_base": args.seed,
            "deterministic_policy": True,
            "video_recording": False,
            "success_definition": "entered goal radius before first collision, timeout, or other termination",
            "goal_radius_m": 0.5,
            "successes": successes,
            "success_rate": successes / args.episodes,
            "success_rate_percent": 100.0 * successes / args.episodes,
            "wilson_95_low": ci_low,
            "wilson_95_high": ci_high,
            "collision_failures": collision_failures,
            "timeout_failures": timeout_failures,
            "other_terminations": other_terminations,
            "incomplete": incompletes,
            "max_steps": args.max_steps,
            "sim_dt": dt,
            "wall_time_seconds": elapsed,
            "episode_csv": str(csv_path),
        }
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")

        print("RESULT_JSON=" + json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
        if incompletes:
            print(f"ERROR: {incompletes} episodes did not terminate", file=sys.stderr, flush=True)
            return 2
        return 0
    except BaseException:
        print("[eval] unhandled evaluation error:", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise
    finally:
        if transformed_env is not None:
            try:
                transformed_env.close()
            except BaseException as exc:  # Isaac cleanup can raise SystemExit
                print(f"Warning: environment close failed: {exc}", file=sys.stderr)
        try:
            sim_app.close()
        except SystemExit:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
