#!/usr/bin/env python3
"""Evaluate a NavRL checkpoint in unseen corridor or staggered-wall scenes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir


SCRIPT_DIR = Path(__file__).resolve().parent
CFG_DIR = SCRIPT_DIR.parent / "cfg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scene", choices=("corridor", "wall"), required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--parallel-envs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output-dir", required=True)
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
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def first_true(mask: torch.Tensor) -> torch.Tensor:
    steps = mask.shape[1]
    indices = torch.arange(steps, device=mask.device).expand_as(mask)
    return torch.where(mask, indices, torch.full_like(indices, steps)).min(dim=1).values


def gather_at(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    values = tensor.squeeze(-1)
    safe_indices = indices.clamp(max=values.shape[1] - 1)
    return values.gather(1, safe_indices.unsqueeze(1)).squeeze(1)


def analyse_batch(trajectories, max_steps: int):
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
    return {
        "success": success,
        "collision_failure": collision_failure,
        "timeout_failure": timeout_failure,
        "other_termination": other_termination,
        "incomplete": incomplete,
        "outcome_step": outcome_step,
        "terminal_episode_len": gather_at(stats.get("episode_len"), first_done),
        "terminal_return": gather_at(stats.get("return"), first_done),
    }


def main() -> int:
    args = parse_args()
    if args.episodes <= 0 or args.parallel_envs <= 0:
        raise ValueError("episode counts must be positive")
    if args.episodes % args.parallel_envs != 0:
        raise ValueError("--episodes must be divisible by --parallel-envs")

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    overrides = [
        "headless=True",
        f"device={args.device}",
        f"seed={args.seed}",
        f"env.num_envs={args.parallel_envs}",
        "env.num_obstacles=0",
        f"env.max_episode_length={args.max_steps}",
        "env_dyn.num_obstacles=0",
        "wandb.mode=disabled",
        f"+generalization.scene_type={args.scene}",
        f"+generalization.lane_count={args.parallel_envs}",
        "+generalization.lane_width=6.5",
        "+generalization.wall_length=38.0",
        "+generalization.wall_height=4.0",
        "+generalization.wall_thickness=0.4",
        "+generalization.gate_width=2.2",
        "+generalization.gate_offset=1.45",
        "viewer.resolution=[1024,1024]",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(CFG_DIR)):
        cfg = compose(config_name="train_curriculum", overrides=overrides)

    from omni.isaac.kit import SimulationApp

    sim_app = SimulationApp({"headless": True, "anti_aliasing": 1, "width": 1024, "height": 1024})
    transformed_env = None
    started = time.time()
    try:
        from omni.isaac.core.utils.viewports import set_camera_view
        from omni_drones.controllers import LeePositionController
        from omni_drones.utils.torchrl import RenderCallback
        from omni_drones.utils.torchrl.transforms import VelController
        from PIL import Image
        from torchrl.envs.transforms import Compose, TransformedEnv
        from torchrl.envs.utils import ExplorationType, set_exploration_type

        from env_generalization import GeneralizationNavigationEnv
        from ppo import PPO

        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        base_env = GeneralizationNavigationEnv(cfg)
        controller = LeePositionController(9.81, base_env.drone.params).to(cfg.device)
        transformed_env = TransformedEnv(
            base_env,
            Compose(VelController(controller, yaw_control=False)),
        )
        transformed_env.eval()

        policy = PPO(cfg.algo, transformed_env.observation_spec, transformed_env.action_spec, cfg.device)
        state = torch.load(str(checkpoint), map_location=cfg.device)
        if isinstance(state, dict) and "policy" in state:
            state = state["policy"]
        policy.load_state_dict(state, strict=True)
        print(f"[generalization] scene={args.scene} environment and checkpoint ready", flush=True)

        # Capture one actual Isaac Sim top-down frame for the presentation.
        torch.manual_seed(args.seed)
        transformed_env.set_seed(args.seed)
        transformed_env.reset()
        base_env.enable_render(True)
        set_camera_view(eye=(0.0, 0.0, 55.0), target=(0.0, 0.0, 0.0))
        render_callback = RenderCallback(interval=1)
        with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
            transformed_env.rollout(
                max_steps=2,
                policy=policy,
                callback=render_callback,
                auto_reset=True,
                break_when_any_done=False,
                return_contiguous=False,
            )
        frames = render_callback.get_video_array(axes="t h w c")
        screenshot_path = output_dir / f"{args.scene}_scene_topdown.png"
        Image.fromarray(frames[-1]).save(screenshot_path)
        base_env.enable_render(False)
        print(f"[generalization] screenshot={screenshot_path}", flush=True)

        rows = []
        batches = args.episodes // args.parallel_envs
        dt = float(cfg.sim.dt) * int(cfg.sim.substeps)
        for batch_index in range(batches):
            batch_seed = args.seed + batch_index
            torch.manual_seed(batch_seed)
            torch.cuda.manual_seed_all(batch_seed)
            transformed_env.set_seed(batch_seed)
            transformed_env.reset()
            with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
                trajectories = transformed_env.rollout(
                    max_steps=args.max_steps + 1,
                    policy=policy,
                    auto_reset=True,
                    break_when_any_done=False,
                    return_contiguous=False,
                )
            result = analyse_batch(trajectories, args.max_steps)
            for lane_index in range(args.parallel_envs):
                episode_id = batch_index * args.parallel_envs + lane_index
                rows.append(
                    {
                        "episode_id": episode_id,
                        "scenario_id": f"{args.scene}:{batch_seed}:{lane_index}",
                        "scene": args.scene,
                        "batch_seed": batch_seed,
                        "lane_index": lane_index,
                        "success": int(result["success"][lane_index].item()),
                        "collision_failure": int(result["collision_failure"][lane_index].item()),
                        "timeout_failure": int(result["timeout_failure"][lane_index].item()),
                        "other_termination": int(result["other_termination"][lane_index].item()),
                        "incomplete": int(result["incomplete"][lane_index].item()),
                        "steps_to_outcome": int(result["outcome_step"][lane_index].item()) + 1,
                        "seconds_to_outcome": (int(result["outcome_step"][lane_index].item()) + 1) * dt,
                        "terminal_episode_len": float(result["terminal_episode_len"][lane_index].item()),
                        "terminal_return": float(result["terminal_return"][lane_index].item()),
                    }
                )
            print(f"[generalization] scene={args.scene} batch={batch_index + 1}/{batches} complete", flush=True)

        csv_path = output_dir / f"{args.scene}_n{args.episodes}_seed{args.seed}_episodes.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        successes = sum(row["success"] for row in rows)
        collisions = sum(row["collision_failure"] for row in rows)
        timeouts = sum(row["timeout_failure"] for row in rows)
        others = sum(row["other_termination"] for row in rows)
        incompletes = sum(row["incomplete"] for row in rows)
        ci_low, ci_high = wilson_interval(successes, args.episodes)
        summary = {
            "scene": args.scene,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "episodes": args.episodes,
            "parallel_envs": args.parallel_envs,
            "seed_base": args.seed,
            "dynamic_obstacles": 0,
            "successes": successes,
            "success_rate": successes / args.episodes,
            "success_rate_percent": 100.0 * successes / args.episodes,
            "wilson_95_low": ci_low,
            "wilson_95_high": ci_high,
            "collision_failures": collisions,
            "timeout_failures": timeouts,
            "other_terminations": others,
            "incomplete": incompletes,
            "goal_radius_m": 0.5,
            "deterministic_policy": True,
            "video_recording": False,
            "screenshot": str(screenshot_path),
            "episode_csv": str(csv_path),
            "wall_time_seconds": time.time() - started,
        }
        summary_path = output_dir / f"{args.scene}_n{args.episodes}_seed{args.seed}_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("RESULT_JSON=" + json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
        return 0 if incompletes == 0 else 2
    except BaseException:
        print("[generalization] unhandled evaluation error:", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise
    finally:
        if transformed_env is not None:
            try:
                transformed_env.close()
            except BaseException as exc:
                print(f"Warning: environment close failed: {exc}", file=sys.stderr)
        try:
            sim_app.close()
        except SystemExit:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
