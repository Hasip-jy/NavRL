#!/usr/bin/env python3
"""Record one reproducible successful NavRL episode in Isaac Sim."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from PIL import Image, ImageDraw, ImageFont


SCRIPT_DIR = Path(__file__).resolve().parent
CFG_DIR = SCRIPT_DIR.parent / "cfg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--obstacles", type=int, default=120)
    parser.add_argument("--max-steps", type=int, default=2200)
    parser.add_argument("--render-interval", type=int, default=2)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def boundary_side(position: np.ndarray) -> str:
    """Identify which ±24 m reset boundary contains a position."""
    x, y = float(position[0]), float(position[1])
    if math.isclose(abs(x), 24.0, abs_tol=1e-4):
        return "x+" if x > 0.0 else "x-"
    if math.isclose(abs(y), 24.0, abs_tol=1e-4):
        return "y+" if y > 0.0 else "y-"
    return "interior"


def is_opposite_side(first: str, second: str) -> bool:
    return (first, second) in {("x+", "x-"), ("x-", "x+"), ("y+", "y-"), ("y-", "y+")}


def load_font(size: int):
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def add_overlay(
    frame: np.ndarray,
    *,
    elapsed_seconds: float,
    distance_m: float,
    obstacles: int,
    status: str,
) -> np.ndarray:
    image = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    title_font = load_font(28)
    text_font = load_font(21)
    status_font = load_font(34)

    draw.rounded_rectangle((18, 18, 570, 164), radius=12, fill=(0, 0, 0, 165))
    draw.text((36, 29), "Isaac Sim | NavRL", font=title_font, fill=(255, 255, 255, 255))
    draw.text(
        (36, 72),
        f"Dynamic obstacles: {obstacles}   Time: {elapsed_seconds:05.1f} s",
        font=text_font,
        fill=(235, 235, 235, 255),
    )
    draw.text((36, 101), f"Distance to goal: {distance_m:05.2f} m", font=text_font, fill=(235, 235, 235, 255))
    draw.ellipse((37, 136, 53, 152), fill=(255, 205, 20, 255))
    draw.text((64, 130), "Yellow sphere: goal | isolated single environment", font=load_font(17), fill=(235, 235, 235, 255))

    if status:
        colour = (35, 185, 90, 225) if status == "SUCCESS" else (205, 55, 55, 225)
        box = (image.size[0] - 260, 24, image.size[0] - 24, 90)
        draw.rounded_rectangle(box, radius=12, fill=colour)
        bbox = draw.textbbox((0, 0), status, font=status_font)
        text_width = bbox[2] - bbox[0]
        draw.text(
            (box[0] + (box[2] - box[0] - text_width) / 2.0, box[1] + 11),
            status,
            font=status_font,
            fill=(255, 255, 255, 255),
        )

    return np.asarray(Image.alpha_composite(image, overlay).convert("RGB"))


def main() -> int:
    args = parse_args()
    if args.render_interval <= 0:
        raise ValueError("render interval must be positive")

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = output.with_suffix(".json")

    overrides = [
        "headless=True",
        f"device={args.device}",
        f"seed={args.seed}",
        "env.num_envs=1",
        "env.num_obstacles=350",
        f"env.max_episode_length={args.max_steps}",
        f"env_dyn.num_obstacles={args.obstacles}",
        "wandb.mode=disabled",
        f"viewer.resolution=[{args.width},{args.height}]",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(CFG_DIR)):
        cfg = compose(config_name="train_curriculum", overrides=overrides)

    from omni.isaac.kit import SimulationApp

    sim_app = SimulationApp(
        {
            "headless": True,
            "anti_aliasing": 2,
            "width": args.width,
            "height": args.height,
        }
    )
    transformed_env = None
    writer = None
    started = time.time()
    try:
        from omni.isaac.core.objects import VisualSphere
        from omni.isaac.core.utils.viewports import set_camera_view
        from omni_drones.controllers import LeePositionController
        from omni_drones.utils.torchrl.transforms import VelController
        from torchrl.envs.transforms import Compose, TransformedEnv
        from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp

        from env import NavigationEnv
        from ppo import PPO

        # These seeds are set before scene construction so dynamic obstacles are reproducible.
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        base_env = NavigationEnv(cfg)
        if base_env.num_envs != 1:
            raise RuntimeError(f"video recording requires exactly one environment, got {base_env.num_envs}")
        controller = LeePositionController(9.81, base_env.drone.params).to(cfg.device)
        transformed_env = TransformedEnv(
            base_env,
            Compose(VelController(controller, yaw_control=False)),
        )
        transformed_env.eval()
        transformed_env.set_seed(args.seed)

        policy = PPO(cfg.algo, transformed_env.observation_spec, transformed_env.action_spec, cfg.device)
        state = torch.load(str(checkpoint), map_location=cfg.device)
        if isinstance(state, dict) and "policy" in state:
            state = state["policy"]
        policy.load_state_dict(state, strict=True)

        base_env.enable_render(True)
        # Scene construction consumes random numbers. Re-seed immediately before
        # reset so start/goal sampling is identical during screening and recording.
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        tensordict = transformed_env.reset()
        fps = 1.0 / (float(cfg.sim.dt) * int(cfg.sim.substeps) * args.render_interval)
        writer = imageio.get_writer(
            str(output),
            fps=fps,
            codec="libx264",
            quality=6,
            macro_block_size=None,
            ffmpeg_log_level="warning",
            output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )

        target_index = 0
        target_pos = base_env.target_pos[target_index, 0].detach().cpu().numpy()
        start_pos = base_env.root_state[target_index, 0, :3].detach().cpu().numpy()
        initial_distance = float(np.linalg.norm(target_pos - start_pos))
        start_side = boundary_side(start_pos)
        goal_side = boundary_side(target_pos)
        route_midpoint = 0.5 * (start_pos + target_pos)
        route_midpoint_offset = float(max(abs(route_midpoint[0]), abs(route_midpoint[1])))
        if not is_opposite_side(start_side, goal_side):
            raise RuntimeError(f"degenerate scene rejected: start={start_side}, goal={goal_side}")
        if initial_distance < 40.0:
            raise RuntimeError(f"degenerate scene rejected: initial distance {initial_distance:.3f} m < 40 m")
        if route_midpoint_offset > 15.0:
            raise RuntimeError(
                f"degenerate scene rejected: route midpoint {route_midpoint.tolist()} misses the central obstacle field"
            )
        goal_marker = VisualSphere(
            prim_path="/World/NavRLVideoGoal",
            name="navrl_video_goal",
            position=target_pos,
            radius=0.65,
            color=np.array([1.0, 0.75, 0.0]),
        )
        sim_app.update()
        last_frame = None
        outcome = "INCOMPLETE"
        outcome_step = args.max_steps
        final_distance = float("nan")

        with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
            for step in range(args.max_steps):
                policy(tensordict)
                transition = transformed_env.step(tensordict)
                next_stats = transition.get(("next", "stats"))
                reached = bool(next_stats.get("reach_goal")[target_index].item())
                collided = bool(next_stats.get("collision")[target_index].item())
                truncated = bool(next_stats.get("truncated")[target_index].item())
                done = bool(transition.get(("next", "done"))[target_index].item())

                position = base_env.root_state[target_index, 0, :3].detach().cpu().numpy()
                direction = target_pos - position
                final_distance = float(np.linalg.norm(direction))

                if step % args.render_interval == 0 or reached or done:
                    horizontal = direction.copy()
                    horizontal[2] = 0.0
                    norm = float(np.linalg.norm(horizontal))
                    if norm < 1e-6:
                        horizontal = np.array([0.0, -1.0, 0.0], dtype=np.float32)
                    else:
                        horizontal /= norm
                    eye = position - 6.5 * horizontal + np.array([0.0, 0.0, 4.2])
                    look_at = position + 4.0 * horizontal + np.array([0.0, 0.0, 0.4])
                    set_camera_view(eye=eye.tolist(), target=look_at.tolist())
                    frame = transformed_env.render(mode="rgb_array")
                    status = "SUCCESS" if reached and not collided else ""
                    last_frame = add_overlay(
                        frame,
                        elapsed_seconds=(step + 1) * float(cfg.sim.dt) * int(cfg.sim.substeps),
                        distance_m=final_distance,
                        obstacles=args.obstacles,
                        status=status,
                    )
                    if step == 0:
                        for _ in range(max(1, int(round(fps)))):
                            writer.append_data(last_frame)
                    writer.append_data(last_frame)

                if reached and not collided:
                    outcome = "SUCCESS"
                    outcome_step = step + 1
                    for _ in range(max(1, int(round(1.5 * fps)))):
                        writer.append_data(last_frame)
                    break
                if collided:
                    outcome = "COLLISION"
                    outcome_step = step + 1
                    break
                if truncated or done:
                    outcome = "TIMEOUT" if truncated else "TERMINATED"
                    outcome_step = step + 1
                    break
                tensordict = step_mdp(transition)

        writer.close()
        writer = None
        metadata = {
            "platform": "Isaac Sim 2023.1.0-hotfix.1",
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "seed": args.seed,
            "numpy_seed_fixed_before_scene_construction": True,
            "num_envs": 1,
            "target_env_index": target_index,
            "recording_mode": "isolated_single_environment",
            "goal_marker": "yellow sphere, radius 0.65 m (visual only)",
            "start_position_m": start_pos.tolist(),
            "goal_position_m": target_pos.tolist(),
            "initial_goal_distance_m": initial_distance,
            "start_boundary": start_side,
            "goal_boundary": goal_side,
            "route_midpoint_m": route_midpoint.tolist(),
            "route_midpoint_max_xy_offset_m": route_midpoint_offset,
            "scene_geometry_constraints": {
                "opposite_boundaries": True,
                "minimum_initial_distance_m": 40.0,
                "maximum_route_midpoint_xy_offset_m": 15.0,
            },
            "static_obstacles": 350,
            "dynamic_obstacles": args.obstacles,
            "deterministic_mean_policy": True,
            "outcome": outcome,
            "steps_to_outcome": outcome_step,
            "simulation_seconds_to_outcome": outcome_step * float(cfg.sim.dt) * int(cfg.sim.substeps),
            "final_distance_m": final_distance,
            "video_fps": fps,
            "video_width": args.width,
            "video_height": args.height,
            "video_file": str(output),
            "video_bytes": output.stat().st_size,
            "video_sha256": sha256_file(output),
            "wall_time_seconds": time.time() - started,
        }
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("VIDEO_RESULT=" + json.dumps(metadata, ensure_ascii=False, sort_keys=True), flush=True)
        return 0 if outcome == "SUCCESS" else 2
    except BaseException:
        print("[record] unhandled recording error:", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise
    finally:
        if writer is not None:
            writer.close()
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
