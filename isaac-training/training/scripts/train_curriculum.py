import datetime
import json
import os
import random

import hydra
import numpy as np
import torch
import wandb
from omegaconf import OmegaConf
from omni.isaac.kit import SimulationApp
from omni_drones.controllers import LeePositionController
from omni_drones.utils.torchrl import EpisodeStats, SyncDataCollector
from omni_drones.utils.torchrl.transforms import VelController
from torchrl.envs.transforms import Compose, TransformedEnv
from torchrl.envs.utils import ExplorationType

from ppo import PPO
from utils import evaluate


FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cfg")


def _atomic_torch_save(payload, path):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _trainer_state(policy, global_step, global_frames, stage_index,
                   stage_start_frames, curriculum_levels, max_stage_frames,
                   best_train_success_by_level, best_eval_success_by_level):
    state = {
        "format_version": 2,
        "policy": policy.state_dict(),
        "feature_extractor_optimizer": policy.feature_extractor_optim.state_dict(),
        "actor_optimizer": policy.actor_optim.state_dict(),
        "critic_optimizer": policy.critic_optim.state_dict(),
        "global_step": int(global_step),
        "global_frames": int(global_frames),
        "curriculum_stage": int(stage_index),
        "stage_start_frames": int(stage_start_frames),
        "curriculum_levels": [int(level) for level in curriculum_levels],
        "max_stage_frames": [int(frames) for frames in max_stage_frames],
        "best_train_success_by_level": dict(best_train_success_by_level),
        "best_eval_success_by_level": dict(best_eval_success_by_level),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    if "torch_rng_state" in state:
        torch.set_rng_state(state["torch_rng_state"].cpu())
    if "cuda_rng_state_all" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [rng_state.cpu() for rng_state in state["cuda_rng_state_all"]]
        )
    if "numpy_rng_state" in state:
        np.random.set_state(state["numpy_rng_state"])
    if "python_rng_state" in state:
        random.setstate(state["python_rng_state"])


@hydra.main(config_path=FILE_PATH, config_name="train_curriculum", version_base=None)
def main(cfg):
    sim_app = SimulationApp({"headless": cfg.headless, "anti_aliasing": 1})

    ckpt_dir = os.path.abspath(os.path.expanduser(str(cfg.ckpt_dir)))
    os.makedirs(ckpt_dir, exist_ok=True)
    metrics_log_path = os.path.abspath(os.path.expanduser(str(cfg.metrics_log)))
    os.makedirs(os.path.dirname(metrics_log_path), exist_ok=True)
    OmegaConf.save(cfg, os.path.join(ckpt_dir, "resolved_config.yaml"))

    levels = [int(x) for x in cfg.curriculum.levels]
    max_stage_frames = [int(x) for x in cfg.curriculum.max_stage_frames]
    if not levels:
        raise ValueError("curriculum.levels must not be empty")
    if levels != sorted(set(levels)):
        raise ValueError("curriculum.levels must be strictly increasing")
    if not 0.0 <= float(cfg.curriculum.success_threshold) <= 1.0:
        raise ValueError("curriculum.success_threshold must be between 0 and 1")
    if int(cfg.curriculum.min_stage_frames) < 0:
        raise ValueError("curriculum.min_stage_frames must be non-negative")
    if len(max_stage_frames) != len(levels) - 1:
        raise ValueError(
            "curriculum.max_stage_frames must contain one cap for every non-final stage"
        )
    if any(frames < int(cfg.curriculum.min_stage_frames) for frames in max_stage_frames):
        raise ValueError("every max_stage_frames entry must be >= min_stage_frames")
    if bool(cfg.curriculum.force_transition):
        print("[Curriculum] TEST MODE: forced transitions are enabled", flush=True)

    print(f"[CKPT] saving policy checkpoints to {ckpt_dir}", flush=True)
    print(f"[METRICS] writing JSONL metrics to {metrics_log_path}", flush=True)
    print(
        f"[Curriculum] levels={levels} threshold={float(cfg.curriculum.success_threshold):.3f} "
        f"min_stage_frames={int(cfg.curriculum.min_stage_frames)} "
        f"max_stage_frames={max_stage_frames}",
        flush=True,
    )
    timeout_budget = sum(max_stage_frames)
    if timeout_budget > int(cfg.max_frame_num):
        print(
            f"[Curriculum] WARNING: timeout-only progression needs {timeout_budget} frames "
            f"to enter the final stage, but max_frame_num={int(cfg.max_frame_num)}. "
            "The final stage is not guaranteed unless earlier stages pass the success threshold.",
            flush=True,
        )

    run = wandb.init(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}/{datetime.datetime.now().strftime('%m-%d_%H-%M')}",
        entity=cfg.wandb.entity,
        config=OmegaConf.to_container(cfg, resolve=True),
        mode=cfg.wandb.mode,
        id=cfg.wandb.run_id or wandb.util.generate_id(),
        resume="must" if cfg.wandb.run_id else None,
    )

    from env_curriculum import NavigationEnv

    env = NavigationEnv(cfg)
    controller = LeePositionController(9.81, env.drone.params).to(cfg.device)
    transformed_env = TransformedEnv(
        env, Compose(VelController(controller, yaw_control=False))
    ).train()
    transformed_env.set_seed(cfg.seed)
    policy = PPO(
        cfg.algo,
        transformed_env.observation_spec,
        transformed_env.action_spec,
        cfg.device,
    )

    global_step_offset = 0
    global_frame_offset = 0
    stage_index = 0
    stage_start_frames = 0
    best_train_success_by_level = {str(level): -1.0 for level in levels}
    best_eval_success_by_level = {str(level): -1.0 for level in levels}

    if cfg.resume_state:
        resume_path = os.path.abspath(os.path.expanduser(str(cfg.resume_state)))
        state = torch.load(resume_path, map_location=cfg.device)
        saved_levels = state.get("curriculum_levels")
        if saved_levels is not None and [int(x) for x in saved_levels] != levels:
            raise ValueError(
                f"resume curriculum levels {saved_levels} do not match configured levels {levels}"
            )
        saved_caps = state.get("max_stage_frames")
        if saved_caps is not None and [int(x) for x in saved_caps] != max_stage_frames:
            raise ValueError(
                f"resume stage caps {saved_caps} do not match configured caps {max_stage_frames}"
            )
        policy.load_state_dict(state["policy"])
        policy.feature_extractor_optim.load_state_dict(state["feature_extractor_optimizer"])
        policy.actor_optim.load_state_dict(state["actor_optimizer"])
        policy.critic_optim.load_state_dict(state["critic_optimizer"])
        global_step_offset = int(state["global_step"]) + 1
        global_frame_offset = int(state["global_frames"])
        stage_index = int(state["curriculum_stage"])
        stage_start_frames = int(state["stage_start_frames"])
        if "best_train_success_by_level" in state:
            best_train_success_by_level.update(
                {str(k): float(v) for k, v in state["best_train_success_by_level"].items()}
            )
        if "best_eval_success_by_level" in state:
            best_eval_success_by_level.update(
                {str(k): float(v) for k, v in state["best_eval_success_by_level"].items()}
            )
        elif "best_eval_success" in state:
            # Backward compatibility for format_version=1 checkpoints.
            best_eval_success_by_level[str(levels[stage_index])] = float(
                state["best_eval_success"]
            )
        env.set_curriculum_level(levels[stage_index])
        _restore_rng_state(state)
        print(
            f"[RESUME] loaded {resume_path} step={global_step_offset} "
            f"frames={global_frame_offset} stage={stage_index} active={levels[stage_index]}",
            flush=True,
        )

    episode_stats_keys = [
        k for k in transformed_env.observation_spec.keys(True, True)
        if isinstance(k, tuple) and k[0] == "stats"
    ]
    episode_stats = EpisodeStats(episode_stats_keys)

    remaining_frames = int(cfg.max_frame_num) - global_frame_offset
    if remaining_frames <= 0:
        raise ValueError("resume state already reached max_frame_num")
    collector = SyncDataCollector(
        transformed_env,
        policy=policy,
        frames_per_batch=cfg.env.num_envs * cfg.algo.training_frame_num,
        total_frames=remaining_frames,
        device=cfg.device,
        return_same_td=True,
        exploration_type=ExplorationType.RANDOM,
    )

    last_success_raw = float("nan")

    def save_training_state(path, step, frames):
        payload = _trainer_state(
            policy, step, frames, stage_index, stage_start_frames,
            levels, max_stage_frames,
            best_train_success_by_level, best_eval_success_by_level,
        )
        _atomic_torch_save(payload, path)

    try:
        for local_step, data in enumerate(collector):
            global_step = global_step_offset + local_step
            global_frames = global_frame_offset + int(collector._frames)
            info = {
                "env_frames": global_frames,
                "rollout_fps": float(collector._fps),
            }

            train_loss_stats = policy.train(data)
            info.update(train_loss_stats)

            stats = None
            eval_info = None
            episode_stats.add(data)
            if len(episode_stats) >= transformed_env.num_envs:
                stats = {
                    "train/" + (".".join(k) if isinstance(k, tuple) else k): torch.mean(v.float()).item()
                    for k, v in episode_stats.pop().items(True, True)
                }
                info.update(stats)
                success_key = "train/stats.reach_goal"
                if success_key in stats:
                    last_success_raw = float(stats[success_key])
                    level_key = str(levels[stage_index])
                    if last_success_raw > best_train_success_by_level[level_key]:
                        best_train_success_by_level[level_key] = last_success_raw
                        torch.save(
                            policy.state_dict(),
                            os.path.join(ckpt_dir, f"checkpoint_best_train_stage{levels[stage_index]}.pt"),
                        )

            stage_frames = global_frames - stage_start_frames
            transition_reason = None
            if stage_index < len(levels) - 1:
                if bool(cfg.curriculum.force_transition):
                    if stage_frames >= int(cfg.curriculum.force_transition_interval_frames):
                        transition_reason = "forced-test"
                elif stage_frames >= int(cfg.curriculum.min_stage_frames) and (
                    last_success_raw >= float(cfg.curriculum.success_threshold)
                ):
                    transition_reason = "success-threshold"
                elif stage_frames >= max_stage_frames[stage_index]:
                    transition_reason = "max-stage-frames"

            if transition_reason:
                old_level = levels[stage_index]
                new_level = levels[stage_index + 1]
                torch.save(
                    policy.state_dict(),
                    os.path.join(ckpt_dir, f"checkpoint_before_{old_level}_to_{new_level}.pt"),
                )
                save_training_state(
                    os.path.join(ckpt_dir, f"trainer_state_stage{old_level}.pt"),
                    global_step, global_frames,
                )
                stage_index += 1
                env.set_curriculum_level(new_level)
                stage_start_frames = global_frames
                last_success_raw = float("nan")
                # Persist the post-transition state immediately. Without this,
                # a crash before the next periodic save could resume the old stage.
                save_training_state(
                    os.path.join(ckpt_dir, f"trainer_state_stage{new_level}_start.pt"),
                    global_step, global_frames,
                )
                save_training_state(
                    os.path.join(ckpt_dir, "trainer_state_latest.pt"),
                    global_step, global_frames,
                )
                print(
                    f"[Curriculum] transition {old_level} -> {new_level} reason={transition_reason} "
                    f"step={global_step} frames={global_frames}",
                    flush=True,
                )

            info.update({
                "curriculum/stage": stage_index,
                "curriculum/active_dynamic_obstacles": levels[stage_index],
                "curriculum/stage_frames": global_frames - stage_start_frames,
                "curriculum/stage_max_frames": (
                    max_stage_frames[stage_index]
                    if stage_index < len(max_stage_frames) else -1
                ),
                "curriculum/success_raw": last_success_raw,
                "curriculum/best_train_success": best_train_success_by_level[str(levels[stage_index])],
                "curriculum/transition_reason": transition_reason or "",
            })

            if global_step > 0 and global_step % int(cfg.eval_interval) == 0:
                print(f"[NavRL]: start evaluating policy at training step: {global_step}", flush=True)
                env.enable_render(True)
                env.eval()
                eval_info = evaluate(
                    env=transformed_env,
                    policy=policy,
                    seed=cfg.seed,
                    cfg=cfg,
                    exploration_type=ExplorationType.MEAN,
                )
                env.enable_render(not cfg.headless)
                env.train()
                env.reset()
                info.update(eval_info)
                eval_success = float(eval_info.get("eval/stats.reach_goal", -1.0))
                level_key = str(levels[stage_index])
                if eval_success > best_eval_success_by_level[level_key]:
                    best_eval_success_by_level[level_key] = eval_success
                    torch.save(
                        policy.state_dict(),
                        os.path.join(ckpt_dir, f"checkpoint_best_eval_stage{levels[stage_index]}.pt"),
                    )
                    print(
                        f"[BEST] stage={levels[stage_index]} eval success improved to "
                        f"{eval_success:.6f} at step={global_step}",
                        flush=True,
                    )
                print("[NavRL]: evaluation done.", flush=True)

            run.log(info, step=global_step)

            metrics = {
                "step": global_step,
                "env_frames": global_frames,
                "rollout_fps": float(collector._fps),
                "curriculum_stage": stage_index,
                "active_dynamic_obstacles": levels[stage_index],
                "stage_frames": global_frames - stage_start_frames,
                "stage_max_frames": (
                    max_stage_frames[stage_index]
                    if stage_index < len(max_stage_frames) else -1
                ),
                "success_raw": last_success_raw,
                "best_train_success": best_train_success_by_level[str(levels[stage_index])],
                "best_eval_success": best_eval_success_by_level[str(levels[stage_index])],
                "transition_reason": transition_reason,
            }
            metrics.update({f"loss/{k}": float(v) for k, v in train_loss_stats.items()})
            if stats:
                metrics.update({k: float(v) for k, v in stats.items()})
            if eval_info:
                metrics.update({
                    k: float(v) for k, v in eval_info.items()
                    if k != "recording"
                })
            with open(metrics_log_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(metrics, sort_keys=True, allow_nan=True) + "\n")

            if global_step % int(cfg.save_interval) == 0:
                torch.save(policy.state_dict(), os.path.join(ckpt_dir, f"checkpoint_{global_step}.pt"))
                print(f"[NavRL]: model saved at training step: {global_step}", flush=True)

            if global_step % int(cfg.trainer_state_interval) == 0:
                save_training_state(
                    os.path.join(ckpt_dir, "trainer_state_latest.pt"),
                    global_step, global_frames,
                )

        final_step = global_step_offset + local_step
        final_frames = global_frame_offset + int(collector._frames)
        torch.save(policy.state_dict(), os.path.join(ckpt_dir, "checkpoint_final.pt"))
        save_training_state(
            os.path.join(ckpt_dir, "trainer_state_final.pt"),
            final_step, final_frames,
        )
        wandb.finish()
        print(
            f"CURRICULUM_TRAINING_COMPLETED step={final_step} frames={final_frames} "
            f"stage={stage_index} active={levels[stage_index]}",
            flush=True,
        )
        print("NO_CLOSE_EXIT", flush=True)
    except KeyboardInterrupt:
        step = locals().get("global_step", global_step_offset)
        frames = locals().get("global_frames", global_frame_offset)
        torch.save(policy.state_dict(), os.path.join(ckpt_dir, "checkpoint_interrupted.pt"))
        save_training_state(os.path.join(ckpt_dir, "trainer_state_interrupted.pt"), step, frames)
        wandb.finish(exit_code=130)
        print(f"CURRICULUM_TRAINING_INTERRUPTED step={step} frames={frames}", flush=True)
        raise
    except Exception:
        step = locals().get("global_step", global_step_offset)
        frames = locals().get("global_frames", global_frame_offset)
        save_training_state(os.path.join(ckpt_dir, "trainer_state_crash.pt"), step, frames)
        wandb.finish(exit_code=1)
        print(f"CURRICULUM_TRAINING_FAILED step={step} frames={frames}", flush=True)
        raise


if __name__ == "__main__":
    main()
