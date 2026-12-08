"""Matched policy-only continuation; both arms reset all optimizers identically."""
import hashlib
import json
import os
import random
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from omni.isaac.kit import SimulationApp


CFG_DIR = str(Path(__file__).resolve().parent.parent / "cfg")


@hydra.main(config_path=CFG_DIR, config_name="train", version_base=None)
def main(cfg):
    destination = Path(str(cfg.output_dir)).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, destination / "resolved_config.yaml")
    app = SimulationApp({"headless": True, "anti_aliasing": 0})
    from env_reward_ablation import NavigationEnv
    from ppo import PPO
    from omni_drones.controllers import LeePositionController
    from omni_drones.utils.torchrl.transforms import VelController
    from omni_drones.utils.torchrl import SyncDataCollector, EpisodeStats
    from torchrl.envs.transforms import TransformedEnv, Compose
    from torchrl.envs.utils import ExplorationType

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    env = NavigationEnv(cfg)
    controller = LeePositionController(9.81, env.drone.params).to(cfg.device)
    transformed = TransformedEnv(env, Compose(VelController(controller, yaw_control=False))).train()
    transformed.set_seed(cfg.seed)
    policy = PPO(cfg.algo, transformed.observation_spec, transformed.action_spec, cfg.device)
    checkpoint = Path(str(cfg.checkpoint)).resolve()
    policy.load_state_dict(torch.load(checkpoint, map_location=cfg.device))
    identity = {"checkpoint": str(checkpoint), "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "optimizer_initialization": "fresh in both arms", "seed": int(cfg.seed),
                "dynamic_stop_penalty": float(cfg.dynamic_stop_penalty)}
    (destination / "initialization.json").write_text(json.dumps(identity, indent=2))
    print("ABLATION_INITIALIZED", json.dumps(identity), flush=True)
    keys = [k for k in transformed.observation_spec.keys(True, True)
            if isinstance(k, tuple) and k[0] == "stats"]
    episodes = EpisodeStats(keys)
    collector = SyncDataCollector(transformed, policy=policy,
        frames_per_batch=cfg.env.num_envs * cfg.algo.training_frame_num,
        total_frames=cfg.max_frame_num, device=cfg.device,
        return_same_td=True, exploration_type=ExplorationType.RANDOM)

    def save_state(name, step):
        state = {"policy": policy.state_dict(), "global_step": step,
                 "additional_frames": int(collector._frames),
                 "feature_extractor_optimizer": policy.feature_extractor_optim.state_dict(),
                 "actor_optimizer": policy.actor_optim.state_dict(),
                 "critic_optimizer": policy.critic_optim.state_dict(),
                 "torch_rng_state": torch.get_rng_state(),
                 "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
                 "numpy_rng_state": np.random.get_state(), "python_rng_state": random.getstate(),
                 "initialization": identity}
        temporary = destination / (name + ".tmp")
        torch.save(state, temporary)
        os.replace(temporary, destination / name)

    with (destination / "metrics.jsonl").open("w", buffering=1) as metrics:
        for step, data in enumerate(collector):
            loss = policy.train(data)
            row = {"step": step, "additional_frames": int(collector._frames),
                   "rollout_fps": float(collector._fps),
                   "dynamic_stop_fraction_last_step": float(env.ablation_stop_fraction)}
            row.update({str(k): float(v) for k, v in loss.items()})
            episodes.add(data)
            if len(episodes) >= transformed.num_envs:
                row.update({"train/" + ".".join(k): float(v.float().mean())
                            for k, v in episodes.pop().items(True, True)})
            metrics.write(json.dumps(row) + "\n")
            if step % 50 == 0:
                torch.save(policy.state_dict(), destination / f"checkpoint_{step}.pt")
                save_state("trainer_state_latest.pt", step)
                print("ABLATION_PROGRESS", json.dumps(row), flush=True)
    torch.save(policy.state_dict(), destination / "checkpoint_final.pt")
    save_state("trainer_state_final.pt", step)
    print(f"ABLATION_COMPLETED frames={collector._frames}", flush=True)
    print("NO_CLOSE_EXIT", flush=True)


if __name__ == "__main__":
    main()
