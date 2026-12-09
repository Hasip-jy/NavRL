"""Opt-in dynamic-stop penalty, preserving the official environment otherwise."""
import torch
from env import NavigationEnv as OfficialNavigationEnv


class RewardAblationEnv(OfficialNavigationEnv):
    def __init__(self, cfg):
        self.stop_coefficient = float(cfg.get("dynamic_stop_penalty", 0.0))
        self.stop_distance = float(cfg.get("dynamic_stop_distance", 1.2))
        self.stop_speed = float(cfg.get("dynamic_stop_speed", 0.2))
        super().__init__(cfg)

    def _compute_state_and_obs(self):
        observation = super()._compute_state_and_obs()
        mask = torch.zeros_like(self.reward, dtype=torch.bool)
        if self.cfg.env_dyn.num_obstacles:
            # Same horizontal centre-distance definition as the reference reward.
            relative = self.dyn_obs_state[None, :, :2] - self.root_state[:, :, :2]
            nearest = relative.norm(dim=-1).min(dim=1, keepdim=True).values
            speed = self.drone.vel_w[..., :2].norm(dim=-1)
            mask = (nearest < self.stop_distance) & (speed < self.stop_speed)
        penalty = mask.to(self.reward.dtype) * self.stop_coefficient
        self.reward.sub_(penalty)
        self.stats["return"].sub_(penalty)
        observation["stats", "return"] = self.stats["return"].clone()
        self.ablation_stop_fraction = mask.float().mean().detach()
        return observation


NavigationEnv = RewardAblationEnv
