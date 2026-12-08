"""Check reward deltas with synthetic states, without starting Isaac Sim."""
import sys
import types
from types import SimpleNamespace

import torch


class Base:
    def _compute_state_and_obs(self):
        self.reward = torch.ones(4, 1)
        self.stats = {"return": torch.full((4, 1), 5.0)}
        return {("stats", "return"): self.stats["return"].clone()}


stub = types.ModuleType("env")
stub.NavigationEnv = Base
sys.modules["env"] = stub
from env_reward_ablation import NavigationEnv


def run(coefficient, count):
    env = NavigationEnv.__new__(NavigationEnv)
    env.stop_coefficient, env.stop_distance, env.stop_speed = coefficient, 1.2, 0.2
    env.cfg = SimpleNamespace(env_dyn=SimpleNamespace(num_obstacles=count))
    env.dyn_obs_state = torch.zeros(1, 13)
    env.root_state = torch.zeros(4, 1, 13)
    env.root_state[:, 0, 0] = torch.tensor([0.5, 0.5, 2.0, 2.0])
    env.drone = SimpleNamespace(vel_w=torch.zeros(4, 1, 6))
    env.drone.vel_w[:, 0, 0] = torch.tensor([0.1, 0.3, 0.1, 0.3])
    obs = env._compute_state_and_obs()
    expected = torch.tensor([[1.0-coefficient], [1.0], [1.0], [1.0]]) if count else torch.ones(4, 1)
    torch.testing.assert_close(env.reward, expected)
    torch.testing.assert_close(env.stats["return"], expected + 4)
    torch.testing.assert_close(obs["stats", "return"], expected + 4)


run(0.0, 1)
run(1.0, 1)
run(1.0, 0)
print("REWARD_DELTA_TESTS_PASSED: near/slow only; zero coefficient; no dynamic obstacles; stats consistent")
