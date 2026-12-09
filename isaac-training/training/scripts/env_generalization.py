"""Evaluation-only structured scenes for NavRL generalization tests."""

from __future__ import annotations

from dataclasses import MISSING

import numpy as np
import torch

import omni.isaac.orbit.sim as sim_utils
from omni.isaac.orbit.assets import AssetBaseCfg
from omni.isaac.orbit.terrains import TerrainGeneratorCfg, TerrainImporter, TerrainImporterCfg
from omni.isaac.orbit.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
from omni.isaac.orbit.terrains.height_field.utils import height_field_to_mesh
from omni.isaac.orbit.utils import configclass
from omni_drones.robots.drone import MultirotorBase
from omni_drones.utils.torch import euler_to_quaternion

from env import NavigationEnv


@height_field_to_mesh
def structured_scene_terrain(difficulty: float, cfg: "HfStructuredSceneTerrainCfg") -> np.ndarray:
    del difficulty
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    heights = np.zeros((width_pixels, length_pixels), dtype=np.int16)
    height_units = int(round(cfg.wall_height / cfg.vertical_scale))

    def x_index(x_m: float) -> int:
        return int(round((x_m + cfg.size[0] / 2.0) / cfg.horizontal_scale))

    def y_index(y_m: float) -> int:
        return int(round((y_m + cfg.size[1] / 2.0) / cfg.horizontal_scale))

    def fill_box(x_min: float, x_max: float, y_min: float, y_max: float) -> None:
        x0 = max(0, min(width_pixels, x_index(x_min)))
        x1 = max(0, min(width_pixels, x_index(x_max)))
        y0 = max(0, min(length_pixels, y_index(y_min)))
        y1 = max(0, min(length_pixels, y_index(y_max)))
        heights[min(x0, x1) : max(x0, x1), min(y0, y1) : max(y0, y1)] = height_units

    lane_width = cfg.lane_width
    scene_half_width = cfg.lane_count * lane_width / 2.0
    half_thickness = cfg.wall_thickness / 2.0

    # Continuous longitudinal walls form five independent evaluation lanes.
    for boundary_index in range(cfg.lane_count + 1):
        x = -scene_half_width + boundary_index * lane_width
        fill_box(x - half_thickness, x + half_thickness, -cfg.wall_length / 2.0, cfg.wall_length / 2.0)

    if cfg.scene_type == "wall":
        # Three staggered gates per lane force alternating lateral avoidance.
        gate_y_positions = (8.0, 0.0, -8.0)
        gate_width = cfg.gate_width
        lane_margin = 0.35
        for lane_index in range(cfg.lane_count):
            left = -scene_half_width + lane_index * lane_width + half_thickness + lane_margin
            right = left + lane_width - cfg.wall_thickness - 2.0 * lane_margin
            centre = (left + right) / 2.0
            pattern_sign = 1.0 if lane_index % 2 == 0 else -1.0
            for gate_index, y in enumerate(gate_y_positions):
                sign = pattern_sign if gate_index % 2 == 0 else -pattern_sign
                gate_centre = centre + sign * cfg.gate_offset
                gate_left = gate_centre - gate_width / 2.0
                gate_right = gate_centre + gate_width / 2.0
                fill_box(left, gate_left, y - half_thickness, y + half_thickness)
                fill_box(gate_right, right, y - half_thickness, y + half_thickness)
    elif cfg.scene_type != "corridor":
        raise ValueError(f"Unsupported structured scene: {cfg.scene_type}")

    return heights


@configclass
class HfStructuredSceneTerrainCfg(HfTerrainBaseCfg):
    function = structured_scene_terrain

    scene_type: str = MISSING
    lane_count: int = 5
    lane_width: float = 6.5
    wall_length: float = 38.0
    wall_height: float = 4.0
    wall_thickness: float = 0.4
    gate_width: float = 2.2
    gate_offset: float = 1.45


class GeneralizationNavigationEnv(NavigationEnv):
    """NavigationEnv with fixed unseen corridor or staggered-wall geometry."""

    def _design_scene(self):
        scene_cfg = self.cfg.generalization
        self.scene_type = str(scene_cfg.scene_type)
        self.lane_count = int(scene_cfg.lane_count)
        self.lane_width = float(scene_cfg.lane_width)
        scene_half_width = self.lane_count * self.lane_width / 2.0
        self.lane_centres = torch.linspace(
            -scene_half_width + self.lane_width / 2.0,
            scene_half_width - self.lane_width / 2.0,
            self.lane_count,
            device=self.cfg.device,
        )

        drone_model = MultirotorBase.REGISTRY[self.cfg.drone.model_name]
        drone_cfg = drone_model.cfg_cls(force_sensor=False)
        self.drone = drone_model(cfg=drone_cfg)
        self.drone.spawn(translations=[(0.0, 0.0, 2.0)])[0]

        light = AssetBaseCfg(
            prim_path="/World/light",
            spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
        )
        sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(color=(0.25, 0.25, 0.35), intensity=2200.0),
        )
        light.spawn.func(light.prim_path, light.spawn, light.init_state.pos)
        sky_light.spawn.func(sky_light.prim_path, sky_light.spawn)

        ground_cfg = sim_utils.GroundPlaneCfg(color=(0.08, 0.08, 0.08), size=(300.0, 300.0))
        ground_cfg.func("/World/defaultGroundPlane", ground_cfg, translation=(0.0, 0.0, 0.01))

        self.map_range = [20.0, 20.0, 4.5]
        terrain_cfg = TerrainImporterCfg(
            num_envs=self.num_envs,
            env_spacing=0.0,
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=TerrainGeneratorCfg(
                seed=0,
                size=(40.0, 40.0),
                border_width=5.0,
                num_rows=1,
                num_cols=1,
                horizontal_scale=0.1,
                vertical_scale=0.1,
                slope_threshold=0.75,
                use_cache=False,
                color_scheme="height",
                sub_terrains={
                    "structured_scene": HfStructuredSceneTerrainCfg(
                        scene_type=self.scene_type,
                        lane_count=self.lane_count,
                        lane_width=self.lane_width,
                        wall_length=float(scene_cfg.wall_length),
                        wall_height=float(scene_cfg.wall_height),
                        wall_thickness=float(scene_cfg.wall_thickness),
                        gate_width=float(scene_cfg.gate_width),
                        gate_offset=float(scene_cfg.gate_offset),
                        border_width=0.0,
                        horizontal_scale=0.1,
                        vertical_scale=0.1,
                        slope_threshold=0.75,
                    )
                },
            ),
            visual_material=None,
            max_init_terrain_level=None,
            collision_group=-1,
            debug_vis=True,
        )
        self.terrain_importer = TerrainImporter(terrain_cfg)

    def _reset_idx(self, env_ids: torch.Tensor):
        if self.training:
            return super()._reset_idx(env_ids)

        self.drone._reset_idx(env_ids, self.training)
        lane_ids = env_ids % self.lane_count
        centres = self.lane_centres[lane_ids]
        count = env_ids.numel()

        start_jitter = (torch.rand(count, device=self.device) - 0.5) * 1.6
        goal_jitter = (torch.rand(count, device=self.device) - 0.5) * 1.6
        start_height = 1.5 + torch.rand(count, device=self.device)
        goal_height = 1.5 + torch.rand(count, device=self.device)

        pos = torch.zeros(count, 1, 3, device=self.device)
        pos[:, 0, 0] = centres + start_jitter
        pos[:, 0, 1] = 17.0
        pos[:, 0, 2] = start_height

        target = torch.zeros(count, 1, 3, device=self.device)
        target[:, 0, 0] = centres + goal_jitter
        target[:, 0, 1] = -17.0
        target[:, 0, 2] = goal_height
        self.target_pos[env_ids] = target
        self.target_dir[env_ids] = target - pos

        rpy = torch.zeros(count, 1, 3, device=self.device)
        diff = target - pos
        rpy[..., 2] = torch.atan2(diff[..., 1], diff[..., 0])
        rot = euler_to_quaternion(rpy)
        self.drone.set_world_poses(pos, rot, env_ids)
        self.drone.set_velocities(self.init_vels[env_ids], env_ids)
        self.prev_drone_vel_w[env_ids] = 0.0
        self.height_range[env_ids, 0, 0] = torch.minimum(pos[:, 0, 2], target[:, 0, 2])
        self.height_range[env_ids, 0, 1] = torch.maximum(pos[:, 0, 2], target[:, 0, 2])
        self.stats[env_ids] = 0.0
