"""Generate a Gazebo-classic world for one 'mixed' scene (10x10 static grid + 3 dynamic obstacles).

Scene geometry comes from quick-demos/policy_ros2_style_compare.py (the same functions the offline
evaluator uses), so seed N here is the *same* scene as seed N in the offline evaluation.

Writes <out>/scene_<seed>.world and <out>/scene_<seed>.json (static circles, dynamic obstacle
initial states, start, goal).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "quick-demos"))
import policy_ros2_style_compare as P  # noqa: E402

DRONE_Z = 1.0          # all geometry is 2-D for the policy; fly at a fixed height
STATIC_HEIGHT = 3.0
DYN_HEIGHT = 2.0


def scene_for_seed(seed, static_grid_div=10, dynamic_count=3, layout="side-crossing", route="random"):
    # identical RNG usage to policy_ros2_style_compare.rollout()
    random.seed(seed)
    np.random.seed(seed)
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
    dyn = P.make_dynamic_obstacles(seed, dynamic_count, pos, goal, layout)
    return {
        "seed": seed,
        "static": [[float(x), float(y), float(r)] for x, y, r in obstacles],
        "dynamic": [{"pos": o["pos"].tolist(), "vel": o["vel"].tolist(), "size": o["size"].tolist()} for o in dyn],
        "start": pos.tolist(),
        "goal": goal.tolist(),
    }


def cylinder_model(name, x, y, radius, height, static=True, color="Grey"):
    return f"""
    <model name="{name}">
      <static>{'true' if static else 'false'}</static>
      <pose>{x:.4f} {y:.4f} {height / 2:.4f} 0 0 0</pose>
      <link name="link">
        {'' if static else '<gravity>false</gravity><kinematic>true</kinematic>'}
        <collision name="c"><geometry><cylinder><radius>{radius:.4f}</radius><length>{height:.4f}</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{radius:.4f}</radius><length>{height:.4f}</length></cylinder></geometry>
          <material><script><uri>file://media/materials/scripts/gazebo.material</uri><name>Gazebo/{color}</name></script></material></visual>
      </link>
    </model>"""


# Planar-move quadrotor stand-in: a small sphere that obeys cmd_vel (holonomic, fixed height) and
# publishes odometry.  The policy only needs odom + cmd_vel, exactly like the Go2/UAV interfaces.
DRONE_SDF = """
    <model name="drone">
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>
      <link name="base_link">
        <gravity>false</gravity>
        <inertial><mass>1.0</mass><inertia><ixx>0.01</ixx><iyy>0.01</iyy><izz>0.01</izz></inertia></inertial>
        <collision name="c"><geometry><sphere><radius>0.3</radius></sphere></geometry></collision>
        <visual name="v"><geometry><sphere><radius>0.3</radius></sphere></geometry>
          <material><script><uri>file://media/materials/scripts/gazebo.material</uri><name>Gazebo/Blue</name></script></material></visual>
      </link>
      <plugin name="planar_move" filename="libgazebo_ros_planar_move.so">
        <ros><namespace>/drone</namespace></ros>
        <command_topic>cmd_vel</command_topic>
        <odometry_topic>odom</odometry_topic>
        <odometry_frame>odom</odometry_frame>
        <robot_base_frame>base_link</robot_base_frame>
        <publish_odom>false</publish_odom>
        <publish_odom_tf>false</publish_odom_tf>
        <update_rate>50</update_rate>
      </plugin>
    </model>"""


def build_world(scene):
    models = []
    for i, (x, y, r) in enumerate(scene["static"]):
        models.append(cylinder_model(f"static_{i}", x, y, r, STATIC_HEIGHT))
    for i, o in enumerate(scene["dynamic"]):
        models.append(cylinder_model(f"dyn_{i}", o["pos"][0], o["pos"][1], o["size"][0] / 2, DYN_HEIGHT,
                                     static=False, color="Red"))
    sx, sy, _ = scene["start"]
    models.append(DRONE_SDF.format(x=sx, y=sy, z=DRONE_Z))
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <world name="navrl_mixed">
    <physics type="ode"><max_step_size>0.002</max_step_size><real_time_update_rate>500</real_time_update_rate></physics>
    <include><uri>model://ground_plane</uri></include>
    <include><uri>model://sun</uri></include>
    <gravity>0 0 0</gravity>
    <plugin name="gz_ros_state" filename="libgazebo_ros_state.so">
      <ros><namespace>/gz</namespace></ros>
      <update_rate>50</update_rate>
    </plugin>{''.join(models)}
  </world>
</sdf>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = scene_for_seed(args.seed)
    (out / f"scene_{args.seed}.json").write_text(json.dumps(scene))
    (out / f"scene_{args.seed}.world").write_text(build_world(scene))
    print(f"seed {args.seed}: {len(scene['static'])} static, {len(scene['dynamic'])} dynamic, "
          f"start={np.round(scene['start'][:2], 2).tolist()} goal={np.round(scene['goal'][:2], 2).tolist()}")


if __name__ == "__main__":
    main()
