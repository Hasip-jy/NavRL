"""Generate a Gazebo-classic world.

--env mixed     : the evaluated scene (10x10 static grid + 3 dynamic), identical to the offline evaluator's
                  'mixed' scene for the same seed.  No camera, so it runs without any display.
--env train_vis : same static grid as 'mixed' but 8 dynamic obstacles, red columns / green cylinders and a
                  chase camera, to mirror the "training terrain" panel (Isaac view).  Visual demo only.
--env corridor  : 40 m x 8 m walled corridor, 8 box obstacles and 6 pedestrians crossing laterally, with a fixed
                  overhead camera, to mirror the "unseen corridor with pedestrians" panel.  Not in the
                  offline evaluator, so there is no offline counterpart.

Writes <out>/scene_<seed>.world and <out>/scene_<seed>.json.
Scene JSON: static circles [x,y,r], boxes [cx,cy,hx,hy] (2-D footprint), dynamic obstacles, start, goal,
dynamic bounce axis/limit, collision convention, camera settings.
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
WALL_HEIGHT = 3.0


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
        "env": "mixed", "seed": seed,
        "static": [[float(x), float(y), float(r)] for x, y, r in obstacles],
        "boxes": [],
        "dynamic": [{"pos": o["pos"].tolist(), "vel": o["vel"].tolist(), "size": o["size"].tolist()} for o in dyn],
        "start": pos.tolist(), "goal": goal.tolist(),
        "dyn_axis": 0, "dyn_limit": 5.0,          # same bounce rule as the offline evaluator
        "dyn_radius_in_collision": False,         # offline convention: centre distance - robot radius
        "timeout": 60.0, "camera": None,
    }


def train_vis_scene(seed):
    s = scene_for_seed(seed, dynamic_count=8)
    s["env"] = "train_vis"
    s["timeout"] = 90.0
    s["dyn_radius_in_collision"] = True
    s["camera"] = {"mode": "follow", "offset": [-7.0, 0.0, 7.0], "pitch": 0.75, "w": 1280, "h": 720}
    return s


def corridor_scene(seed, length=40.0, width=8.0):
    rng = np.random.default_rng(seed)
    hl, hw = length / 2, width / 2
    t = 0.15
    walls = [[0.0, hw + t, hl + 2 * t, t], [0.0, -hw - t, hl + 2 * t, t],
             [hl + t, 0.0, t, hw + 2 * t], [-hl - t, 0.0, t, hw + 2 * t]]
    boxes = []
    for i, x in enumerate(np.linspace(-14.0, 14.0, 8)):
        y = (1.6 if i % 2 == 0 else -1.6) + rng.uniform(-0.6, 0.6)
        h = rng.uniform(0.45, 0.65)
        boxes.append([float(x), float(y), float(h), float(h)])
    dyn = []
    for i, x in enumerate(np.linspace(-15.0, 15.0, 6)):
        side = 1.0 if i % 2 == 0 else -1.0
        speed = rng.uniform(0.4, 0.8)
        dyn.append({"pos": [float(x + rng.uniform(-1.0, 1.0)), float(-side * rng.uniform(1.0, 3.0)), 0.0],
                    "vel": [0.0, float(side * speed), 0.0], "size": [0.6, 0.6, 0.6]})
    return {
        "env": "corridor", "seed": seed, "static": [], "boxes": walls + boxes, "dynamic": dyn,
        "start": [-18.0, 0.0, 0.0], "goal": [18.0, 0.0, 0.0],
        "dyn_axis": 1, "dyn_limit": hw - 0.6,
        "dyn_radius_in_collision": True, "timeout": 150.0,
        "camera": {"mode": "fixed", "pose": [0.0, 0.0, 30.0, 0.0, 1.5708, 1.5708], "w": 1600, "h": 400,
                   "hfov": 1.25},
    }


def material(color):
    return (f"<material><script><uri>file://media/materials/scripts/gazebo.material</uri>"
            f"<name>Gazebo/{color}</name></script></material>")


def cylinder_model(name, x, y, radius, height, static=True, color="Grey"):
    kin = "" if static else "<gravity>false</gravity><kinematic>true</kinematic>"
    return f"""
    <model name="{name}">
      <static>{'true' if static else 'false'}</static>
      <pose>{x:.4f} {y:.4f} {height / 2:.4f} 0 0 0</pose>
      <link name="link">{kin}
        <collision name="c"><geometry><cylinder><radius>{radius:.4f}</radius><length>{height:.4f}</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{radius:.4f}</radius><length>{height:.4f}</length></cylinder></geometry>{material(color)}</visual>
      </link>
    </model>"""


def marker_model(name, x, y, color):
    """Visual-only disc on the ground (no collision): start / goal marker."""
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x:.4f} {y:.4f} 0.02 0 0 0</pose>
      <link name="link">
        <visual name="v"><geometry><cylinder><radius>0.9</radius><length>0.04</length></cylinder></geometry>{material(color)}</visual>
      </link>
    </model>"""


def box_model(name, cx, cy, hx, hy, height, color="Wood"):
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{cx:.4f} {cy:.4f} {height / 2:.4f} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>{2 * hx:.4f} {2 * hy:.4f} {height:.4f}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{2 * hx:.4f} {2 * hy:.4f} {height:.4f}</size></box></geometry>{material(color)}</visual>
      </link>
    </model>"""


# Planar-move quadrotor stand-in: a sphere that obeys cmd_vel (holonomic, fixed height) and
# publishes nothing itself; odometry comes from Gazebo's model_states via the bridge.
DRONE_SDF = """
    <model name="drone">
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>
      <link name="base_link">
        <gravity>false</gravity>
        <inertial><mass>1.0</mass><inertia><ixx>0.01</ixx><iyy>0.01</iyy><izz>0.01</izz></inertia></inertial>
        <collision name="c"><geometry><sphere><radius>0.3</radius></sphere></geometry></collision>
        <visual name="v"><geometry><sphere><radius>0.3</radius></sphere></geometry>{blue}</visual>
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

CAMERA_SDF = """
    <model name="cam">
      <static>false</static>
      <pose>{px:.4f} {py:.4f} {pz:.4f} {pr:.4f} {pp:.4f} {pyaw:.4f}</pose>
      <link name="link">
        <gravity>false</gravity>
        <kinematic>true</kinematic>
        <inertial><mass>0.1</mass><inertia><ixx>0.001</ixx><iyy>0.001</iyy><izz>0.001</izz></inertia></inertial>
        <sensor name="camera" type="camera">
          <always_on>true</always_on>
          <update_rate>15</update_rate>
          <camera>
            <horizontal_fov>{hfov:.4f}</horizontal_fov>
            <image><width>{w}</width><height>{h}</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>200</far></clip>
          </camera>
          <plugin name="camera_plugin" filename="libgazebo_ros_camera.so">
            <ros><namespace>/cam</namespace></ros>
            <camera_name>cam</camera_name>
            <frame_name>cam_link</frame_name>
          </plugin>
        </sensor>
      </link>
    </model>"""


def build_world(scene):
    vis = scene["env"] != "mixed"
    models = []
    for i, (x, y, r) in enumerate(scene["static"]):
        models.append(cylinder_model(f"static_{i}", x, y, r, STATIC_HEIGHT, color="Red" if vis else "Grey"))
    for i, (cx, cy, hx, hy) in enumerate(scene["boxes"]):
        is_wall = scene["env"] == "corridor" and i < 4
        models.append(box_model(f"box_{i}", cx, cy, hx, hy, WALL_HEIGHT if is_wall else 1.5,
                                "Orange" if is_wall else "Wood"))
    for i, o in enumerate(scene["dynamic"]):
        models.append(cylinder_model(f"dyn_{i}", o["pos"][0], o["pos"][1], o["size"][0] / 2, DYN_HEIGHT,
                                     static=False, color="Green" if vis else "Red"))
    sx, sy, _ = scene["start"]
    if vis:
        models.append(marker_model("start_marker", sx, sy, "Red"))
        models.append(marker_model("goal_marker", scene["goal"][0], scene["goal"][1], "Yellow"))
    models.append(DRONE_SDF.format(x=sx, y=sy, z=DRONE_Z, blue=material("Blue")))
    cam = scene.get("camera")
    if cam:
        if cam["mode"] == "fixed":
            px, py, pz, pr, pp, pyaw = cam["pose"]
        else:   # follow: initial pose behind the start, along start->goal
            d = np.array(scene["goal"][:2]) - np.array(scene["start"][:2])
            yaw = float(np.arctan2(d[1], d[0]))
            ox, oy, oz = cam["offset"]
            px = sx + ox * np.cos(yaw) - oy * np.sin(yaw)
            py = sy + ox * np.sin(yaw) + oy * np.cos(yaw)
            pz, pr, pp, pyaw = oz, 0.0, cam["pitch"], yaw
        models.append(CAMERA_SDF.format(px=px, py=py, pz=pz, pr=pr, pp=pp, pyaw=pyaw, w=cam["w"], h=cam["h"],
                                        hfov=cam.get("hfov", 1.2)))
    ground = ("<include><uri>model://ground_plane</uri></include>"
              "<include><uri>model://sun</uri></include>")
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <world name="navrl_{scene['env']}">
    <physics type="ode"><max_step_size>0.002</max_step_size><real_time_update_rate>500</real_time_update_rate></physics>
    {ground}
    <gravity>0 0 0</gravity>
    <scene><ambient>0.6 0.6 0.6 1</ambient><background>0.8 0.88 0.96 1</background><shadows>false</shadows></scene>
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
    ap.add_argument("--env", default="mixed", choices=["mixed", "train_vis", "corridor"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = {"mixed": scene_for_seed, "train_vis": train_vis_scene, "corridor": corridor_scene}[args.env](args.seed)
    (out / f"scene_{args.seed}.json").write_text(json.dumps(scene))
    (out / f"scene_{args.seed}.world").write_text(build_world(scene))
    print(f"{args.env} seed {args.seed}: {len(scene['static'])} static circles, {len(scene['boxes'])} boxes, "
          f"{len(scene['dynamic'])} dynamic, start={np.round(scene['start'][:2], 2).tolist()} "
          f"goal={np.round(scene['goal'][:2], 2).tolist()}")


if __name__ == "__main__":
    main()
