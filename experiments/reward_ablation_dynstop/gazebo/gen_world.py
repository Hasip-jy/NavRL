"""Generate a Gazebo-classic world.

--env mixed     : the evaluated scene (10x10 static grid + 3 dynamic), identical to the offline evaluator's
                  'mixed' scene for the same seed.  No camera, so it runs without any display.
--env train_vis : "training terrain" of the Isaac environment: 40 m x 40 m, 350 static columns (red,
                  width 0.4-1.1 m) and 120 dynamic cylinders (green, diameters 0.25/0.5/0.75/1.0 m, driven by the
                  Isaac random-walk rule inside Gazebo by the navrl_dyn_obstacle plugin), chase camera.
                  The drone is a 6-DoF quadrotor (navrl_quadrotor plugin) in every environment.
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


TERRAIN_HALF = 20.0            # Isaac map_range = [20, 20]: 40 m x 40 m
N_STATIC_TERRAIN = 350         # cfg.env.num_obstacles
N_DYN_TERRAIN = 120            # final curriculum stage
DYN_WIDTHS = [0.25, 0.5, 0.75, 1.0]   # Isaac: N_w = 4 width bins in (0, 1]
CUBOID_H = 1.0                 # Isaac max_obs_3d_height: floating "3-D" cuboids
CYL_H = 5.0                    # Isaac max_obs_2d_height: full-height "2-D" cylinders
FLIGHT_Z = 2.0                 # Isaac evaluation: start and goal at z = 2 m
STATIC_VIS_H = 3.0             # Isaac heights are 1-6 m (>= 1 m, i.e. all block a drone flying at 1 m); drawn at 3 m


def isaac_static_field(rng, n, keep_out_pts, half=TERRAIN_HALF, scale=0.1):
    """Static obstacles with the placement rule of orbit's discrete_obstacles_terrain (the training terrain):
    footprint width/length in {0.4, 0.8} m, positions on a 0.4 m grid, and a new obstacle is rejected when its
    clear gap to any earlier one lies in [0.2, 1.0] m (so gaps are either closed or >= 1 m wide).
    Returns [(cx, cy, hx, hy)]."""
    W = int(round(2 * half / scale))
    sizes = np.arange(int(0.4 / scale), int(1.1 / scale), 4)      # -> [4, 8] pixels
    grid = np.arange(0, W, 4)
    hist = np.zeros((0, 4))
    for _ in range(n):
        for attempt in range(100000):
            w, l = int(rng.choice(sizes)), int(rng.choice(sizes))
            x, y = int(rng.choice(grid)), int(rng.choice(grid))
            x = min(x, W - w)
            y = min(y, W - l)
            cx, cy = (x + w / 2) * scale - half, (y + l / 2) * scale - half
            if any(np.hypot(cx - px, cy - py) < ko for px, py, ko in keep_out_pts):
                continue
            if len(hist) == 0:
                break
            dx = np.abs(hist[:, 0] - x) - w
            dy = np.abs(hist[:, 1] - y) - l
            d = np.hypot(dx, dy)
            overlapping = (dx < 0) & (dy < 0)
            if not np.any(~overlapping & (d >= 2) & (d <= 10)):
                break
        hist = np.vstack([hist, [x, y, w, l]])
    boxes = [((x + w / 2) * scale - half, (y + l / 2) * scale - half, w * scale / 2, l * scale / 2)
             for x, y, w, l in hist]
    # heights: the Isaac "range" mode, pick one of the intervals [1,1.5) [1.5,2) [2,4) [4,6) with p = .1 .15 .2 .55
    edges = [1.0, 1.5, 2.0, 4.0, 6.0]
    pick = rng.choice(4, size=len(boxes), p=[0.1, 0.15, 0.2, 0.55])
    heights = [float(rng.uniform(edges[k], edges[k + 1])) for k in pick]
    return boxes, heights


def train_vis_scene(seed, n_static=N_STATIC_TERRAIN, n_dyn=N_DYN_TERRAIN):
    """40 x 40 m training terrain: 350 static columns + 120 random-walk dynamic obstacles (half floating
    1 m cuboids that also move in z, half 5 m cylinders), both generated with the NavRL Isaac rules."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    half = TERRAIN_HALF
    start = np.array([float(rng.uniform(-10, 10)), 17.0])
    goal = np.array([float(rng.uniform(-10, 10)), -17.0])
    keep_out = 2.5                                   # nothing within 2.5 m of start / goal at t = 0
    boxes, box_heights = isaac_static_field(rng, n_static, [(start[0], start[1], keep_out), (goal[0], goal[1], keep_out)])
    # dynamic origins evenly spread (Isaac rule: min distance 2*sqrt(A/N), relaxed x0.8 when stuck)
    obs_dist = 2 * np.sqrt(half * half / max(n_dyn, 1))
    cur = obs_dist
    origins = []
    fails = 0
    while len(origins) < n_dyn:
        ox, oy = rng.uniform(-half, half, 2)
        ok = (np.hypot(ox - start[0], oy - start[1]) > keep_out + 1.0
              and np.hypot(ox - goal[0], oy - goal[1]) > keep_out + 1.0
              and all(np.hypot(ox - px, oy - py) > cur for px, py in origins))
        if ok:
            origins.append((float(ox), float(oy)))
            cur = obs_dist
            fails = 0
        else:
            fails += 1
            if fails > 2000:
                cur *= 0.8
                fails = 0
    ncat = 2 * len(DYN_WIDTHS)                       # 4 cuboid widths + 4 cylinder widths
    per = max(n_dyn // ncat, 1)
    dyn = []
    for i, (ox, oy) in enumerate(origins):
        cat = min(i // per, ncat - 1)
        w = DYN_WIDTHS[cat % len(DYN_WIDTHS)]
        if cat < len(DYN_WIDTHS):                    # 3-D obstacle: floating cuboid
            kind, h, oz = "cuboid", CUBOID_H, float(rng.uniform(0.0, 4.5))
        else:                                        # 2-D obstacle: full-height cylinder
            kind, h, oz = "cylinder", CYL_H, CYL_H / 2
        dyn.append({"pos": [ox, oy, oz], "vel": [0.0, 0.0, 0.0], "size": [w, w, h], "kind": kind,
                    "seed": int(seed) * 1000 + i})
    return {
        "env": "train_vis", "seed": seed, "static": [], "boxes": [list(map(float, b)) for b in boxes],
        "box_heights": box_heights,
        "dynamic": dyn,
        "start": [float(start[0]), float(start[1]), FLIGHT_Z], "goal": [float(goal[0]), float(goal[1]), FLIGHT_Z],
        "dyn_driver": "plugin",                      # moved inside Gazebo by libnavrl_dyn_obstacle.so
        "dyn_local_range": 5.0, "dyn_vel_range": [0.5, 1.5], "map_half": half,
        "dyn_radius_in_collision": True, "timeout": 150.0,
        "camera": {"mode": "follow", "offset": [-1.0, 0.0, 13.0], "pitch": 1.45, "w": 1280, "h": 720},
    }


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


def cylinder_model(name, x, y, radius, height, static=True, color="Grey", plugin=""):
    kin = "" if static else "<gravity>false</gravity><kinematic>true</kinematic>"
    return f"""
    <model name="{name}">
      <static>{'true' if static else 'false'}</static>
      <pose>{x:.4f} {y:.4f} {height / 2:.4f} 0 0 0</pose>
      <link name="link">{kin}
        <collision name="c"><geometry><cylinder><radius>{radius:.4f}</radius><length>{height:.4f}</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{radius:.4f}</radius><length>{height:.4f}</length></cylinder></geometry>{material(color)}</visual>
      </link>{plugin}
    </model>"""


def dyn_box_model(name, x, y, z, width, height, plugin):
    return f"""
    <model name="{name}">
      <static>false</static>
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>
      <link name="link"><gravity>false</gravity><kinematic>true</kinematic>
        <collision name="c"><geometry><box><size>{width:.3f} {width:.3f} {height:.3f}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{width:.3f} {width:.3f} {height:.3f}</size></box></geometry>{material("Green")}</visual>
      </link>{plugin}
    </model>"""


def border_model(name, cx, cy, sx, sy):
    """Visual-only thin strip on the ground (terrain boundary)."""
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{cx:.4f} {cy:.4f} 0.015 0 0 0</pose>
      <link name="link">
        <visual name="v"><geometry><box><size>{sx:.3f} {sy:.3f} 0.03</size></box></geometry>{material("White")}</visual>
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


# 6-DoF quadrotor (X configuration, ~0.5 m rotor-to-rotor span, 1.2 kg).  It is a free rigid body with
# gravity; the navrl_quadrotor plugin turns /drone/cmd_vel (body-frame velocity + yaw rate) into four
# rotor thrusts through a cascaded velocity / geometric-attitude controller with motor lag.
# Odometry comes from Gazebo's model_states via the bridge.
def _rotor_visual(name, x, y, color):
    return (f'<visual name="{name}"><pose>{x:.4f} {y:.4f} 0.03 0 0 0</pose><geometry><cylinder><radius>0.10</radius>'
            f'<length>0.012</length></cylinder></geometry>{material(color)}</visual>'
            f'<visual name="{name}_motor"><pose>{x:.4f} {y:.4f} 0.012 0 0 0</pose><geometry><cylinder><radius>0.022</radius>'
            f'<length>0.04</length></cylinder></geometry>{material("Black")}</visual>')


QUAD_DEFAULTS = {"max_rotor_thrust": 8.0, "motor_time_constant": 0.012, "kp_vel": 8.0, "ki_vel": 2.0,
                 "max_horizontal_acc": 9.0, "max_tilt_deg": 45, "kr_roll_pitch": 400, "kw_roll_pitch": 30}


def drone_sdf(x, y, z):
    import os
    q = dict(QUAD_DEFAULTS)
    q.update(json.loads(os.environ.get("QUAD_GAINS", "{}")))        # sensitivity studies only
    d = 0.20 / np.sqrt(2.0)
    rotors = "".join([_rotor_visual("r_fl", d, d, "Red"), _rotor_visual("r_fr", d, -d, "Red"),
                      _rotor_visual("r_rl", -d, d, "Blue"), _rotor_visual("r_rr", -d, -d, "Blue")])
    return f"""
    <model name="drone">
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>
      <link name="base_link">
        <inertial><mass>1.2</mass><inertia><ixx>0.012</ixx><iyy>0.012</iyy><izz>0.022</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="c"><geometry><sphere><radius>0.2</radius></sphere></geometry></collision>
        <visual name="body"><geometry><box><size>0.14 0.14 0.05</size></box></geometry>{material("DarkGrey")}</visual>
        <visual name="arm1"><pose>0 0 0.005 0 0 0.785398</pose><geometry><box><size>0.40 0.025 0.02</size></box></geometry>{material("Black")}</visual>
        <visual name="arm2"><pose>0 0 0.005 0 0 -0.785398</pose><geometry><box><size>0.40 0.025 0.02</size></box></geometry>{material("Black")}</visual>
        {rotors}
      </link>
      <plugin name="quadrotor" filename="libnavrl_quadrotor.so">
        <ros><namespace>/drone</namespace></ros>
        <link>base_link</link>
        <arm_length>0.20</arm_length>
        <max_rotor_thrust>{q["max_rotor_thrust"]}</max_rotor_thrust>
        <motor_time_constant>{q["motor_time_constant"]}</motor_time_constant>
        <kp_vel>{q["kp_vel"]}</kp_vel>
        <ki_vel>{q["ki_vel"]}</ki_vel>
        <max_horizontal_acc>{q["max_horizontal_acc"]}</max_horizontal_acc>
        <max_tilt_deg>{q["max_tilt_deg"]}</max_tilt_deg>
        <kr_roll_pitch>{q["kr_roll_pitch"]}</kr_roll_pitch>
        <kw_roll_pitch>{q["kw_roll_pitch"]}</kw_roll_pitch>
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



# DIAGNOSTIC ONLY (--drone ball): the earlier planar-move sphere, kept to A/B the quadrotor against kinematics.
DRONE_BALL_SDF = """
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

def build_world(scene):
    vis = scene["env"] != "mixed"
    models = []
    for i, (x, y, r) in enumerate(scene["static"]):
        models.append(cylinder_model(f"static_{i}", x, y, r, STATIC_HEIGHT, color="Red" if vis else "Grey"))
    for i, (cx, cy, hx, hy) in enumerate(scene["boxes"]):
        if scene["env"] == "train_vis":
            models.append(box_model(f"box_{i}", cx, cy, hx, hy, scene["box_heights"][i], "Red"))
            continue
        is_wall = scene["env"] == "corridor" and i < 4
        models.append(box_model(f"box_{i}", cx, cy, hx, hy, WALL_HEIGHT if is_wall else 1.5,
                                "Orange" if is_wall else "Wood"))
    for i, o in enumerate(scene["dynamic"]):
        if scene.get("dyn_driver") == "plugin":
            lo, hi = scene["dyn_vel_range"]
            zm = 1 if o["kind"] == "cuboid" else 0
            plugin = (f'\n      <plugin name="dyn" filename="libnavrl_dyn_obstacle.so"><seed>{o["seed"]}</seed>'
                      f'<local_range>{scene["dyn_local_range"]}</local_range><map_range>{scene["map_half"]}</map_range>'
                      f'<z_motion>{zm}</z_motion><vel_min>{lo}</vel_min><vel_max>{hi}</vel_max></plugin>')
            if o["kind"] == "cuboid":
                models.append(dyn_box_model(f"dyn_{i}", *o["pos"], o["size"][0], o["size"][2], plugin))
            else:
                models.append(cylinder_model(f"dyn_{i}", o["pos"][0], o["pos"][1], o["size"][0] / 2, o["size"][2],
                                             static=False, color="Green", plugin=plugin))
        else:
            models.append(cylinder_model(f"dyn_{i}", o["pos"][0], o["pos"][1], o["size"][0] / 2, DYN_HEIGHT,
                                         static=False, color="Green" if vis else "Red"))
    if scene.get("dyn_driver") == "plugin":
        hh = scene["map_half"]
        for k, (cx, cy, sx, sy) in enumerate([(0, hh, 2 * hh, 0.15), (0, -hh, 2 * hh, 0.15),
                                              (hh, 0, 0.15, 2 * hh), (-hh, 0, 0.15, 2 * hh)]):
            models.append(border_model(f"border_{k}", cx, cy, sx, sy))
    sx, sy, _ = scene["start"]
    if vis:
        models.append(marker_model("start_marker", sx, sy, "Red"))
        models.append(marker_model("goal_marker", scene["goal"][0], scene["goal"][1], "Yellow"))
    if scene.get("drone") == "ball":
        models.append(DRONE_BALL_SDF.format(x=sx, y=sy, z=DRONE_Z, blue=material("Blue")))
    else:
        models.append(drone_sdf(sx, sy, scene["start"][2] if scene["start"][2] > 0 else DRONE_Z))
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
    <gravity>0 0 -9.81</gravity>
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
    ap.add_argument("--n-static", type=int, default=None, help="train_vis only: static columns (default 350)")
    ap.add_argument("--n-dyn", type=int, default=None, help="train_vis only: dynamic cylinders (default 120)")
    ap.add_argument("--drone", default="quadrotor", choices=["quadrotor", "ball"], help="ball = diagnostic only")
    ap.add_argument("--no-camera", action="store_true", help="drop the camera (headless statistics runs)")
    ap.add_argument("--env", default="mixed", choices=["mixed", "train_vis", "corridor"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.env == "train_vis":
        scene = train_vis_scene(args.seed, n_static=350 if args.n_static is None else args.n_static,
                                n_dyn=120 if args.n_dyn is None else args.n_dyn)
    else:
        scene = {"mixed": scene_for_seed, "corridor": corridor_scene}[args.env](args.seed)
    if args.no_camera:
        scene["camera"] = None
    scene["drone"] = args.drone
    (out / f"scene_{args.seed}.json").write_text(json.dumps(scene))
    (out / f"scene_{args.seed}.world").write_text(build_world(scene))
    print(f"{args.env} seed {args.seed}: {len(scene['static'])} static circles, {len(scene['boxes'])} boxes, "
          f"{len(scene['dynamic'])} dynamic, start={np.round(scene['start'][:2], 2).tolist()} "
          f"goal={np.round(scene['goal'][:2], 2).tolist()}")


if __name__ == "__main__":
    main()
