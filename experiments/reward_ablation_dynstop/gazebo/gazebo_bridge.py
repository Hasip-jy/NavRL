#!/usr/bin/env python3
"""Gazebo <-> NavRL ROS2 bridge for the sim-to-sim check (one episode per run).

Provides the interfaces the *unmodified* navigation_runner/navigation_node.py expects:
  * /drone/odom                              nav_msgs/Odometry (world-frame pose, body-frame twist),
                                             derived from Gazebo's /gz/model_states (drone physics is Gazebo)
  * /occupancy_map/raycast                   map_manager/RayCast   (ground-truth static lidar)
  * /onboard_detector/get_dynamic_obstacles  onboard_detector/GetDynamicObstacles (ground truth)
and moves the kinematic dynamic obstacles in Gazebo with the same rule as the offline evaluator
(constant velocity, x-velocity flips when |x| > 5), publishes the goal, judges the episode and
writes <result> as JSON.

Ground truth perception (no point-cloud mapping / detector) is deliberate: the aim is to test whether
the *policy* transfers from the Isaac-trained setting to a different simulator's dynamics and ROS2
call chain, not to test the perception stack.
"""
import argparse
import json
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import PoseStamped, Point, Vector3, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
from gazebo_msgs.msg import ModelStates
from gazebo_msgs.srv import SetEntityState
from map_manager.srv import RayCast
from onboard_detector.srv import GetDynamicObstacles

ROBOT_RADIUS = 0.3
MAX_RAY = 4.0


def quat_to_yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Bridge(Node):
    def __init__(self, scene, result_path, timeout_s):
        super().__init__("navrl_gz_bridge")
        self.scene = scene
        self.result_path = result_path
        self.timeout_s = timeout_s
        self.statics = np.array(scene["static"], dtype=float).reshape(-1, 3)
        self.boxes = np.array(scene.get("boxes", []), dtype=float).reshape(-1, 4)   # cx, cy, hx, hy
        bh = scene.get("box_heights")
        self.box_h = None if bh is None else np.array(bh, dtype=float)       # per-box height => 3-D ray casting
        self.dyn_axis = int(scene.get("dyn_axis", 0))
        self.dyn_limit = float(scene.get("dyn_limit", 5.0))
        self.dyn_radius_in_collision = bool(scene.get("dyn_radius_in_collision", False))
        self.cam = scene.get("camera")
        self.dyn_plugin = scene.get("dyn_driver") == "plugin"
        self.t_dyn = None
        self.max_tilt = 0.0
        self.max_speed = 0.0
        self.roll = 0.0
        self.pitch = 0.0
        self.dyn_trace = []
        self.last_dyn_log = -1.0
        self.trace = []
        self.dyn = [{"pos": np.array(o["pos"], float), "vel": np.array(o["vel"], float),
                     "size": np.array(o["size"], float)} for o in scene["dynamic"]]
        self.goal = np.array(scene["goal"], float)
        self.goal[2] = float(scene["goal"][2]) if scene["goal"][2] > 0 else 1.0   # fixed flight altitude
        self.cb = ReentrantCallbackGroup()          # subscription + services
        self.timer_cb = MutuallyExclusiveCallbackGroup()   # step() and send_goal() must never overlap
        self.pose = None
        self.vel_world = np.zeros(3)
        self.yaw = 0.0
        self.t_start = None
        self.last_sim_t = None
        self.min_static = math.inf
        self.min_dynamic = math.inf
        self.path_len = 0.0
        self.last_xy = None
        self.done = False
        self.status = None
        self.goal_sent = 0
        self.start_xy = None
        self.moved = False

        self.odom_pub = self.create_publisher(Odometry, "/drone/odom", 10)
        self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)
        self.dyn_enable_pub = self.create_publisher(Bool, "/navrl/dyn_enable", 10)   # starts navrl_dyn_obstacle plugins
        self.create_subscription(ModelStates, "/gz/model_states", self.on_states, 10, callback_group=self.cb)
        self.last_cmd = (0.0, 0.0, 0.0)
        self.create_subscription(Twist, "/drone/cmd_vel", self.on_cmd, 10, callback_group=self.cb)   # logged only
        self.set_state = self.create_client(SetEntityState, "/gz/set_entity_state", callback_group=self.cb)
        self.create_service(RayCast, "/occupancy_map/raycast", self.on_raycast, callback_group=self.cb)
        self.create_service(GetDynamicObstacles, "/onboard_detector/get_dynamic_obstacles",
                            self.on_dynamic, callback_group=self.cb)
        self.create_timer(0.05, self.step, callback_group=self.timer_cb)
        self.create_timer(0.5, self.send_goal, callback_group=self.timer_cb)
        self.get_logger().info("bridge ready")

    def on_cmd(self, m):
        self.last_cmd = (m.linear.x, m.linear.y, m.angular.z)

    # ---- Gazebo state -> odometry ---------------------------------------------------------------
    def on_states(self, msg):
        if "drone" not in msg.name:
            return
        if self.dyn_plugin:         # dynamic obstacles are driven inside Gazebo: read their true state back
            for k, nm in enumerate(msg.name):
                if nm.startswith("dyn_"):
                    j = int(nm[4:])
                    pj, tj = msg.pose[k], msg.twist[k]
                    self.dyn[j]["pos"] = np.array([pj.position.x, pj.position.y, pj.position.z])
                    self.dyn[j]["vel"] = np.array([tj.linear.x, tj.linear.y, tj.linear.z])
        i = msg.name.index("drone")
        p, t = msg.pose[i], msg.twist[i]
        self.pose = np.array([p.position.x, p.position.y, p.position.z])
        self.yaw = quat_to_yaw(p.orientation)
        q = p.orientation
        self.roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        self.pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        self.vel_world = np.array([t.linear.x, t.linear.y, t.linear.z])
        # odometry twist is expressed in the BODY frame (nav_msgs/Odometry convention); navigation.py rebuilds the
        # world velocity with the full rotation matrix, so the body twist must use the full rotation too
        # (a yaw-only conversion corrupts the velocity input whenever the quadrotor is tilted)
        qw, qx, qy, qz = q.w, q.x, q.y, q.z
        Rm = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                       [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                       [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]])
        vb = Rm.T @ self.vel_world
        o = Odometry()
        o.header.stamp = self.get_clock().now().to_msg()
        o.header.frame_id = "world"
        o.child_frame_id = "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = map(float, self.pose)
        o.pose.pose.orientation = p.orientation
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = map(float, vb)
        self.odom_pub.publish(o)

    # ---- perception services (ground truth) -----------------------------------------------------
    def _hit_dists(self, pos, angles, max_range):
        """Vectorised ground-truth ray cast in the horizontal plane: distance to the first static obstacle
        (circle or axis-aligned box) for every beam angle, capped at max_range."""
        angles = np.asarray(angles, dtype=float)
        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)               # (n, 2)
        best = np.full(len(angles), float(max_range))
        if len(self.statics):
            rel = self.statics[:, :2] - pos[None, :2]                       # (m, 2)
            proj = d @ rel.T                                                # (n, m)
            perp2 = (rel ** 2).sum(1)[None, :] - proj ** 2
            r = self.statics[:, 2][None, :]
            hit = (proj >= 0) & (proj <= max_range) & (perp2 <= r ** 2)
            dist = np.where(hit, np.maximum(proj - r, 0.0), np.inf)
            best = np.minimum(best, dist.min(axis=1))
        if len(self.boxes):
            lo = np.stack([self.boxes[:, 0] - self.boxes[:, 2], self.boxes[:, 1] - self.boxes[:, 3]], axis=1)  # (m, 2)
            hi = np.stack([self.boxes[:, 0] + self.boxes[:, 2], self.boxes[:, 1] + self.boxes[:, 3]], axis=1)
            t0 = np.zeros((len(angles), len(self.boxes)))
            t1 = np.broadcast_to(best[:, None], t0.shape).copy()
            ok = np.ones_like(t0, dtype=bool)
            for ax in (0, 1):
                dd = d[:, ax][:, None]                                      # (n, 1)
                o = pos[ax]
                par = np.abs(dd) < 1e-9
                with np.errstate(divide="ignore", invalid="ignore"):
                    a_ = (lo[:, ax][None, :] - o) / dd
                    b_ = (hi[:, ax][None, :] - o) / dd
                inside = (o >= lo[:, ax][None, :]) & (o <= hi[:, ax][None, :])
                ok &= np.where(par, inside, True)
                tmin = np.where(par, -np.inf, np.minimum(a_, b_))
                tmax = np.where(par, np.inf, np.maximum(a_, b_))
                t0 = np.maximum(t0, tmin)
                t1 = np.minimum(t1, tmax)
            ok &= (t0 <= t1)
            best = np.minimum(best, np.where(ok, t0, np.inf).min(axis=1))
        return best

    def _hit_dists_3d(self, pos, angles, elevs_deg, max_range):
        """3-D ray cast against height-limited boxes (the NavRL lidar: horizontal azimuths x vertical elevations).
        Returns the 3-D ray length (<= max_range) for every (azimuth, elevation); side faces and top faces
        (for downward rays) are both handled; the ground plane is ignored (as in the Isaac environment)."""
        angles = np.asarray(angles, float)
        elev = np.radians(np.asarray(elevs_deg, float))
        out = np.full((len(angles), len(elev)), float(max_range))
        if not len(self.boxes):
            return out
        lo = np.stack([self.boxes[:, 0] - self.boxes[:, 2], self.boxes[:, 1] - self.boxes[:, 3]], axis=1)
        hi = np.stack([self.boxes[:, 0] + self.boxes[:, 2], self.boxes[:, 1] + self.boxes[:, 3]], axis=1)
        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        H = self.box_h[None, :]
        near = ((np.abs(self.boxes[:, 0] - pos[0]) < max_range + self.boxes[:, 2]) &
                (np.abs(self.boxes[:, 1] - pos[1]) < max_range + self.boxes[:, 3]))
        idx = np.where(near)[0]
        if not len(idx):
            return out
        lo, hi, H = lo[idx], hi[idx], H[:, idx]
        t0 = np.zeros((len(angles), len(idx)))
        t1 = np.full_like(t0, np.inf)
        ok = np.ones_like(t0, dtype=bool)
        for ax in (0, 1):
            dd = d[:, ax][:, None]
            par = np.abs(dd) < 1e-9
            with np.errstate(divide="ignore", invalid="ignore"):
                a_ = (lo[:, ax][None, :] - pos[ax]) / dd
                b_ = (hi[:, ax][None, :] - pos[ax]) / dd
            inside = (pos[ax] >= lo[:, ax][None, :]) & (pos[ax] <= hi[:, ax][None, :])
            ok &= np.where(par, inside, True)
            t0 = np.maximum(t0, np.where(par, -np.inf, np.minimum(a_, b_)))
            t1 = np.minimum(t1, np.where(par, np.inf, np.maximum(a_, b_)))
        ok &= (t0 <= t1)
        for k, e in enumerate(elev):
            m, c = math.tan(e), math.cos(e)
            reach = max_range * c                                   # horizontal reach of this beam
            z0 = pos[2] + m * t0                                    # height where the ray enters the footprint
            side = ok & (t0 <= reach) & (z0 >= 0.0) & (z0 <= H)
            cand = np.where(side, t0, np.inf)
            if m < -1e-9:                                           # downward ray: may land on the top face
                with np.errstate(divide="ignore", invalid="ignore"):
                    t_top = (H - pos[2]) / m
                top = ok & (z0 > H) & (t_top >= t0) & (t_top <= t1) & (t_top <= reach)
                cand = np.minimum(cand, np.where(top, t_top, np.inf))
            out[:, k] = np.minimum(max_range, cand.min(axis=1) / c)
        return out

    def on_raycast(self, req, res):
        if self.box_h is not None:                                  # 3-D scene (training terrain)
            pos = np.array([req.position.x, req.position.y, req.position.z])
            hbeams = int(round(360.0 / req.hres))
            angs = req.start_angle + np.radians(np.arange(hbeams) * req.hres)
            el = np.linspace(req.vfov_min, req.vfov_max, req.vbeams)
            dist = self._hit_dists_3d(pos, angs, el, req.range)
            pts = []
            for h in range(hbeams):
                for v in range(req.vbeams):
                    e = math.radians(el[v])
                    r = float(dist[h, v])
                    pts += [pos[0] + r * math.cos(e) * math.cos(angs[h]), pos[1] + r * math.cos(e) * math.sin(angs[h]),
                            pos[2] + r * math.sin(e)]
            res.points = pts
            return res
        return self._on_raycast_2d(req, res)

    def _on_raycast_2d(self, req, res):
        pos = np.array([req.position.x, req.position.y, req.position.z])
        hbeams = int(round(360.0 / req.hres))
        angs = req.start_angle + np.radians(np.arange(hbeams) * req.hres)
        dist = self._hit_dists(pos, angs, req.range)
        pts = []
        for h in range(hbeams):
            for v in range(req.vbeams):
                # same convention as the offline evaluator's make_raypoints: beam 0 never hits
                dd = req.range if v == 0 else float(dist[h])
                pts += [pos[0] + dd * math.cos(angs[h]), pos[1] + dd * math.sin(angs[h]), pos[2]]
        res.points = pts
        return res

    def on_dynamic(self, req, res):
        pos = np.array([req.current_position.x, req.current_position.y])
        items = []
        for o in self.dyn:
            d = float(np.linalg.norm(o["pos"][:2] - pos))
            if d <= req.range:
                items.append((d, o))
        items.sort(key=lambda it: it[0])
        for _, o in items:
            # planar scenes (mixed, corridor): obstacles live at the drone's flight altitude, as in the offline
            # evaluator where drone and obstacles share z = 0 (a z = 0 obstacle seen from a drone at z = 1 m would
            # be read by the policy as "1 m below" and flown into)
            zz = float(o["pos"][2]) if self.dyn_plugin else float(self.goal[2])
            res.position.append(Vector3(x=float(o["pos"][0]), y=float(o["pos"][1]), z=zz))
            res.velocity.append(Vector3(x=float(o["vel"][0]), y=float(o["vel"][1]), z=float(o["vel"][2])))
            res.size.append(Vector3(x=float(o["size"][0]), y=float(o["size"][1]), z=float(o["size"][2])))
        return res

    # ---- dynamic obstacles, goal, episode judgement ---------------------------------------------
    def send_goal(self):
        # keep (re)sending until the navigation node is up and the drone starts moving; a re-sent goal
        # re-derives target_dir from the current position, so stop as soon as motion begins
        if self.pose is None or self.done or self.goal_sent >= 3:
            return
        if self.goal_pub.get_subscription_count() == 0:
            return
        m = PoseStamped()
        m.header.frame_id = "world"
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, self.goal)
        m.pose.orientation.w = 1.0
        self.goal_pub.publish(m)
        self.goal_sent += 1
        self.get_logger().info("goal delivered")

    def step(self):
        try:
            self._step()
        except Exception as e:      # the executor would otherwise swallow this silently
            import traceback
            self.get_logger().error('STEP_EXCEPTION ' + traceback.format_exc())

    def _step(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.pose is None or self.done:
            return
        if self.t_start is None:
            # the episode (and its timeout) starts when the first goal has been delivered to a subscriber,
            # NOT at first motion, so a policy that never moves is correctly scored as a timeout
            if self.goal_sent > 0:
                self.t_start = now
                self.last_sim_t = now
                self.last_xy = self.pose[:2].copy()
            return
        # dynamic obstacles start walking when the drone starts to move (or after 8 s at the latest), so the
        # ~3 s the navigation node needs to wake up are not spent being run over while hovering at the start
        if self.dyn_plugin and self.t_dyn is None and (np.linalg.norm(self.vel_world[:2]) > 0.2
                                                       or now - self.t_start > 8.0):
            self.t_dyn = now
        if self.dyn_plugin and self.t_dyn is not None and now - self.t_dyn < 2.0:
            self.dyn_enable_pub.publish(Bool(data=True))   # repeat for 2 s in case a message is dropped
        dt = now - self.last_sim_t
        if dt <= 0.0:       # sim clock did not advance (slow rendering makes timers fire in bursts)
            return
        self.last_sim_t = now
        # move dynamic obstacles (same law as update_dynamic_obstacles in the offline evaluator); with
        # dyn_driver == "plugin" Gazebo moves them (Isaac random-walk rule) and on_states reads them back
        for i, o in enumerate(self.dyn):
            if self.dyn_plugin:
                break
            o["pos"] = o["pos"] + o["vel"] * dt
            # direction-based bounce: a plain sign toggle flips twice if the position is still beyond the
            # limit on the next tick, after which the obstacle escapes the bounds for good
            a = self.dyn_axis
            if o["pos"][a] > self.dyn_limit:
                o["vel"][a] = -abs(o["vel"][a])
            elif o["pos"][a] < -self.dyn_limit:
                o["vel"][a] = abs(o["vel"][a])
            if self.set_state.service_is_ready():
                rq = SetEntityState.Request()
                rq.state.name = f"dyn_{i}"
                rq.state.pose.position.x = float(o["pos"][0])
                rq.state.pose.position.y = float(o["pos"][1])
                rq.state.pose.position.z = 1.0
                rq.state.pose.orientation.w = 1.0
                rq.state.reference_frame = "world"
                self.set_state.call_async(rq)
        # judgement
        xy = self.pose[:2]
        self.path_len += float(np.linalg.norm(xy - self.last_xy))
        self.last_xy = xy.copy()
        dist_goal = float(np.linalg.norm(self.goal[:2] - xy))
        if len(self.statics):
            self.min_static = min(self.min_static,
                                  float(np.min(np.linalg.norm(self.statics[:, :2] - xy, axis=1) - self.statics[:, 2])))
        if len(self.boxes):
            dx = np.maximum(np.abs(xy[0] - self.boxes[:, 0]) - self.boxes[:, 2], 0.0)
            dy = np.maximum(np.abs(xy[1] - self.boxes[:, 1]) - self.boxes[:, 3], 0.0)
            if self.box_h is not None:      # 3-D: distance to the box volume [0, H]; flying above a low column is safe
                dz = np.maximum(self.pose[2] - self.box_h, 0.0)
                self.min_static = min(self.min_static, float(np.min(np.sqrt(dx * dx + dy * dy + dz * dz))))
            else:
                self.min_static = min(self.min_static, float(np.min(np.hypot(dx, dy))))
        if self.dyn:
            # offline convention (dyn_radius_in_collision=False): centre distance - robot radius;
            # visual scenes use the true surface distance: centre distance - obstacle radius
            sub = {True: lambda o: o["size"][0] / 2, False: lambda o: ROBOT_RADIUS}[self.dyn_radius_in_collision]
            if self.dyn_plugin:
                # Isaac rule (env.py): collision iff 2-D centre distance <= w/2 + r  AND  |dz| <= h/2 + r, so a
                # floating 1 m cuboid only matters while it is at the drone's altitude
                cand = [float(np.linalg.norm(o["pos"][:2] - xy)) - sub(o) for o in self.dyn
                        if abs(o["pos"][2] - self.pose[2]) <= o["size"][2] / 2 + ROBOT_RADIUS]
                if cand:
                    self.min_dynamic = min(self.min_dynamic, min(cand))
            else:
                self.min_dynamic = min(self.min_dynamic, min(float(np.linalg.norm(o["pos"][:2] - xy)) - sub(o)
                                                             for o in self.dyn))
        el = now - self.t_start
        self.max_tilt = max(self.max_tilt, math.degrees(math.hypot(self.roll, self.pitch)))
        self.max_speed = max(self.max_speed, float(np.linalg.norm(self.vel_world[:2])))
        if self.dyn_plugin:
            # drone every step, obstacles at 2 Hz (120 obstacles x 20 Hz would make the trace huge)
            self.trace.append([round(el, 2), round(float(xy[0]), 3), round(float(xy[1]), 3),
                               round(float(self.pose[2]), 3), round(math.degrees(self.roll), 1),
                               round(math.degrees(self.pitch), 1), round(math.degrees(self.yaw), 1),
                               round(self.last_cmd[0], 2), round(self.last_cmd[1], 2), round(self.last_cmd[2], 2)])
            if el - self.last_dyn_log >= 0.5:
                self.last_dyn_log = el
                self.dyn_trace.append([round(el, 2)] + [round(float(v), 2) for o in self.dyn for v in o["pos"][:2]])
        else:
            self.trace.append([round(el, 2), round(float(xy[0]), 3), round(float(xy[1]), 3)] +
                              [round(float(v), 3) for o in self.dyn for v in o["pos"][:2]] +
                              [round(float(self.pose[2]), 3), round(math.degrees(self.roll), 1),
                               round(math.degrees(self.pitch), 1), round(math.degrees(self.yaw), 1),
                               round(self.last_cmd[0], 2), round(self.last_cmd[1], 2), round(self.last_cmd[2], 2)])
        if self.cam and self.cam["mode"] == "follow" and self.set_state.service_is_ready():
            yaw = math.atan2(self.goal[1] - xy[1], self.goal[0] - xy[0])
            ox, oy, oz = self.cam["offset"]
            rq = SetEntityState.Request()
            rq.state.name = "cam"
            rq.state.pose.position.x = float(xy[0] + ox * math.cos(yaw) - oy * math.sin(yaw))
            rq.state.pose.position.y = float(xy[1] + ox * math.sin(yaw) + oy * math.cos(yaw))
            rq.state.pose.position.z = float(oz)
            pp = self.cam["pitch"]          # camera looks along +x of its frame; rotate about y by pitch, z by yaw
            cy_, sy_, cp_, sp_ = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pp / 2), math.sin(pp / 2)
            rq.state.pose.orientation.w = cy_ * cp_
            rq.state.pose.orientation.x = -sy_ * sp_
            rq.state.pose.orientation.y = cy_ * sp_
            rq.state.pose.orientation.z = sy_ * cp_
            rq.state.reference_frame = "world"
            self.set_state.call_async(rq)
        elapsed = now - self.t_start
        oob = self.dyn_plugin and (self.pose[2] < 0.2 or self.pose[2] > 4.5)   # Isaac: below_bound / above_bound
        if oob:
            self.finish("out_of_bounds", elapsed, dist_goal)
        elif dist_goal <= 1.0:
            self.finish("reached", elapsed, dist_goal)
        elif self.min_static <= ROBOT_RADIUS:
            self.finish("static_collision", elapsed, dist_goal)
        elif self.min_dynamic <= ROBOT_RADIUS:
            self.finish("dynamic_collision", elapsed, dist_goal)
        elif elapsed > self.timeout_s:
            self.finish("timeout", elapsed, dist_goal)

    def finish(self, status, elapsed, dist_goal):
        self.done = True
        self.status = status
        out = {"seed": self.scene["seed"], "status": status, "sim_time_s": elapsed,
               "final_dist": dist_goal, "path_len": self.path_len,
               "min_static": self.min_static if math.isfinite(self.min_static) else None,
               "min_dynamic": self.min_dynamic if math.isfinite(self.min_dynamic) else None,
               "max_tilt_deg": self.max_tilt, "max_speed": self.max_speed, "vehicle": "quadrotor_6dof",
               "wall_time": time.time()}
        with open(self.result_path, "w") as f:
            json.dump(out, f)
        if self.dyn_plugin:
            cols = "t,drone_x,drone_y,drone_z,roll_deg,pitch_deg,yaw_deg,cmd_vx_body,cmd_vy_body,cmd_yaw_rate; obstacles in dyn_rows (2 Hz): t,x0,y0,x1,y1,..."
        else:
            cols = "t,drone_x,drone_y, then x,y per dynamic obstacle, then drone_z,roll_deg,pitch_deg,yaw_deg,cmd_vx_body,cmd_vy_body,cmd_yaw_rate"
        with open(self.result_path.replace(".json", "_trace.json"), "w") as f:
            json.dump({"cols": cols, "rows": self.trace, "dyn_rows": self.dyn_trace}, f)
        self.get_logger().info(f"EPISODE_DONE {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--timeout", type=float, default=60.0)
    args, _ = ap.parse_known_args()
    scene = json.load(open(args.scene))
    rclpy.init()
    node = Bridge(scene, args.result, scene.get("timeout", args.timeout) if args.timeout == 60.0 else args.timeout)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        while rclpy.ok() and not node.done:
            ex.spin_once(timeout_sec=0.05)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
