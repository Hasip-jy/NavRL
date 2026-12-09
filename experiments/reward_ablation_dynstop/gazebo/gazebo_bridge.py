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
from geometry_msgs.msg import PoseStamped, Point, Vector3
from nav_msgs.msg import Odometry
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
        self.dyn_axis = int(scene.get("dyn_axis", 0))
        self.dyn_limit = float(scene.get("dyn_limit", 5.0))
        self.dyn_radius_in_collision = bool(scene.get("dyn_radius_in_collision", False))
        self.cam = scene.get("camera")
        self.trace = []
        self.dyn = [{"pos": np.array(o["pos"], float), "vel": np.array(o["vel"], float),
                     "size": np.array(o["size"], float)} for o in scene["dynamic"]]
        self.goal = np.array(scene["goal"], float)
        self.goal[2] = 1.0   # drone flies at fixed height; nav node copies odom z into the goal anyway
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
        self.create_subscription(ModelStates, "/gz/model_states", self.on_states, 10, callback_group=self.cb)
        self.set_state = self.create_client(SetEntityState, "/gz/set_entity_state", callback_group=self.cb)
        self.create_service(RayCast, "/occupancy_map/raycast", self.on_raycast, callback_group=self.cb)
        self.create_service(GetDynamicObstacles, "/onboard_detector/get_dynamic_obstacles",
                            self.on_dynamic, callback_group=self.cb)
        self.create_timer(0.05, self.step, callback_group=self.timer_cb)
        self.create_timer(0.5, self.send_goal, callback_group=self.timer_cb)
        self.get_logger().info("bridge ready")

    # ---- Gazebo state -> odometry ---------------------------------------------------------------
    def on_states(self, msg):
        if "drone" not in msg.name:
            return
        i = msg.name.index("drone")
        p, t = msg.pose[i], msg.twist[i]
        self.pose = np.array([p.position.x, p.position.y, p.position.z])
        self.yaw = quat_to_yaw(p.orientation)
        self.vel_world = np.array([t.linear.x, t.linear.y, t.linear.z])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        vb = np.array([c * self.vel_world[0] + s * self.vel_world[1],
                       -s * self.vel_world[0] + c * self.vel_world[1], self.vel_world[2]])
        o = Odometry()
        o.header.stamp = self.get_clock().now().to_msg()
        o.header.frame_id = "world"
        o.child_frame_id = "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = map(float, self.pose)
        o.pose.pose.orientation = p.orientation
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = map(float, vb)
        self.odom_pub.publish(o)

    # ---- perception services (ground truth) -----------------------------------------------------
    def _hit_dist(self, pos, angle, max_range):
        d = np.array([math.cos(angle), math.sin(angle)])
        best = max_range
        if len(self.statics):
            rel = self.statics[:, :2] - pos[:2]
            proj = rel @ d
            perp = np.linalg.norm(rel - proj[:, None] * d[None, :], axis=1)
            hit = (proj >= 0) & (proj <= max_range) & (perp <= self.statics[:, 2])
            if hit.any():
                best = min(best, float(max(np.min(proj[hit] - self.statics[hit, 2]), 0.0)))
        for cx, cy, hx, hy in self.boxes:           # ray vs axis-aligned box (slab method)
            t0, t1 = 0.0, best
            ok = True
            for o, dd, lo, hi in ((pos[0], d[0], cx - hx, cx + hx), (pos[1], d[1], cy - hy, cy + hy)):
                if abs(dd) < 1e-9:
                    if o < lo or o > hi:
                        ok = False
                        break
                else:
                    a, b = (lo - o) / dd, (hi - o) / dd
                    t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
                    if t0 > t1:
                        ok = False
                        break
            if ok:
                best = min(best, t0)
        return best

    def on_raycast(self, req, res):
        pos = np.array([req.position.x, req.position.y, req.position.z])
        hbeams = int(round(360.0 / req.hres))
        pts = []
        for h in range(hbeams):
            ang = req.start_angle + math.radians(h * req.hres)
            dist = self._hit_dist(pos, ang, req.range)
            for v in range(req.vbeams):
                # same convention as the offline evaluator's make_raypoints: beam 0 never hits
                d = req.range if v == 0 else dist
                pts += [pos[0] + d * math.cos(ang), pos[1] + d * math.sin(ang), pos[2]]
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
            res.position.append(Vector3(x=float(o["pos"][0]), y=float(o["pos"][1]), z=float(o["pos"][2])))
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
        dt = now - self.last_sim_t
        if dt <= 0.0:       # sim clock did not advance (slow rendering makes timers fire in bursts)
            return
        self.last_sim_t = now
        # move dynamic obstacles (same law as update_dynamic_obstacles in the offline evaluator)
        for i, o in enumerate(self.dyn):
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
            self.min_static = min(self.min_static, float(np.min(np.hypot(dx, dy))))
        if self.dyn:
            # offline convention (dyn_radius_in_collision=False): centre distance - robot radius;
            # visual scenes use the true surface distance: centre distance - obstacle radius
            sub = {True: lambda o: o["size"][0] / 2, False: lambda o: ROBOT_RADIUS}[self.dyn_radius_in_collision]
            self.min_dynamic = min(self.min_dynamic, min(float(np.linalg.norm(o["pos"][:2] - xy)) - sub(o)
                                                         for o in self.dyn))
        self.trace.append([round(now - self.t_start, 2), round(float(xy[0]), 3), round(float(xy[1]), 3)] +
                          [round(float(v), 3) for o in self.dyn for v in o["pos"][:2]])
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
        if dist_goal <= 1.0:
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
               "wall_time": time.time()}
        with open(self.result_path, "w") as f:
            json.dump(out, f)
        with open(self.result_path.replace(".json", "_trace.json"), "w") as f:
            json.dump({"cols": "t,drone_x,drone_y,then x,y per dynamic obstacle", "rows": self.trace}, f)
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
