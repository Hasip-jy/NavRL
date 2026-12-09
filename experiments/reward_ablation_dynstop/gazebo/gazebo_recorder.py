#!/usr/bin/env python3
"""Record the Gazebo camera topic to an mp4 (no cv_bridge needed).

usage: gazebo_recorder.py --out video.mp4 [--topic /cam/cam/image_raw] [--fps 15] [--stop-file path]
Frames are written until --stop-file appears or no frame arrives for --idle seconds.
Optionally overlays a text label (--label) and, if --trace is given, nothing else (plain camera view).
"""
import argparse
import os
import time

import imageio
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class Recorder(Node):
    def __init__(self, out, topic, fps):
        super().__init__("gz_recorder")
        self.writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=7, macro_block_size=1)
        self.n = 0
        self.last = time.time()
        self.create_subscription(Image, topic, self.cb, qos_profile_sensor_data)

    def cb(self, m):
        a = np.frombuffer(m.data, dtype=np.uint8)
        frame = a.reshape(m.height, m.width, 3)          # camera format is R8G8B8 (rgb8)
        self.writer.append_data(frame)
        self.n += 1
        self.last = time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--topic", default="/cam/cam/image_raw")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--idle", type=float, default=20.0)
    args, _ = ap.parse_known_args()
    rclpy.init()
    node = Recorder(args.out, args.topic, args.fps)
    t0 = time.time()
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
        if args.stop_file and os.path.exists(args.stop_file):
            break
        if node.n > 0 and time.time() - node.last > args.idle:
            break
        if node.n == 0 and time.time() - t0 > 60:
            break
    node.writer.close()
    print(f"RECORDED_FRAMES {node.n}", flush=True)
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
