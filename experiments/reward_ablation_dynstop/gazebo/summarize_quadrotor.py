#!/usr/bin/env python3
"""Summarise a Gazebo batch directory (result_<label>_<seed>.json) per model.

usage: summarize_quadrotor.py <outdir> [<outdir> ...] [--md out.md]
Prints counts per status, success rate with Wilson 95% CI, mean time-to-goal of successful episodes and the
largest roll/pitch tilt seen, and optionally writes a markdown table.
"""
import argparse
import glob
import json
import math
import os
import re
from collections import Counter, defaultdict


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(outdir):
    runs = defaultdict(dict)
    for f in glob.glob(os.path.join(outdir, "result_*.json")):
        m = re.match(r"result_(.+)_(\d+)\.json$", os.path.basename(f))
        if not m or f.endswith("_trace.json"):
            continue
        runs[m.group(1)][int(m.group(2))] = json.load(open(f))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    lines = []
    for d in a.dirs:
        runs = load(d)
        lines.append(f"### {os.path.basename(d.rstrip('/'))}\n")
        lines.append("| 模型 | 回合 | 到达 | 静态碰撞 | 动态碰撞 | 超时 | 到达率(Wilson 95%) | 到达平均用时 | 最大倾角 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for label in sorted(runs):
            rs = list(runs[label].values())
            c = Counter(r["status"] for r in rs)
            n, k = len(rs), c["reached"]
            lo, hi = wilson(k, n)
            tt = [r["sim_time_s"] for r in rs if r["status"] == "reached"]
            tilt = max((r.get("max_tilt_deg", 0.0) for r in rs), default=0.0)
            lines.append(f"| {label} | {n} | **{k}** | {c['static_collision']} | {c['dynamic_collision']} | {c['timeout']} | "
                         f"{100 * k / n:.0f}% ({100 * lo:.0f}-{100 * hi:.0f}%) | "
                         f"{(sum(tt) / len(tt)) if tt else float('nan'):.1f} s | {tilt:.0f} deg |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")


if __name__ == "__main__":
    main()
