#!/usr/bin/env python3
"""RViz-style top-down trajectory figures for the Gazebo sim-to-sim runs.

  plot_trajectories.py corridor  --scene scene.json --run LABEL:COLOR:result.json:trace.json [--run ...] --out fig.png
  plot_trajectories.py terrain   --scene scene.json --run ...  --out fig.png

Style follows the right-bottom panel of the original paper figure (RViz): orange free space, obstacles
coloured by height with an inflated halo, a coloured trajectory from Start to Goal.
Trace format (gazebo_bridge.py):
  corridor / mixed : rows = [t, x, y, <x,y of every dynamic obstacle>, z, roll, pitch]
  terrain          : rows = [t, x, y, z, roll, pitch],  dyn_rows = [t, x0, y0, x1, y1, ...] (2 Hz)
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

for fam in ("PingFang SC", "Heiti SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "Arial Unicode MS"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False

ORANGE = "#f7941d"
HALO = "#b04dff"


def load_run(spec):
    label, color, res, tr = spec.split(":", 3)
    return {"label": label, "color": color, "res": json.load(open(res)), "tr": json.load(open(tr))}


def smooth(v, k=5):
    """5-sample moving average, display only (removes the +-5 cm sampling jitter of the 10 Hz trace)."""
    if len(v) < k + 2:
        return v
    p = np.pad(v, (k // 2, k // 2), mode="edge")
    out = np.convolve(p, np.ones(k) / k, mode="valid")
    out[0], out[-1] = v[0], v[-1]
    return out


def rows_xy(run, n_dyn):
    r = np.array(run["tr"]["rows"], dtype=float)
    return r[:, 0], smooth(r[:, 1]), smooth(r[:, 2]), r


def outcome_text(run):
    s = run["res"]["status"]
    t = run["res"]["sim_time_s"]
    names = {"reached": "到达", "static_collision": "碰撞(静态)", "dynamic_collision": "碰撞(动态)", "timeout": "超时"}
    return f'{run["label"]} {names.get(s, s)} {t:.1f} s'


def draw_boxes(ax, boxes, heights, vmin, vmax, halo=0.25, cmap="rainbow"):
    cm = plt.get_cmap(cmap)
    for k, (cx, cy, hx, hy) in enumerate(boxes):
        h = heights[k] if heights is not None else vmax
        ax.add_patch(Rectangle((cx - hx - halo, cy - hy - halo), 2 * (hx + halo), 2 * (hy + halo),
                               fc=HALO, ec="none", alpha=0.35, zorder=2))
        ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc=cm((h - vmin) / max(vmax - vmin, 1e-6)),
                               ec="#3a1a78", lw=0.6, zorder=3))


def endpoints(ax, scene, fs):
    sx, sy = scene["start"][:2]
    gx, gy = scene["goal"][:2]
    ax.add_patch(Circle((sx, sy), 0.55, fc="#ff2a2a", ec="white", lw=1.6, zorder=8))
    ax.add_patch(Circle((gx, gy), 0.55, fc="#ffd400", ec="#8a6d00", lw=1.6, zorder=8))
    return sx, sy, gx, gy


SCALE = 1.0   # figure size multiplier; fonts / line widths scale with sqrt(SCALE) so slides stay legible


def fs(v):
    return v * SCALE ** 0.5


def add_note(ax, note, loc):
    if not note:
        return
    x, ha = (0.995, "right") if loc == "right" else (0.005, "left")
    ax.text(x, 0.985, note, transform=ax.transAxes, ha=ha, va="top", fontsize=fs(13), zorder=30, weight="bold",
            bbox=dict(fc="white", ec="#444", alpha=0.9, boxstyle="round,pad=0.3"))


def corridor(scene, runs, out, note=""):
    n_dyn = len(scene["dynamic"])
    boxes = scene["boxes"]
    walls, obst = boxes[:4], boxes[4:]
    fig, ax = plt.subplots(figsize=(16 * SCALE, 3.56 * SCALE), dpi=200)
    fig.patch.set_facecolor("white")
    ax.add_patch(Rectangle((-30, -10), 60, 20, fc=ORANGE, ec="none", zorder=0))
    for cx, cy, hx, hy in walls:
        ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc="#7a3b00", ec="none", zorder=4))
    draw_boxes(ax, obst, [1.5] * len(obst), 0.0, 3.0)
    # pedestrians: positions along the first run at 6 instants, fading from light to opaque, + their range
    run0 = runs[0]
    _, _, _, R = rows_xy(run0, n_dyn)
    lim = scene["dyn_limit"]
    d0 = scene["dynamic"]
    for i in range(n_dyn):
        ax.plot([d0[i]["pos"][0]] * 2, [-lim, lim], color="#6b8e23", lw=3, alpha=0.35, zorder=2, solid_capstyle="round")
    idx = np.linspace(0, len(R) - 1, 6).astype(int)
    for a, k in enumerate(idx):
        al = 0.25 + 0.75 * a / (len(idx) - 1)
        for i in range(n_dyn):
            ax.add_patch(Circle((R[k, 3 + 2 * i], R[k, 4 + 2 * i]), 0.3, fc="#25d03c", ec="#0b5d17", lw=0.8,
                                alpha=al, zorder=5))
    for run in runs:
        t, x, y, _ = rows_xy(run, n_dyn)
        ax.plot(x, y, color=run["color"], lw=fs(2.8), zorder=7, label=outcome_text(run), solid_capstyle="round")
        ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[max(len(x) - 6, 0)], y[max(len(y) - 6, 0)]),
                    arrowprops=dict(arrowstyle="-|>", color=run["color"], lw=2), zorder=7)
        if run["res"]["status"].endswith("collision"):
            ax.plot(x[-1], y[-1], "X", color="black", ms=fs(11), zorder=9)
    sx, sy, gx, gy = endpoints(ax, scene, 14)
    ax.text(sx, sy + 1.3, "Start", color="white", fontsize=fs(17), ha="center", va="bottom", weight="bold", zorder=9)
    ax.text(gx, gy + 1.3, "Goal", color="white", fontsize=fs(17), ha="center", va="bottom", weight="bold", zorder=9)
    ax.set_xlim(-20.4, 20.4)
    ax.set_ylim(-4.4, 4.4)
    ax.set_aspect("equal")
    ax.axis("off")
    leg = ax.legend(loc="lower center", ncol=len(runs) + 1, fontsize=fs(13), frameon=True, framealpha=0.9,
                    bbox_to_anchor=(0.5, -0.02),
                    handles=[plt.Line2D([], [], color="#25d03c", marker="o", mec="#0b5d17", ls="", ms=fs(9), label="行人(多时刻)")] +
                            [plt.Line2D([], [], color=r["color"], lw=fs(3), label=outcome_text(r)) for r in runs])
    leg.set_zorder(20)
    add_note(ax, note, "right")
    fig.subplots_adjust(0.005, 0.0, 0.995, 1.0)
    fig.savefig(out, dpi=200, facecolor="white")
    print("saved", out)


def terrain(scene, runs, out, note=""):
    half = scene["map_half"]
    fig, ax = plt.subplots(figsize=(8.4, 8.4), dpi=150)
    ax.add_patch(Rectangle((-half - 3, -half - 3), 2 * half + 6, 2 * half + 6, fc=ORANGE, ec="none", zorder=0))
    heights = scene.get("box_heights")
    draw_boxes(ax, scene["boxes"], heights, 1.0, 6.0, halo=0.15)
    run0 = runs[0]
    dr = np.array(run0["tr"].get("dyn_rows", []), dtype=float)
    dyn = scene["dynamic"]
    if len(dr):
        for when, al in ((0, 0.35), (-1, 1.0)):
            P = dr[when, 1:].reshape(-1, 2)
            for i, o in enumerate(dyn):
                w = o["size"][0]
                if o["kind"] == "cuboid":
                    ax.add_patch(Rectangle((P[i, 0] - w / 2, P[i, 1] - w / 2), w, w, fc="#25d03c", ec="#0b5d17",
                                           lw=0.5, alpha=al, zorder=5))
                else:
                    ax.add_patch(Circle((P[i, 0], P[i, 1]), w / 2, fc="#25d03c", ec="#0b5d17", lw=0.5, alpha=al,
                                        zorder=5))
    for run in runs:
        t, x, y, R = rows_xy(run, 0)
        pts = np.array([x, y]).T.reshape(-1, 1, 2)
        seg = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(seg, colors=run["color"], linewidths=3.0, zorder=7, label=outcome_text(run))
        ax.add_collection(lc)
        if run["res"]["status"].endswith("collision"):
            ax.plot(x[-1], y[-1], "X", color="black", ms=12, zorder=9)
    sx, sy, gx, gy = endpoints(ax, scene, 14)
    ax.text(sx, sy + 1.0, "Start", color="white", fontsize=14, ha="center", weight="bold", zorder=9)
    ax.text(gx, gy - 1.9, "Goal", color="white", fontsize=14, ha="center", weight="bold", zorder=9)
    ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, fc="none", ec="white", lw=1.5, zorder=9))
    ax.set_xlim(-half - 1, half + 1)
    ax.set_ylim(-half - 1, half + 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower center", ncol=len(runs), fontsize=12, frameon=True, framealpha=0.92,
              bbox_to_anchor=(0.5, -0.01))
    add_note(ax, note, "left")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, dpi=150, facecolor="white")
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["corridor", "terrain"])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--run", action="append", required=True, help="LABEL:COLOR:result.json:trace.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--note", default="", help="text box with the batch statistics")
    a = ap.parse_args()
    global SCALE
    SCALE = a.scale
    scene = json.load(open(a.scene))
    runs = [load_run(s) for s in a.run]
    {"corridor": corridor, "terrain": terrain}[a.kind](scene, runs, a.out, a.note)


if __name__ == "__main__":
    main()
