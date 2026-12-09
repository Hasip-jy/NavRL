"""Summarise the Gazebo sim-to-sim batch and compare it with the offline evaluator on the same seeds."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - m), 100 * (c + m)


def mcnemar(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)


def main():
    gz = Path(sys.argv[1])
    offline = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    rows = [json.loads(p.read_text()) | {"policy": p.stem.split("_")[1]} for p in sorted(gz.glob("result_*_*.json")) if not p.stem.endswith("_trace")]
    by = defaultdict(dict)
    for r in rows:
        by[r["policy"]][r["seed"]] = r
    out = ["# Gazebo sim-to-sim：混合场景", ""]
    off = {}
    if offline and offline.exists():
        for r in csv.DictReader(offline.open()):
            if r["scene"] == "mixed":
                off[(r["policy"], int(r["seed"]))] = r["status"]
    out += ["| 模型 | 回合 | 到达 | 静态碰撞 | 动态碰撞 | 超时 | 成功率 95% Wilson | 到达平均用时(s) | 平均路径(m) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for pol, d in by.items():
        n = len(d)
        c = {s: sum(r["status"] == s for r in d.values()) for s in
             ("reached", "static_collision", "dynamic_collision", "timeout")}
        lo, hi = wilson(c["reached"], n)
        ok = [r for r in d.values() if r["status"] == "reached"]
        t = sum(r["sim_time_s"] for r in ok) / len(ok) if ok else float("nan")
        pl = sum(r["path_len"] for r in ok) / len(ok) if ok else float("nan")
        out.append(f"| {pol} | {n} | {c['reached']} | {c['static_collision']} | {c['dynamic_collision']} | "
                   f"{c['timeout']} | {lo:.1f}–{hi:.1f}% | {t:.1f} | {pl:.1f} |")
    if off:
        out += ["", "## 与离线评估（同种子）的逐回合一致性", "",
                "| 模型 | 同种子回合 | 状态一致 | Gazebo 到达/离线到达 | 仅 Gazebo 成功 | 仅离线成功 |", "|---|---|---|---|---|---|"]
        for pol, d in by.items():
            seeds = [s for s in d if (pol, s) in off]
            same = sum((d[s]["status"] == "reached") == (off[(pol, s)] == "reached") for s in seeds)
            g = sum(d[s]["status"] == "reached" for s in seeds)
            o = sum(off[(pol, s)] == "reached" for s in seeds)
            gw = sum(d[s]["status"] == "reached" and off[(pol, s)] != "reached" for s in seeds)
            ow = sum(d[s]["status"] != "reached" and off[(pol, s)] == "reached" for s in seeds)
            out.append(f"| {pol} | {len(seeds)} | {same} | {g}/{o} | {gw} | {ow} |")
    if {"initial", "author"} <= set(by):
        seeds = sorted(set(by["initial"]) & set(by["author"]))
        w = sum(by["initial"][s]["status"] == "reached" and by["author"][s]["status"] != "reached" for s in seeds)
        l = sum(by["initial"][s]["status"] != "reached" and by["author"][s]["status"] == "reached" for s in seeds)
        out += ["", f"initial 相对 author（同种子配对）：新增成功 {w}，损失成功 {l}，精确 McNemar p={mcnemar(w, l):.4g}。"]
    out += ["", "## 逐回合", "", "| seed | initial | author |", "|---|---|---|"]
    for s in sorted({s for d in by.values() for s in d}):
        cell = lambda p: (f"{by[p][s]['status']} ({by[p][s]['sim_time_s']:.0f}s)" if s in by[p] else "-")
        out.append(f"| {s} | {cell('initial')} | {cell('author')} |")
    text = "\n".join(out)
    (gz / "GAZEBO_RESULTS.md").write_text(text, encoding="utf-8")
    csv_rows = [{"policy": r["policy"], "seed": r["seed"], "status": r["status"], "sim_time_s": round(r["sim_time_s"], 2),
                 "final_dist": round(r["final_dist"], 3), "path_len": round(r["path_len"], 2),
                 "min_static": r["min_static"], "min_dynamic": r["min_dynamic"]} for r in rows]
    with (gz / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print(text)


if __name__ == "__main__":
    main()
