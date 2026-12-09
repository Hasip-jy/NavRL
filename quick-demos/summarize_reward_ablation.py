"""Summarize paired outcomes without treating episodes as training-seed replications."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import sys


def interval(k, n):
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z*z/n
    centre = (p + z*z/(2*n)) / denominator
    margin = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return f"{100*(centre-margin):.1f}–{100*(centre+margin):.1f}%"


def main():
    root = Path(sys.argv[1])
    sections = ["# NavRL 动态停滞奖励消融结果", "",
                "评估为几何 ROS2-style 离线场景，无安全屏蔽；不是 Isaac 物理或实际 ROS 部署。",
                "训练两组从相同策略权重、新优化器和seed=0开始，固定350静态/120动态障碍，各续训5M帧。",
                "事件测试seed重复不等于多训练种子；峰值模型和最终模型不可混为一谈。", ""]
    for folder in ("pre_eval", "post_eval", "holdout_eval"):
        path = root / folder / "episodes.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(path.open()))
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["scene"], row["policy"]].append(row)
        sections += [f"## {folder}", "",
                     "| 场景 | 模型 | 到达 | 静态碰撞 | 动态碰撞 | 超时 | 成功率95% Wilson区间 |",
                     "|---|---|---:|---:|---:|---:|---|"]
        for (scene, policy), group in grouped.items():
            counts = {key: sum(r["status"] == key for r in group)
                      for key in ("reached", "static_collision", "dynamic_collision", "timeout")}
            n, k = len(group), counts["reached"]
            sections.append(f"| {scene} | {policy} | {k}/{n} | {counts['static_collision']} | "
                            f"{counts['dynamic_collision']} | {counts['timeout']} | {interval(k,n)} |")
        sections.append("")
        for scene in dict.fromkeys(r["scene"] for r in rows):
            control = {r["seed"]: r["status"] == "reached" for r in grouped[scene, "control"]}
            treated = {r["seed"]: r["status"] == "reached" for r in grouped[scene, "dynstop"]}
            if not control or not treated:
                continue
            assert control.keys() == treated.keys()
            wins = sum(treated[s] and not control[s] for s in control)
            losses = sum(control[s] and not treated[s] for s in control)
            discordant = wins + losses
            p = min(1.0, 2*sum(math.comb(discordant, i) for i in range(min(wins, losses)+1)) / 2**discordant) if discordant else 1.0
            sections.append(f"- {scene}：停滞惩罚相对对照新增成功 {wins} 例、损失成功 {losses} 例；"
                            f"配对精确 McNemar p={p:.4g}（探索性、未作多重比较校正）。")
        sections.append("")
    sections += ["## 训练记录", ""]
    for arm in ("control", "dynstop"):
        metrics = root / arm / "metrics.jsonl"
        if metrics.exists():
            data = [json.loads(s) for s in metrics.read_text().splitlines()]
            if data:
                sections.append(f"- {arm}：{len(data)}批、{data[-1]['additional_frames']}新增帧；"
                                f"末步停滞比例均值={sum(r['dynamic_stop_fraction_last_step'] for r in data)/len(data):.4f}。")
    sections += ["", "只有同起点、同预算的control与dynstop比较才能初步判断奖励作用；",
                 "若仅比旧final提升，仍可能来自额外训练。横穿改善还必须检查静态、迎面及混合场景是否退化。"]
    (root / "RESULTS.md").write_text("\n".join(sections), encoding="utf-8")
    print("\n".join(sections))


if __name__ == "__main__":
    main()
