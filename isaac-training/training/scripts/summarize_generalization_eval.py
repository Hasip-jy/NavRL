#!/usr/bin/env python3
"""Validate structured-scene results and build presentation assets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SCENES = ("corridor", "wall")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    return parser.parse_args()


def main() -> int:
    run_dir = Path(parse_args().run_dir).expanduser().resolve()
    results_dir = run_dir / "results"
    summaries = []
    all_rows = []
    episode_fields = None

    for scene in SCENES:
        summary_path = results_dir / f"{scene}_n50_seed20261209_summary.json"
        csv_path = results_dir / f"{scene}_n50_seed20261209_episodes.csv"
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            episode_fields = reader.fieldnames

        assert summary["scene"] == scene
        assert summary["episodes"] == 50
        assert summary["incomplete"] == 0
        assert len(rows) == 50
        assert sum(int(row["success"]) for row in rows) == summary["successes"]
        assert sum(int(row["collision_failure"]) for row in rows) == summary["collision_failures"]
        assert sum(int(row["timeout_failure"]) for row in rows) == summary["timeout_failures"]
        assert (
            summary["successes"]
            + summary["collision_failures"]
            + summary["timeout_failures"]
            + summary["other_terminations"]
            == 50
        )
        summaries.append(summary)
        all_rows.extend(rows)

    with (results_dir / "structured_generalization_all_episodes.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=episode_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)

    summary_fields = [
        "scene",
        "episodes",
        "successes",
        "success_rate_percent",
        "wilson_95_low_percent",
        "wilson_95_high_percent",
        "collision_failures",
        "timeout_failures",
        "other_terminations",
        "seed_base",
        "checkpoint_sha256",
    ]
    summary_rows = []
    for summary in summaries:
        summary_rows.append(
            {
                "scene": summary["scene"],
                "episodes": summary["episodes"],
                "successes": summary["successes"],
                "success_rate_percent": summary["success_rate_percent"],
                "wilson_95_low_percent": 100.0 * summary["wilson_95_low"],
                "wilson_95_high_percent": 100.0 * summary["wilson_95_high"],
                "collision_failures": summary["collision_failures"],
                "timeout_failures": summary["timeout_failures"],
                "other_terminations": summary["other_terminations"],
                "seed_base": summary["seed_base"],
                "checkpoint_sha256": summary["checkpoint_sha256"],
            }
        )
    with (results_dir / "structured_generalization_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)

    markdown = [
        "# Isaac Sim structured-scene generalization",
        "",
        "- Model: `checkpoint_best_eval_stage120.pt`",
        f"- Checkpoint SHA-256: `{summaries[0]['checkpoint_sha256']}`",
        "- Unseen evaluation-only static geometry; no dynamic obstacles",
        "- 50 trials per scene, deterministic mean policy",
        "- Success: enter the 0.5 m goal region before first collision or timeout",
        "- Actual Isaac Sim scene screenshots are included",
        "",
        "| Scene | Success | Rate | 95% Wilson CI | Collisions | Timeouts |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    display_names = {"corridor": "Corridor", "wall": "Staggered wall"}
    for row in summary_rows:
        markdown.append(
            f"| {display_names[row['scene']]} | {row['successes']}/50 | "
            f"{row['success_rate_percent']:.1f}% | "
            f"{row['wilson_95_low_percent']:.1f}%–{row['wilson_95_high_percent']:.1f}% | "
            f"{row['collision_failures']} | {row['timeout_failures']} |"
        )
    (results_dir / "README.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from PIL import Image

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(12.8, 8.0), facecolor="white")
    grid = GridSpec(2, 2, figure=fig, height_ratios=(3.0, 1.65), hspace=0.22, wspace=0.08)
    for column, scene in enumerate(SCENES):
        axis = fig.add_subplot(grid[0, column])
        axis.imshow(Image.open(results_dir / f"{scene}_scene_topdown.png"))
        axis.set_title("Corridor scene" if scene == "corridor" else "Staggered-wall scene", fontsize=17)
        axis.axis("off")

    axis = fig.add_subplot(grid[1, :])
    labels = ["Corridor", "Staggered wall"]
    values = [row["success_rate_percent"] for row in summary_rows]
    lower = [value - row["wilson_95_low_percent"] for value, row in zip(values, summary_rows)]
    upper = [row["wilson_95_high_percent"] - value for value, row in zip(values, summary_rows)]
    positions = [0, 1]
    bars = axis.barh(positions, values, height=0.52, color=("#3977B8", "#D2763D"), edgecolor="#303030")
    axis.errorbar(values, positions, xerr=[lower, upper], fmt="none", ecolor="#202020", capsize=5, linewidth=1.3)
    for bar, row in zip(bars, summary_rows):
        axis.text(
            min(97.0, row["wilson_95_high_percent"] + 2.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{row['successes']}/50  ({row['success_rate_percent']:.0f}%)",
            va="center",
            ha="left",
            fontsize=13,
        )
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xlabel("Success rate (%)", fontsize=13)
    axis.set_title("Navigation success in unseen structured scenes", fontsize=17)
    axis.text(
        0.99,
        0.05,
        "n=50 per scene; error bars: 95% Wilson CI",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        color="#444444",
    )
    fig.suptitle("Isaac Sim structured-scene generalization", fontsize=21, y=0.985)
    fig.savefig(results_dir / "structured_generalization_results.png", dpi=250, bbox_inches="tight")
    fig.savefig(results_dir / "structured_generalization_results.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Validated {len(all_rows)} episodes across {len(summaries)} scenes")
    for row in summary_rows:
        print(f"scene={row['scene']} success={row['successes']}/50 rate={row['success_rate_percent']:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
