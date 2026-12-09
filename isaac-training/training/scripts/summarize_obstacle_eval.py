#!/usr/bin/env python3
"""Validate and summarize a completed NavRL obstacle-density sweep."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


EXPECTED_OBSTACLES = (60, 80, 100, 120)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    results_dir = run_dir / "results"

    summaries = []
    all_rows = []
    fieldnames = None
    for obstacles in EXPECTED_OBSTACLES:
        summary_path = results_dir / f"obstacles_{obstacles}_n50_seed20261208_summary.json"
        episodes_path = results_dir / f"obstacles_{obstacles}_n50_seed20261208_episodes.csv"
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        with episodes_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fieldnames = reader.fieldnames

        assert summary["dynamic_obstacles"] == obstacles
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
            + summary["incomplete"]
            == 50
        )
        # Normalize generated CSVs to repository-friendly LF line endings.
        with episodes_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        summaries.append(summary)
        all_rows.extend(rows)

    summary_fields = [
        "dynamic_obstacles",
        "episodes",
        "successes",
        "success_rate_percent",
        "wilson_95_low_percent",
        "wilson_95_high_percent",
        "collision_failures",
        "timeout_failures",
        "other_terminations",
        "incomplete",
        "seed_base",
        "checkpoint_sha256",
    ]
    summary_rows = []
    for summary in summaries:
        summary_rows.append(
            {
                "dynamic_obstacles": summary["dynamic_obstacles"],
                "episodes": summary["episodes"],
                "successes": summary["successes"],
                "success_rate_percent": summary["success_rate_percent"],
                "wilson_95_low_percent": 100.0 * summary["wilson_95_low"],
                "wilson_95_high_percent": 100.0 * summary["wilson_95_high"],
                "collision_failures": summary["collision_failures"],
                "timeout_failures": summary["timeout_failures"],
                "other_terminations": summary["other_terminations"],
                "incomplete": summary["incomplete"],
                "seed_base": summary["seed_base"],
                "checkpoint_sha256": summary["checkpoint_sha256"],
            }
        )

    with (results_dir / "obstacle_sweep_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)

    with (results_dir / "obstacle_sweep_all_episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)

    markdown = [
        "# Isaac Sim obstacle-density evaluation",
        "",
        "- Model: `checkpoint_best_eval_stage120.pt`",
        f"- Checkpoint SHA-256: `{summaries[0]['checkpoint_sha256']}`",
        "- Policy: deterministic mean action",
        "- Trials: 50 first episodes per obstacle density",
        "- Seed base: `20261208`",
        "- Success: enter the 0.5 m goal region before first collision or timeout",
        "- Video recording: disabled",
        "",
        "| Dynamic obstacles | Success | Rate | 95% Wilson CI | Collisions | Timeouts |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        markdown.append(
            f"| {row['dynamic_obstacles']} | {row['successes']}/50 | "
            f"{row['success_rate_percent']:.1f}% | "
            f"{row['wilson_95_low_percent']:.1f}%–{row['wilson_95_high_percent']:.1f}% | "
            f"{row['collision_failures']} | {row['timeout_failures']} |"
        )
    (results_dir / "README.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

    try:
        import matplotlib.pyplot as plt

        x = [row["dynamic_obstacles"] for row in summary_rows]
        y = [row["success_rate_percent"] for row in summary_rows]
        lower = [yval - row["wilson_95_low_percent"] for yval, row in zip(y, summary_rows)]
        upper = [row["wilson_95_high_percent"] - yval for yval, row in zip(y, summary_rows)]

        plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        bars = ax.bar(x, y, width=12, color="#3977B8", edgecolor="#204A73", linewidth=0.8)
        ax.errorbar(x, y, yerr=[lower, upper], fmt="none", ecolor="#202020", capsize=5, linewidth=1.3)
        for bar, row in zip(bars, summary_rows):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                row["wilson_95_high_percent"] + 1.5,
                f"{row['successes']}/50\n{row['success_rate_percent']:.0f}%",
                ha="center",
                va="bottom",
                fontsize=10,
            )
        ax.set_xlabel("Number of dynamic obstacles")
        ax.set_ylabel("Success rate (%)")
        ax.set_title("Isaac Sim navigation success by obstacle density")
        ax.set_xticks(x)
        ax.set_ylim(0, 105)
        fig.text(
            0.99,
            0.015,
            "n=50 per condition; error bars: 95% Wilson CI",
            ha="right",
            va="bottom",
            fontsize=9,
            color="#444444",
        )
        fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
        fig.savefig(results_dir / "success_rate_by_obstacles.png", dpi=300, bbox_inches="tight")
        fig.savefig(results_dir / "success_rate_by_obstacles.pdf", bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        print("matplotlib is unavailable; CSV and Markdown outputs were still generated")

    print(f"Validated {len(all_rows)} episodes across {len(summaries)} conditions")
    for row in summary_rows:
        print(
            f"obstacles={row['dynamic_obstacles']} success={row['successes']}/50 "
            f"rate={row['success_rate_percent']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
