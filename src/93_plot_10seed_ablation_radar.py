"""Draw one run-axis radar chart per unknown condition for the A0--KG+ ablation."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "runs" / "ABL10_SCREENSHOT_SOURCEZSCORE_SUMMARY"
INPUT = SUMMARY / "all_results.csv"
SEEDS = list(range(42, 52))
METHODS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "KG-", "KG+ (Ours)"]
LABELS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "KG−", "KG+"]
COLORS = ["#7f7f7f", "#8c564b", "#bcbd22", "#17becf", "#1f77b4", "#9467bd", "#ff7f0e", "#2ca02c", "#4c78a8", "#d62728"]
TARGETS = [("S1", "Unknown S1"), ("S2", "Unknown S2"), ("S3", "Unknown S3")]


def load() -> dict[tuple[str, str, int], float]:
    result: dict[tuple[str, str, int], float] = defaultdict(float)
    with INPUT.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            result[(row["code"], row["target"], int(row["seed"]))] = float(row["accuracy"]) * 100.0
    for method in METHODS:
        for target, _ in TARGETS:
            missing = [seed for seed in SEEDS if (method, target, seed) not in result]
            if missing:
                raise RuntimeError(f"Missing {method}/{target}: {missing}")
    return result


def draw(values: dict[tuple[str, str, int], float], target: str, title: str) -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "pdf.fonttype": 42})
    angles = np.linspace(0, 2 * np.pi, len(SEEDS), endpoint=False)
    closed_angles = np.r_[angles, angles[0]]
    fig, axis = plt.subplots(figsize=(7.8, 7.1), subplot_kw={"polar": True})
    axis.set_theta_offset(np.pi / 2)
    axis.set_theta_direction(-1)
    axis.set_xticks(angles, [f"Run {seed}" for seed in SEEDS], fontsize=10)
    axis.set_ylim(0, 100)
    axis.set_yticks([20, 40, 60, 80, 100], ["20", "40", "60", "80", "100"], fontsize=8)
    axis.set_rlabel_position(78)
    axis.grid(color="#c7c7c7", linestyle="--", linewidth=0.6)

    for method, label, color in zip(METHODS, LABELS, COLORS):
        series = [values[(method, target, seed)] for seed in SEEDS]
        closed = np.r_[series, series[0]]
        emphasis = method == "KG+ (Ours)"
        axis.plot(closed_angles, closed, color=color, linewidth=2.3 if emphasis else 1.25, marker="o", markersize=3.1 if emphasis else 2.3, label=label, zorder=3 if emphasis else 2)
        if emphasis:
            axis.fill(closed_angles, closed, color=color, alpha=0.08)

    axis.set_title(f"{title}: 10-seed staged ablation", pad=22, fontsize=14)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False, fontsize=9, columnspacing=1.1, handletextpad=0.35)
    fig.tight_layout()
    stem = SUMMARY / f"radar_10seed_ablation_{target}"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {stem.with_suffix('.png')}")
    print(f"Saved: {stem.with_suffix('.pdf')}")


def draw_average(values: dict[tuple[str, str, int], float]) -> None:
    averaged = {
        (method, seed): float(np.mean([values[(method, target, seed)] for target, _ in TARGETS]))
        for method in METHODS for seed in SEEDS
    }
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "pdf.fonttype": 42})
    angles = np.linspace(0, 2 * np.pi, len(SEEDS), endpoint=False)
    closed_angles = np.r_[angles, angles[0]]
    fig, axis = plt.subplots(figsize=(7.8, 7.1), subplot_kw={"polar": True})
    axis.set_theta_offset(np.pi / 2)
    axis.set_theta_direction(-1)
    axis.set_xticks(angles, [f"Run {seed}" for seed in SEEDS], fontsize=10)
    axis.set_ylim(0, 100)
    axis.set_yticks([20, 40, 60, 80, 100], ["20", "40", "60", "80", "100"], fontsize=8)
    axis.set_rlabel_position(78)
    axis.grid(color="#c7c7c7", linestyle="--", linewidth=0.6)
    for method, label, color in zip(METHODS, LABELS, COLORS):
        series = [averaged[(method, seed)] for seed in SEEDS]
        closed = np.r_[series, series[0]]
        emphasis = method == "KG+ (Ours)"
        axis.plot(closed_angles, closed, color=color, linewidth=2.3 if emphasis else 1.25, marker="o", markersize=3.1 if emphasis else 2.3, label=label, zorder=3 if emphasis else 2)
        if emphasis:
            axis.fill(closed_angles, closed, color=color, alpha=0.08)
    axis.set_title("Average over S1, S2 and S3: 10-seed staged ablation", pad=22, fontsize=14)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False, fontsize=9, columnspacing=1.1, handletextpad=0.35)
    fig.tight_layout()
    stem = SUMMARY / "radar_10seed_ablation_average"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {stem.with_suffix('.png')}")
    print(f"Saved: {stem.with_suffix('.pdf')}")


def main() -> None:
    values = load()
    for target, title in TARGETS:
        draw(values, target, title)
    draw_average(values)


if __name__ == "__main__":
    main()
