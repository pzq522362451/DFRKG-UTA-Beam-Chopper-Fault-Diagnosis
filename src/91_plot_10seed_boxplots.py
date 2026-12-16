"""Create publication-style 10-seed boxplots from the clean comparison CSV."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "runs" / "CMP20_CLEAN_SOURCEZSCORE_SUMMARY"
INPUT_CSV = SUMMARY_DIR / "all_results.csv"
OUTPUT_PNG = SUMMARY_DIR / "boxplot_10seed_by_target.png"
OUTPUT_PDF = SUMMARY_DIR / "boxplot_10seed_by_target.pdf"

METHODS = ["ERM", "Deep CORAL", "DANN-DG", "MixStyle", "DFDN-style", "CIS2N-style", "KG+ (Ours)"]
LABELS = ["ERM", "CORAL", "DANN", "MixStyle", "DFDN", "CIS2N", "KG+"]
TASKS = [
    ("S1_S2_to_S3", "Unknown S3", "unknown_S3", (60, 102)),
    ("S1_S3_to_S2", "Unknown S2", "unknown_S2", (60, 102)),
    ("S2_S3_to_S1", "Unknown S1", "unknown_S1", (0, 102)),
]


def load_values() -> dict[tuple[str, str], list[float]]:
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            values[(row["method"], row["task"])].append(float(row["accuracy"]) * 100.0)
    for method in METHODS:
        for task, _, _, _ in TASKS:
            n = len(values[(method, task)])
            if n != 10:
                raise RuntimeError(f"Expected 10 values for {method}, {task}; found {n}.")
    return values


def set_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "font.size": 10,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def draw_boxplot(data: list[list[float]], title: str, output_stem: str, y_limits: tuple[int, int]) -> None:
    """Save one high-resolution PNG and one vector PDF."""
    fig, axis = plt.subplots(figsize=(6.15, 4.5))
    bp = axis.boxplot(
        data,
        widths=0.58,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "^", "markerfacecolor": "#19a354", "markeredgecolor": "#19a354", "markersize": 6},
        medianprops={"color": "#d94841", "linewidth": 1.1},
        boxprops={"edgecolor": "#2f59ff", "linewidth": 1.0},
        whiskerprops={"color": "#2f59ff", "linewidth": 0.9},
        capprops={"color": "#2f59ff", "linewidth": 0.9},
        flierprops={"marker": "o", "markerfacecolor": "none", "markeredgecolor": "#2f59ff", "markersize": 4},
    )
    for idx, box in enumerate(bp["boxes"]):
        box.set_facecolor("#ffffff" if idx < len(METHODS) - 1 else "#f3eaff")

    axis.set_title(title, pad=9, fontsize=13)
    axis.set_xticks(range(1, len(LABELS) + 1), LABELS)
    axis.set_xlabel("Methods", fontsize=11)
    axis.set_ylabel("Accuracy (%)", fontsize=11)
    axis.set_ylim(*y_limits)
    axis.set_yticks(np.arange(((y_limits[0] + 9) // 10) * 10, y_limits[1] + 1, 10))
    axis.grid(axis="y", color="#d9d9d9", linestyle="--", linewidth=0.6)
    axis.tick_params(axis="both", direction="in", length=3.5, width=0.6)
    axis.set_axisbelow(True)
    fig.tight_layout()
    png_path = SUMMARY_DIR / f"{output_stem}.png"
    pdf_path = SUMMARY_DIR / f"{output_stem}.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def main() -> None:
    values = load_values()
    set_publication_style()

    # Four independent figures requested for the paper: three target conditions
    # plus the seed-wise average over all three conditions.
    for task, title, stem, y_limits in TASKS:
        draw_boxplot([values[(method, task)] for method in METHODS], title, f"boxplot_10seed_{stem}", y_limits)

    mean_data: list[list[float]] = []
    for method in METHODS:
        per_seed = [np.mean([values[(method, task)][idx] for task, _, _, _ in TASKS]) for idx in range(10)]
        mean_data.append(per_seed)
    draw_boxplot(mean_data, "Average over S1, S2 and S3", "boxplot_10seed_overall_average", (45, 102))

    # Keep the existing three-panel overview as a convenient supplementary figure.
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55), sharey=True)

    for axis, (task, title, _, _) in zip(axes, TASKS):
        data = [values[(method, task)] for method in METHODS]
        bp = axis.boxplot(
            data,
            widths=0.58,
            patch_artist=True,
            showmeans=True,
            meanprops={"marker": "^", "markerfacecolor": "#19a354", "markeredgecolor": "#19a354", "markersize": 5},
            medianprops={"color": "#d94841", "linewidth": 1.05},
            boxprops={"edgecolor": "#2f59ff", "linewidth": 0.9},
            whiskerprops={"color": "#2f59ff", "linewidth": 0.85},
            capprops={"color": "#2f59ff", "linewidth": 0.85},
            flierprops={"marker": "o", "markerfacecolor": "none", "markeredgecolor": "#2f59ff", "markersize": 3},
        )
        for idx, box in enumerate(bp["boxes"]):
            box.set_facecolor("#ffffff" if idx < len(METHODS) - 1 else "#f3eaff")

        axis.set_title(title, pad=7, fontsize=11)
        axis.set_xticks(range(1, len(LABELS) + 1), LABELS, rotation=0)
        axis.set_ylim(0, 102)
        axis.set_yticks(np.arange(0, 101, 20))
        axis.grid(axis="y", color="#d9d9d9", linestyle="--", linewidth=0.55)
        axis.tick_params(axis="both", direction="in", length=3, width=0.55)
        axis.set_axisbelow(True)

    axes[0].set_ylabel("Accuracy (%)", fontsize=11)
    fig.text(0.5, 0.015, "Methods", ha="center", fontsize=11)
    fig.text(0.5, 0.965, "10-seed comparison (mean marker: ▲)", ha="center", fontsize=11)
    fig.tight_layout(rect=(0.015, 0.06, 0.995, 0.94), w_pad=0.55)
    fig.savefig(OUTPUT_PNG, dpi=400, bbox_inches="tight")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
