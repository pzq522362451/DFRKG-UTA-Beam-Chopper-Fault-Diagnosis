"""Summarise and plot R2 source-CoT budget results."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "cot_study_seed53"


def main() -> None:
    with (OUT / "r2_cot_budget_results.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    budgets = sorted({int(row["budget_per_source_class"]) for row in rows})
    targets = ("S1", "S2", "S3")
    values = {(int(row["budget_per_source_class"]), row["target"]): 100 * float(row["accuracy"]) for row in rows}
    summary = []
    for budget in budgets:
        row = {"budget_per_source_class": budget, "total_source_cot_per_task": budget * 16}
        scores = []
        for target in targets:
            row[target] = values[(budget, target)]
            scores.append(row[target])
        row["mean"] = float(np.mean(scores))
        summary.append(row)
    with (OUT / "r2_cot_budget_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
        writer.writeheader(); writer.writerows(summary)
    # Compact single-column paper panel, following the thin-line/marker style.
    fig, axis = plt.subplots(figsize=(3.5, 2.7))
    colors = {"S1": "#2F63A3", "S2": "#D38A10", "S3": "#5B9E54", "Mean": "#333333"}
    markers = {"S1": "o", "S2": "^", "S3": "s", "Mean": "D"}
    for target in targets:
        axis.plot(budgets, [values[(budget, target)] for budget in budgets], marker=markers[target], linewidth=1.15,
                  markersize=4.2, markeredgewidth=0.55, label=target, color=colors[target])
    axis.plot(budgets, [row["mean"] for row in summary], marker=markers["Mean"], linewidth=1.35, markersize=4.4,
              markeredgewidth=0.55, label="Mean", color=colors["Mean"])
    axis.set_xscale("log")
    axis.set_xticks(budgets); axis.set_xticklabels([str(budget) for budget in budgets], fontsize=8)
    axis.minorticks_off()
    axis.set_xlabel("CoT samples per source condition and class", fontsize=8, labelpad=3)
    axis.set_ylabel("Target accuracy (%)", fontsize=8, labelpad=3)
    axis.set_title("Effect of CoT supervision budget", fontsize=9, pad=4)
    axis.set_ylim(93.8, 100.15)
    axis.tick_params(axis="both", labelsize=8, length=3, width=0.65)
    axis.grid(axis="both", linestyle="-", linewidth=0.35, alpha=0.35, color="#9EA3A8")
    for spine in axis.spines.values():
        spine.set_linewidth(0.7); spine.set_color("#555555")
    axis.legend(frameon=False, ncol=2, fontsize=7, loc="lower left", handlelength=1.8,
                columnspacing=0.9, borderaxespad=0.3)
    fig.tight_layout(pad=0.45)
    fig.savefig(OUT / "r2_cot_budget_accuracy_curve.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / "r2_cot_budget_accuracy_curve.pdf", bbox_inches="tight")
    plt.close(fig)
    print(OUT / "r2_cot_budget_summary.csv")


if __name__ == "__main__":
    main()
