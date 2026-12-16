"""Plot the retrained true-vs-randomized FRKG semantic-faithfulness control."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "kgplus_best_seed50_frkg_evidence"
TASKS = [("S1", "S2+S3", "S2_S3_to_S1"), ("S2", "S1+S3", "S1_S3_to_S2"), ("S3", "S1+S2", "S1_S2_to_S3")]


def main():
    random_path = OUT / "frkg_randomized_topology_control_seed50.csv"
    with random_path.open(encoding="utf-8-sig", newline="") as handle:
        random_rows = {row["target"]: row for row in csv.DictReader(handle)}
    rows = []
    for target, sources, tag in TASKS:
        metric = ROOT / "runs" / f"ABL10_SCREENSHOT_SOURCEZSCORE_KGPLUS_{tag}_E12_seed50" / f"infer_{sources}_to_{target}_R01" / "metrics.json"
        full = json.loads(metric.read_text(encoding="utf-8"))["accuracy"]
        shuffled = float(random_rows[target]["accuracy"])
        rows.extend([
            {"target": target, "topology": "Source-derived FRKG", "accuracy": full, "delta_vs_true_pp": 0.0, "target_labels_metric_only": True},
            {"target": target, "topology": "Randomly rewired FRKG", "accuracy": shuffled,
             "delta_vs_true_pp": 100 * (shuffled - full), "target_labels_metric_only": True},
        ])
    mean_full = float(np.mean([r["accuracy"] for r in rows if r["topology"] == "Source-derived FRKG"]))
    mean_random = float(np.mean([r["accuracy"] for r in rows if r["topology"] == "Randomly rewired FRKG"]))
    rows.extend([
        {"target": "Mean", "topology": "Source-derived FRKG", "accuracy": mean_full, "delta_vs_true_pp": 0.0, "target_labels_metric_only": True},
        {"target": "Mean", "topology": "Randomly rewired FRKG", "accuracy": mean_random,
         "delta_vs_true_pp": 100 * (mean_random - mean_full), "target_labels_metric_only": True},
    ])
    with (OUT / "frkg_semantic_faithfulness_summary_seed50.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)

    groups = ["S1", "S2", "S3", "Mean"]
    truth = [100 * next(r["accuracy"] for r in rows if r["target"] == group and r["topology"] == "Source-derived FRKG") for group in groups]
    random = [100 * next(r["accuracy"] for r in rows if r["target"] == group and r["topology"] == "Randomly rewired FRKG") for group in groups]
    x = np.arange(len(groups)); width = .34
    fig, ax = plt.subplots(figsize=(6.5, 3.45), constrained_layout=True)
    bars_true = ax.bar(x - width / 2, truth, width, color="#2F65A7", label="Source-derived FRKG")
    bars_random = ax.bar(x + width / 2, random, width, color="#B7BDC5", label="Randomly rewired FRKG")
    for bar, value in zip(bars_true, truth): ax.text(bar.get_x() + bar.get_width()/2, value + .6, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    for bar, value in zip(bars_random, random): ax.text(bar.get_x() + bar.get_width()/2, value + .6, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    for i, (a, b) in enumerate(zip(truth, random)):
        ax.annotate(f"{a-b:+.2f} pp", xy=(i, max(a, b) + 4.5), ha="center", fontsize=7.3, color="#333333")
    ax.set_xticks(x, groups, fontsize=9); ax.set_ylabel("Target accuracy (%)", fontsize=9)
    ax.set_ylim(max(0, min(random) - 9), 106.5); ax.grid(axis="y", alpha=.28, lw=.55)
    ax.set_title("Semantic faithfulness of FRKG topology (best seed 50)", fontsize=10.5, pad=6)
    ax.legend(loc="lower left", fontsize=7.6, frameon=False)
    fig.savefig(OUT / "frkg_semantic_faithfulness_best_seed50.png", dpi=600)
    fig.savefig(OUT / "frkg_semantic_faithfulness_best_seed50.pdf")
    plt.close(fig)
    print(json.dumps({"true_mean": mean_full, "random_mean": mean_random, "drop_pp": 100*(mean_full-mean_random)}, indent=2))


if __name__ == "__main__":
    main()
