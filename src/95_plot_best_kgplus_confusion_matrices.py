"""Export confusion matrices for the best overall KG+ seed from the 10-seed comparison."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SUMMARY = RUNS / "CMP20_CLEAN_SOURCEZSCORE_SUMMARY"
OUTPUT = ROOT / "outputs" / "10seed_method_comparison" / "confusion_matrices_best_kgplus"
METHOD = "KG+ (Ours)"
TARGETS = ("S1", "S2", "S3")


def load_best_runs() -> tuple[int, dict[str, str]]:
    with (SUMMARY / "all_results.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["method"] == METHOD]
    seed_rows: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        seed_rows.setdefault(int(row["seed"]), []).append(row)
    best_seed = max(seed_rows, key=lambda seed: np.mean([float(row["accuracy"]) for row in seed_rows[seed]]))
    run_by_target = {row["target"]: row["run_name"] for row in seed_rows[best_seed]}
    if set(run_by_target) != set(TARGETS):
        raise RuntimeError(f"Incomplete target conditions for seed {best_seed}: {run_by_target}")
    return best_seed, run_by_target


def load_metrics(run_name: str) -> dict:
    run_dir = RUNS / run_name
    infer_dirs = [item for item in run_dir.iterdir() if item.is_dir() and item.name.startswith("infer_")]
    if len(infer_dirs) != 1:
        raise RuntimeError(f"Expected one inference directory: {run_dir}")
    return json.loads((infer_dirs[0] / "metrics.json").read_text(encoding="utf-8"))


def draw(target: str, metrics: dict, seed: int) -> None:
    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    labels = [entry["code"] for entry in metrics["per_class"]]
    # Match the compact 274 x 213 px at 150 dpi paper figure at 4x density.
    fig, axis = plt.subplots(figsize=(274 / 150, 213 / 150))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.035)
    colorbar.ax.tick_params(labelsize=4.2, length=1.5, width=0.45, pad=1)
    colorbar.outline.set_linewidth(0.45)
    axis.set(
        xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
        xticklabels=labels, yticklabels=labels,
        xlabel="Predicted label", ylabel="True label",
        title=(f"{target} · Acc {metrics['accuracy'] * 100:.2f}% · "
               f"F1 {metrics['macro_f1'] * 100:.2f}%"),
    )
    axis.set_title(axis.get_title(), fontsize=6.0, pad=2)
    axis.xaxis.label.set_fontsize(5.2)
    axis.yaxis.label.set_fontsize(5.2)
    axis.xaxis.labelpad = 1.5
    axis.yaxis.labelpad = 1.5
    axis.tick_params(axis="both", labelsize=4.2, length=1.5, width=0.45, pad=1)
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for spine in axis.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("#4A4A4A")
    threshold = matrix.max() / 2.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center",
                      color="white" if matrix[row, col] > threshold else "#111827", fontsize=3.5)
    axis.set_ylim(len(labels) - 0.5, -0.5)
    fig.subplots_adjust(left=0.16, right=0.91, bottom=0.18, top=0.86)
    stem = OUTPUT / f"kgplus_best_seed{seed}_confusion_{target}"
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    seed, runs = load_best_runs()
    print(f"Best KG+ seed by 3-condition mean accuracy: {seed}")
    for target in TARGETS:
        draw(target, load_metrics(runs[target]), seed)
    print(f"Saved six files in: {OUTPUT}")


if __name__ == "__main__":
    main()
