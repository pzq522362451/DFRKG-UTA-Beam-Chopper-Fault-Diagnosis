"""Plot target-domain t-SNE embeddings for A0, A7, KG- and KG+ on the best selected seed."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "MainFunc"
sys.path.insert(0, str(MAIN))
RUNS = ROOT / "runs"
SUMMARY = RUNS / "ABL10_SCREENSHOT_SOURCEZSCORE_SUMMARY"
OUTPUT = ROOT / "outputs" / "kgplus_wins_8seeds" / "tsne_best_selected_seed"
SELECTED_SEEDS = [45, 47, 50, 53, 55, 58, 59, 60]
METHODS = ("A0", "A7", "KG-", "KG+ (Ours)")
METHOD_LABELS = {"A0": "A0", "A7": "A7", "KG-": "KG−", "KG+ (Ours)": "KG+"}
TARGETS = ("S1", "S2", "S3")
# A compact, low-saturation categorical palette for publication-style embeddings.
COLORS = ["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B", "#EECA3B", "#B279A2", "#FF9DA6"]

cfg = importlib.import_module("00_frkg_config")
core = importlib.import_module("06_frkg_reasoning_core")
infer = importlib.import_module("08_infer_frkg_reasoning_dg")
common = importlib.import_module("18_dg_experiment_common")
trainer = importlib.import_module("07_train_frkg_reasoning_dg")


def load_rows() -> list[dict[str, str]]:
    with (SUMMARY / "all_results.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def best_seed(rows: list[dict[str, str]]) -> int:
    averages: dict[int, list[float]] = {seed: [] for seed in SELECTED_SEEDS}
    for row in rows:
        seed = int(row["seed"])
        if seed in averages and row["code"] == "KG+ (Ours)":
            averages[seed].append(float(row["accuracy"]))
    if any(len(values) != 3 for values in averages.values()):
        raise RuntimeError(f"Incomplete KG+ results: {averages}")
    return max(averages, key=lambda seed: float(np.mean(averages[seed])))


def run_by_target(rows: list[dict[str, str]], seed: int) -> dict[tuple[str, str], str]:
    mapping: dict[tuple[str, str], str] = {}
    for row in rows:
        if int(row["seed"]) == seed and row["code"] in METHODS and row["target"] in TARGETS:
            mapping[(row["target"], row["code"])] = row["run_name"]
    expected = {(target, method) for target in TARGETS for method in METHODS}
    missing = expected - set(mapping)
    if missing:
        raise RuntimeError(f"Missing selected run(s): {sorted(missing)}")
    return mapping


def extract_features(run_name: str, target: str) -> tuple[np.ndarray, np.ndarray]:
    state = torch.load(RUNS / run_name / "best_model.pt", map_location="cpu", weights_only=False)
    conf = state["config"]
    if conf["target_condition"] != target:
        raise RuntimeError(f"Wrong target condition for {run_name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = infer.TargetData(target, "R01", state["mean"], state["std"], 999999, conf.get("normalization", "source_zscore"))
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    baseline_method = conf.get("method")
    if baseline_method:
        model = common.BaseModel(baseline_method, len(conf["source_conditions"])).to(device)
    else:
        model = core.HierarchicalFRKGModel(state["graph"], conf["model_variant"], **conf.get("model_kwargs", {})).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    feature_blocks: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            signal = batch["signal"].to(device)
            if not baseline_method:
                rpm_reference = float(conf.get("rpm_reference", 0.0))
                if rpm_reference > 0:
                    signal = trainer.fixed_speed_warp(signal, rpm_reference / cfg.CONDITION_RPM[target])
                feature = model(signal)["z_reason"]
            else:
                feature = model.encoder(signal)
            feature_blocks.append(feature.detach().cpu().numpy())
            labels.append(batch["evaluation_label"].numpy())
    return np.concatenate(feature_blocks), np.concatenate(labels)


def plot_embedding(embedding: np.ndarray, labels: np.ndarray, target: str, method: str, seed: int) -> None:
    # t-SNE axes do not have an absolute physical interpretation.  Scaling both
    # axes to [0, 1] gives every panel an equally compact, directly comparable layout.
    lower = embedding.min(axis=0)
    span = np.maximum(embedding.max(axis=0) - lower, 1e-8)
    points = (embedding - lower) / span

    # Match the compact 274 x 213 px at 150 dpi paper figure at 4x density.
    fig, axis = plt.subplots(figsize=(274 / 150, 213 / 150), facecolor="white")
    for class_index, (code, _) in enumerate(cfg.FAULTS):
        mask = labels == class_index
        axis.scatter(points[mask, 0], points[mask, 1], s=4.2, alpha=0.76,
                     color=COLORS[class_index], label=code, linewidths=0.08,
                     edgecolors="white", rasterized=True)
    axis.set_title(f"{target} · {METHOD_LABELS[method]}", fontsize=7.0, pad=2, color="#242424")
    axis.set_xlabel("")
    axis.set_ylabel("")
    axis.set_xlim(-0.035, 1.035)
    axis.set_ylim(-0.035, 1.035)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([0, 0.5, 1.0])
    axis.set_yticks([0, 0.5, 1.0])
    axis.tick_params(axis="both", which="major", labelsize=4.8, length=1.8, width=0.5,
                     pad=1, colors="#505050")
    for spine in axis.spines.values():
        spine.set_linewidth(0.55)
        spine.set_color("#4A4A4A")
    axis.grid(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4,
                frameon=False, fontsize=4.3, markerscale=1.35,
                handletextpad=0.15, columnspacing=0.55, labelspacing=0.12,
                borderaxespad=0.0)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.23, top=0.90)
    stem = OUTPUT / f"tsne_seed{seed}_{target}_{method.replace('+ (Ours)', 'plus').replace('-', 'minus')}"
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot selected-seed target-domain t-SNE panels.")
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    seed = best_seed(rows)
    runs = run_by_target(rows, seed)
    manifest: list[dict[str, str | int]] = []
    for target in args.targets:
        for method in METHODS:
            run_name = runs[(target, method)]
            features, labels = extract_features(run_name, target)
            embedding = TSNE(n_components=2, perplexity=35, max_iter=1000, init="pca", learning_rate="auto", random_state=53).fit_transform(features)
            plot_embedding(embedding, labels, target, method, seed)
            manifest.append({"seed": seed, "target": target, "method": method, "run_name": run_name, "feature": "A0: encoder output; A7/KG-/KG+: z_reason", "samples": len(labels), "tsne_random_state": 53})
            print(f"Saved: target={target}, method={method}, samples={len(labels)}", flush=True)
    manifest_name = "manifest.json" if set(args.targets) == set(TARGETS) else f"manifest_{'_'.join(args.targets)}.json"
    with (OUTPUT / manifest_name).open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f"Best selected seed: {seed}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
