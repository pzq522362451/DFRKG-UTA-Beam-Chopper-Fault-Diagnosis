"""Create one publication-ready Dynamic-FRKG qualitative case figure.

The target label is never supplied to the model.  It is used after inference only
to select one correctly diagnosed B-4 example whose retrieved mechanism agrees
with the source-graph mechanism, for an honest qualitative illustration.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "kgplus_best_seed50_frkg_evidence"
SCRIPT = Path(__file__).with_name("113_export_best_kgplus_frkg_evidence.py")
spec = importlib.util.spec_from_file_location("frkg_visuals", SCRIPT)
visuals = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(visuals)


def main():
    target, sources, tag = visuals.TASKS[0]  # S2+S3 -> unseen S1
    _, state, conf, model, dataset, device = visuals.load_task(target, sources, tag)
    result = visuals.evaluate(model, dataset, conf, target, device, collect=True)
    graph = state["graph"]

    # B-4 is used only as a post-inference illustrative case-selection criterion.
    b4_index = next(i for i, fault in enumerate(visuals.cfg.FAULTS) if fault[0] == "B-4")
    cases = [r for r in result["records"] if r["true"] == b4_index and r["pred"] == b4_index
             and visuals.best_path(r, graph)[-1][1] == visuals.cfg.CLASS_MECHANISM_NAMES[b4_index]]
    if not cases:
        raise RuntimeError("No correctly retrieved B-4 qualitative case was available.")
    record = max(cases, key=lambda item: item["confidence"])
    path = visuals.best_path(record, graph)
    channel = int(np.argmax(record["attention"]["channel"]))
    signal = np.asarray(record["raw"])[channel]

    evidence_names = graph["names_by_level"]["evidence"]
    evidence_attention = np.asarray(record["attention"]["feature"])
    top_indices = np.argsort(evidence_attention)[-4:][::-1]

    fig = plt.figure(figsize=(7.1, 5.15), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1, 1])

    # (a) Input signal
    ax_wave = fig.add_subplot(grid[0, 0])
    ax_wave.plot(np.arange(signal.size), signal, color="#315B8A", lw=.65)
    ax_wave.set_title("(a) Target-domain vibration signal", fontsize=9, fontweight="bold", loc="left")
    ax_wave.set_xlabel("Sample point", fontsize=7)
    ax_wave.set_ylabel("Acceleration (a.u.)", fontsize=7)
    ax_wave.tick_params(labelsize=6)
    ax_wave.grid(alpha=.22, lw=.4)
    rms = float(np.sqrt(np.mean(signal ** 2)))
    p2p = float(np.ptp(signal))
    centered = signal - signal.mean()
    kurtosis = float(np.mean(centered ** 4) / (np.mean(centered ** 2) ** 2 + 1e-12))
    ax_wave.text(.985, .95, f"CH{channel + 1}\nRMS = {rms:.3f}\nP2P = {p2p:.3f}\nKurtosis = {kurtosis:.2f}",
                 transform=ax_wave.transAxes, ha="right", va="top", fontsize=6.4,
                 bbox=dict(boxstyle="round,pad=.35", fc="white", ec="#AAB4BE", alpha=.93))

    # (b) Dynamic evidence weights
    ax_att = fig.add_subplot(grid[1, 0])
    labels = [evidence_names[i].replace("_", " ") for i in top_indices][::-1]
    values = evidence_attention[top_indices][::-1]
    bars = ax_att.barh(np.arange(len(values)), values, color="#4C78A8", alpha=.9)
    for bar, value in zip(bars, values):
        ax_att.text(value + .005, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=6.4)
    ax_att.set_yticks(np.arange(len(values)), labels, fontsize=6.8)
    ax_att.set_xlabel("Evidence attention weight", fontsize=7)
    ax_att.set_title("(b) Dynamically selected signal evidence", fontsize=9, fontweight="bold", loc="left")
    ax_att.tick_params(axis="x", labelsize=6)
    ax_att.set_xlim(0, max(values) * 1.23)
    ax_att.grid(axis="x", alpha=.2, lw=.4)

    # (c) Activated hierarchical path, with the three nodes and output in one panel.
    ax_path = fig.add_subplot(grid[:, 1])
    ys = [0.82, 0.55, 0.28]
    level_titles = ["Signal evidence", "Fault phenomenon", "Physical mechanism"]
    for (level, node, score), y, level_title in zip(path, ys, level_titles):
        ax_path.scatter(.5, y, s=1750, color=visuals.COLORS[level], edgecolor="white", linewidth=1.5, zorder=3)
        ax_path.text(.5, y + .072, level_title, ha="center", va="center", fontsize=6.6, color="#3E464D")
        ax_path.text(.5, y - .005, node.replace("_", "\n"), ha="center", va="center", fontsize=7.2,
                     color="white", fontweight="bold", zorder=4)
        ax_path.text(.5, y - .108, f"attention = {score:.3f}", ha="center", fontsize=6.2, color="#3E464D")
    for y0, y1 in zip(ys[:-1], ys[1:]):
        ax_path.annotate("", xy=(.5, y1 + .105), xytext=(.5, y0 - .12),
                         arrowprops=dict(arrowstyle="->", lw=1.9, color="#69737C"))
    ax_path.text(.5, .045, f"Prediction: B-4\nConfidence: {record['confidence']:.3f}", ha="center", va="center",
                 fontsize=8.3, fontweight="bold", color="#202428",
                 bbox=dict(boxstyle="round,pad=.42", fc="#EAF2E5", ec="#54A24B", lw=1))
    ax_path.set_title("(c) Activated Dynamic FRKG subgraph", fontsize=9, fontweight="bold", loc="left", pad=7)
    ax_path.set_xlim(0, 1); ax_path.set_ylim(0, 1); ax_path.axis("off")

    fig.suptitle("One qualitative example of dynamic FRKG reasoning (unseen S1 target sample)",
                 fontsize=10.5, fontweight="bold")
    fig.text(.5, .003, "The target label is used only after inference to select this correctly diagnosed illustrative case.",
             ha="center", fontsize=6.3, color="#555C63")
    base = OUT / "dynamic_frkg_single_case_S1_B4_best_seed50"
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved: {base}")


if __name__ == "__main__":
    main()
