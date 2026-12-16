"""Create the main R1 signal-to-Codex/GPT-CoT visualisation figure."""
from __future__ import annotations

import importlib
import json
import re
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent.parent
cfg = importlib.import_module("00_frkg_config")
source_train = importlib.import_module("07_train_frkg_reasoning_dg")
OUT = ROOT / "outputs" / "cot_study_seed53" / "r1_codex_teacher_cot"
CLASSES = [1, 4, 7]  # fixed random draw under seed 53; kept for reproducibility
CONDITION = "S2"  # source-only demonstration condition


def load_signal(code: str, name: str, source_index: int) -> np.ndarray:
    with cfg.processed_path(code, name, CONDITION, "test", "R01").open("rb") as handle:
        samples = np.asarray(source_train.NumpyCompatUnpickler(handle).load(), dtype=np.float32)
    return samples[source_index]


def compact_cot(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    def capture(pattern: str, fallback: str) -> str:
        match = re.search(pattern, text)
        return match.group(1).strip() if match else fallback
    stats = capture(r"统计特征分析：(.*?)(?=2\.\s*1024点波形分析)", "统计特征未提取")
    evidence = capture(r"1024点波形分析：(.*?)(?=。对应可审计证据节点)", "未提取到时域证据")
    mechanism = capture(r"物理故障推演：(.*?)(?=。该机理)", "未提取到现象—机理路径")
    diagnosis = capture(r"诊断结论：(.*?)(?=。由于|</think>)", "未提取到诊断结论")
    # Chinese text does not contain the whitespace that textwrap normally uses.
    # Make a compact, line-bounded figure excerpt while retaining the complete
    # Codex/GPT chain in the accompanying .txt artefact.
    def excerpt(value: str, limit: int = 72) -> str:
        value = value.strip()
        return value[:limit].rstrip("，；。 ") + ("…" if len(value) > limit else "")

    def cjk_wrap(value: str, width: int = 35) -> str:
        return "\n".join(value[start : start + width] for start in range(0, len(value), width))

    items = [
        ("1. 统计", excerpt(stats)),
        ("2. 证据", excerpt(evidence)),
        ("3. 现象→机理", excerpt(mechanism)),
        ("4. 类别", excerpt(diagnosis, 54)),
    ]
    return "\n".join(f"{prefix}：{cjk_wrap(value)}" for prefix, value in items)


def main() -> None:
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    chinese = FontProperties(fname=str(font_path)) if font_path.exists() else None
    chain_path = ROOT / f"LLM_Reasoning_{CONDITION}_R01" / "CH1" / "test_reasoning_chains.jsonl"
    rows = [json.loads(line) for line in chain_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fig = plt.figure(figsize=(10.2, 8.0), facecolor="white")
    grid = fig.add_gridspec(3, 3, width_ratios=[1.0, 0.13, 1.42], hspace=0.34, wspace=0.07)
    fig.suptitle("R1: Codex/GPT Teacher CoT from Source Vibration Signals", fontsize=15, fontweight="bold", y=0.985)
    for row_index, class_index in enumerate(CLASSES):
        code, name = cfg.FAULTS[class_index]
        row = next(item for item in rows if int(item["class_index"]) == class_index)
        signal = load_signal(code, name, int(row["source_index"]))
        wave_host = fig.add_subplot(grid[row_index, 0])
        wave_host.set_axis_off()
        box = FancyBboxPatch((0, 0), 1, 1, transform=wave_host.transAxes, boxstyle="round,pad=0.012,rounding_size=0.025",
                             facecolor="#F7FAFC", edgecolor="#91A4B7", linewidth=0.9)
        wave_host.add_patch(box)
        wave_host.text(0.04, 0.93, f"{code}: {name}", transform=wave_host.transAxes, fontsize=9,
                       fontproperties=chinese, fontweight="bold", va="top")
        inner = wave_host.inset_axes([0.09, 0.14, 0.86, 0.68])
        scale = max(float(np.abs(signal).max()), 1e-7)
        for channel in range(signal.shape[0]):
            trace = signal[channel] / scale * 0.30 + (signal.shape[0] - 1 - channel)
            inner.plot(trace, color="#2F63A3", linewidth=0.55)
        inner.set_xlim(0, signal.shape[-1] - 1); inner.set_ylim(-0.45, signal.shape[0] - 0.45)
        inner.set_yticks(range(signal.shape[0])); inner.set_yticklabels([f"CH{n}" for n in range(4, 0, -1)], fontsize=6)
        inner.set_xticks([0, 512, 1023]); inner.set_xticklabels(["0", "512", "1024"], fontsize=6)
        inner.set_xlabel("Sample index", fontsize=6, labelpad=1)
        for spine in inner.spines.values(): spine.set_linewidth(0.45); spine.set_color("#AAB7C4")
        arrow_axis = fig.add_subplot(grid[row_index, 1]); arrow_axis.set_axis_off()
        arrow_axis.add_patch(FancyArrowPatch((0.05, 0.5), (0.96, 0.5), transform=arrow_axis.transAxes,
                                             arrowstyle="simple", mutation_scale=19, color="#C9861B", alpha=0.92))
        cot_axis = fig.add_subplot(grid[row_index, 2]); cot_axis.set_axis_off()
        cot_box = FancyBboxPatch((0, 0), 1, 1, transform=cot_axis.transAxes, boxstyle="round,pad=0.012,rounding_size=0.025",
                                 facecolor="#FFF9EC", edgecolor="#D7B66C", linewidth=0.9)
        cot_axis.add_patch(cot_box)
        cot_axis.text(0.03, 0.93, "Codex/GPT 教师 CoT（摘要）", transform=cot_axis.transAxes, fontsize=9,
                      fontproperties=chinese, va="top", color="#6C4C10")
        cot_axis.text(0.03, 0.83, compact_cot(row["reasoning_chain"]), transform=cot_axis.transAxes,
                      fontsize=6.6, fontproperties=chinese, va="top", linespacing=1.18, color="#262626", clip_on=True)
    fig.text(0.5, 0.012, "Source-domain supervised examples only; target-domain signals and labels are not used.",
             ha="center", fontsize=8.2, color="#555555")
    fig.savefig(OUT / "r1_codex_teacher_cot_flowchart.png", dpi=600)
    fig.savefig(OUT / "r1_codex_teacher_cot_flowchart.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
