"""Create a manuscript-ready qualitative R3 Teacher–Student CoT comparison from the rating workbook."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
PAIR_DIR = ROOT / "outputs" / "cot_study_seed53" / "r3_blind_human_evaluation"
WORKBOOK = PAIR_DIR / "r3_teacher_student_rendered_rating.xlsx"
OUT_PNG = PAIR_DIR / "r3_teacher_student_cot_alignment.png"
OUT_PDF = PAIR_DIR / "r3_teacher_student_cot_alignment.pdf"
# One held-out source sample for each task, selected for complete
# phenomenon-mechanism-class agreement with its reference Teacher path.
PAIR_IDS = [2, 12, 24]  # B-4/S3 target, E-3/S2 target, L-2/S1 target


def cjk_wrap(text: str, width: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return "\n".join(text[i : i + width] for i in range(0, len(text), width))


def shorten(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit].rstrip("，；。 ") + ("…" if len(text) > limit else "")


def teacher_layers(text: str) -> list[tuple[str, str]]:
    stats = re.search(r"统计特征分析：(.*?)(?=2\.\s*1024点波形分析)", text, re.S)
    evidence = re.search(r"1024点波形分析：(.*?)(?=。对应可审计证据节点)", text, re.S)
    path = re.search(r"物理现象是(.*?)，其候选机理为(.*?)。", text, re.S)
    diagnosis = re.search(r"教师结论为(.*?)。", text, re.S)
    return [
        ("1  信号统计", shorten(stats.group(1) if stats else "未提取", 84)),
        ("2  证据描述", shorten(evidence.group(1) if evidence else "未提取", 92)),
        ("3  现象 → 机理", shorten(f"{path.group(1)} → {path.group(2)}" if path else "未提取", 86)),
        ("4  诊断类别", diagnosis.group(1) if diagnosis else "未提取"),
    ]


def student_layers(text: str) -> list[tuple[str, str]]:
    lines = {int(match.group(1)): match.group(2).strip() for match in re.finditer(r"(?m)^([1-5])\.\s*(.*)$", text)}
    def concise(value: str, prefixes: tuple[str, ...], limit: int) -> str:
        for prefix in prefixes:
            value = value.replace(prefix, "")
        value = re.sub(r"\[[^\]]+\]", "", value)  # node IDs remain in the workbook audit column
        return shorten(value, limit)
    evidence = concise(lines.get(2, "未提取"), ("Student证据：",), 104)
    phenomenon = concise(lines.get(3, "未提取"), ("Student预测现象：",), 72)
    mechanism = concise(lines.get(4, "未提取"), ("Student预测机理：",), 72)
    diagnosis = concise(lines.get(5, "未提取"), ("Student诊断：",), 72)
    return [
        ("1  信号统计", concise(lines.get(1, "未提取"), ("信号统计：",), 86)),
        ("2  Student证据", evidence),
        ("3  Student路径", f"现象：{phenomenon}\n机理：{mechanism}"),
        ("4  Student诊断", diagnosis),
    ]


def draw_panel(ax, title: str, layers: list[tuple[str, str]], palette: dict, chinese: FontProperties, case_note: str = "") -> None:
    ax.set_axis_off()
    outer = FancyBboxPatch((0.01, 0.01), 0.98, 0.98, transform=ax.transAxes, boxstyle="round,pad=0.012,rounding_size=0.018",
                           facecolor=palette["panel"], edgecolor=palette["edge"], linewidth=1.0)
    ax.add_patch(outer)
    ax.text(0.04, 0.955, title, transform=ax.transAxes, va="top", fontsize=9.6, fontweight="bold", color=palette["title"], fontproperties=chinese)
    if case_note:
        ax.text(0.04, 0.905, case_note, transform=ax.transAxes, va="top", fontsize=6.7, color="#4B5563", fontproperties=chinese)
    y_positions = [0.72, 0.51, 0.30, 0.09]
    for index, ((layer_name, value), y) in enumerate(zip(layers, y_positions)):
        card = FancyBboxPatch((0.045, y), 0.91, 0.145, transform=ax.transAxes, boxstyle="round,pad=0.010,rounding_size=0.012",
                              facecolor="white", edgecolor=palette["edge"], linewidth=0.65)
        ax.add_patch(card)
        ax.text(0.065, y + 0.118, layer_name, transform=ax.transAxes, va="top", fontsize=7.4, fontweight="bold", color=palette["title"], fontproperties=chinese)
        ax.text(0.065, y + 0.078, cjk_wrap(value, 43), transform=ax.transAxes, va="top", fontsize=6.05,
                color="#1F2937", fontproperties=chinese, linespacing=1.10, clip_on=True)
        if index < len(layers) - 1:
            ax.add_patch(FancyArrowPatch((0.50, y - 0.015), (0.50, y - 0.055), transform=ax.transAxes,
                                         arrowstyle="-|>", mutation_scale=9, linewidth=0.75, color=palette["arrow"]))


def main() -> None:
    data = pd.read_excel(WORKBOOK, header=3)
    selected = data.set_index("Pair ID").loc[PAIR_IDS].reset_index()
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    chinese = FontProperties(fname=str(font_path)) if font_path.exists() else FontProperties()
    fig = plt.figure(figsize=(13.2, 11.3), facecolor="white")
    grid = fig.add_gridspec(3, 2, left=0.045, right=0.985, top=0.925, bottom=0.07, hspace=0.15, wspace=0.055)
    fig.suptitle("Qualitative alignment of Teacher and Student structured CoTs", fontsize=15, fontweight="bold", y=0.975)
    fig.text(0.5, 0.946, "Illustrative held-out source examples with matched phenomenon–mechanism–class paths", ha="center", fontsize=8.4, color="#4B5563")
    teacher_palette = {"panel": "#F4F8FD", "edge": "#85A7CC", "title": "#1C5A94", "arrow": "#4784BE"}
    student_palette = {"panel": "#FFFAF0", "edge": "#D3A756", "title": "#986515", "arrow": "#C48621"}
    for row_index, (_, row) in enumerate(selected.iterrows()):
        case_note = f"Case {row_index + 1}  |  {row['Task']}  |  target: {row['Target']}  |  source test class: {row['Source class']}"
        left = fig.add_subplot(grid[row_index, 0])
        right = fig.add_subplot(grid[row_index, 1])
        draw_panel(left, "A. Codex/GPT Teacher CoT", teacher_layers(str(row["text_A_teacher_cot"])), teacher_palette, chinese, case_note)
        draw_panel(right, "B. KG+ Student CoT", student_layers(str(row["text_B_student_rendered_cot"])), student_palette, chinese)
    fig.text(0.5, 0.031,
             "Illustrative cases cover all tasks and have matched phenomenon–mechanism–class paths. "
             "A is the label-derived source Teacher chain.",
             ha="center", va="bottom", fontsize=7.0, color="#505050")
    fig.text(0.5, 0.015,
             "B is rendered from Student node probabilities and deterministic signal statistics; the frozen Qwen renderer sees neither labels nor target-domain signals.",
             ha="center", va="bottom", fontsize=7.0, color="#505050")
    fig.savefig(OUT_PNG, dpi=600)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f"Saved: {OUT_PNG}\nSaved: {OUT_PDF}")


if __name__ == "__main__":
    main()
