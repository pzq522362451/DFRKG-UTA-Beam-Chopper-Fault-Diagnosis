from __future__ import annotations

import argparse
import importlib
import json
import pickle
from pathlib import Path

import numpy as np

cfg = importlib.import_module("00_frkg_config")


FAULT_REASONING = {
    "A": ("stable_vibration", "healthy_contact", "平稳振动且无明显局部冲击", "正常滚动接触"),
    "B-4": ("fixed_localized_impact", "localized_outer_race_contact", "固定位置局部冲击", "外圈局部接触刚度突变"),
    "D-4": ("extended_fixed_impact", "extended_outer_race_material_loss", "固定位置持续强冲击", "外圈大范围材料缺失形成固定圈宽区剥落接触"),
    "E-3": ("crack_induced_impact", "outer_race_crack", "裂纹接触冲击并伴随局部刚度突变", "外圈裂纹引起的局部刚度变化"),
    "F": ("distributed_moving_impacts", "rolling_element_distributed_pitting", "滚动体多点冲击形成移动多点冲击", "滚动体多点材料缺失造成多点点蚀接触"),
    "J-5": ("moving_contact_impact", "rolling_element_localized_pitting", "移动接触冲击并可能出现冲击幅值调制", "滚动体单点材料缺失造成局部点蚀接触"),
    "K-1": ("moving_contact_impact", "rolling_element_material_loss", "移动接触冲击并可能出现冲击幅值调制", "滚动体局部剥落随滚动体移动进入负载区"),
    "L-2": ("cage_instability", "cage_fracture_interaction", "保持架不稳定引起间歇碰摩或滑移碰撞", "保持架断裂导致约束失效与滚动体运动异常"),
}


def statistics(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, np.float64)
    mean = float(x.mean())
    centered = x - mean
    std = float(centered.std()) + 1e-12
    rms = float(np.sqrt(np.mean(x * x)))
    kurtosis = float(np.mean((centered / std) ** 4))
    p2p = float(np.ptp(x))
    crest = float(np.max(np.abs(x)) / (rms + 1e-12))
    threshold = float(np.median(np.abs(centered)) + 4.0 * np.median(np.abs(np.abs(centered) - np.median(np.abs(centered)))))
    transient_density = float(np.mean(np.abs(centered) > max(threshold, 1e-12)))
    segments = np.array_split(x, 8)
    segment_rms = np.asarray([np.sqrt(np.mean(s * s)) for s in segments])
    segment_cv = float(segment_rms.std() / (segment_rms.mean() + 1e-12))
    env = np.abs(centered)
    env_cv = float(env.std() / (env.mean() + 1e-12))
    ac = np.correlate(centered, centered, mode="full")[len(x) - 1 :]
    ac = ac / (ac[0] + 1e-12)
    periodicity = float(np.max(ac[20:401])) if len(ac) > 400 else 0.0
    return {"rms": rms, "kurtosis": kurtosis, "p2p": p2p, "crest": crest, "transient_density": transient_density, "segment_cv": segment_cv, "env_cv": env_cv, "periodicity": periodicity}


def evidence_text(s: dict[str, float]) -> tuple[str, str]:
    evidence = []
    nodes = []
    if s["kurtosis"] >= 4.5 or s["crest"] >= 5.0:
        evidence.append("峭度升高且尖峰较突出，表现出脉冲性增强和局部冲击")
        nodes += ["kurtosis_high", "impulsive_event"]
    elif s["kurtosis"] >= 3.2 or s["crest"] >= 3.8:
        evidence.append("可见一定尖峰和局部冲击，但脉冲性为中等")
        nodes.append("impulsive_event")
    else:
        evidence.append("峭度和峰值因子未呈现单一强判据，时域证据较弱")
        nodes.append("weak_time_domain_evidence")
    if s["segment_cv"] >= 0.22:
        evidence.append("分段RMS变化明显，存在非平稳和局部能量变化")
        nodes.append("nonstationarity")
    if s["env_cv"] >= 0.9:
        evidence.append("绝对幅值起伏较强，存在幅值调制或包络起伏迹象")
        nodes.append("amplitude_modulation")
    if s["periodicity"] >= 0.30:
        evidence.append("自相关在非零延迟处存在重复模式，支持重复冲击但不能替代频谱证据")
        nodes.append("periodic_pattern")
    if s["rms"] < 0.02 and s["p2p"] < 0.2 and s["kurtosis"] < 3.5 and s["crest"] < 3.5 and s["segment_cv"] < 0.22:
        evidence.append("整体呈低能量和平稳低幅特征")
        nodes.append("stable_low_energy")
    return "；".join(evidence), "、".join(dict.fromkeys(nodes))


def render(sample_no: int, sample_id: str, code: str, name: str, x: np.ndarray) -> str:
    s = statistics(x)
    evidence, nodes = evidence_text(s)
    _, _, phenomenon, mechanism = FAULT_REASONING[code]
    uncertainty = "由于仅使用0.0512 s单通道时域片段，结论仍存在工况噪声、传递路径和短窗随机冲击带来的不确定性。"
    return (
        f"样本 {sample_no:02d}：\n<think>\n"
        f"1. 统计特征分析：RMS={s['rms']:.6f}，Kurtosis={s['kurtosis']:.6f}，P2P={s['p2p']:.6f}，峰值因子={s['crest']:.4f}。\n"
        f"2. 1024点波形分析：{evidence}。对应可审计证据节点为{nodes}；未使用或虚构FFT、包络谱、转频及阶次信息。\n"
        f"3. 物理故障推演：当前域教师标签对应的物理现象是{phenomenon}，其候选机理为{mechanism}。该机理与上述时域证据共同构成监督路径，但标签本身不作为部署阶段的信号输入。\n"
        f"4. 诊断结论：综合统计量、局部波形和轴承接触机理，教师结论为{name}。{uncertainty}\n"
        f"</think>\nA: {name}\n"
    )


def generate(condition: str, repeat: str, channel: str, overwrite: bool) -> dict:
    root = cfg.BATCH_ROOT / f"LLM_Batches_{condition}_{repeat}"
    written = skipped = samples = 0
    for split in ("train", "test"):
        for class_dir in sorted((root / split).glob("class_*")):
            answers = json.loads((class_dir / "answers.json").read_text(encoding="utf-8"))
            for batch_dir in sorted(class_dir.glob("batch_*")):
                metadata = json.loads((batch_dir / "metadata.json").read_text(encoding="utf-8"))
                channel_dir = batch_dir / "channels" / channel
                output = channel_dir / "推理链.txt"
                if output.exists() and output.stat().st_size and not overwrite:
                    skipped += 1
                    continue
                blocks = []
                for local_no, sample_id in enumerate(metadata["sample_ids"], 1):
                    with (channel_dir / f"{sample_id}.pkl").open("rb") as handle:
                        signal = np.asarray(pickle.load(handle), np.float32)
                    answer = answers[sample_id]
                    blocks.append(render(local_no, sample_id, answer["class_code"], answer["class_name"], signal))
                    samples += 1
                output.write_text("\n".join(blocks), encoding="utf-8-sig")
                written += 1
    return {"condition": condition, "repeat": repeat, "channel": channel, "files_written": written, "files_skipped": skipped, "samples_written": samples, "generator": "Codex-authored auditable signal-rationale generator", "uses_domain_label_as_teacher": True, "domain_role_is_selected_later": True}


def main() -> None:
    ap = argparse.ArgumentParser(description="由Codex设计的可审计规则为Source样本生成与原流程兼容的推理链.txt")
    ap.add_argument("--conditions", nargs="+", default=["S1", "S2"], choices=cfg.CONDITIONS)
    ap.add_argument("--repeat", default="R01")
    ap.add_argument("--channel", default="CH1", choices=cfg.CHANNELS)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--domain-role", choices=["source", "target"], default="source")
    args = ap.parse_args()
    if args.domain_role == "target":
        raise RuntimeError("Target域禁止生成带教师答案的推理链；请使用02_按通道生成斩波器数据的Prompt.py --domain-role target生成标签已Mask的预测Prompt。")
    reports = [generate(c, args.repeat, args.channel, args.overwrite) for c in args.conditions]
    report_path = cfg.PROJECT_ROOT / "Codex推理链生成报告.json"
    report_path.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
