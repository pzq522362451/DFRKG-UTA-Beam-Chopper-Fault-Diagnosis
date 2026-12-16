from __future__ import annotations

import argparse
import importlib
import json
import pickle

import numpy as np

cfg = importlib.import_module("00_frkg_config")

PROMPT_HEAD = """你是一名旋转机械与斩波器轴承振动故障诊断专家。
这里的斩波器是由电机驱动旋转叶片的机械斩波器，诊断对象是HRB 30207圆锥滚子轴承，不是电力电子DC-DC斩波电路。
下面提供同一个振动加速度测量通道中的10个时域样本。每个样本包含RMS、Kurtosis、P2P、真实标签，以及20 kHz采样下连续的1024个幅值（约0.0512 s）。

请同时结合1024点序列的波形起伏、峰值突变、冲击间隔、冲击簇、幅值调制、局部畸变与非平稳现象，以及统计特征，为每个样本生成独立的物理诊断推理。

候选类别：{class_names}。

【强制原则】
每个样本必须完全独立、自给自足，不得跨样本比较。不得仅凭RMS或Kurtosis确定类别，不得忽略原始序列，不得虚构FFT、频谱、转频、啮合频率、边带、包络谱或阶次分析。证据不足时须明确说明不确定性，不得为了迎合标签虚构波形特征。

请严格输出10个样本：
样本 01：
<think>
1. 统计特征分析：分析RMS、Kurtosis和P2P。
2. 1024点波形分析：分析冲击、尖峰、调制、畸变和非平稳性。
3. 物理故障推演：结合正常滚动接触、外圈固定位置点蚀/剥落/裂纹、滚动体点蚀/剥落随转动进入负载区产生的冲击与调制，以及保持架断裂导致的约束失效、滑移或间歇碰摩解释原因。
4. 诊断结论：说明证据如何支持真实标签并指出不确定性。
</think>
A: 故障名称

以下是本批数据：
"""

TARGET_PROMPT_HEAD = """你是一名旋转机械与斩波器轴承振动故障诊断专家。
这里的斩波器是由电机驱动旋转叶片的机械斩波器，诊断对象是HRB 30207圆锥滚子轴承。
下面提供同一个振动加速度测量通道中的10个目标域时域样本。真实标签已严格隐藏；不得索取、猜测隐藏字段或引用答案文件。

候选类别：{class_names}。

请仅依据给定统计量和1024点序列，为每个样本独立输出信号证据、物理推演和预测结论，并明确不确定性。不得虚构FFT、包络谱、转频、边带或阶次分析。
以下是本批目标域数据：
"""


def features(signal: np.ndarray) -> tuple[float, float, float]:
    mean, std = float(signal.mean()), float(signal.std())
    rms = float(np.sqrt(np.mean(signal * signal)))
    kurtosis = float(np.mean(((signal - mean) / (std + 1e-12)) ** 4))
    return rms, kurtosis, float(np.ptp(signal))


def main() -> None:
    ap = argparse.ArgumentParser(description="为LLM_Batches中的CH1-CH4生成10样本Prompt。")
    ap.add_argument("--condition", default="S3", choices=cfg.CONDITIONS)
    ap.add_argument("--repeat", default="R01")
    ap.add_argument("--channels", nargs="+", default=["CH1"], help="FRKG默认只需CH1；可传CH1 CH2 CH3 CH4。")
    ap.add_argument("--decimal-places", type=int, default=4)
    ap.add_argument("--domain-role", choices=["source", "target"], default="source", help="source可包含教师答案；target强制隐藏真实标签并写入独立Prompt。")
    args = ap.parse_args()
    channels = [channel.upper() for channel in args.channels]
    if any(channel not in set(cfg.CHANNELS) for channel in channels):
        raise ValueError(f"channels只能是{cfg.CHANNELS}。")
    batch_root = cfg.BATCH_ROOT / f"LLM_Batches_{args.condition}_{args.repeat}"
    manifest = json.loads((batch_root / "manifest.json").read_text(encoding="utf-8"))
    class_names = "、".join(f"{code}（{name}）" for code, name in cfg.FAULTS)
    prompt_count = sample_entries = 0
    for split in ("train", "test"):
        for class_dir in sorted((batch_root / split).glob("class_*")):
            answers = json.loads((class_dir / "answers.json").read_text(encoding="utf-8"))
            for batch_dir in sorted(class_dir.glob("batch_*")):
                metadata = json.loads((batch_dir / "metadata.json").read_text(encoding="utf-8"))
                for channel in channels:
                    channel_dir = batch_dir / "channels" / channel
                    signals = []
                    for sample_id in metadata["sample_ids"]:
                        with (channel_dir / f"{sample_id}.pkl").open("rb") as handle:
                            signals.append(np.asarray(pickle.load(handle), np.float32))
                    batch = np.stack(signals)
                    if batch.shape != (manifest["samples_per_batch"], cfg.WINDOW_SIZE):
                        raise ValueError(f"单通道Batch形状错误：{channel_dir} -> {batch.shape}")
                    text = (PROMPT_HEAD if args.domain_role == "source" else TARGET_PROMPT_HEAD).format(class_names=class_names)
                    rpm = cfg.CONDITION_RPM[args.condition]
                    text += (
                        f"\n【数据集划分】{split}\n【工况】{args.condition}={rpm} r/min，{cfg.LOAD_DESCRIPTION}，{cfg.PRESSURE_DESCRIPTION}\n"
                        f"【当前通道】{channel}\n【通道说明】{cfg.CHANNEL_DESCRIPTION}。\n"
                        "本Prompt只分析该通道，不得声称观察到其他通道，也不得虚构传感器安装方位。\n\n"
                    )
                    for local_index, (signal, sample_id) in enumerate(zip(batch, metadata["sample_ids"]), 1):
                        rms, kurtosis, p2p = features(signal)
                        values = " ".join(f"{value:.{args.decimal_places}f}" for value in signal)
                        text += (
                            f"【样本 {local_index:02d}（样本ID：{sample_id}，原{split}索引：{metadata['source_indices'][local_index - 1]}）】\n"
                            f"- 样本文件：{sample_id}.pkl\n- 通道：{channel}\n"
                            f"- 特征：RMS={rms:.6f}, Kurtosis={kurtosis:.6f}, P2P={p2p:.6f}\n"
                            f"- 真实标签：{answers[sample_id]['class_name'] if args.domain_role == 'source' else '[MASKED_TARGET_LABEL]'}\n- 1024点序列：[{values}]\n\n"
                        )
                        sample_entries += 1
                    output_name = "prompt.txt" if args.domain_role == "source" else "prompt_target_masked.txt"
                    (channel_dir / output_name).write_text(text, encoding="utf-8-sig")
                    prompt_count += 1
    report = {"condition": args.condition, "repeat": args.repeat, "domain_role": args.domain_role, "channels": channels, "prompts": prompt_count, "sample_channel_entries": sample_entries, "contains_true_label": args.domain_role == "source", "target_labels_masked": args.domain_role == "target", "shuffled": False}
    (batch_root / "Prompt生成报告.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
