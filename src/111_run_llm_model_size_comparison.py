"""Evaluate frozen local instruction LLMs as prompt-only vibration classifiers.

The prompt contains source-training feature prototypes and an unlabeled target
test signal feature card.  Target labels are used only after generation to
score accuracy.  This is a model-size efficiency baseline, not a replacement
for the raw-waveform KG+ architecture.
"""
from __future__ import annotations

import csv
import gc
import importlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
ROOT = Path(__file__).resolve().parent.parent
# Keep both model and dynamic-module caches inside the writable project tree.
os.environ["HF_HOME"] = str(ROOT / ".hf_cache")
os.environ["HF_MODULES_CACHE"] = str(ROOT / ".hf_modules_cache")
os.environ["TRANSFORMERS_CACHE"] = str(ROOT / ".hf_cache")
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

# MiniCPM3's official custom code uses the post-4.45 cache method name.
# In transformers 4.45.2 the equivalent API is get_max_length().
if not hasattr(DynamicCache, "get_max_cache_shape"):
    DynamicCache.get_max_cache_shape = DynamicCache.get_max_length

OUT = ROOT / "outputs" / "llm_model_size_comparison_seed53"
cfg = importlib.import_module("00_frkg_config")
source_train = importlib.import_module("07_train_frkg_reasoning_dg")

TASKS = [(["S1", "S2"], "S3", "S1_S2_to_S3"), (["S1", "S3"], "S2", "S1_S3_to_S2"), (["S2", "S3"], "S1", "S2_S3_to_S1")]
OURS = {"S1_S2_to_S3": "ABL10_SCREENSHOT_SOURCEZSCORE_KGPLUS_S1_S2_to_S3_E12_seed53", "S1_S3_to_S2": "ABL10_SCREENSHOT_SOURCEZSCORE_KGPLUS_S1_S3_to_S2_E12_seed53", "S2_S3_to_S1": "ABL10_SCREENSHOT_SOURCEZSCORE_KGPLUS_S2_S3_to_S1_E12_seed53"}
MODELS = [
    {"name": "Qwen2.5-1.5B", "path": ROOT / "local_models" / "Qwen2.5-1.5B-Instruct", "params_b": 1.54, "batch_size": 12, "trust_remote_code": False},
    {"name": "MiniCPM3-4B", "path": ROOT / "local_models" / "MiniCPM3-4B", "params_b": 4.00, "batch_size": 6, "trust_remote_code": True},
    {"name": "Qwen2.5-7B", "path": ROOT / "local_models" / "Qwen2.5-7B-Instruct", "params_b": 7.61, "batch_size": 6, "trust_remote_code": False},
]
FEATURE_NAMES = ("RMS", "STD", "Kurtosis", "Crest", "P2P", "SpectralCentroid", "SpectralEntropy")
LABELS = [code for code, _ in cfg.FAULTS]


def feature_card(x: np.ndarray) -> np.ndarray:
    """Seven deterministic time/frequency statistics; shape (N, 7)."""
    x = x.astype(np.float32, copy=False)
    centered = x - x.mean(axis=-1, keepdims=True)
    rms_channel = np.sqrt(np.mean(x * x, axis=-1) + 1e-12)
    std_channel = np.sqrt(np.mean(centered * centered, axis=-1) + 1e-12)
    kurtosis = np.mean(centered ** 4, axis=-1) / (std_channel ** 4 + 1e-12)
    crest = np.max(np.abs(x), axis=-1) / (rms_channel + 1e-12)
    p2p = np.ptp(x, axis=-1)
    power = np.abs(np.fft.rfft(centered, axis=-1)) ** 2
    power[..., 0] = 0
    bins = np.linspace(0, 1, power.shape[-1], dtype=np.float32)
    total = power.sum(axis=-1) + 1e-12
    centroid = (power * bins).sum(axis=-1) / total
    distribution = power / total[..., None]
    entropy = -(distribution * np.log(distribution + 1e-12)).sum(axis=-1) / np.log(power.shape[-1])
    return np.stack([rms_channel.mean(1), std_channel.mean(1), kurtosis.mean(1), crest.mean(1), p2p.mean(1), centroid.mean(1), entropy.mean(1)], axis=1)


def cache_task(sources: list[str], target: str, tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache = OUT / "feature_cache" / f"{tag}.npz"; cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        data = np.load(cache); return data["prototypes"], data["mean"], data["std"], data["target_features"], data["target_y"]
    source_x, source_y, _ = source_train.load_arrays("train", sources, ["R01"])
    target_x, target_y, _ = source_train.load_arrays("test", [target], ["R01"])
    source_features = feature_card(source_x); target_features = feature_card(target_x)
    mean, std = source_features.mean(0), source_features.std(0).clip(1e-6)
    source_z, target_z = (source_features - mean) / std, (target_features - mean) / std
    prototypes = np.stack([source_z[source_y == label].mean(0) for label in range(len(LABELS))])
    np.savez_compressed(cache, prototypes=prototypes, mean=mean, std=std, target_features=target_z, target_y=target_y)
    return prototypes, mean, std, target_z, target_y


def number_line(values: np.ndarray) -> str:
    return ", ".join(f"{name}={value:+.2f}" for name, value in zip(FEATURE_NAMES, values))


def prompt_for(prototypes: np.ndarray, target_feature: np.ndarray) -> str:
    prototype_text = "\n".join(f"{label}: {number_line(prototypes[index])}" for index, label in enumerate(LABELS))
    return (
        "You are a deterministic bearing-fault classifier. Domain shift is present. "
        "Use only the source-domain prototypes and the target signal feature card below. "
        "The feature values are source-standardized; higher/lower values are relative to the source training distribution.\n\n"
        f"Allowed labels: {', '.join(LABELS)}\n"
        "Source-domain class prototypes:\n" + prototype_text + "\n\n"
        "Unlabelled target signal:\n" + number_line(target_feature) + "\n\n"
        "Return exactly one item in this form and nothing else: LABEL=<one allowed label>."
    )


def parse_label(response: str) -> int:
    match = re.search(r"LABEL\s*[:=]\s*(B-4|D-4|E-3|J-5|K-1|L-2|A|F)\b", response.upper())
    if not match: return -1
    return LABELS.index(match.group(1))


def existing_records(path: Path) -> list[dict[str, str]]:
    if not path.exists(): return []
    with path.open(encoding="utf-8-sig", newline="") as handle: return list(csv.DictReader(handle))


def run_llm(model_spec: dict, tag: str, prototypes: np.ndarray, target_features: np.ndarray, target_y: np.ndarray) -> tuple[float, float, Path]:
    model_name = model_spec["name"]; pred_path = OUT / "predictions" / f"{model_name}_{tag}.csv"; pred_path.parent.mkdir(parents=True, exist_ok=True)
    previous = existing_records(pred_path)
    if len(previous) == len(target_y):
        pred = np.asarray([int(row["prediction"]) for row in previous]); return float((pred == target_y).mean()), float(previous[0].get("latency_sec_per_sample", "nan")), pred_path
    if previous: pred_path.unlink()
    if not model_spec["path"].exists(): raise FileNotFoundError(model_spec["path"])
    tokenizer = AutoTokenizer.from_pretrained(model_spec["path"], trust_remote_code=model_spec["trust_remote_code"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_spec["path"], torch_dtype=torch.float16, trust_remote_code=model_spec["trust_remote_code"], low_cpu_mem_usage=True).to("cuda").eval()
    prompts = [prompt_for(prototypes, item) for item in target_features]
    records=[]; start=time.perf_counter(); batch_size=model_spec["batch_size"]
    for begin in range(0, len(prompts), batch_size):
        text = prompts[begin:begin + batch_size]
        messages = [[{"role":"user", "content": item}] for item in text]
        try: rendered = [tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True) for message in messages]
        except (AttributeError, ValueError): rendered = text
        inputs = tokenizer(rendered, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        with torch.inference_mode(): output = model.generate(**inputs, max_new_tokens=10, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        generated = tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for offset, response in enumerate(generated): records.append({"sample_index":begin + offset,"prediction":parse_label(response),"true_index":int(target_y[begin + offset]),"response":response})
        if (begin // batch_size + 1) % 20 == 0 or begin + batch_size >= len(prompts): print(f"LLM_PROGRESS model={model_name} task={tag} samples={len(records)}/{len(prompts)}", flush=True)
    elapsed=time.perf_counter() - start; latency=elapsed / len(records)
    for row in records: row["latency_sec_per_sample"] = f"{latency:.8f}"
    with pred_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer=csv.DictWriter(handle, fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
    pred=np.asarray([int(row["prediction"]) for row in records]); del model; gc.collect(); torch.cuda.empty_cache()
    return float((pred == target_y).mean()), latency, pred_path


def ours_rows() -> list[dict]:
    rows=[]
    for sources, target, tag in TASKS:
        metric_path=cfg.RUN_ROOT / OURS[tag] / f"infer_{'+'.join(sources)}_to_{target}_R01" / "metrics.json"; metric=json.loads(metric_path.read_text(encoding="utf-8"))
        state=torch.load(cfg.RUN_ROOT / OURS[tag] / "best_model.pt", map_location="cpu", weights_only=False)
        params=sum(value.numel() for value in state["model"].values() if torch.is_tensor(value)) / 1e9
        rows.append({"model":"KG+ (Ours)","params_b":params,"target":target,"task":tag,"accuracy":metric["accuracy"],"latency_sec_per_sample":np.nan,"protocol":"raw-waveform KG+; target labels used only for metrics"})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows=ours_rows()
    for model_spec in MODELS:
        for sources, target, tag in TASKS:
            prototypes, _, _, test_feature, target_y = cache_task(sources, target, tag)
            accuracy, latency, _ = run_llm(model_spec, tag, prototypes, test_feature, target_y)
            rows.append({"model":model_spec["name"],"params_b":model_spec["params_b"],"target":target,"task":tag,"accuracy":accuracy,"latency_sec_per_sample":latency,"protocol":"frozen prompt-only LLM; source prototypes + target feature card; target labels metrics-only"})
            with (OUT / "llm_model_size_results.json").open("w",encoding="utf-8") as handle: json.dump(rows,handle,ensure_ascii=False,indent=2)
            with (OUT / "llm_model_size_results.csv").open("w",encoding="utf-8-sig",newline="") as handle:
                writer=csv.DictWriter(handle,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
            print(f"MODEL_TASK_COMPLETE model={model_spec['name']} task={tag} accuracy={accuracy:.4f} latency={latency:.4f}", flush=True)
    print(json.dumps({"status":"complete","output":str(OUT),"rows":len(rows)},ensure_ascii=False))


if __name__ == "__main__": main()
