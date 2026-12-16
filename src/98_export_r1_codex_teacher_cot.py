"""Export original Codex/GPT source-CoT text and matched waveforms for R1."""
from __future__ import annotations

import csv
import importlib
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
cfg = importlib.import_module("00_frkg_config")
source_train = importlib.import_module("07_train_frkg_reasoning_dg")
OUT = ROOT / "outputs" / "cot_study_seed53" / "r1_codex_teacher_cot"


def load_signal(condition: str, code: str, name: str, source_index: int) -> np.ndarray:
    """Read the current-workspace processed array; archived chains retain an old PC path."""
    with cfg.processed_path(code, name, condition, "test", "R01").open("rb") as handle:
        samples = np.asarray(source_train.NumpyCompatUnpickler(handle).load(), dtype=np.float32)
    return samples[int(source_index)]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for condition in cfg.CONDITIONS:
        source = ROOT / f"LLM_Reasoning_{condition}_R01" / "CH1" / "test_reasoning_chains.jsonl"
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        for class_index, (code, name) in enumerate(cfg.FAULTS):
            row = next(item for item in rows if int(item["class_index"]) == class_index)
            stem = f"{condition}_{class_index:02d}_{code}"
            cot_path = OUT / f"{stem}_teacher_cot.txt"
            cot_path.write_text(row["reasoning_chain"], encoding="utf-8")
            signal = load_signal(condition, code, name, int(row["source_index"]))
            fig, axes = plt.subplots(signal.shape[0], 1, figsize=(8.0, 5.0), sharex=True)
            for channel, axis in enumerate(np.atleast_1d(axes)):
                axis.plot(signal[channel], color="#4C78A8", linewidth=0.75)
                axis.set_ylabel(f"Ch {channel + 1}", fontsize=8)
                axis.grid(alpha=0.18, linewidth=0.4)
            axes[0].set_title(f"Source waveform | {condition} | {code}", fontsize=11)
            axes[-1].set_xlabel("Sample index", fontsize=9)
            fig.tight_layout()
            fig.savefig(OUT / f"{stem}_waveform.png", dpi=400)
            fig.savefig(OUT / f"{stem}_waveform.pdf")
            plt.close(fig)
            records.append({"condition": condition, "class_index": class_index, "class_code": code,
                            "class_name": name, "source_index": int(row["source_index"]),
                            "sample_pkl": row["sample_pkl"], "teacher_cot_txt": cot_path.name,
                            "waveform_png": f"{stem}_waveform.png", "split": "source_test"})
    with (OUT / "r1_teacher_cot_index.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader(); writer.writerows(records)
    (OUT / "README.txt").write_text(
        "R1 source-supervised CoT evidence. Each .txt is the original Codex/GPT reasoning chain; "
        "each waveform is the matched source-test vibration sample. Target-domain data are not used.\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(OUT), "cases": len(records)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
