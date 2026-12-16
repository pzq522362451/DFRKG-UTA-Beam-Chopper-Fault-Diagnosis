"""Create the compact public demonstration assets from a local full dataset.

The public repository ships only the resulting files under ``data/demo`` and
``artifacts/demo_graph``.  This helper is retained for traceability; it is not
required to run the released demonstration.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np


FAULTS = ("A", "B-4", "D-4", "E-3", "F", "J-5", "K-1", "L-2")
CONDITIONS = ("S1", "S2", "S3")


def load_windows(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        data = np.asarray(pickle.load(handle), dtype=np.float32)
    if data.ndim != 3 or data.shape[1:] != (4, 1024):
        raise ValueError(f"Unexpected window shape {data.shape}: {path}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--windows-per-class", type=int, default=2)
    args = parser.parse_args()

    source = args.source_root.resolve()
    output = args.output_root.resolve()
    data_dir = output / "data" / "demo"
    graph_dir = output / "artifacts" / "demo_graph"
    data_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    arrays, labels, conditions, split = [], [], [], []
    for condition in CONDITIONS:
        for label, code in enumerate(FAULTS):
            for partition in ("train", "test"):
                pkl_path = source / "Processed_Datasets" / code / f"{code}{condition}L3P1R01" / "zd" / f"{partition}.pkl"
                windows = load_windows(pkl_path)[: args.windows_per_class]
                arrays.append(windows)
                labels.extend([label] * len(windows))
                conditions.extend([condition] * len(windows))
                split.extend([partition] * len(windows))

    np.savez_compressed(
        data_dir / "beam_chopper_demo.npz",
        x=np.concatenate(arrays, axis=0),
        y=np.asarray(labels, dtype=np.int64),
        condition=np.asarray(conditions),
        split=np.asarray(split),
    )
    metadata = {
        "description": "Compact demonstration subset of processed multichannel vibration windows.",
        "shape_per_window": [4, 1024],
        "sampling_rate_hz": 20000,
        "conditions": {"S1": 200, "S2": 400, "S3": 600},
        "fault_classes": list(FAULTS),
        "windows_per_class_per_split": args.windows_per_class,
        "note": "This is not the full experimental dataset and must not be used to reproduce reported statistics.",
    }
    (data_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    structured = source / "frkg_v2_artifacts" / "structured" / "S1_R01" / "train_structured.jsonl"
    selected = structured.read_text(encoding="utf-8").splitlines()[:8]
    (graph_dir / "sample_structured_cot.jsonl").write_text("\n".join(selected) + "\n", encoding="utf-8")
    graph_source = source / "frkg_v2_artifacts" / "graphs" / "S1_S2_to_S3"
    for filename in ("node_table.json", "edge_table.json", "graph_config.json"):
        shutil.copy2(graph_source / filename, graph_dir / filename)


if __name__ == "__main__":
    main()
