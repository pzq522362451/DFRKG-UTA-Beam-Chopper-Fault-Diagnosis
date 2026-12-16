"""Run the ten staged ablations shown in the paper table for seeds 42--51.

All target labels remain metric-only.  The runner is restart-safe: completed
stages and metric rows are reused on a subsequent invocation.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
cfg = importlib.import_module("00_frkg_config")
PREFIX = "ABL10_SCREENSHOT_SOURCEZSCORE"
TASKS = [
    (["S1", "S2"], "S3", "S1_S2_to_S3"),
    (["S1", "S3"], "S2", "S1_S3_to_S2"),
    (["S2", "S3"], "S1", "S2_S3_to_S1"),
]
METHODS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "KG-", "KG+ (Ours)"]
TITLES = {
    "A0": "Plain CNN",
    "A1": "Source-only Think-FRKG",
    "A2": "+ hard-example/source-DG training",
    "A3": "+ amplitude scaling and random time warp",
    "A4": "+ masked-target pair MixStyle",
    "A5": "+ confidence filtering and CORAL",
    "A6": "+ balanced prototype self-training",
    "A7": "+ masked-target Think-EMA teacher (8 epochs)",
    "KG-": "A7 without knowledge graph",
    "KG+ (Ours)": "Complete Think-EMA knowledge-graph method (12 epochs)",
}


def call(command: list[str | Path], retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        print(f"RUN attempt={attempt}/{retries}", " ".join(map(str, command)), flush=True)
        result = subprocess.run([str(item) for item in command], check=False)
        if result.returncode == 0:
            return
        if attempt == retries:
            raise subprocess.CalledProcessError(result.returncode, command)
        time.sleep(5)


def run_dir(name: str) -> Path:
    return cfg.RUN_ROOT / name


def trained(name: str) -> bool:
    return (run_dir(name) / "best_model.pt").exists()


def inference_metric(name: str, sources: list[str], target: str) -> Path:
    metric = run_dir(name) / f"infer_{'+'.join(sources)}_to_{target}_R01" / "metrics.json"
    if not metric.exists():
        call([
            sys.executable, ROOT / "08_infer_frkg_reasoning_dg.py", "--run-name", name,
            "--target-condition", target, "--repeat", "R01", "--limit-per-class", "999999",
            "--batch-size", "256",
        ])
    return metric


def source_run(code: str, sources: list[str], target: str, tag: str, seed: int) -> str:
    name = f"{PREFIX}_{code}_SOURCE_{tag}_E12_seed{seed}"
    if trained(name):
        return name
    graph_mode = "no_frkg" if code == "KGMINUS" else "dynamic_frkg"
    command: list[str | Path] = [
        sys.executable, ROOT / "07_train_frkg_reasoning_dg.py", "--source-conditions", *sources,
        "--target-condition", target, "--graph-name", tag, "--run-name", name,
        "--variant", "hybrid_cnn_frkg", "--hybrid-graph-mode", graph_mode,
        "--hybrid-final-mode", "reason", "--epochs", "12", "--batch-size", "128",
        "--seed", str(seed), "--hybrid-stage1-epochs", "3", "--normalization", "source_zscore",
        "--lambda-reason", ".15", "--lambda-path", ".1", "--lambda-ri", "0",
        "--top-k-feature", "8", "--retrieval-warmup-fraction", ".2",
        "--global-feature-residual", ".15", "--max-reasoning-residual", ".10",
        "--lambda-branch", ".10", "--reasoning-supervision", "structured",
        "--lambda-subgraph", ".03" if code != "KGMINUS" else "0",
        "--lambda-retrieval-separation", ".03" if code != "KGMINUS" else "0",
        "--lambda-retrieval-diversity", ".03" if code != "KGMINUS" else "0",
        "--lambda-retrieval-sparsity", ".001" if code != "KGMINUS" else "0",
    ]
    if code == "A2":
        command += ["--hard-example-gamma", "2", "--class-dro-eta", ".01"]
    if code in {"A3", "KGMINUS"}:
        command += ["--amplitude-scale-min", ".35", "--amplitude-scale-max", "1.25", "--graph-speed-warp", ".55"]
    call(command)
    return name


def mix_run(code: str, init_run: str, target: str, tag: str, seed: int, coral: bool) -> str:
    name = f"{PREFIX}_{code}_MIX_{tag}_E6_seed{seed}"
    if not trained(name):
        call([
            sys.executable, ROOT / "76_train_masked_target_mixstyle.py", "--init-run", init_run,
            "--run-name", name, "--target-condition", target, "--epochs", "6", "--batch-size", "128",
            "--seed", str(seed), "--mixstyle-p", "1", "--mixstyle-alpha", ".1",
            "--target-style-strength", ".25", "--lambda-information", "0",
            "--lambda-coral", ".1" if coral else "0", "--lambda-pseudo", ".1" if coral else "0",
            "--pseudo-threshold", ".9", "--source-speed-warp", ".55",
        ])
    return name


def self_run(init_run: str, target: str, tag: str, seed: int, code: str = "A6") -> str:
    name = f"{PREFIX}_{code}_SELF_{tag}_E2_seed{seed}"
    if not trained(name):
        call([
            sys.executable, ROOT / "80_train_masked_prototype_selftrain.py", "--init-run", init_run,
            "--run-name", name, "--target-condition", target, "--epochs", "2", "--batch-size", "128",
            "--keep-fraction", ".5", "--lambda-pseudo", ".1", "--lambda-coral", ".05", "--seed", str(seed),
        ])
    return name


def teacher_run(code: str, init_run: str, target: str, tag: str, seed: int, epochs: int) -> str:
    name = f"{PREFIX}_{code}_{tag}_E{epochs}_seed{seed}"
    if not trained(name):
        call([
            sys.executable, ROOT / "84_train_masked_think_teacher.py", "--init-run", init_run,
            "--run-name", name, "--target-condition", target, "--epochs", str(epochs),
            "--batch-size", "128", "--seed", str(seed), "--ema-decay", ".995",
        ])
    return name


def plain_cnn(sources: list[str], target: str, tag: str, seed: int) -> tuple[str, Path]:
    name = f"{PREFIX}_A0_{tag}_E12_seed{seed}"
    metric = run_dir(name) / "target_metrics.json"
    if not metric.exists():
        call([
            sys.executable, ROOT / "19_compare_ERM.py", "--source-conditions", *sources,
            "--target-condition", target, "--run-name", name, "--epochs", "12", "--batch-size", "128",
            "--seed", str(seed), "--normalization", "source_zscore",
        ])
    return name, metric


def append_row(rows: list[dict[str, object]], code: str, seed: int, tag: str, target: str, name: str, metric_path: Path) -> None:
    metric = json.loads(metric_path.read_text(encoding="utf-8"))
    rows.append({
        "code": code, "title": TITLES[code], "seed": seed, "task": tag, "target": target,
        "run_name": name, "accuracy": metric["accuracy"], "macro_f1": metric["macro_f1"],
        "normalization": metric.get("normalization", "source_zscore"),
        "target_labels_used_for_metrics_only": True,
    })


def write_outputs(rows: list[dict[str, object]], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "all_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "all_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    summary = []
    for code in METHODS:
        selected = [row for row in rows if row["code"] == code]
        accuracy = [float(row["accuracy"]) for row in selected]
        summary.append({"code": code, "title": TITLES[code], "n": len(selected),
                        "accuracy_mean": statistics.mean(accuracy),
                        "accuracy_std": statistics.stdev(accuracy) if len(accuracy) > 1 else 0.0})
    (output / "mean_std_overall.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def load_existing_rows(output: Path) -> list[dict[str, object]]:
    path = output / "all_results.csv"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="10-seed staged A0--A7, KG-/KG+ ablation")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    args = parser.parse_args()
    output = cfg.RUN_ROOT / f"{PREFIX}_SUMMARY"
    rows: list[dict[str, object]] = load_existing_rows(output)
    expected_total = len(rows) + len(args.seeds) * len(TASKS) * len(METHODS)
    existing = {(int(row["seed"]), row["task"], row["code"]) for row in rows}
    for seed in args.seeds:
        for sources, target, tag in TASKS:
            a0, a0_metric = plain_cnn(sources, target, tag, seed)
            a1 = source_run("A1", sources, target, tag, seed)
            a2 = source_run("A2", sources, target, tag, seed)
            a3 = source_run("A3", sources, target, tag, seed)
            a4 = mix_run("A4", a3, target, tag, seed, coral=False)
            a5 = mix_run("A5", a4, target, tag, seed, coral=True)
            a6 = self_run(a5, target, tag, seed)
            a7 = teacher_run("A7", a6, target, tag, seed, epochs=8)
            kg_minus_source = source_run("KGMINUS", sources, target, tag, seed)
            kg_minus_mix = mix_run("KGMINUS", kg_minus_source, target, tag, seed, coral=True)
            kg_minus_self = self_run(kg_minus_mix, target, tag, seed, code="KGMINUS")
            kg_minus = teacher_run("KGMINUS", kg_minus_self, target, tag, seed, epochs=8)
            kg_plus = teacher_run("KGPLUS", a6, target, tag, seed, epochs=12)
            named = {"A0": (a0, a0_metric), "A1": (a1, inference_metric(a1, sources, target)),
                     "A2": (a2, inference_metric(a2, sources, target)), "A3": (a3, inference_metric(a3, sources, target)),
                     "A4": (a4, inference_metric(a4, sources, target)), "A5": (a5, inference_metric(a5, sources, target)),
                     "A6": (a6, inference_metric(a6, sources, target)), "A7": (a7, inference_metric(a7, sources, target)),
                     "KG-": (kg_minus, inference_metric(kg_minus, sources, target)),
                     "KG+ (Ours)": (kg_plus, inference_metric(kg_plus, sources, target))}
            for code in METHODS:
                if (seed, tag, code) not in existing:
                    append_row(rows, code, seed, tag, target, *named[code])
            write_outputs(rows, output)
            print(f"PROGRESS {len(rows)}/{expected_total}: seed={seed} {tag}", flush=True)
    print(json.dumps({"status": "complete", "output": str(output)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
