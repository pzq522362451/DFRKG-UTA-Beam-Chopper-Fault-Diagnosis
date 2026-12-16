from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
cfg = importlib.import_module("00_frkg_config")

TASKS = [
    ("S1_S2_to_S3", ["S1", "S2"], "S3"),
    ("S1_S3_to_S2", ["S1", "S3"], "S2"),
    ("S2_S3_to_S1", ["S2", "S3"], "S1"),
]

BASELINES = [
    ("ERM", "19_compare_ERM.py"),
    ("Deep CORAL", "20_compare_CORAL.py"),
    ("DANN-DG", "21_compare_DANN.py"),
    ("MixStyle", "22_compare_MixStyle.py"),
    ("DFDN-style", "23_compare_DFDN_style.py"),
    ("CIS2N-style", "24_compare_CIS2N_style.py"),
]


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Clean 20-seed comparison: original DG baselines versus masked-target Think-EMA KG+"
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 62)))
    p.add_argument("--prefix", default="CMP20_CLEAN_SOURCEZSCORE")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--source-epochs", type=int, default=12)
    p.add_argument("--teacher-epochs", type=int, default=12)
    return p.parse_args()


def call(command: list[str | Path], retries: int = 3) -> None:
    """Run one GPU child process; retry only transient Windows/CUDA child failures."""
    rendered = [str(value) for value in command]
    for attempt in range(1, retries + 1):
        print(f"RUN attempt={attempt}/{retries}", " ".join(rendered), flush=True)
        result = subprocess.run(rendered)
        if result.returncode == 0:
            return
        if attempt == retries:
            raise subprocess.CalledProcessError(result.returncode, rendered)
        print(
            f"Transient child failure (exit={result.returncode}); retrying in 5 seconds.",
            flush=True,
        )
        time.sleep(5)


def valid_metrics(path: Path) -> bool:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        return all(math.isfinite(float(result[key])) for key in ("accuracy", "macro_f1"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def infer(run_name: str, sources: list[str], target: str) -> Path:
    metric = (
        cfg.RUN_ROOT
        / run_name
        / f"infer_{'+'.join(sources)}_to_{target}_R01"
        / "metrics.json"
    )
    if not valid_metrics(metric):
        call(
            [
                sys.executable,
                ROOT / "08_infer_frkg_reasoning_dg.py",
                "--run-name",
                run_name,
                "--target-condition",
                target,
                "--repeat",
                "R01",
                "--limit-per-class",
                "999999",
                "--batch-size",
                "256",
            ]
        )
    return metric


def run_baseline(
    method: str,
    script: str,
    tag: str,
    sources: list[str],
    target: str,
    seed: int,
    run_prefix: str,
    epochs: int,
    batch_size: int,
) -> tuple[str, Path]:
    safe = method.replace(" ", "_").replace("-", "_")
    run_name = f"{run_prefix}_{safe}_{tag}_seed{seed}"
    metric = cfg.RUN_ROOT / run_name / "target_metrics.json"
    if not valid_metrics(metric):
        call(
            [
                sys.executable,
                ROOT / script,
                "--source-conditions",
                *sources,
                "--target-condition",
                target,
                "--run-name",
                run_name,
                "--epochs",
                str(epochs),
                "--batch-size",
                str(batch_size),
                "--seed",
                str(seed),
                "--normalization",
                "source_zscore",
            ]
        )
    return run_name, metric


def run_ours(
    tag: str,
    sources: list[str],
    target: str,
    seed: int,
    run_prefix: str,
    source_epochs: int,
    teacher_epochs: int,
    batch_size: int,
) -> tuple[str, Path]:
    source = f"{run_prefix}_OURS_KG_SOURCE_{tag}_E{source_epochs}_seed{seed}"
    if not (cfg.RUN_ROOT / source / "best_model.pt").exists():
        call(
            [
                sys.executable,
                ROOT / "07_train_frkg_reasoning_dg.py",
                "--source-conditions",
                *sources,
                "--target-condition",
                target,
                "--graph-name",
                tag,
                "--run-name",
                source,
                "--variant",
                "hybrid_cnn_frkg",
                "--hybrid-graph-mode",
                "dynamic_frkg",
                "--hybrid-final-mode",
                "reason",
                "--epochs",
                str(source_epochs),
                "--batch-size",
                str(batch_size),
                "--seed",
                str(seed),
                "--hybrid-stage1-epochs",
                "3",
                "--normalization",
                "source_zscore",
                "--amplitude-scale-min",
                ".35",
                "--amplitude-scale-max",
                "1.25",
                "--graph-speed-warp",
                ".55",
                "--signal-mixstyle",
                "--mixstyle-p",
                ".5",
                "--mixstyle-alpha",
                ".1",
                "--lambda-reason",
                ".15",
                "--lambda-path",
                ".1",
                "--lambda-ri",
                "0",
                "--top-k-feature",
                "8",
                "--retrieval-warmup-fraction",
                ".2",
                "--global-feature-residual",
                ".15",
                "--max-reasoning-residual",
                ".10",
                "--lambda-branch",
                ".10",
                "--reasoning-supervision",
                "structured",
                "--lambda-subgraph",
                ".03",
                "--lambda-retrieval-separation",
                ".03",
                "--lambda-retrieval-diversity",
                ".03",
                "--lambda-retrieval-sparsity",
                ".001",
            ]
        )

    mix = f"{run_prefix}_OURS_KG_MIX_{tag}_E6_seed{seed}"
    if not (cfg.RUN_ROOT / mix / "best_model.pt").exists():
        call(
            [
                sys.executable,
                ROOT / "76_train_masked_target_mixstyle.py",
                "--init-run",
                source,
                "--run-name",
                mix,
                "--target-condition",
                target,
                "--epochs",
                "6",
                "--batch-size",
                str(batch_size),
                "--seed",
                str(seed),
                "--mixstyle-p",
                "1",
                "--mixstyle-alpha",
                ".1",
                "--target-style-strength",
                ".25",
                "--lambda-information",
                "0",
                "--lambda-coral",
                ".1",
                "--lambda-pseudo",
                "0",
                "--source-speed-warp",
                ".55",
            ]
        )

    self_train = f"{run_prefix}_OURS_KG_SELF_{tag}_E2_seed{seed}"
    if not (cfg.RUN_ROOT / self_train / "best_model.pt").exists():
        call(
            [
                sys.executable,
                ROOT / "80_train_masked_prototype_selftrain.py",
                "--init-run",
                mix,
                "--run-name",
                self_train,
                "--target-condition",
                target,
                "--epochs",
                "2",
                "--batch-size",
                str(batch_size),
                "--keep-fraction",
                ".5",
                "--lambda-pseudo",
                ".1",
                "--lambda-coral",
                ".05",
                "--seed",
                str(seed),
            ]
        )

    final = f"{run_prefix}_OURS_KG_{tag}_E{teacher_epochs}_seed{seed}"
    if not (cfg.RUN_ROOT / final / "best_model.pt").exists():
        call(
            [
                sys.executable,
                ROOT / "84_train_masked_think_teacher.py",
                "--init-run",
                self_train,
                "--run-name",
                final,
                "--target-condition",
                target,
                "--epochs",
                str(teacher_epochs),
                "--batch-size",
                str(batch_size),
                "--seed",
                str(seed),
                "--ema-decay",
                ".995",
            ]
        )
    return final, infer(final, sources, target)


def build_row(
    method: str,
    access: str,
    tag: str,
    target: str,
    seed: int,
    run_name: str,
    metric_path: Path,
) -> dict[str, object]:
    metric = json.loads(metric_path.read_text(encoding="utf-8"))
    return {
        "method": method,
        "target_access": access,
        "task": tag,
        "target": target,
        "seed": seed,
        "run_name": run_name,
        "accuracy": metric["accuracy"],
        "macro_f1": metric["macro_f1"],
        "normalization": metric.get("normalization"),
        "target_labels_used_for_metrics_only": metric.get(
            "target_labels_used_for_metrics_only", True
        ),
    }


def write_summary(output: Path, rows: list[dict[str, object]]) -> None:
    fields = list(rows[0].keys())
    with (output / "all_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "all_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = []
    for method in sorted({str(row["method"]) for row in rows}):
        for tag, _, _ in TASKS:
            selected = [row for row in rows if row["method"] == method and row["task"] == tag]
            if not selected:
                continue
            summary.append(
                {
                    "method": method,
                    "target_access": selected[0]["target_access"],
                    "task": tag,
                    "n": len(selected),
                    "accuracy_mean": statistics.mean(float(row["accuracy"]) for row in selected),
                    "accuracy_std": statistics.stdev(float(row["accuracy"]) for row in selected)
                    if len(selected) > 1
                    else 0.0,
                    "macro_f1_mean": statistics.mean(float(row["macro_f1"]) for row in selected),
                    "macro_f1_std": statistics.stdev(float(row["macro_f1"]) for row in selected)
                    if len(selected) > 1
                    else 0.0,
                }
            )
    (output / "mean_std_by_task.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    overall = []
    for method in sorted({str(row["method"]) for row in rows}):
        selected = [row for row in rows if row["method"] == method]
        overall.append(
            {
                "method": method,
                "target_access": selected[0]["target_access"],
                "n": len(selected),
                "accuracy_mean": statistics.mean(float(row["accuracy"]) for row in selected),
                "accuracy_std": statistics.stdev(float(row["accuracy"]) for row in selected)
                if len(selected) > 1
                else 0.0,
                "macro_f1_mean": statistics.mean(float(row["macro_f1"]) for row in selected),
                "macro_f1_std": statistics.stdev(float(row["macro_f1"]) for row in selected)
                if len(selected) > 1
                else 0.0,
            }
        )
    (output / "mean_std_overall.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    a = args()
    output = cfg.RUN_ROOT / f"{a.prefix}_SUMMARY"
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "seeds": a.seeds,
        "normalization": "source_zscore",
        "baseline_protocol": "Original source-only DG implementations; no Think or knowledge graph.",
        "ours_protocol": "Masked target unlabeled adaptation with source Think, dynamic knowledge graph, and EMA teacher; target labels and target Think are masked.",
        "target_label_rule": "All methods use target labels for final metrics only.",
        "source_epochs": a.source_epochs,
        "teacher_epochs": a.teacher_epochs,
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows: list[dict[str, object]] = []
    total = len(a.seeds) * len(TASKS) * (len(BASELINES) + 1)
    done = 0
    for seed in a.seeds:
        for tag, sources, target in TASKS:
            for method, script in BASELINES:
                run_name, metric = run_baseline(
                    method,
                    script,
                    tag,
                    sources,
                    target,
                    seed,
                    a.prefix,
                    a.source_epochs,
                    a.batch_size,
                )
                rows.append(build_row(method, "source-only", tag, target, seed, run_name, metric))
                done += 1
                print(f"PROGRESS {done}/{total}: {method} {tag} seed={seed}", flush=True)

            run_name, metric = run_ours(
                tag,
                sources,
                target,
                seed,
                a.prefix,
                a.source_epochs,
                a.teacher_epochs,
                a.batch_size,
            )
            rows.append(build_row("KG+ (Ours)", "masked-target unlabeled", tag, target, seed, run_name, metric))
            done += 1
            print(f"PROGRESS {done}/{total}: KG+ (Ours) {tag} seed={seed}", flush=True)
            write_summary(output, rows)

    write_summary(output, rows)
    print(json.dumps({"status": "complete", "output": str(output)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
