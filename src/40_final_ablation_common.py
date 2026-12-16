from __future__ import annotations

import argparse
import csv
import importlib
import json
import subprocess
import sys
from pathlib import Path


TASK_ERM = {
    ("S1", "S2", "S3"): "PAPER_E50_19_compare_ERM_S1_S2_to_S3_E50",
    ("S2", "S3", "S1"): "PAPER_E50_19_compare_ERM_S2_S3_to_S1_E50",
    ("S1", "S3", "S2"): "PAPER_E50_19_compare_ERM_S1_S3_to_S2_E50",
}

SPECS = {
    "A0": {"title": "Plain CNN", "backend": "plaincnn"},
    "A1": {"title": "Strong CNN (ERM)", "backend": "erm"},
    "A2": {"title": "Strong CNN + Transformer (no LoRA, no Think)", "graph_mode": "no_frkg", "disable_lora": True, "reasoning_supervision": "none"},
    "A3": {"title": "Strong CNN + Transformer + LoRA (no Think)", "graph_mode": "no_frkg", "reasoning_supervision": "none"},
    "A4": {"title": "+ Source-supervised Reasoning Distillation, no FRKG", "graph_mode": "no_frkg", "lambda_reason": .15},
    "A5": {"title": "+ Fixed FRKG", "graph_mode": "full", "lambda_reason": .15, "lambda_path": .10},
    "A6": {"title": "+ Dynamic FRKG, no anti-collapse", "graph_mode": "dynamic_frkg", "lambda_reason": .15, "lambda_path": .10, "anti": False},
    "A7": {"title": "+ Dynamic FRKG, no path supervision", "graph_mode": "dynamic_frkg", "lambda_reason": .15, "lambda_path": 0.0, "anti": True},
    # 最终方法只保留已由受控实验支持的模块。RI在当前数据上降低平均精度，
    # 因此移入超参数/补充实验，不再为主方法的强制组成部分。
    "A8": {"title": "Complete model: Source-supervised CoT + hierarchical dynamic FRKG + LoRA", "graph_mode": "dynamic_frkg", "lambda_reason": .15, "lambda_path": .10, "anti": True, "lambda_ri": 0.0},
}


def call(command: list[str | Path]) -> None:
    command = [str(x) for x in command]
    print("RUN:", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def ensure_erm_initialization(root: Path, cfg, sources: list[str], target: str, graph_name: str) -> str:
    key = (*sources, target)
    if key not in TASK_ERM:
        raise ValueError(f"Unsupported source-target task: {key}")
    erm_run = TASK_ERM[key]
    if not (cfg.RUN_ROOT / erm_run / "best_model.pt").exists():
        call([
            sys.executable, root / "19_compare_ERM.py", "--source-conditions", *sources,
            "--target-condition", target, "--run-name", erm_run, "--epochs", "50",
        ])
    init_run = f"FINAL_ABLATION_INIT_{'_'.join(sources)}_to_{target}"
    if not (cfg.RUN_ROOT / init_run / "best_model.pt").exists():
        call([
            sys.executable, root / "35_prepare_erm_initialized_frkg.py",
            "--erm-run", erm_run, "--graph-name", graph_name,
            "--output-run", init_run, "--max-reasoning-residual", "0.10",
        ])
    return init_run


def export_csv(run_dir: Path) -> None:
    metrics_path = run_dir / "target_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    with (run_dir / "target_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "samples", "accuracy", "macro_precision", "macro_recall", "macro_f1"])
        writer.writerow([
            "R01 overall", metrics["samples"], metrics["accuracy"],
            metrics["macro_precision"], metrics["macro_recall"], metrics["macro_f1"],
        ])
        for row in metrics.get("R01_R10", [{"repeat":"R01","samples":metrics["samples"],"accuracy":metrics["accuracy"],"macro_precision":metrics["macro_precision"],"macro_recall":metrics["macro_recall"],"macro_f1":metrics["macro_f1"]}]):
            writer.writerow([
                row["repeat"], row["samples"], row["accuracy"], row["macro_precision"],
                row["macro_recall"], row["macro_f1"],
            ])
    with (run_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["code", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(metrics["per_class"])
    with (run_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        labels = [x["code"] for x in metrics["per_class"]]
        writer.writerow(["true\\pred", *labels])
        for label, row in zip(labels, metrics["confusion_matrix"]):
            writer.writerow([label, *row])


def run_ablation(code: str) -> None:
    parser = argparse.ArgumentParser(description=f"Final controlled ablation {code}: {SPECS[code]['title']}")
    parser.add_argument("--source-conditions", nargs="+", required=True, choices=["S1", "S2", "S3"])
    parser.add_argument("--target-condition", required=True, choices=["S1", "S2", "S3"])
    parser.add_argument("--graph-name", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reasoning-supervision", choices=["structured", "signal_only", "none"], default="structured")
    parser.add_argument("--normalization", choices=["source_zscore", "window_channel_zscore", "window_global_rms"], default="window_channel_zscore")
    args = parser.parse_args()
    sources = sorted(set(args.source_conditions))
    if args.target_condition in sources:
        raise ValueError("Strict Source-only violation: target appears in sources")
    root = Path(__file__).resolve().parent
    cfg = importlib.import_module("00_frkg_config")
    spec = SPECS[code]

    if spec.get("backend") in {"plaincnn", "erm"}:
        method = "plaincnn" if spec["backend"] == "plaincnn" else "erm"
        script = root / ("26_ablation_CNN_classifier.py" if method == "plaincnn" else "19_compare_ERM.py")
        baseline_command = [
            sys.executable, script, "--source-conditions", *sources,
            "--target-condition", args.target_condition, "--run-name", args.run_name,
            "--epochs", args.epochs, "--batch-size", args.batch_size,
            "--normalization", args.normalization,
        ]
        baseline_command += ["--seed", args.seed]
        call(baseline_command)
        export_csv(cfg.RUN_ROOT / args.run_name)
        return

    command = [
        sys.executable, root / "07_train_frkg_reasoning_dg.py",
        "--source-conditions", *sources, "--target-condition", args.target_condition,
        "--graph-name", args.graph_name, "--run-name", args.run_name,
        "--variant", "hybrid_cnn_frkg", "--hybrid-graph-mode", spec["graph_mode"],
        "--hybrid-final-mode", "reason",
        "--epochs", args.epochs,
        "--batch-size", args.batch_size, "--seed", args.seed,
        "--hybrid-stage1-epochs", "3", "--normalization", args.normalization,
        "--signal-mixstyle", "--mixstyle-p", ".5", "--mixstyle-alpha", ".1",
        "--lambda-reason", spec.get("lambda_reason", 0.0),
        "--lambda-path", spec.get("lambda_path", 0.0),
        "--lambda-ri", spec.get("lambda_ri", 0.0),
        "--top-k-feature", "8", "--retrieval-warmup-fraction", ".2",
        "--global-feature-residual", ".15", "--max-reasoning-residual", ".10",
        "--lambda-branch", ".10",
        "--reasoning-supervision", spec.get("reasoning_supervision", args.reasoning_supervision),
    ]
    if spec.get("disable_lora"):
        command.append("--disable-lora")
    if spec.get("anti", False):
        command += [
            "--lambda-subgraph", ".03", "--lambda-retrieval-separation", ".03",
            "--lambda-retrieval-diversity", ".03", "--lambda-retrieval-sparsity", ".001",
        ]
    else:
        command += [
            "--lambda-subgraph", "0", "--lambda-retrieval-separation", "0",
            "--lambda-retrieval-diversity", "0", "--lambda-retrieval-sparsity", "0",
        ]
    run_dir = cfg.RUN_ROOT / args.run_name
    if not (run_dir / "final_model.pt").exists():
        call(command)
    else:
        existing_config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
        requested_supervision = spec.get("reasoning_supervision", args.reasoning_supervision)
        existing_supervision = existing_config.get("reasoning_supervision", "structured")
        if existing_supervision != requested_supervision:
            raise RuntimeError(
                f"Existing checkpoint uses reasoning_supervision={existing_supervision}, requested={requested_supervision}. "
                "Use a new --run-name; legacy label-derived checkpoints must not be reused as signal-only runs."
            )
        if existing_config.get("normalization") != args.normalization:
            raise RuntimeError(
                f"Existing checkpoint uses normalization={existing_config.get('normalization')}, requested={args.normalization}. "
                "Use a new --run-name for a normalization ablation."
            )
        print(f"SKIP completed training checkpoint: {run_dir / 'final_model.pt'}", flush=True)
    for index in range(1, 2):
        repeat = f"R{index:02d}"
        infer_metrics = run_dir / f"infer_{'+'.join(sources)}_to_{args.target_condition}_{repeat}" / "metrics.json"
        if infer_metrics.exists():
            print(f"SKIP completed target repeat: {repeat}", flush=True)
            continue
        call([
            sys.executable, root / "08_infer_frkg_reasoning_dg.py", "--run-name", args.run_name,
            "--target-condition", args.target_condition, "--repeat", repeat,
            "--limit-per-class", "999999", "--batch-size", args.batch_size,
        ])
    importlib.import_module("25_ablation_common").aggregate(args.run_name, sources, args.target_condition)
    export_csv(cfg.RUN_ROOT / args.run_name)
