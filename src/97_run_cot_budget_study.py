"""CoT-budget study: vary only the amount of source Codex/GPT CoT supervision.

For every budget, all raw source signals and all masked-target adaptation settings
remain fixed.  The only intervention is the stratified source-CoT corpus used to
construct the source-only graph and the structured path targets.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
cfg = importlib.import_module("00_frkg_config")
PREFIX = "COT_BUDGET_STUDY"
SEED = 53
TASKS = [
    (["S1", "S2"], "S3", "S1_S2_to_S3"),
    (["S1", "S3"], "S2", "S1_S3_to_S2"),
    (["S2", "S3"], "S1", "S2_S3_to_S1"),
]
FULL_RUNS = {
    "S1_S2_to_S3": "ABL10_SCREENSHOT_SOURCEZSCORE_KGPLUS_S1_S2_to_S3_E12_seed53",
    "S1_S3_to_S2": "ABL10_SCREENSHOT_SOURCEZSCORE_KGPLUS_S1_S3_to_S2_E12_seed53",
    "S2_S3_to_S1": "ABL10_SCREENSHOT_SOURCEZSCORE_KGPLUS_S2_S3_to_S1_E12_seed53",
}


def call(command: list[str | Path]) -> None:
    print("RUN", " ".join(map(str, command)), flush=True)
    subprocess.run([str(x) for x in command], check=True)


def trained(name: str) -> bool:
    return (cfg.RUN_ROOT / name / "best_model.pt").exists()


def metric(name: str, sources: list[str], target: str) -> Path:
    path = cfg.RUN_ROOT / name / f"infer_{'+'.join(sources)}_to_{target}_R01" / "metrics.json"
    if not path.exists():
        call([sys.executable, ROOT / "08_infer_frkg_reasoning_dg.py", "--run-name", name,
              "--target-condition", target, "--repeat", "R01", "--limit-per-class", "999999", "--batch-size", "256"])
    return path


def make_subset(conditions: list[str], budget: int) -> str:
    variant = f"cot_budget_{budget}_seed{SEED}"
    for condition in conditions:
        source = cfg.ARTIFACT_ROOT / "structured" / f"{condition}_R01" / "train_structured.jsonl"
        dest = cfg.ARTIFACT_ROOT / "structured" / variant / f"{condition}_R01" / "train_structured.jsonl"
        if dest.exists():
            continue
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        chosen = []
        for class_index in range(len(cfg.FAULTS)):
            group = [row for row in rows if int(row["class_index"]) == class_index]
            rng = random.Random(10_000 * SEED + 100 * budget + 10 * cfg.CONDITIONS.index(condition) + class_index)
            rng.shuffle(group)
            if len(group) < budget:
                raise RuntimeError(f"{condition} class {class_index}: {len(group)} < {budget}")
            chosen.extend(sorted(group[:budget], key=lambda row: int(row["source_index"])))
        chosen.sort(key=lambda row: (int(row["class_index"]), int(row["source_index"])))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as handle:
            for row in chosen:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return variant


def build_graph(sources: list[str], target: str, tag: str, variant: str, budget: int) -> str:
    graph_name = f"{PREFIX}_K{budget}_{tag}"
    graph = cfg.ARTIFACT_ROOT / "graphs" / graph_name / "graph.pt"
    if not graph.exists():
        call([sys.executable, ROOT / "05_构建SourceOnly_FRKG.py", "--source-conditions", *sources,
              "--target-condition", target, "--run-name", graph_name, "--graph-type", "llm",
              "--seed", str(SEED), "--structured-variant", variant])
    return graph_name


def source_stage(sources: list[str], target: str, tag: str, graph_name: str, variant: str, budget: int) -> str:
    name = f"{PREFIX}_K{budget}_SOURCE_{tag}_E12_seed{SEED}"
    if not trained(name):
        call([sys.executable, ROOT / "07_train_frkg_reasoning_dg.py", "--source-conditions", *sources,
              "--target-condition", target, "--graph-name", graph_name, "--run-name", name,
              "--variant", "hybrid_cnn_frkg", "--hybrid-graph-mode", "dynamic_frkg",
              "--hybrid-final-mode", "reason", "--epochs", "12", "--batch-size", "128", "--seed", str(SEED),
              "--hybrid-stage1-epochs", "3", "--normalization", "source_zscore",
              "--lambda-reason", ".15", "--lambda-path", ".1", "--lambda-ri", "0", "--top-k-feature", "8",
              "--retrieval-warmup-fraction", ".2", "--global-feature-residual", ".15",
              "--max-reasoning-residual", ".10", "--lambda-branch", ".10", "--reasoning-supervision", "structured",
              "--structured-variant", variant, "--lambda-subgraph", ".03", "--lambda-retrieval-separation", ".03",
              "--lambda-retrieval-diversity", ".03", "--lambda-retrieval-sparsity", ".001",
              "--amplitude-scale-min", ".35", "--amplitude-scale-max", "1.25", "--graph-speed-warp", ".55"])
    return name


def mix_stage(init_run: str, target: str, tag: str, budget: int, code: str, coral: bool) -> str:
    name = f"{PREFIX}_K{budget}_{code}_{tag}_E6_seed{SEED}"
    if not trained(name):
        call([sys.executable, ROOT / "76_train_masked_target_mixstyle.py", "--init-run", init_run, "--run-name", name,
              "--target-condition", target, "--epochs", "6", "--batch-size", "128", "--seed", str(SEED),
              "--mixstyle-p", "1", "--mixstyle-alpha", ".1", "--target-style-strength", ".25",
              "--lambda-information", "0", "--lambda-coral", ".1" if coral else "0",
              "--lambda-pseudo", ".1" if coral else "0", "--pseudo-threshold", ".9", "--source-speed-warp", ".55"])
    return name


def self_stage(init_run: str, target: str, tag: str, budget: int) -> str:
    name = f"{PREFIX}_K{budget}_SELF_{tag}_E2_seed{SEED}"
    if not trained(name):
        call([sys.executable, ROOT / "80_train_masked_prototype_selftrain.py", "--init-run", init_run, "--run-name", name,
              "--target-condition", target, "--epochs", "2", "--batch-size", "128", "--keep-fraction", ".5",
              "--lambda-pseudo", ".1", "--lambda-coral", ".05", "--seed", str(SEED)])
    return name


def teacher_stage(init_run: str, target: str, tag: str, budget: int) -> str:
    name = f"{PREFIX}_K{budget}_KGPLUS_{tag}_E12_seed{SEED}"
    if not trained(name):
        call([sys.executable, ROOT / "84_train_masked_think_teacher.py", "--init-run", init_run, "--run-name", name,
              "--target-condition", target, "--epochs", "12", "--batch-size", "128", "--seed", str(SEED), "--ema-decay", ".995"])
    return name


def main() -> None:
    parser = argparse.ArgumentParser(description="Run source CoT budget study for seed 53 KG+.")
    parser.add_argument("--budgets", nargs="+", type=int, default=[1, 3, 10, 30])
    args = parser.parse_args()
    out = ROOT.parent / "outputs" / "cot_study_seed53"
    out.mkdir(parents=True, exist_ok=True)
    all_conditions = sorted({condition for sources, _, _ in TASKS for condition in sources})
    variants = {budget: make_subset(all_conditions, budget) for budget in args.budgets}
    rows = []
    for sources, target, tag in TASKS:
        full_metric = json.loads(metric(FULL_RUNS[tag], sources, target).read_text(encoding="utf-8"))
        rows.append({"budget_per_source_class": 80, "total_cot_per_task": 80 * len(sources) * len(cfg.FAULTS),
                     "target": target, "task": tag, "run_name": FULL_RUNS[tag], "accuracy": full_metric["accuracy"],
                     "macro_f1": full_metric["macro_f1"], "reused_full_cot_kgplus": True})
        for budget in args.budgets:
            variant = variants[budget]
            graph = build_graph(sources, target, tag, variant, budget)
            source = source_stage(sources, target, tag, graph, variant, budget)
            a4 = mix_stage(source, target, tag, budget, "A4", False)
            a5 = mix_stage(a4, target, tag, budget, "A5", True)
            a6 = self_stage(a5, target, tag, budget)
            final = teacher_stage(a6, target, tag, budget)
            result = json.loads(metric(final, sources, target).read_text(encoding="utf-8"))
            rows.append({"budget_per_source_class": budget, "total_cot_per_task": budget * len(sources) * len(cfg.FAULTS),
                         "target": target, "task": tag, "run_name": final, "accuracy": result["accuracy"],
                         "macro_f1": result["macro_f1"], "reused_full_cot_kgplus": False})
        with (out / "r2_cot_budget_results.json").open("w", encoding="utf-8") as handle:
            json.dump(rows, handle, ensure_ascii=False, indent=2)
        with (out / "r2_cot_budget_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader(); writer.writerows(rows)
        print(f"PROGRESS task={tag} rows={len(rows)}", flush=True)
    print(json.dumps({"status": "complete", "output": str(out), "rows": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
