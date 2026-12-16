"""Train a best-seed random-edge FRKG control for a semantic-faithfulness test.

Only graph topology is randomized.  Source/target splits, CoT targets, Student
architecture, EMA, adaptation schedule, seed and all optimization hyperparameters
match the seed-50 KG+ protocol. Target labels remain metric-only.
"""
from __future__ import annotations

import csv
import importlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
cfg = importlib.import_module("00_frkg_config")
OUT = ROOT.parent / "outputs" / "kgplus_best_seed50_frkg_evidence"
SEED = 50
TASKS = [("S1", ["S2", "S3"], "S2_S3_to_S1"), ("S2", ["S1", "S3"], "S1_S3_to_S2"), ("S3", ["S1", "S2"], "S1_S2_to_S3")]


def call(command):
    print("RUN", " ".join(map(str, command)), flush=True)
    subprocess.run([str(x) for x in command], check=True)


def exists(name):
    return (cfg.RUN_ROOT / name / "best_model.pt").exists()


def infer(name, sources, target):
    metric = cfg.RUN_ROOT / name / f"infer_{'+'.join(sources)}_to_{target}_R01" / "metrics.json"
    if not metric.exists():
        call([sys.executable, ROOT / "08_infer_frkg_reasoning_dg.py", "--run-name", name, "--target-condition", target,
              "--repeat", "R01", "--limit-per-class", "999999", "--batch-size", "256"])
    return json.loads(metric.read_text(encoding="utf-8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for target, sources, tag in TASKS:
        graph = f"FAITHFUL_RANDOM_FRKG_{tag}_seed{SEED}"
        if not (cfg.ARTIFACT_ROOT / "graphs" / graph / "graph.pt").exists():
            call([sys.executable, ROOT / "05_构建SourceOnly_FRKG.py", "--source-conditions", *sources,
                  "--target-condition", target, "--run-name", graph, "--graph-type", "random", "--seed", str(SEED)])
        source = f"FAITHFUL_RANDOM_SOURCE_{tag}_E12_seed{SEED}"
        if not exists(source):
            call([sys.executable, ROOT / "07_train_frkg_reasoning_dg.py", "--source-conditions", *sources,
                  "--target-condition", target, "--graph-name", graph, "--run-name", source,
                  "--variant", "hybrid_cnn_frkg", "--hybrid-graph-mode", "dynamic_frkg", "--hybrid-final-mode", "reason",
                  "--epochs", "12", "--batch-size", "128", "--seed", str(SEED), "--hybrid-stage1-epochs", "3",
                  "--normalization", "source_zscore", "--lambda-reason", ".15", "--lambda-path", ".1", "--lambda-ri", "0",
                  "--top-k-feature", "8", "--retrieval-warmup-fraction", ".2", "--global-feature-residual", ".15",
                  "--max-reasoning-residual", ".10", "--lambda-branch", ".10", "--reasoning-supervision", "structured",
                  "--lambda-subgraph", ".03", "--lambda-retrieval-separation", ".03", "--lambda-retrieval-diversity", ".03",
                  "--lambda-retrieval-sparsity", ".001"])
        mix0 = f"FAITHFUL_RANDOM_A4_MIX_{tag}_E6_seed{SEED}"
        if not exists(mix0):
            call([sys.executable, ROOT / "76_train_masked_target_mixstyle.py", "--init-run", source, "--run-name", mix0,
                  "--target-condition", target, "--epochs", "6", "--batch-size", "128", "--seed", str(SEED),
                  "--mixstyle-p", "1", "--mixstyle-alpha", ".1", "--target-style-strength", ".25",
                  "--lambda-information", "0", "--lambda-coral", "0", "--lambda-pseudo", "0", "--pseudo-threshold", ".9",
                  "--source-speed-warp", ".55"])
        mix = f"FAITHFUL_RANDOM_A5_MIX_{tag}_E6_seed{SEED}"
        if not exists(mix):
            call([sys.executable, ROOT / "76_train_masked_target_mixstyle.py", "--init-run", mix0, "--run-name", mix,
                  "--target-condition", target, "--epochs", "6", "--batch-size", "128", "--seed", str(SEED),
                  "--mixstyle-p", "1", "--mixstyle-alpha", ".1", "--target-style-strength", ".25",
                  "--lambda-information", "0", "--lambda-coral", ".1", "--lambda-pseudo", ".1", "--pseudo-threshold", ".9",
                  "--source-speed-warp", ".55"])
        self_run = f"FAITHFUL_RANDOM_SELF_{tag}_E2_seed{SEED}"
        if not exists(self_run):
            call([sys.executable, ROOT / "80_train_masked_prototype_selftrain.py", "--init-run", mix, "--run-name", self_run,
                  "--target-condition", target, "--epochs", "2", "--batch-size", "128", "--keep-fraction", ".5",
                  "--lambda-pseudo", ".1", "--lambda-coral", ".05", "--seed", str(SEED)])
        final = f"FAITHFUL_RANDOM_KGPLUS_{tag}_E12_seed{SEED}"
        if not exists(final):
            call([sys.executable, ROOT / "84_train_masked_think_teacher.py", "--init-run", self_run, "--run-name", final,
                  "--target-condition", target, "--epochs", "12", "--batch-size", "128", "--seed", str(SEED), "--ema-decay", ".995"])
        metric = infer(final, sources, target)
        rows.append({"target": target, "sources": "+".join(sources), "run_name": final, "accuracy": metric["accuracy"],
                     "macro_f1": metric["macro_f1"], "target_labels_metric_only": True})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    with (OUT / "frkg_randomized_topology_control_seed50.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"status": "complete", "output": str(OUT), "rows": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
