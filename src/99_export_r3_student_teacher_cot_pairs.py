"""Create R3 pairs: original Codex/GPT CoT (A) versus student structured CoT (B)."""
from __future__ import annotations

import csv
import importlib
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "MainFunc"
sys.path.insert(0, str(MAIN))
cfg = importlib.import_module("00_frkg_config")
core = importlib.import_module("06_frkg_reasoning_core")
source_train = importlib.import_module("07_train_frkg_reasoning_dg")
OUT = ROOT / "outputs" / "cot_study_seed53"
TASK_SOURCES = {"S1_S2_to_S3": ["S1", "S2"], "S1_S3_to_S2": ["S1", "S3"], "S2_S3_to_S1": ["S2", "S3"]}


def load_processed(condition: str, code: str, name: str, source_index: int) -> np.ndarray:
    with cfg.processed_path(code, name, condition, "test", "R01").open("rb") as handle:
        data = np.asarray(source_train.NumpyCompatUnpickler(handle).load(), dtype=np.float32)
    return data[int(source_index)]


def choose_best(rows: list[dict[str, str]]) -> int:
    scores: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        scores[int(row["budget_per_source_class"])].append(float(row["accuracy"]))
    if any(len(values) != 3 for values in scores.values()):
        raise RuntimeError(f"Incomplete R2 results: {dict(scores)}")
    return max(scores, key=lambda budget: float(np.mean(scores[budget])))


def student_text(state: dict, signal: np.ndarray) -> str:
    conf = state["config"]
    model = core.HierarchicalFRKGModel(state["graph"], conf["model_variant"], **conf.get("model_kwargs", {}))
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    mean = np.asarray(state["mean"], dtype=np.float32)[:, None]
    std = np.asarray(state["std"], dtype=np.float32)[:, None]
    x = torch.from_numpy(((signal - mean) / std)[None])
    with torch.no_grad():
        output = model(x)
    names = state["graph"]["names_by_level"]
    evidence = torch.sigmoid(output["path_logits"]["evidence"][0]).topk(3).indices.tolist()
    phenomenon = torch.sigmoid(output["path_logits"]["phenomenon"][0]).topk(1).indices.tolist()
    mechanism = torch.sigmoid(output["path_logits"]["mechanism"][0]).topk(1).indices.tolist()
    class_index = int(output["logits"].argmax(1).item())
    class_code, class_name = cfg.FAULTS[class_index]
    return (
        "<think>\n"
        f"1. Student evidence nodes: {', '.join(names['evidence'][i] for i in evidence)}.\n"
        f"2. Student inferred phenomenon: {names['phenomenon'][phenomenon[0]]}.\n"
        f"3. Student inferred mechanism: {names['mechanism'][mechanism[0]]}.\n"
        f"4. Student diagnostic conclusion: {class_code} ({class_name}).\n"
        "</think>"
    )


def main() -> None:
    result_file = OUT / "r2_cot_budget_results.csv"
    with result_file.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    budget = choose_best(rows)
    selected = {row["task"]: row for row in rows if int(row["budget_per_source_class"]) == budget}
    pair_dir = OUT / "r3_blind_human_evaluation"
    pair_dir.mkdir(parents=True, exist_ok=True)
    unblinded: list[dict[str, str | int]] = []
    paired: list[dict[str, str | int]] = []
    pair_id = 1
    for task, sources in TASK_SOURCES.items():
        state = torch.load(ROOT / "runs" / selected[task]["run_name"] / "best_model.pt", map_location="cpu", weights_only=False)
        condition = sources[0]
        chain_file = ROOT / f"LLM_Reasoning_{condition}_R01" / "CH1" / "test_reasoning_chains.jsonl"
        chain_rows = [json.loads(line) for line in chain_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        for class_index, (code, name) in enumerate(cfg.FAULTS):
            row = next(item for item in chain_rows if int(item["class_index"]) == class_index)
            signal = load_processed(condition, code, name, int(row["source_index"]))
            teacher = row["reasoning_chain"]
            student = student_text(state, signal)
            item = {"pair_id": pair_id, "task": task, "target": selected[task]["target"], "source_condition": condition,
                    "audit_class_code": code, "teacher_cot": teacher, "student_cot": student}
            unblinded.append(item)
            # Fixed, auditable mapping required for R3 presentation:
            # A is the original Codex/GPT chain saved during source-CoT generation;
            # B is the final KG+ student's structured output for the exact same signal.
            paired.append({"pair_id": pair_id, "task": task, "target": selected[task]["target"],
                           "source_condition": condition, "source_class": code,
                           "text_A_teacher_cot": teacher, "text_B_student_cot": student})
            pair_id += 1
    with (pair_dir / "r3_unblinded_audit.json").open("w", encoding="utf-8") as handle:
        json.dump({"best_budget_per_source_class": budget, "pairs": unblinded}, handle, ensure_ascii=False, indent=2)
    with (pair_dir / "r3_teacher_student_rating.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["pair_id", "task", "target", "source_condition", "source_class", "text_A_teacher_cot",
                  "text_B_student_cot", "A_evidence_1to5", "B_evidence_1to5", "A_logic_1to5",
                  "B_logic_1to5", "A_mechanism_1to5", "B_mechanism_1to5", "A_diagnosis_1to5",
                  "B_diagnosis_1to5", "overall_A_B_or_tie", "reviewer_id", "comments"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in paired: writer.writerow({key: row.get(key, "") for key in fields})
    (pair_dir / "README.txt").write_text(
        "R3 fixed comparison: text_A_teacher_cot is the original Codex/GPT chain stored during source-CoT "
        "generation; text_B_student_cot is the final KG+ student output on the identical source signal. "
        "Score A and B independently from 1 (poor) to 5 (excellent) for evidence grounding, logic, "
        "mechanism plausibility, and diagnostic support; then choose A, B, or tie.\n",
        encoding="utf-8",
    )
    print(json.dumps({"best_budget": budget, "pairs": len(paired), "output": str(pair_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
