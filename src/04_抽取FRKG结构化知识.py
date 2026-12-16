from __future__ import annotations

import argparse
import importlib
import json
import re
from pathlib import Path

cfg = importlib.import_module("00_frkg_config")


def clean_think(text: str) -> str:
    match = re.search(r"<think>(.*?)</think>", text or "", re.S | re.I)
    text = match.group(1) if match else re.split(r"\bA\s*[:：]", text or "", maxsplit=1)[0]
    text = re.sub(r"(?:^|\n)\s*A\s*[:：].*?(?=\n|$)", " ", text, flags=re.I)
    for term in sorted(set(cfg.MASK_TERMS), key=len, reverse=True):
        if not term: continue
        pattern = rf"(?<![A-Za-z0-9_-]){re.escape(term)}(?![A-Za-z0-9_-])" if re.fullmatch(r"[A-Za-z0-9_-]+", term) else re.escape(term)
        text = re.sub(pattern, "故障类别", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip().lower()


def match_nodes(text: str) -> dict[str, list[str]]:
    selected = {}
    for level, nodes in cfg.ONTOLOGY.items():
        selected[level] = [node for node, phrases in nodes.items() if any(p.lower() in text for p in phrases)]
    return selected


def build_edges(nodes: dict[str, list[str]]) -> list[list[str]]:
    active = set(sum(nodes.values(), []))
    return [[source, target] for source in sorted(active) for target in cfg.EDGE_PRIORS.get(source, []) if target in active]


def main() -> None:
    ap = argparse.ArgumentParser(description="从已有CH1推理链确定性抽取无类别节点的FRKG知识。")
    ap.add_argument("--condition", default="S3", choices=cfg.CONDITIONS)
    ap.add_argument("--repeat", default="R01")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    args = ap.parse_args()

    source = cfg.PROJECT_ROOT / f"LLM_Reasoning_{args.condition}_{args.repeat}" / "CH1" / f"{args.split}_reasoning_chains.jsonl"
    output_dir = cfg.ARTIFACT_ROOT / "structured" / f"{args.condition}_{args.repeat}"
    output = output_dir / f"{args.split}_structured.jsonl"
    if not source.exists():
        raise FileNotFoundError(source)

    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    converted = []
    empty = []
    for row in rows:
        text = clean_think(row.get("reasoning_chain", ""))
        nodes = match_nodes(text)
        all_nodes = sum(nodes.values(), [])
        item = {
            "condition": args.condition,
            "repeat": args.repeat,
            "split": args.split,
            "sample_pkl": str(Path(row["sample_pkl"]).resolve()),
            "source_index": int(row["source_index"]),
            "class_index": int(row["class_index"]),
            "class_code_for_audit_only": row["class_code"],
            "nodes": nodes,
            "edges": build_edges(nodes),
            "masked_reasoning": text,
            "fault_state_nodes_in_supervision": False,
        }
        if not all_nodes:
            empty.append(item["sample_pkl"])
        converted.append(item)

    output_dir.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for item in converted:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = {
        "condition": args.condition,
        "repeat": args.repeat,
        "split": args.split,
        "source": str(source),
        "output": str(output),
        "samples": len(converted),
        "samples_without_matched_nodes": len(empty),
        "fault_names_and_codes_masked": True,
        "fault_state_nodes_in_supervision": False,
    }
    (output_dir / f"{args.split}_extraction_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
