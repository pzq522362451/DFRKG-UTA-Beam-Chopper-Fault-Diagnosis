from __future__ import annotations

import argparse
import importlib
import json
import re
from pathlib import Path

cfg = importlib.import_module("00_frkg_config")


def normalize_block(block: str) -> str:
    block = block.strip()
    if block and "<think>" not in block:
        answers = list(re.finditer(r"A\s*[:：]", block, flags=re.I))
        if answers:
            position = answers[-1].start()
            block = f"<think>\n{block[:position].strip()}\n</think>\n{block[position:].strip()}"
    return block


def extract_blocks(text: str) -> dict[int, str]:
    pattern = re.compile(
        r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*{0,2})?(?:Sample|样本)\s*0*(\d+)\s*[:：](?:\*{0,2})?\s*(.*?)"
        r"(?=(?:\n\s*(?:#{1,6}\s*)?(?:\*{0,2})?(?:Sample|样本)\s*0*\d+\s*[:：])|\Z)", re.I | re.S,
    )
    return {int(match.group(1)): normalize_block(match.group(2)) for match in pattern.finditer(text.replace("\r\n", "\n"))}


def answer_label(block: str) -> str:
    match = re.search(r"A\s*[:：]\s*([^\r\n]+)", block, flags=re.I)
    if not match: return ""
    for _, name in cfg.FAULTS:
        if name in match.group(1): return name
    return match.group(1).strip().strip("*`。.;； ")


def main() -> None:
    ap = argparse.ArgumentParser(description="合并FRKG目录流程生成的GPT推理链，并严格检查完整性。")
    ap.add_argument("--condition", default="S1", choices=cfg.CONDITIONS)
    ap.add_argument("--repeat", default="R01")
    ap.add_argument("--channel", default="CH1")
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()
    channel = args.channel.upper()
    batch_root = cfg.BATCH_ROOT / f"LLM_Batches_{args.condition}_{args.repeat}"
    output_dir = cfg.PROJECT_ROOT / f"LLM_Reasoning_{args.condition}_{args.repeat}" / channel
    output_dir.mkdir(parents=True, exist_ok=True)
    all_splits, errors = {}, []
    for split in ("train", "test"):
        rows = []
        for class_dir in sorted((batch_root / split).glob("class_*")):
            answers = json.loads((class_dir / "answers.json").read_text(encoding="utf-8"))
            for batch_dir in sorted(class_dir.glob("batch_*")):
                metadata_path = batch_dir / "metadata.json"
                response_path = batch_dir / "channels" / channel / "推理链.txt"
                if not metadata_path.exists() or not response_path.exists() or response_path.stat().st_size == 0:
                    errors.append(f"缺少metadata或推理链：{batch_dir}"); continue
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                blocks = extract_blocks(response_path.read_text(encoding="utf-8-sig"))
                expected = set(range(1, len(metadata["sample_ids"]) + 1))
                if set(blocks) != expected:
                    errors.append(f"推理链拆分异常：{response_path}，期望={sorted(expected)}，实际={sorted(blocks)}"); continue
                for local_no, (sample_id, source_index) in enumerate(zip(metadata["sample_ids"], metadata["source_indices"]), 1):
                    answer = answers[sample_id]
                    sample_path = batch_dir / "channels" / channel / f"{sample_id}.pkl"
                    chain = blocks[local_no]
                    rows.append({
                        "condition": args.condition, "repeat": args.repeat, "split": split,
                        "class_index": answer["class_index"], "class_code": answer["class_code"], "class_name": answer["class_name"],
                        "batch": batch_dir.name, "channel": channel, "local_sample_no": local_no,
                        "sample_id": sample_id, "source_index": source_index, "sample_pkl": str(sample_path.resolve()),
                        "response_file": str(response_path.resolve()), "reasoning_chain": chain,
                        "reasoned_label": answer_label(chain), "label_match": answer_label(chain) == answer["class_name"],
                    })
        all_splits[split] = rows
    if errors:
        report_path = output_dir / "合并错误报告.txt"
        report_path.write_text("\n".join(errors), encoding="utf-8")
        if not args.allow_incomplete: raise RuntimeError(f"发现{len(errors)}个错误，已停止输出：{report_path}")
    for split, rows in all_splits.items():
        with (output_dir / f"{split}_reasoning_chains.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows: handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    combined = all_splits["train"] + all_splits["test"]
    with (output_dir / "all_reasoning_chains.jsonl").open("w", encoding="utf-8") as handle:
        for row in combined: handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    mismatches = sum(not row["label_match"] for row in combined)
    summary = {"condition": args.condition, "repeat": args.repeat, "channel": channel, "train_samples": len(all_splits["train"]), "test_samples": len(all_splits["test"]), "all_samples": len(combined), "label_mismatches": mismatches, "errors": len(errors), "output_dir": str(output_dir)}
    (output_dir / "合并汇总.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
