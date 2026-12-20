"""Resumable inference and prediction verification CLI for Hindi NER (Qwen2.5 + QLoRA).

Designed for the untouched 867-row held-out test split (`test_gold.jsonl`), or any
aligned JSONL split, without losing progress on free-tier GPU disconnects:
- Appends and flushes each prediction immediately after generating it.
- Resumes cleanly from existing `index` entries on restart (skipping completed rows).
- Optionally copies an incremental backup file when requested.
- Verifies output integrity: row count, exact indices, duplicate indices, missing
  indices, token alignment, and strict JSON schema validity.

Do NOT run GPU inference while another download/inference job is still using
the same output path or GPU.

Usage:
    # 1. Verify an existing predictions file (CPU-only, fast):
    python -m src.infer_ner \\
        --gold data/processed/jsonl/test_gold.jsonl \\
        --output outputs/predictions.jsonl \\
        --verify-only

    # 2. Run resumable GPU inference with a published QLoRA adapter:
    python -m src.infer_ner \\
        --gold data/processed/jsonl/test_gold.jsonl \\
        --output outputs/predictions.jsonl \\
        --base-model Qwen/Qwen2.5-1.5B-Instruct \\
        --adapter-id <YOUR_HF_USERNAME>/<YOUR_ADAPTER_REPO> \\
        --max-new-tokens 512 \\
        --backup-path outputs/predictions.backup.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
from typing import Any

from src.evaluate_ner import load_jsonl, parse_entities_json

SYSTEM_PROMPT = (
    "You are an expert Hindi Named Entity Recognition (NER) system. "
    "Extract all named entities from the given Hindi sentence and return ONLY valid JSON "
    'with the exact schema: {"entities": [{"text": "...", "type": "PER|ORG|LOC"}]}. '
    "Allowed types are strictly PER, ORG, and LOC. "
    "Preserve entity text exactly as it appears in the sentence. "
    'If there are no entities, return {"entities": []}.'
)


def build_messages(tokens: list[str]) -> list[dict[str, str]]:
    """Build chat messages for a single tokenized Hindi sentence."""
    sentence = " ".join(tokens)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sentence: {sentence}"},
    ]


def load_completed_indices(output_path: Path) -> tuple[set[int], int]:
    """Read already-saved prediction records to support safe resume."""
    if not output_path.exists():
        return set(), 0

    completed: set[int] = set()
    total_lines = 0
    with output_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupted JSONL line at {output_path}:{line_num} — "
                    f"back up and fix before resuming: {exc}"
                ) from exc
            idx = record.get("index")
            if not isinstance(idx, int):
                raise ValueError(
                    f"Missing integer 'index' at {output_path}:{line_num}."
                )
            completed.add(idx)
            total_lines += 1
    return completed, total_lines


def verify_predictions_file(
    predictions_path: Path,
    gold_path: Path,
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Verify row count, index coverage, duplicates, token alignment, and JSON validity."""
    gold_records = load_jsonl(gold_path)
    expected_total = expected_count if expected_count is not None else len(gold_records)

    errors: list[str] = []
    if not predictions_path.exists():
        return {
            "valid": False,
            "predictions_file": str(predictions_path),
            "gold_file": str(gold_path),
            "expected_rows": expected_total,
            "found_rows": 0,
            "errors": [f"Predictions file not found: {predictions_path}"],
        }

    pred_records = load_jsonl(predictions_path)
    seen_indices: dict[int, int] = {}
    duplicate_indices: list[int] = []
    token_mismatches: list[int] = []
    valid_json = 0
    invalid_json = 0
    invalid_indices: list[int] = []

    for line_idx, rec in enumerate(pred_records):
        idx = rec.get("index", line_idx)
        if not isinstance(idx, int):
            errors.append(f"Non-integer index at record {line_idx}: {idx!r}")
            continue

        if idx in seen_indices:
            duplicate_indices.append(idx)
        seen_indices[idx] = seen_indices.get(idx, 0) + 1

        if 0 <= idx < len(gold_records):
            if "tokens" in rec and rec["tokens"] != gold_records[idx].get("tokens"):
                token_mismatches.append(idx)
        else:
            errors.append(f"Out-of-range index {idx} (gold has {len(gold_records)} rows).")

        if parse_entities_json(rec.get("prediction")) is None:
            invalid_json += 1
            invalid_indices.append(idx)
        else:
            valid_json += 1

    expected_index_set = set(range(expected_total))
    missing_indices = sorted(expected_index_set - set(seen_indices.keys()))

    if len(pred_records) != expected_total:
        errors.append(
            f"Row count mismatch: found {len(pred_records)}, expected {expected_total}."
        )
    if duplicate_indices:
        errors.append(f"Duplicate indices found: {sorted(set(duplicate_indices))[:20]}")
    if missing_indices:
        errors.append(f"Missing indices ({len(missing_indices)}): {missing_indices[:20]}")
    if token_mismatches:
        errors.append(f"Token mismatches ({len(token_mismatches)}): {token_mismatches[:20]}")

    total_found = len(pred_records)
    return {
        "valid": len(errors) == 0,
        "predictions_file": str(predictions_path),
        "gold_file": str(gold_path),
        "expected_rows": expected_total,
        "found_rows": total_found,
        "duplicate_count": len(duplicate_indices),
        "missing_count": len(missing_indices),
        "token_mismatch_count": len(token_mismatches),
        "json_validity": {
            "valid": valid_json,
            "invalid": invalid_json,
            "valid_percentage": round(valid_json / total_found * 100, 2) if total_found else 0.0,
            "invalid_percentage": round(invalid_json / total_found * 100, 2) if total_found else 0.0,
        },
        "sample_invalid_indices": invalid_indices[:20],
        "errors": errors,
    }


def _load_model_and_tokenizer(base_model: str, adapter_id: str | None) -> tuple[Any, Any]:
    """Load 4-bit NF4 base model and optional PEFT LoRA adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False,
    )
    if adapter_id:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_id)

    model.eval()
    return model, tokenizer


def run_resumable_inference(
    gold_path: Path,
    output_path: Path,
    base_model: str,
    adapter_id: str | None = None,
    max_new_tokens: int = 512,
    backup_path: Path | None = None,
    timing_path: Path | None = None,
) -> dict[str, Any]:
    """Generate predictions row-by-row with immediate flush and resume support."""
    import torch

    gold_records = load_jsonl(gold_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed, existing_count = load_completed_indices(output_path)

    print(
        f"Loaded {len(gold_records)} gold records from {gold_path}. "
        f"Already completed: {existing_count}."
    )

    remaining = [i for i in range(len(gold_records)) if i not in completed]
    if not remaining:
        print("All examples already completed. Running verification...")
        return verify_predictions_file(output_path, gold_path)

    model, tokenizer = _load_model_and_tokenizer(base_model, adapter_id)
    start_time = time.perf_counter()
    newly_generated = 0

    with output_path.open("a", encoding="utf-8") as out_f:
        for idx in remaining:
            rec = gold_records[idx]
            tokens = rec["tokens"]
            messages = build_messages(tokens)

            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            completion_ids = generated_ids[0][input_len:]
            prediction_text = tokenizer.decode(
                completion_ids, skip_special_tokens=True
            ).strip()

            out_record = {
                "index": idx,
                "tokens": tokens,
                "target": rec.get("target"),
                "prediction": prediction_text,
            }
            out_f.write(json.dumps(out_record, ensure_ascii=False) + "\n")
            out_f.flush()
            newly_generated += 1

            if backup_path is not None:
                backup_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(output_path, backup_path)

            if newly_generated % 25 == 0 or newly_generated == len(remaining):
                elapsed = time.perf_counter() - start_time
                print(
                    f"[{newly_generated}/{len(remaining)}] saved index={idx} "
                    f"(elapsed {elapsed:.1f}s)"
                )

    elapsed_total = time.perf_counter() - start_time
    verification = verify_predictions_file(output_path, gold_path)
    verification["session_newly_generated"] = newly_generated
    verification["session_elapsed_seconds"] = round(elapsed_total, 2)
    verification["base_model"] = base_model
    verification["adapter_id"] = adapter_id
    verification["max_new_tokens"] = max_new_tokens

    if timing_path is not None:
        timing_path.parent.mkdir(parents=True, exist_ok=True)
        with timing_path.open("w", encoding="utf-8") as tf:
            json.dump(verification, tf, ensure_ascii=False, indent=2)

    return verification


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable Hindi NER inference & prediction integrity verifier."
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=Path("data/processed/jsonl/test_gold.jsonl"),
        help="Path to gold JSONL file (default: data/processed/jsonl/test_gold.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/predictions.jsonl"),
        help="Path to output predictions JSONL file (default: outputs/predictions.jsonl).",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Base Hugging Face model ID.",
    )
    parser.add_argument(
        "--adapter-id",
        default=None,
        help="Published PEFT LoRA adapter repo ID or local path.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum generated tokens per sentence (default: 512 to prevent JSON truncation).",
    )
    parser.add_argument(
        "--backup-path",
        type=Path,
        default=None,
        help="Optional backup JSONL path updated after each saved prediction.",
    )
    parser.add_argument(
        "--timing-path",
        type=Path,
        default=Path("outputs/inference_verification.json"),
        help="Optional JSON path to save verification & timing summary.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing predictions JSONL file without running GPU inference.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.verify_only:
        report = verify_predictions_file(args.output, args.gold)
    else:
        report = run_resumable_inference(
            gold_path=args.gold,
            output_path=args.output,
            base_model=args.base_model,
            adapter_id=args.adapter_id,
            max_new_tokens=args.max_new_tokens,
            backup_path=args.backup_path,
            timing_path=args.timing_path,
        )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
