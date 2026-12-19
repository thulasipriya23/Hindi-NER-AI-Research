"""General-purpose strict entity-level NER evaluation script for JSONL predictions.

Evaluates structured JSON entity predictions (PER, ORG, LOC) against gold JSONL
references using occurrence-aware exact matching (preserving repeated identical
entities within a sentence).

Usage:
    python -m src.evaluate_ner \\
        --predictions outputs/val_predictions.jsonl \\
        --gold data/processed/jsonl/validation.jsonl \\
        --output outputs/val_evaluation.json

    # With custom JSON keys if needed:
    python -m src.evaluate_ner \\
        --predictions path/to/preds.jsonl \\
        --gold path/to/gold.jsonl \\
        --prediction-key prediction \\
        --target-key target
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

ALLOWED_ENTITY_TYPES: tuple[str, ...] = ("PER", "ORG", "LOC")
ALLOWED_ENTITY_TYPE_SET: frozenset[str] = frozenset(ALLOWED_ENTITY_TYPES)


def parse_entities_json(raw_value: Any) -> list[tuple[str, str]] | None:
    """Safely parse a JSON string encoding `{"entities": [{"text": ..., "type": ...}]}`.

    Returns a list of `(text, type)` tuples preserving duplicates for
    occurrence-aware matching, or `None` if the input is malformed JSON or
    violates the expected schema.
    """
    if not isinstance(raw_value, str):
        return None

    try:
        parsed = json.loads(raw_value)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None

    if not isinstance(parsed, dict):
        return None

    entities = parsed.get("entities")
    if not isinstance(entities, list):
        return None

    extracted: list[tuple[str, str]] = []
    for item in entities:
        if not isinstance(item, dict):
            return None

        text = item.get("text")
        entity_type = item.get("type")
        if not isinstance(text, str) or not text.strip():
            return None
        if entity_type not in ALLOWED_ENTITY_TYPE_SET:
            return None

        extracted.append((text, entity_type))

    return extracted


def compute_prf1(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    """Compute precision, recall, and F1 score from TP/FP/FN counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TP": tp,
        "FP": fp,
        "FN": fn,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty lines from a JSONL file as a list of dictionaries."""
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSONL at {path}:{line_num}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object at {path}:{line_num}, got {type(record).__name__}."
                )
            records.append(record)

    return records


def evaluate_records(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    prediction_key: str = "prediction",
    target_key: str = "target",
) -> dict[str, Any]:
    """Score aligned prediction and gold records using occurrence-aware matching."""
    if not gold_records:
        raise ValueError("Gold records list is empty; cannot evaluate 0 sentences.")
    if len(predictions) != len(gold_records):
        raise ValueError(
            f"Record count mismatch: predictions={len(predictions)} != gold={len(gold_records)}."
        )

    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)

    valid_json = 0
    invalid_json = 0

    for idx, (pred_rec, gold_rec) in enumerate(zip(predictions, gold_records)):
        if (
            "tokens" in pred_rec
            and "tokens" in gold_rec
            and pred_rec["tokens"] != gold_rec["tokens"]
        ):
            raise ValueError(
                f"Token sequence mismatch at record index {idx}."
            )

        gold_entities = parse_entities_json(gold_rec.get(target_key))
        if gold_entities is None:
            raise ValueError(f"Invalid gold JSON target at record index {idx}.")

        pred_entities = parse_entities_json(pred_rec.get(prediction_key))
        if pred_entities is None:
            invalid_json += 1
            pred_entities = []
        else:
            valid_json += 1

        # Multiset (Counter) matching preserves repeated identical entities within a sentence.
        pred_counts = Counter(pred_entities)
        gold_counts = Counter(gold_entities)

        for (_, ent_type), count in (pred_counts & gold_counts).items():
            tp[ent_type] += count
        for (_, ent_type), count in (pred_counts - gold_counts).items():
            fp[ent_type] += count
        for (_, ent_type), count in (gold_counts - pred_counts).items():
            fn[ent_type] += count

    results: dict[str, Any] = {}
    for ent_type in ALLOWED_ENTITY_TYPES:
        results[ent_type] = compute_prf1(tp[ent_type], fp[ent_type], fn[ent_type])

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    results["overall_micro"] = compute_prf1(total_tp, total_fp, total_fn)

    total_sentences = len(predictions)
    results["json_validity"] = {
        "valid": valid_json,
        "invalid": invalid_json,
        "valid_percentage": round(valid_json / total_sentences * 100, 2),
        "invalid_percentage": round(invalid_json / total_sentences * 100, 2),
    }
    results["total_sentences"] = total_sentences
    results["matching_mode"] = "occurrence_aware_exact"
    return results


def evaluate_files(
    predictions_path: Path,
    gold_path: Path,
    output_path: Path | None = None,
    prediction_key: str = "prediction",
    target_key: str = "target",
) -> dict[str, Any]:
    """Load prediction/gold JSONL files, evaluate them, and save results as JSON."""
    predictions = load_jsonl(predictions_path)
    gold_records = load_jsonl(gold_path)

    results = evaluate_records(
        predictions=predictions,
        gold_records=gold_records,
        prediction_key=prediction_key,
        target_key=target_key,
    )
    results["predictions_file"] = str(predictions_path)
    results["gold_file"] = str(gold_path)

    resolved_output = (
        output_path
        if output_path is not None
        else predictions_path.with_name(f"{predictions_path.stem}_evaluation.json")
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    with resolved_output.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for NER evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate Hindi NER JSONL predictions against gold JSONL references.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m src.evaluate_ner \\\n"
            "      --predictions outputs/val_predictions.jsonl \\\n"
            "      --gold data/processed/jsonl/validation.jsonl \\\n"
            "      --output outputs/val_evaluation.json\n"
        ),
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to the predictions JSONL file.",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        required=True,
        help="Path to the gold reference JSONL file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Path to save evaluation JSON. Defaults to "
            "<predictions_dir>/<predictions_stem>_evaluation.json."
        ),
    )
    parser.add_argument(
        "--prediction-key",
        default="prediction",
        help="JSON key containing the predicted JSON string (default: 'prediction').",
    )
    parser.add_argument(
        "--target-key",
        default="target",
        help="JSON key containing the gold JSON string (default: 'target').",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for strict occurrence-aware NER evaluation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    results = evaluate_files(
        predictions_path=args.predictions,
        gold_path=args.gold,
        output_path=args.output,
        prediction_key=args.prediction_key,
        target_key=args.target_key,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
