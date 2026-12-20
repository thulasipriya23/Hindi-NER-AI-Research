"""Automated error analysis for Hindi NER JSONL predictions.

Categorizes sentence-level mistakes between aligned prediction and gold JSONL
files using the same occurrence-aware exact matching rules as `src.evaluate_ner`:

Categories tracked per mistake:
- invalid_json: Prediction fails JSON parsing or required schema validation.
- type_confusion: Exact entity `text` matches gold, but `type` differs (PER/ORG/LOC).
- boundary_mismatch: Predicted span overlaps/contains/is contained in an unmatched gold span.
- duplicate_mismatch: Exact `(text, type)` appears in both, but multiplicity differs.
- spurious_entity: Predicted entity does not match or overlap any unmatched gold entity (FP).
- omitted_entity: Gold entity is missed in a valid JSON prediction without span overlap (FN).

Usage:
    python -m src.error_analysis \\
        --predictions outputs/predictions.jsonl \\
        --gold data/processed/jsonl/test_gold.jsonl \\
        --output-json outputs/error_analysis/error_summary.json \\
        --output-md outputs/error_analysis/error_examples.md \\
        --max-examples 40
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from src.evaluate_ner import (
    ALLOWED_ENTITY_TYPES,
    load_jsonl,
    parse_entities_json,
)


def _spans_overlap(text_a: str, text_b: str) -> bool:
    """Return True if two non-empty entity strings share a meaningful boundary overlap."""
    a = text_a.strip()
    b = text_b.strip()
    if not a or not b or a == b:
        return False
    if a in b or b in a:
        return True
    tokens_a = set(a.split())
    tokens_b = set(b.split())
    return bool(tokens_a & tokens_b)


def _format_entities(entities: list[tuple[str, str]]) -> str:
    """Format a list of `(text, type)` tuples as compact JSON for markdown tables."""
    payload = [{"text": t, "type": et} for t, et in entities]
    return json.dumps({"entities": payload}, ensure_ascii=False)


def _escape_md(text: str) -> str:
    """Escape pipe characters and newlines for clean markdown table cells."""
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def analyze_errors(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    prediction_key: str = "prediction",
    target_key: str = "target",
    max_examples: int = 40,
) -> dict[str, Any]:
    """Categorize all errors between aligned prediction and gold JSONL records."""
    if not gold_records:
        raise ValueError("Gold records list is empty; cannot analyze 0 sentences.")
    if len(predictions) != len(gold_records):
        raise ValueError(
            f"Record count mismatch: predictions={len(predictions)} != gold={len(gold_records)}."
        )

    category_counts: Counter[str] = Counter()
    confusion_matrix: dict[str, dict[str, int]] = {
        gold_t: {pred_t: 0 for pred_t in ALLOWED_ENTITY_TYPES}
        for gold_t in ALLOWED_ENTITY_TYPES
    }
    examples: list[dict[str, Any]] = []
    sentences_with_errors = 0

    for idx, (pred_rec, gold_rec) in enumerate(zip(predictions, gold_records)):
        if (
            "tokens" in pred_rec
            and "tokens" in gold_rec
            and pred_rec["tokens"] != gold_rec["tokens"]
        ):
            raise ValueError(f"Token sequence mismatch at record index {idx}.")

        gold_entities = parse_entities_json(gold_rec.get(target_key))
        if gold_entities is None:
            raise ValueError(f"Invalid gold JSON target at record index {idx}.")

        raw_pred = pred_rec.get(prediction_key)
        pred_entities = parse_entities_json(raw_pred)
        sentence = " ".join(gold_rec.get("tokens", []))

        if pred_entities is None:
            category_counts["invalid_json"] += 1
            sentences_with_errors += 1
            if len(examples) < max_examples:
                examples.append(
                    {
                        "index": idx,
                        "sentence": sentence,
                        "gold": _format_entities(gold_entities),
                        "predicted": str(raw_pred) if raw_pred is not None else "",
                        "categories": ["invalid_json"],
                        "details": f"Invalid JSON/schema; {len(gold_entities)} gold entities counted as FN.",
                    }
                )
            continue

        pred_counts = Counter(pred_entities)
        gold_counts = Counter(gold_entities)

        exact_matches = pred_counts & gold_counts
        rem_pred = list((pred_counts - gold_counts).elements())
        rem_gold = list((gold_counts - pred_counts).elements())

        if not rem_pred and not rem_gold:
            continue

        sentences_with_errors += 1
        row_categories: list[str] = []
        row_notes: list[str] = []

        # 1. Duplicate multiplicity mismatches (exact pair already matched at least once).
        matched_pairs = set(exact_matches.keys())
        next_rem_pred: list[tuple[str, str]] = []
        next_rem_gold: list[tuple[str, str]] = []
        dup_preds = [e for e in rem_pred if e in matched_pairs]
        dup_golds = [e for e in rem_gold if e in matched_pairs]
        for e in rem_pred:
            if e not in matched_pairs:
                next_rem_pred.append(e)
        for e in rem_gold:
            if e not in matched_pairs:
                next_rem_gold.append(e)

        for text, ent_type in dup_preds:
            category_counts["duplicate_mismatch"] += 1
            row_categories.append("duplicate_mismatch")
            row_notes.append(f"over-predicted duplicate ({text}, {ent_type})")
        for text, ent_type in dup_golds:
            category_counts["duplicate_mismatch"] += 1
            row_categories.append("duplicate_mismatch")
            row_notes.append(f"under-predicted duplicate ({text}, {ent_type})")

        rem_pred = next_rem_pred
        rem_gold = next_rem_gold

        # 2. Type confusions (same exact text, wrong entity type).
        used_gold_idx: set[int] = set()
        after_type_pred: list[tuple[str, str]] = []
        for p_text, p_type in rem_pred:
            matched_idx = None
            for g_i, (g_text, g_type) in enumerate(rem_gold):
                if g_i not in used_gold_idx and g_text == p_text and g_type != p_type:
                    matched_idx = g_i
                    break
            if matched_idx is not None:
                used_gold_idx.add(matched_idx)
                _, g_type = rem_gold[matched_idx]
                category_counts["type_confusion"] += 1
                confusion_matrix[g_type][p_type] += 1
                row_categories.append("type_confusion")
                row_notes.append(f"{p_text}: gold={g_type} vs pred={p_type}")
            else:
                after_type_pred.append((p_text, p_type))

        after_type_gold = [
            g for g_i, g in enumerate(rem_gold) if g_i not in used_gold_idx
        ]

        # 3. Boundary mismatches (overlapping spans).
        used_gold_idx = set()
        spurious_preds: list[tuple[str, str]] = []
        for p_text, p_type in after_type_pred:
            matched_idx = None
            for g_i, (g_text, g_type) in enumerate(after_type_gold):
                if g_i not in used_gold_idx and _spans_overlap(p_text, g_text):
                    matched_idx = g_i
                    break
            if matched_idx is not None:
                used_gold_idx.add(matched_idx)
                g_text, g_type = after_type_gold[matched_idx]
                category_counts["boundary_mismatch"] += 1
                row_categories.append("boundary_mismatch")
                row_notes.append(
                    f"gold=({g_text}, {g_type}) vs pred=({p_text}, {p_type})"
                )
            else:
                spurious_preds.append((p_text, p_type))

        omitted_golds = [
            g for g_i, g in enumerate(after_type_gold) if g_i not in used_gold_idx
        ]

        # 4. Spurious entities (FP with no overlap).
        for p_text, p_type in spurious_preds:
            category_counts["spurious_entity"] += 1
            row_categories.append("spurious_entity")
            row_notes.append(f"spurious ({p_text}, {p_type})")

        # 5. Omitted entities (FN with no overlap).
        for g_text, g_type in omitted_golds:
            category_counts["omitted_entity"] += 1
            row_categories.append("omitted_entity")
            row_notes.append(f"missed ({g_text}, {g_type})")

        if len(examples) < max_examples:
            unique_cats = sorted(set(row_categories))
            examples.append(
                {
                    "index": idx,
                    "sentence": sentence,
                    "gold": _format_entities(gold_entities),
                    "predicted": _format_entities(pred_entities),
                    "categories": unique_cats,
                    "details": "; ".join(row_notes),
                }
            )

    return {
        "total_sentences": len(gold_records),
        "sentences_with_errors": sentences_with_errors,
        "category_counts": dict(category_counts),
        "type_confusion_matrix": confusion_matrix,
        "examples_included": len(examples),
        "examples": examples,
    }


def render_error_markdown(report: dict[str, Any]) -> str:
    """Render a markdown summary and table of categorized sentence-level errors."""
    lines: list[str] = [
        "# Automated Error Analysis Output",
        "",
        f"- **Total sentences:** `{report['total_sentences']}`",
        f"- **Sentences with at least one error:** `{report['sentences_with_errors']}`",
        f"- **Examples shown:** `{report['examples_included']}`",
        "",
        "## Error Category Counts",
        "",
        "| Error Category | Count |",
        "|---|---:|",
    ]
    for category, count in sorted(
        report["category_counts"].items(), key=lambda kv: (-kv[1], kv[0])
    ):
        lines.append(f"| `{category}` | {count} |")

    lines.extend(
        [
            "",
            "## Type Confusion Matrix (Gold Rows -> Predicted Columns)",
            "",
            "| Gold \\ Predicted | `PER` | `ORG` | `LOC` |",
            "|---|---:|---:|---:|",
        ]
    )
    cm = report["type_confusion_matrix"]
    for gold_t in ALLOWED_ENTITY_TYPES:
        lines.append(
            f"| `{gold_t}` | {cm[gold_t]['PER']} | {cm[gold_t]['ORG']} | {cm[gold_t]['LOC']} |"
        )

    lines.extend(
        [
            "",
            "## Categorized Error Examples",
            "",
            "| # | Row | Sentence | Gold Entities | Predicted Output | Category | Details |",
            "|---:|---:|---|---|---|---|---|",
        ]
    )
    for num, ex in enumerate(report["examples"], start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(num),
                    str(ex["index"]),
                    _escape_md(ex["sentence"]),
                    f"`{_escape_md(ex['gold'])}`",
                    f"`{_escape_md(ex['predicted'])}`",
                    ", ".join(f"`{c}`" for c in ex["categories"]),
                    _escape_md(ex["details"]),
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def run_error_analysis(
    predictions_path: Path,
    gold_path: Path,
    output_json: Path,
    output_md: Path | None = None,
    prediction_key: str = "prediction",
    target_key: str = "target",
    max_examples: int = 40,
) -> dict[str, Any]:
    """Load JSONL files, categorize errors, and save JSON (+ optional markdown) reports."""
    predictions = load_jsonl(predictions_path)
    gold_records = load_jsonl(gold_path)

    report = analyze_errors(
        predictions=predictions,
        gold_records=gold_records,
        prediction_key=prediction_key,
        target_key=target_key,
        max_examples=max_examples,
    )
    report["predictions_file"] = str(predictions_path)
    report["gold_file"] = str(gold_path)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        with output_md.open("w", encoding="utf-8") as f:
            f.write(render_error_markdown(report))

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for automated NER error analysis."""
    parser = argparse.ArgumentParser(
        description="Categorize Hindi NER prediction errors for Part 4.5 error analysis."
    )
    parser.add_argument("--predictions", type=Path, required=True, help="Predictions JSONL path.")
    parser.add_argument("--gold", type=Path, required=True, help="Gold reference JSONL path.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/error_analysis/error_summary.json"),
        help="Path to write JSON error report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("outputs/error_analysis/error_examples.md"),
        help="Path to write markdown error table.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=40,
        help="Maximum number of sentence-level error examples to include (default: 40).",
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
    """CLI entry point for automated NER error analysis."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    report = run_error_analysis(
        predictions_path=args.predictions,
        gold_path=args.gold,
        output_json=args.output_json,
        output_md=args.output_md,
        prediction_key=args.prediction_key,
        target_key=args.target_key,
        max_examples=args.max_examples,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
