"""Reproducible sentence-level bootstrap confidence interval evaluation for Hindi NER.

Computes point estimates and percentile bootstrap confidence intervals for
PER F1, ORG F1, LOC F1, and overall micro F1 using the same occurrence-aware
exact entity matching methodology as `src/evaluate_ner.py`.

Usage:
    python -m src.bootstrap_ner \\
        --predictions outputs/val_predictions.jsonl \\
        --gold data/processed/jsonl/validation.jsonl \\
        --output outputs/val_bootstrap_ci.json

    # With custom bootstrap settings:
    python -m src.bootstrap_ner \\
        --predictions outputs/val_predictions.jsonl \\
        --gold data/processed/jsonl/validation.jsonl \\
        --n-resamples 2000 \\
        --seed 42 \\
        --confidence-level 0.95 \\
        --output outputs/val_bootstrap_ci.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from typing import Any

from src.evaluate_ner import (
    ALLOWED_ENTITY_TYPES,
    compute_prf1,
    evaluate_records,
    load_jsonl,
    parse_entities_json,
)


def percentile_linear(sorted_values: list[float], q: float) -> float:
    """Compute a linear-interpolated percentile at quantile `q` in [0, 1]."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty list.")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Quantile must be in [0, 1], got {q}.")

    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]

    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def _extract_sentence_counts(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    prediction_key: str,
    target_key: str,
) -> list[tuple[int, int, int, int, int, int, int, int, int]]:
    """Precompute per-sentence (TP, FP, FN) counts for PER, ORG, and LOC."""
    sentence_stats: list[tuple[int, int, int, int, int, int, int, int, int]] = []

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

        pred_entities = parse_entities_json(pred_rec.get(prediction_key))
        if pred_entities is None:
            pred_entities = []

        pred_counts = Counter(pred_entities)
        gold_counts = Counter(gold_entities)

        tp = {"PER": 0, "ORG": 0, "LOC": 0}
        fp = {"PER": 0, "ORG": 0, "LOC": 0}
        fn = {"PER": 0, "ORG": 0, "LOC": 0}

        for (_, ent_type), count in (pred_counts & gold_counts).items():
            tp[ent_type] += count
        for (_, ent_type), count in (pred_counts - gold_counts).items():
            fp[ent_type] += count
        for (_, ent_type), count in (gold_counts - pred_counts).items():
            fn[ent_type] += count

        sentence_stats.append(
            (
                tp["PER"],
                fp["PER"],
                fn["PER"],
                tp["ORG"],
                fp["ORG"],
                fn["ORG"],
                tp["LOC"],
                fp["LOC"],
                fn["LOC"],
            )
        )

    return sentence_stats


def _f1_safe(tp: int, fp: int, fn: int) -> float:
    """Return F1 from TP/FP/FN counts using `compute_prf1` with zero-division safety."""
    return float(compute_prf1(tp, fp, fn)["f1"])


def bootstrap_evaluate_records(
    predictions: list[dict[str, Any]],
    gold_records: list[dict[str, Any]],
    n_resamples: int = 2000,
    seed: int = 42,
    confidence_level: float = 0.95,
    prediction_key: str = "prediction",
    target_key: str = "target",
) -> dict[str, Any]:
    """Run sentence-level bootstrap resampling to compute F1 confidence intervals."""
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(
            f"confidence_level must be strictly between 0 and 1, got {confidence_level}."
        )

    point_eval = evaluate_records(
        predictions=predictions,
        gold_records=gold_records,
        prediction_key=prediction_key,
        target_key=target_key,
    )
    sentence_stats = _extract_sentence_counts(
        predictions=predictions,
        gold_records=gold_records,
        prediction_key=prediction_key,
        target_key=target_key,
    )

    n_sentences = len(sentence_stats)
    rng = random.Random(seed)
    population = range(n_sentences)

    boot_f1: dict[str, list[float]] = {
        "PER_f1": [],
        "ORG_f1": [],
        "LOC_f1": [],
        "overall_micro_f1": [],
    }

    for _ in range(n_resamples):
        tp_per = fp_per = fn_per = 0
        tp_org = fp_org = fn_org = 0
        tp_loc = fp_loc = fn_loc = 0

        for idx in rng.choices(population, k=n_sentences):
            s = sentence_stats[idx]
            tp_per += s[0]
            fp_per += s[1]
            fn_per += s[2]
            tp_org += s[3]
            fp_org += s[4]
            fn_org += s[5]
            tp_loc += s[6]
            fp_loc += s[7]
            fn_loc += s[8]

        boot_f1["PER_f1"].append(_f1_safe(tp_per, fp_per, fn_per))
        boot_f1["ORG_f1"].append(_f1_safe(tp_org, fp_org, fn_org))
        boot_f1["LOC_f1"].append(_f1_safe(tp_loc, fp_loc, fn_loc))
        boot_f1["overall_micro_f1"].append(
            _f1_safe(
                tp_per + tp_org + tp_loc,
                fp_per + fp_org + fp_loc,
                fn_per + fn_org + fn_loc,
            )
        )

    alpha = 1.0 - confidence_level
    lower_q = alpha / 2.0
    upper_q = 1.0 - alpha / 2.0

    metric_map = {
        "PER_f1": float(point_eval["PER"]["f1"]),
        "ORG_f1": float(point_eval["ORG"]["f1"]),
        "LOC_f1": float(point_eval["LOC"]["f1"]),
        "overall_micro_f1": float(point_eval["overall_micro"]["f1"]),
    }

    confidence_intervals: dict[str, dict[str, float]] = {}
    for metric_name, point_val in metric_map.items():
        sorted_samples = sorted(boot_f1[metric_name])
        confidence_intervals[metric_name] = {
            "point_estimate": point_val,
            "lower": percentile_linear(sorted_samples, lower_q),
            "upper": percentile_linear(sorted_samples, upper_q),
            "confidence_level": confidence_level,
        }

    point_estimates = {
        **{ent_type: point_eval[ent_type] for ent_type in ALLOWED_ENTITY_TYPES},
        "overall_micro": point_eval["overall_micro"],
    }

    return {
        "config": {
            "n_resamples": n_resamples,
            "seed": seed,
            "confidence_level": confidence_level,
            "matching_mode": point_eval["matching_mode"],
            "total_sentences": n_sentences,
        },
        "point_estimates": point_estimates,
        "confidence_intervals": confidence_intervals,
        "json_validity": point_eval["json_validity"],
    }


def bootstrap_evaluate_files(
    predictions_path: Path,
    gold_path: Path,
    output_path: Path | None = None,
    n_resamples: int = 2000,
    seed: int = 42,
    confidence_level: float = 0.95,
    prediction_key: str = "prediction",
    target_key: str = "target",
) -> dict[str, Any]:
    """Load JSONL files, compute bootstrap confidence intervals, and save JSON."""
    predictions = load_jsonl(predictions_path)
    gold_records = load_jsonl(gold_path)

    results = bootstrap_evaluate_records(
        predictions=predictions,
        gold_records=gold_records,
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
        prediction_key=prediction_key,
        target_key=target_key,
    )
    results["config"]["predictions_file"] = str(predictions_path)
    results["config"]["gold_file"] = str(gold_path)

    resolved_output = (
        output_path
        if output_path is not None
        else predictions_path.with_name(f"{predictions_path.stem}_bootstrap.json")
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    with resolved_output.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for sentence-level bootstrap evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute sentence-level percentile bootstrap confidence intervals "
            "for Hindi NER JSONL predictions."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m src.bootstrap_ner \\\n"
            "      --predictions outputs/val_predictions.jsonl \\\n"
            "      --gold data/processed/jsonl/validation.jsonl \\\n"
            "      --output outputs/val_bootstrap_ci.json\n"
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
            "Path to save bootstrap JSON results. Defaults to "
            "<predictions_dir>/<predictions_stem>_bootstrap.json."
        ),
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=2000,
        help="Number of bootstrap resamples (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible resampling (default: 42).",
    )
    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Confidence level in (0, 1) for percentile intervals (default: 0.95).",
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
    """CLI entry point for reproducible bootstrap confidence interval calculation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    results = bootstrap_evaluate_files(
        predictions_path=args.predictions,
        gold_path=args.gold,
        output_path=args.output,
        n_resamples=args.n_resamples,
        seed=args.seed,
        confidence_level=args.confidence_level,
        prediction_key=args.prediction_key,
        target_key=args.target_key,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
