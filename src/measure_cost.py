"""Measure tokenizer efficiency (average tokens per Hindi sentence) for NER cost reporting.

Implements the Part 4.6 cost requirement from the assessment:
- Average number of tokens the model's tokenizer uses per Hindi test sentence.
- Median, min, max, and p95 token counts for distribution transparency.
- Optional comparison of raw sentence tokens vs. whitespace word count (fertility).

Usage:
    python -m src.measure_cost \\
        --gold data/processed/jsonl/test_gold.jsonl \\
        --model-id Qwen/Qwen2.5-1.5B-Instruct \\
        --output outputs/cost_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Protocol

from src.evaluate_ner import load_jsonl


class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface used for unit testing and Hugging Face tokenizers."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ...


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


def compute_token_cost_stats(
    records: list[dict[str, Any]],
    tokenizer: TokenizerProtocol,
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
) -> dict[str, Any]:
    """Compute per-sentence token-length statistics over JSONL records with `tokens`."""
    if not records:
        raise ValueError("Records list is empty; cannot measure tokenizer cost.")

    token_counts: list[int] = []
    word_counts: list[int] = []

    for idx, rec in enumerate(records):
        tokens = rec.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise ValueError(f"Invalid or missing 'tokens' list at record index {idx}.")

        sentence = " ".join(tokens)
        encoded = tokenizer.encode(sentence, add_special_tokens=False)
        token_counts.append(len(encoded))
        word_counts.append(len(tokens))

    total_sentences = len(records)
    total_subword_tokens = sum(token_counts)
    total_words = sum(word_counts)

    sorted_tokens = sorted(float(c) for c in token_counts)
    avg_tokens = total_subword_tokens / total_sentences
    avg_words = total_words / total_sentences
    fertility = (total_subword_tokens / total_words) if total_words > 0 else 0.0

    return {
        "model_id": model_id,
        "total_sentences": total_sentences,
        "total_words": total_words,
        "total_tokenizer_tokens": total_subword_tokens,
        "avg_tokens_per_sentence": round(avg_tokens, 4),
        "avg_words_per_sentence": round(avg_words, 4),
        "tokens_per_word_ratio": round(fertility, 4),
        "min_tokens": int(sorted_tokens[0]),
        "median_tokens": round(percentile_linear(sorted_tokens, 0.5), 2),
        "p95_tokens": round(percentile_linear(sorted_tokens, 0.95), 2),
        "max_tokens": int(sorted_tokens[-1]),
    }


def measure_cost_from_files(
    gold_path: Path,
    model_id: str,
    output_path: Path | None = None,
    inference_seconds: float | None = None,
) -> dict[str, Any]:
    """Load gold JSONL and a Hugging Face tokenizer, compute stats, and save JSON."""
    from transformers import AutoTokenizer

    records = load_jsonl(gold_path)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

    stats = compute_token_cost_stats(records=records, tokenizer=tokenizer, model_id=model_id)
    stats["gold_file"] = str(gold_path)

    if inference_seconds is not None:
        if inference_seconds < 0:
            raise ValueError("inference_seconds must be non-negative.")
        stats["inference_time_seconds"] = round(inference_seconds, 2)
        stats["inference_seconds_per_sentence"] = round(
            inference_seconds / stats["total_sentences"], 4
        )

    resolved_output = (
        output_path
        if output_path is not None
        else Path("outputs") / "cost_summary.json"
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    with resolved_output.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for tokenizer cost measurement."""
    parser = argparse.ArgumentParser(
        description="Measure average tokenizer tokens per Hindi sentence for Part 4.6 cost reporting."
    )
    parser.add_argument(
        "--gold",
        type=Path,
        required=True,
        help="Path to the Hindi NER JSONL file containing a 'tokens' list per row.",
    )
    parser.add_argument(
        "--model-id",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Hugging Face model/tokenizer ID (default: Qwen/Qwen2.5-1.5B-Instruct).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cost_summary.json"),
        help="Path to write JSON summary (default: outputs/cost_summary.json).",
    )
    parser.add_argument(
        "--inference-seconds",
        type=float,
        default=None,
        help="Optional measured test-split inference duration in seconds to record alongside token cost.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for tokenizer cost measurement."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    stats = measure_cost_from_files(
        gold_path=args.gold,
        model_id=args.model_id,
        output_path=args.output,
        inference_seconds=args.inference_seconds,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
