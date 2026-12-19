"""Phase 2: Exploratory Data and Label-Noise Analysis for ai4bharat/naamapadam (hi).

This script inspects the dataset schema, split sizes, BIO tag & entity distributions,
invalid BIO transitions, exact duplicates, cross-split overlaps, and real suspicious
examples of machine-generated training label noise.

Important fairness rule:
- `train` and `validation` are analyzed in full (including labels).
- `test` is ONLY inspected for split count, structural validity, and text-only
  duplicate/leakage checks. Test labels are never analyzed or used for rule design.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from typing import Any

from datasets import load_dataset
from tqdm import tqdm

from src.utils import (
    decode_tags,
    detect_ner_columns,
    extract_entities_from_bio,
    extract_label_names,
    is_valid_bio_sequence,
    load_config,
    normalize_sentence_text,
)

# Common Hindi function words / postpositions / auxiliaries that should almost never
# be tagged as standalone named entities in clean NER annotations.
COMMON_HINDI_FUNCTION_WORDS = {
    "के",
    "की",
    "का",
    "को",
    "में",
    "से",
    "पर",
    "ने",
    "और",
    "या",
    "है",
    "हैं",
    "था",
    "थी",
    "थे",
    "हो",
    "कर",
    "लिए",
    "एक",
    "यह",
    "वह",
    "कि",
    "भी",
    "ही",
    "नहीं",
    "तक",
    "द्वारा",
}

# Common punctuation tokens that indicate word-alignment projection noise if tagged as entities.
PUNCTUATION_TOKENS = set(".,!?;:\"'`~()[]{}<>/-_–—।॥|\\@#$%^&*+=")

# High-precision Hindi indicators often present when an entity was missed (all-O long sentences).
LIKELY_ENTITY_MARKERS = {
    "श्री",
    "डॉ",
    "प्रधानमंत्री",
    "मुख्यमंत्री",
    "राष्ट्रपति",
    "मंत्रालय",
    "सरकार",
    "लिमिटेड",
    "बैंक",
    "विश्वविद्यालय",
    "भारत",
    "दिल्ली",
    "मुंबई",
}


def load_naamapadam_hindi(hf_name: str, config_name: str) -> Any:
    """Load the Hugging Face dataset safely across different `datasets` versions.

    Older/script-based datasets may require `trust_remote_code=True` in `datasets` 2.x/3.x.
    """
    try:
        return load_dataset(hf_name, config_name)
    except ValueError as exc:
        if "trust_remote_code" in str(exc):
            return load_dataset(hf_name, config_name, trust_remote_code=True)
        raise


def inspect_dataset_schema(dataset: Any) -> dict[str, Any]:
    """Inspect split names, column names, feature schema, and dataset card metadata."""
    split_names = list(dataset.keys())
    schema_info: dict[str, Any] = {
        "available_splits": split_names,
        "splits": {},
        "dataset_card_metadata": {},
    }

    for split_name in split_names:
        split_obj = dataset[split_name]
        token_col, tag_col = detect_ner_columns(split_obj.column_names)
        label_names = extract_label_names(split_obj, tag_col)
        schema_info["splits"][split_name] = {
            "num_rows": len(split_obj),
            "column_names": list(split_obj.column_names),
            "detected_token_col": token_col,
            "detected_tag_col": tag_col,
            "label_names": label_names,
            "features_repr": {k: str(v) for k, v in split_obj.features.items()},
        }

    # Read metadata from the first available split's DatasetInfo
    first_split = dataset[split_names[0]]
    info = getattr(first_split, "info", None)
    if info is not None:
        schema_info["dataset_card_metadata"] = {
            "description": getattr(info, "description", "") or "",
            "citation": getattr(info, "citation", "") or "",
            "homepage": getattr(info, "homepage", "") or "",
            "license": getattr(info, "license", "") or "",
        }

    return schema_info


def _is_punctuation_only(text: str) -> bool:
    """Return True if every non-space character in text is punctuation."""
    stripped = text.strip()
    return bool(stripped) and all(ch in PUNCTUATION_TOKENS for ch in stripped)


def analyze_labeled_split(
    split_records: Any,
    split_name: str,
    token_col: str,
    tag_col: str,
    label_names: list[str] | None,
    min_tokens: int = 3,
    max_tokens: int = 128,
    collect_suspicious: bool = False,
    max_suspicious_per_category: int = 5,
    max_suspicious_total: int = 20,
) -> dict[str, Any]:
    """Run structural, BIO, entity, duplicate, and noise analysis on a labeled split.

    Args:
        split_records: Iterable of dataset examples (e.g., dataset['train']).
        split_name: Name of the split ('train' or 'validation').
        token_col: Name of the token column.
        tag_col: Name of the NER tag column.
        label_names: List mapping tag IDs to BIO strings, or None if already strings.
        min_tokens: Lower length threshold for flagging very short sentences.
        max_tokens: Upper length threshold for flagging very long sentences.
        collect_suspicious: Whether to collect concrete suspicious noisy examples.
        max_suspicious_per_category: Cap per noise category to keep examples diverse.
        max_suspicious_total: Overall cap on saved suspicious examples.

    Returns:
        Dictionary of summary statistics, sentence/token sets for overlap checks,
        and optional suspicious examples.
    """
    num_rows = 0
    total_tokens = 0
    lengths: list[int] = []

    empty_examples = 0
    length_mismatch_examples = 0
    whitespace_token_examples = 0
    too_short_examples = 0
    too_long_examples = 0
    all_o_examples = 0

    bio_tag_counts: Counter[str] = Counter()
    entity_type_counts: Counter[str] = Counter()
    invalid_bio_sentence_count = 0
    invalid_bio_transition_count = 0
    invalid_transition_reasons: Counter[str] = Counter()
    invalid_transition_pairs: Counter[str] = Counter()

    sentence_counts: Counter[str] = Counter()
    # Store hashes of tag tuples instead of full string tuples to keep RAM low on ~986k rows
    sentence_to_tag_sigs: dict[str, set[int]] = defaultdict(set)
    token_vocab: Counter[str] = Counter()

    suspicious_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _add_suspicious(category: str, row_idx: int, reason: str, tokens: list[str], tags: list[str]) -> None:
        if not collect_suspicious:
            return
        if len(suspicious_by_category[category]) >= max_suspicious_per_category:
            return
        suspicious_by_category[category].append(
            {
                "row_index": row_idx,
                "category": category,
                "reason": reason,
                "tokens": tokens[:40],
                "tags": tags[:40],
                "truncated": len(tokens) > 40,
                "sentence_preview": " ".join(tokens[:40]),
            }
        )

    for idx, row in enumerate(tqdm(split_records, desc=f"Analyzing {split_name}")):
        num_rows += 1
        tokens = list(row[token_col])
        raw_tags = list(row[tag_col])
        tags = decode_tags(raw_tags, label_names)

        # Structural checks
        if len(tokens) == 0:
            empty_examples += 1
            continue
        if len(tokens) != len(tags):
            length_mismatch_examples += 1
            continue
        if any(not str(t).strip() for t in tokens):
            whitespace_token_examples += 1

        seq_len = len(tokens)
        lengths.append(seq_len)
        total_tokens += seq_len

        if seq_len < min_tokens:
            too_short_examples += 1
        if seq_len > max_tokens:
            too_long_examples += 1

        # Token vocabulary & sentence duplicate tracking
        for tok in tokens:
            token_vocab[tok] += 1

        norm_sent = normalize_sentence_text(tokens)
        if norm_sent:
            sentence_counts[norm_sent] += 1
            if collect_suspicious and len(sentence_to_tag_sigs[norm_sent]) < 3:
                sentence_to_tag_sigs[norm_sent].add(hash(tuple(tags)))

        # BIO tag distribution
        for tag in tags:
            bio_tag_counts[tag] += 1

        if all(tag == "O" for tag in tags):
            all_o_examples += 1

        # BIO transition validity
        is_valid, violations = is_valid_bio_sequence(tags)
        if not is_valid:
            invalid_bio_sentence_count += 1
            invalid_bio_transition_count += len(violations)
            for v in violations:
                invalid_transition_reasons[v["reason"]] += 1
                pair_key = f"{v['prev_tag']} -> {v['curr_tag']}"
                invalid_transition_pairs[pair_key] += 1
            _add_suspicious(
                category="invalid_bio_transition",
                row_idx=idx,
                reason=f"Invalid BIO transition: {violations[0]['reason']} ({violations[0]['prev_tag']} -> {violations[0]['curr_tag']})",
                tokens=tokens,
                tags=tags,
            )

        # Entity extraction & suspicious training label heuristics
        entities = extract_entities_from_bio(tokens, tags)
        for ent in entities:
            entity_type_counts[ent["type"]] += 1

            if collect_suspicious:
                if _is_punctuation_only(ent["text"]):
                    _add_suspicious(
                        category="punctuation_tagged_as_entity",
                        row_idx=idx,
                        reason=f"Punctuation token '{ent['text']}' tagged as {ent['type']}",
                        tokens=tokens,
                        tags=tags,
                    )
                elif ent["text"] in COMMON_HINDI_FUNCTION_WORDS:
                    _add_suspicious(
                        category="function_word_tagged_as_entity",
                        row_idx=idx,
                        reason=f"Common Hindi function word '{ent['text']}' tagged as {ent['type']}",
                        tokens=tokens,
                        tags=tags,
                    )
                elif ent["length"] >= 7:
                    _add_suspicious(
                        category="overly_long_entity_span",
                        row_idx=idx,
                        reason=f"Suspiciously long {ent['type']} span ({ent['length']} tokens): '{ent['text']}'",
                        tokens=tokens,
                        tags=tags,
                    )

        if collect_suspicious and seq_len >= 15 and all(tag == "O" for tag in tags):
            matched_markers = [t for t in tokens if t in LIKELY_ENTITY_MARKERS]
            if matched_markers:
                _add_suspicious(
                    category="possible_missed_entity_all_o",
                    row_idx=idx,
                    reason=f"Long sentence ({seq_len} tokens) has all 'O' tags despite entity cue(s): {matched_markers[:3]}",
                    tokens=tokens,
                    tags=tags,
                )

    # Duplicate statistics within the split
    duplicate_unique_sentences = sum(1 for c in sentence_counts.values() if c > 1)
    duplicate_extra_rows = sum(c - 1 for c in sentence_counts.values() if c > 1)

    conflicting_duplicate_sentences = 0
    if collect_suspicious:
        for sent, sigs in sentence_to_tag_sigs.items():
            if len(sigs) > 1:
                conflicting_duplicate_sentences += 1

    # Add conflicting duplicate examples if found
    if collect_suspicious and conflicting_duplicate_sentences > 0:
        conflicting_keys = {
            sent for sent, sigs in sentence_to_tag_sigs.items() if len(sigs) > 1
        }
        seen_conflict: set[str] = set()
        for idx, row in enumerate(split_records):
            if len(suspicious_by_category["conflicting_duplicate_labels"]) >= max_suspicious_per_category:
                break
            tokens = list(row[token_col])
            norm_sent = normalize_sentence_text(tokens)
            if norm_sent in conflicting_keys and norm_sent not in seen_conflict:
                seen_conflict.add(norm_sent)
                tags = decode_tags(list(row[tag_col]), label_names)
                _add_suspicious(
                    category="conflicting_duplicate_labels",
                    row_idx=idx,
                    reason="Exact sentence appears multiple times in train with conflicting BIO tags",
                    tokens=tokens,
                    tags=tags,
                )

    # Flatten suspicious examples cleanly up to max_suspicious_total
    suspicious_examples: list[dict[str, Any]] = []
    for cat_examples in suspicious_by_category.values():
        for ex in cat_examples:
            if len(suspicious_examples) < max_suspicious_total:
                suspicious_examples.append(ex)

    length_stats = (
        {
            "min": min(lengths),
            "max": max(lengths),
            "mean": round(statistics.mean(lengths), 2),
            "median": round(statistics.median(lengths), 2),
        }
        if lengths
        else {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
    )

    return {
        "summary": {
            "num_rows": num_rows,
            "total_tokens": total_tokens,
            "unique_tokens": len(token_vocab),
            "unique_sentences": len(sentence_counts),
            "duplicate_unique_sentences": duplicate_unique_sentences,
            "duplicate_extra_rows": duplicate_extra_rows,
            "conflicting_duplicate_sentences": conflicting_duplicate_sentences if collect_suspicious else None,
            "empty_examples": empty_examples,
            "length_mismatch_examples": length_mismatch_examples,
            "whitespace_token_examples": whitespace_token_examples,
            "too_short_examples": too_short_examples,
            "too_long_examples": too_long_examples,
            "all_o_examples": all_o_examples,
            "all_o_ratio": round(all_o_examples / num_rows, 4) if num_rows else 0.0,
            "sentence_length_stats": length_stats,
            "bio_tag_counts": dict(bio_tag_counts.most_common()),
            "entity_type_counts": dict(entity_type_counts.most_common()),
            "total_entities": sum(entity_type_counts.values()),
            "invalid_bio_sentence_count": invalid_bio_sentence_count,
            "invalid_bio_transition_count": invalid_bio_transition_count,
            "invalid_transition_reasons": dict(invalid_transition_reasons.most_common()),
            "top_invalid_transition_pairs": dict(invalid_transition_pairs.most_common(15)),
        },
        "sentence_counts": sentence_counts,
        "token_vocab": set(token_vocab.keys()),
        "suspicious_examples": suspicious_examples,
    }


def analyze_test_structure_only(
    test_records: Any,
    token_col: str,
    tag_col: str,
    min_tokens: int = 3,
    max_tokens: int = 128,
) -> dict[str, Any]:
    """Inspect ONLY row count, structural validity, and text tokens on the test split.

    Never reads or summarizes test NER labels so test evaluation remains strictly unbiased.
    """
    num_rows = 0
    total_tokens = 0
    empty_examples = 0
    length_mismatch_examples = 0
    too_short_examples = 0
    too_long_examples = 0
    lengths: list[int] = []
    sentence_counts: Counter[str] = Counter()
    token_vocab: set[str] = set()

    for row in tqdm(test_records, desc="Checking test structure (text-only)"):
        num_rows += 1
        tokens = list(row[token_col])
        raw_tags = row[tag_col]

        if len(tokens) == 0:
            empty_examples += 1
            continue
        if len(tokens) != len(raw_tags):
            length_mismatch_examples += 1
            continue

        seq_len = len(tokens)
        lengths.append(seq_len)
        total_tokens += seq_len
        if seq_len < min_tokens:
            too_short_examples += 1
        if seq_len > max_tokens:
            too_long_examples += 1

        token_vocab.update(tokens)
        norm_sent = normalize_sentence_text(tokens)
        if norm_sent:
            sentence_counts[norm_sent] += 1

    duplicate_unique = sum(1 for c in sentence_counts.values() if c > 1)
    duplicate_extra = sum(c - 1 for c in sentence_counts.values() if c > 1)

    return {
        "summary": {
            "num_rows": num_rows,
            "total_tokens": total_tokens,
            "unique_tokens": len(token_vocab),
            "unique_sentences": len(sentence_counts),
            "duplicate_unique_sentences": duplicate_unique,
            "duplicate_extra_rows": duplicate_extra,
            "empty_examples": empty_examples,
            "length_mismatch_examples": length_mismatch_examples,
            "too_short_examples": too_short_examples,
            "too_long_examples": too_long_examples,
            "note": "Test NER labels were intentionally NOT inspected to prevent evaluation bias.",
        },
        "sentence_counts": sentence_counts,
        "token_vocab": token_vocab,
    }


def compute_cross_split_overlap(
    split_sentences: dict[str, Counter[str]],
    split_vocabs: dict[str, set[str]],
) -> dict[str, Any]:
    """Compute exact sentence overlap and token vocabulary overlap across splits."""
    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    sentence_overlaps: dict[str, Any] = {}
    token_overlaps: dict[str, Any] = {}

    for left, right in pairs:
        if left not in split_sentences or right not in split_sentences:
            continue
        left_sents = split_sentences[left]
        right_sents = split_sentences[right]
        shared_sents = set(left_sents.keys()) & set(right_sents.keys())

        sentence_overlaps[f"{left}_vs_{right}"] = {
            "shared_unique_sentences": len(shared_sents),
            f"affected_rows_in_{left}": sum(left_sents[s] for s in shared_sents),
            f"affected_rows_in_{right}": sum(right_sents[s] for s in shared_sents),
        }

        left_tok = split_vocabs[left]
        right_tok = split_vocabs[right]
        shared_tok = left_tok & right_tok
        token_overlaps[f"{left}_vs_{right}"] = {
            f"{left}_vocab_size": len(left_tok),
            f"{right}_vocab_size": len(right_tok),
            "shared_unique_tokens": len(shared_tok),
            f"{right}_token_coverage_by_{left}": round(len(shared_tok) / len(right_tok), 4) if right_tok else 0.0,
        }

    return {
        "sentence_overlaps": sentence_overlaps,
        "token_vocab_overlaps": token_overlaps,
    }


def build_recommended_cleaning_rules(report: dict[str, Any]) -> list[dict[str, str]]:
    """Generate documented, justified cleaning rules for Phase 3 without mutating data yet."""
    train_summary = report["splits_analysis"].get("train", {})
    overlaps = report["cross_split_overlap"]["sentence_overlaps"]
    train_vs_val = overlaps.get("train_vs_validation", {}).get("shared_unique_sentences", 0)
    train_vs_test = overlaps.get("train_vs_test", {}).get("shared_unique_sentences", 0)

    return [
        {
            "rule_id": "R1_structural_validity",
            "action": "Drop any row with empty tokens or len(tokens) != len(ner_tags).",
            "reason": (
                f"Observed {train_summary.get('empty_examples', 0)} empty rows and "
                f"{train_summary.get('length_mismatch_examples', 0)} length mismatches in train; "
                "misaligned sequences cannot be trained or evaluated safely."
            ),
        },
        {
            "rule_id": "R2_remove_cross_split_leakage",
            "action": "Remove sentences from train that exactly match validation or test sentences.",
            "reason": (
                f"Found {train_vs_val} shared sentences with validation and {train_vs_test} "
                "shared sentences with test. Removing them from train prevents evaluation leakage."
            ),
        },
        {
            "rule_id": "R3_deduplicate_train",
            "action": "Deduplicate exact repeated sentences in train (and drop conflicting duplicates).",
            "reason": (
                f"Found {train_summary.get('duplicate_extra_rows', 0)} extra duplicate rows in train "
                f"and {train_summary.get('conflicting_duplicate_sentences', 0)} conflicting-label groups; "
                "deduplication prevents overfitting and contradictory gradients."
            ),
        },
        {
            "rule_id": "R4_repair_or_filter_invalid_bio",
            "action": "Repair simple orphan I-X tags (after O or start -> B-X) or filter inconsistent BIO sequences in train.",
            "reason": (
                f"Observed {train_summary.get('invalid_bio_sentence_count', 0)} train sentences with "
                f"{train_summary.get('invalid_bio_transition_count', 0)} invalid BIO transitions."
            ),
        },
        {
            "rule_id": "R5_filter_extreme_lengths_and_noise",
            "action": "Filter train sequences outside configured token length bounds and severe punctuation-only entity noise.",
            "reason": (
                "Machine-projected Naamapadam train labels can contain noisy fragments and alignment artifacts; "
                "every dropped example count will be logged transparently in Phase 3."
            ),
        },
        {
            "rule_id": "R6_preserve_test_untouched",
            "action": "Never modify, filter, or train on the test split.",
            "reason": "Test must remain an untouched, human-annotated benchmark for honest final evaluation.",
        },
    ]


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format the JSON quality report into a clear, beginner-friendly Markdown document."""
    lines: list[str] = [
        "# Phase 2: Data & Label-Noise Analysis Report (`ai4bharat/naamapadam`, `hi`)",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset:** `{report['dataset_name']}` (config: `{report['config_name']}`)",
        f"- **Assessment PDF Comparison:** {report['assessment_pdf_comparison']}",
        "",
        "---",
        "",
        "## 1. Dataset Schema & Split Sizes",
        "",
        "| Split | Rows | Token Column | Tag Column | Empty Rows | Length Mismatches |",
        "|---|---:|---|---|---:|---:|",
    ]

    for split_name, schema in report["schema"]["splits"].items():
        stats = report["splits_analysis"].get(split_name, {})
        lines.append(
            f"| `{split_name}` | {schema['num_rows']:,} | `{schema['detected_token_col']}` | "
            f"`{schema['detected_tag_col']}` | {stats.get('empty_examples', 0)} | "
            f"{stats.get('length_mismatch_examples', 0)} |"
        )

    first_split_schema = next(iter(report["schema"]["splits"].values()))
    lines.extend(
        [
            "",
            f"- **Detected BIO `label_names`:** `{first_split_schema.get('label_names')}`",
            "",
            "---",
            "",
            "## 2. Label, Entity, & BIO Noise Analysis (`train` and `validation`)",
            "",
        ]
    )

    for split_name in ("train", "validation"):
        stats = report["splits_analysis"].get(split_name)
        if not stats:
            continue
        lines.extend(
            [
                f"### Split: `{split_name}`",
                f"- **Total tokens:** {stats['total_tokens']:,} (unique: {stats['unique_tokens']:,})",
                f"- **Sentence length (min / mean / median / max):** "
                f"{stats['sentence_length_stats']['min']} / {stats['sentence_length_stats']['mean']} / "
                f"{stats['sentence_length_stats']['median']} / {stats['sentence_length_stats']['max']}",
                f"- **All-`O` sentences (no entities):** {stats['all_o_examples']:,} ({stats['all_o_ratio'] * 100:.2f}%)",
                f"- **Duplicate extra rows within split:** {stats['duplicate_extra_rows']:,}",
                f"- **Invalid BIO sentences:** {stats['invalid_bio_sentence_count']:,} "
                f"(total invalid transitions: {stats['invalid_bio_transition_count']:,})",
                f"- **Entity type counts:** `{stats['entity_type_counts']}`",
                f"- **BIO tag counts:** `{stats['bio_tag_counts']}`",
                f"- **Invalid transition reasons:** `{stats['invalid_transition_reasons']}`",
                "",
            ]
        )

    lines.extend(["---", "", "## 3. Cross-Split Overlap & Leakage Check", ""])
    for pair_name, ov in report["cross_split_overlap"]["sentence_overlaps"].items():
        lines.append(f"- **`{pair_name}` exact sentence overlaps:** `{ov}`")
    for pair_name, ov in report["cross_split_overlap"]["token_vocab_overlaps"].items():
        lines.append(f"- **`{pair_name}` token vocabulary overlap:** `{ov}`")

    lines.extend(["", "---", "", "## 4. Sample Suspicious Training Labels", ""])
    suspicious = report.get("suspicious_training_examples", [])
    if not suspicious:
        lines.append("_No suspicious examples collected._")
    else:
        for i, ex in enumerate(suspicious, start=1):
            paired = " ".join(f"{tok}/{tag}" for tok, tag in zip(ex["tokens"], ex["tags"]))
            lines.extend(
                [
                    f"{i}. **[{ex['category']}]** (train row `{ex['row_index']}`): {ex['reason']}",
                    f"   - `{paired}`",
                ]
            )

    lines.extend(["", "---", "", "## 5. Recommended Cleaning Rules (For Phase 3)", ""])
    for rule in report["recommended_cleaning_rules"]:
        lines.append(f"- **`{rule['rule_id']}`:** {rule['action']} — *Reason:* {rule['reason']}")

    return "\n".join(lines) + "\n"


def run_analysis(config_path: str | Path = "configs/config.yaml", max_rows: int | None = None) -> dict[str, Any]:
    """Run the full Phase 2 exploratory data and label-noise analysis pipeline."""
    cfg = load_config(config_path)
    hf_name = cfg["dataset"]["hf_name"]
    config_name = cfg["dataset"]["config_name"]
    train_split = cfg["dataset"]["train_split"]
    val_split = cfg["dataset"]["val_split"]
    test_split = cfg["dataset"]["test_split"]
    min_tokens = cfg["data_prep"]["min_tokens"]
    max_tokens = cfg["data_prep"]["max_tokens"]
    out_dir = Path(cfg["outputs"].get("data_analysis_dir", "outputs/data_analysis"))
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_naamapadam_hindi(hf_name, config_name)
    schema = inspect_dataset_schema(dataset)

    splits_analysis: dict[str, Any] = {}
    split_sentences: dict[str, Counter[str]] = {}
    split_vocabs: dict[str, set[str]] = {}
    suspicious_examples: list[dict[str, Any]] = []

    for split_name in (train_split, val_split):
        if split_name not in dataset:
            continue
        split_obj = dataset[split_name]
        if max_rows is not None:
            split_obj = split_obj.select(range(min(max_rows, len(split_obj))))
        split_schema = schema["splits"][split_name]
        res = analyze_labeled_split(
            split_records=split_obj,
            split_name=split_name,
            token_col=split_schema["detected_token_col"],
            tag_col=split_schema["detected_tag_col"],
            label_names=split_schema["label_names"],
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            collect_suspicious=(split_name == train_split),
        )
        splits_analysis[split_name] = res["summary"]
        split_sentences[split_name] = res["sentence_counts"]
        split_vocabs[split_name] = res["token_vocab"]
        if split_name == train_split:
            suspicious_examples = res["suspicious_examples"]

    if test_split in dataset:
        test_obj = dataset[test_split]
        if max_rows is not None:
            test_obj = test_obj.select(range(min(max_rows, len(test_obj))))
        test_schema = schema["splits"][test_split]
        test_res = analyze_test_structure_only(
            test_records=test_obj,
            token_col=test_schema["detected_token_col"],
            tag_col=test_schema["detected_tag_col"],
            min_tokens=min_tokens,
            max_tokens=max_tokens,
        )
        splits_analysis[test_split] = test_res["summary"]
        split_sentences[test_split] = test_res["sentence_counts"]
        split_vocabs[test_split] = test_res["token_vocab"]

    cross_split_overlap = compute_cross_split_overlap(split_sentences, split_vocabs)

    report: dict[str, Any] = {
        "status": "COMPLETED",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": hf_name,
        "config_name": config_name,
        "max_rows_limit": max_rows,
        "assessment_pdf_comparison": (
            "No assessment PDF file was found in the workspace; compare the actual split row counts "
            "reported in `schema.splits` directly against your assessment PDF."
        ),
        "schema": schema,
        "splits_analysis": splits_analysis,
        "cross_split_overlap": cross_split_overlap,
        "suspicious_training_examples": suspicious_examples,
    }
    report["recommended_cleaning_rules"] = build_recommended_cleaning_rules(report)

    json_path = out_dir / "data_quality_report.json"
    md_path = out_dir / "data_quality_report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    with md_path.open("w", encoding="utf-8") as f:
        f.write(render_markdown_report(report))

    print(f"Saved JSON report to: {json_path}")
    print(f"Saved Markdown report to: {md_path}")
    return report


def main() -> None:
    """CLI entry point for Phase 2 data analysis."""
    parser = argparse.ArgumentParser(description="Analyze ai4bharat/naamapadam (hi) data quality.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row cap per split for fast smoke tests (omit for full dataset analysis).",
    )
    args = parser.parse_args()
    run_analysis(config_path=args.config, max_rows=args.max_rows)


if __name__ == "__main__":
    main()
