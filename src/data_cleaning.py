"""Phase 3: Reproducible, memory-conscious data cleaning for ai4bharat/naamapadam (hi).

This module cleans the Hindi Naamapadam dataset without modifying the original raw
data or test split:
1. Preserves `test` untouched and NEVER reads `test` labels during cleaning.
2. Removes structurally malformed rows (empty or token/tag length mismatch) and logs counts.
3. Removes `train` sentences whose normalized token sequences overlap `validation` or `test`.
4. Deduplicates exact repeated sentences in `train`, keeping the first occurrence.
5. Repairs invalid `I-X` BIO transitions in `train` to `B-X` while preserving valid `I-X`
   continuations, and logs every individual repair to JSONL.
6. Preserves `validation_original` and creates `validation_model_selection` excluding
   sentences that overlap `test` (preventing ~357-sentence test leakage during model selection).
7. Saves the processed `DatasetDict` via Hugging Face `save_to_disk()` under `data/processed/`
   and writes a full audit report to `outputs/data_analysis/cleaning_summary.json`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

from datasets import DatasetDict, load_dataset
from tqdm import tqdm

from src.utils import (
    decode_tags,
    detect_ner_columns,
    extract_label_names,
    load_config,
    normalize_sentence_text,
    parse_bio_tag,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def repair_bio_tags(tags: list[str]) -> tuple[list[str], list[dict[str, Any]]]:
    """Repair invalid BIO transitions in a tag sequence while preserving valid ones.

    Rules:
    - An `I-X` tag at position 0 is repaired to `B-X`.
    - An `I-X` tag following `O` (or an unrecognized tag) is repaired to `B-X`.
    - An `I-X` tag following `B-Y` or `I-Y` where `Y != X` is repaired to `B-X`.
    - Valid `I-X` continuations following `B-X` or `I-X` (including repaired ones)
      are preserved unchanged.

    Args:
        tags: Sequence of BIO tag strings for one sentence.

    Returns:
        Tuple of (repaired_tags, repair_events), where each repair event records
        `position`, `old_tag`, `new_tag`, `prev_tag`, and `reason`.
    """
    repaired: list[str] = []
    repairs: list[dict[str, Any]] = []
    prev_prefix = "O"
    prev_type: str | None = None

    for idx, tag in enumerate(tags):
        prefix, ent_type = parse_bio_tag(tag)

        if prefix == "INVALID":
            new_tag = "O"
            repairs.append(
                {
                    "position": idx,
                    "old_tag": tag,
                    "new_tag": new_tag,
                    "prev_tag": repaired[-1] if repaired else None,
                    "reason": "unrecognized_tag_converted_to_o",
                }
            )
            repaired.append(new_tag)
            prev_prefix, prev_type = "O", None
            continue

        if prefix == "I":
            reason: str | None = None
            if idx == 0:
                reason = "i_tag_at_sentence_start"
            elif prev_prefix == "O":
                reason = "i_tag_after_outside"
            elif prev_type != ent_type:
                reason = "i_tag_entity_type_mismatch"

            if reason is not None:
                new_tag = f"B-{ent_type}"
                repairs.append(
                    {
                        "position": idx,
                        "old_tag": tag,
                        "new_tag": new_tag,
                        "prev_tag": repaired[-1] if repaired else None,
                        "reason": reason,
                    }
                )
                repaired.append(new_tag)
                prev_prefix, prev_type = "B", ent_type
                continue

        repaired.append(tag)
        prev_prefix, prev_type = prefix, ent_type

    return repaired, repairs


def extract_token_sentence_set(dataset_split: Any, token_col: str, split_label: str) -> set[str]:
    """Extract normalized token-only sentence strings from a split.

    Crucially, this function ONLY reads `dataset_split[token_col]` and never accesses
    the NER tag column, guaranteeing that test labels are never inspected.
    """
    sentence_set: set[str] = set()
    for tokens in tqdm(dataset_split[token_col], desc=f"Indexing {split_label} token sequences"):
        norm = normalize_sentence_text(list(tokens))
        if norm:
            sentence_set.add(norm)
    return sentence_set


def select_clean_train_indices(
    train_split: Any,
    token_col: str,
    tag_col: str,
    val_sentences: set[str],
    test_sentences: set[str],
    scan_batch_size: int = 5000,
) -> tuple[list[int], dict[str, int]]:
    """Scan train in Arrow batches to choose kept row indices and account for every dropped row.

    Dropping order (mutually exclusive accounting so no example is silently lost):
    1. Structural invalidity (empty tokens, token/tag length mismatch, blank text)
    2. Cross-split overlap with validation and/or test
    3. Exact duplicate within train (retaining first occurrence)
    """
    keep_indices: list[int] = []
    seen_train: set[str] = set()

    stats = {
        "input_rows": 0,
        "kept_rows": 0,
        "dropped_empty": 0,
        "dropped_length_mismatch": 0,
        "dropped_blank_sentence": 0,
        "removed_overlap_val_only": 0,
        "removed_overlap_test_only": 0,
        "removed_overlap_val_and_test": 0,
        "removed_total_overlap": 0,
        "removed_duplicates": 0,
    }

    num_rows = len(train_split)
    for start in tqdm(range(0, num_rows, scan_batch_size), desc="Scanning train for duplicates & leakage"):
        end = min(start + scan_batch_size, num_rows)
        batch = train_split[start:end]
        # Support both HF Dataset column-dict slicing and list-of-dicts inputs
        if isinstance(batch, dict):
            batch_tokens = batch[token_col]
            batch_tags = batch[tag_col]
        else:
            batch_tokens = [r[token_col] for r in batch]
            batch_tags = [r[tag_col] for r in batch]

        for offset, (tokens, raw_tags) in enumerate(zip(batch_tokens, batch_tags)):
            idx = start + offset
            stats["input_rows"] += 1

            if len(tokens) == 0:
                stats["dropped_empty"] += 1
                continue
            if len(tokens) != len(raw_tags):
                stats["dropped_length_mismatch"] += 1
                continue

            norm = normalize_sentence_text(tokens)
            if not norm:
                stats["dropped_blank_sentence"] += 1
                continue

            in_val = norm in val_sentences
            in_test = norm in test_sentences
            if in_val or in_test:
                if in_val and in_test:
                    stats["removed_overlap_val_and_test"] += 1
                elif in_val:
                    stats["removed_overlap_val_only"] += 1
                else:
                    stats["removed_overlap_test_only"] += 1
                stats["removed_total_overlap"] += 1
                continue

            if norm in seen_train:
                stats["removed_duplicates"] += 1
                continue

            seen_train.add(norm)
            keep_indices.append(idx)

    stats["kept_rows"] = len(keep_indices)
    return keep_indices, stats


def repair_train_bio_in_batches(
    filtered_train: Any,
    keep_indices: list[int],
    tag_col: str,
    label_names: list[str] | None,
    repair_log_path: Path,
    batch_size: int = 2000,
) -> tuple[Any, dict[str, Any]]:
    """Repair invalid BIO transitions in the filtered train split using batched `.map()`.

    Preserves the original Hugging Face `ClassLabel` feature schema and writes every
    individual repair record to `repair_log_path` in JSONL format.
    """
    repair_log_path.parent.mkdir(parents=True, exist_ok=True)
    tags_are_ints = label_names is not None
    tag_to_id = {name: idx for idx, name in enumerate(label_names)} if label_names else {}

    repair_stats: dict[str, Any] = {
        "sentences_checked": 0,
        "sentences_repaired": 0,
        "total_tags_repaired": 0,
        "repairs_by_reason": {},
        "repairs_by_transition": {},
        "sample_repairs": [],
    }

    with repair_log_path.open("w", encoding="utf-8") as log_f:

        def _repair_batch(batch: dict[str, list[Any]], indices: list[int]) -> dict[str, list[Any]]:
            updated_tag_col: list[Any] = []
            for local_pos, raw_tags in enumerate(batch[tag_col]):
                repair_stats["sentences_checked"] += 1
                str_tags = decode_tags(list(raw_tags), label_names)
                repaired_strs, events = repair_bio_tags(str_tags)

                if events:
                    repair_stats["sentences_repaired"] += 1
                    repair_stats["total_tags_repaired"] += len(events)
                    orig_row_idx = keep_indices[indices[local_pos]]

                    for ev in events:
                        reason = ev["reason"]
                        trans_key = f"{ev['old_tag']} -> {ev['new_tag']}"
                        repair_stats["repairs_by_reason"][reason] = (
                            repair_stats["repairs_by_reason"].get(reason, 0) + 1
                        )
                        repair_stats["repairs_by_transition"][trans_key] = (
                            repair_stats["repairs_by_transition"].get(trans_key, 0) + 1
                        )
                        record = {
                            "split": "train",
                            "original_row_index": orig_row_idx,
                            "cleaned_row_index": indices[local_pos],
                            **ev,
                        }
                        log_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        if len(repair_stats["sample_repairs"]) < 15:
                            repair_stats["sample_repairs"].append(record)

                if tags_are_ints:
                    updated_tag_col.append([tag_to_id[t] for t in repaired_strs])
                else:
                    updated_tag_col.append(repaired_strs)

            return {tag_col: updated_tag_col}

        repaired_train = filtered_train.map(
            _repair_batch,
            with_indices=True,
            batched=True,
            batch_size=batch_size,
            features=filtered_train.features,
            load_from_cache_file=False,
            desc="Repairing invalid BIO transitions in train",
        )

    return repaired_train, repair_stats


def build_model_selection_validation(
    val_split: Any,
    token_col: str,
    test_sentences: set[str],
) -> tuple[Any, dict[str, int]]:
    """Create a validation split for checkpoint selection excluding test overlaps."""
    keep_val_indices: list[int] = []
    excluded_test_overlap = 0

    for idx, tokens in enumerate(tqdm(val_split[token_col], desc="Filtering validation vs test overlap")):
        norm = normalize_sentence_text(list(tokens))
        if norm in test_sentences:
            excluded_test_overlap += 1
            continue
        keep_val_indices.append(idx)

    val_model_selection = val_split.select(keep_val_indices)
    val_stats = {
        "original_validation_rows": len(val_split),
        "excluded_due_to_test_overlap": excluded_test_overlap,
        "model_selection_validation_rows": len(val_model_selection),
    }
    return val_model_selection, val_stats


def clean_dataset_splits(
    raw_dataset: DatasetDict,
    train_split_name: str = "train",
    val_split_name: str = "validation",
    test_split_name: str = "test",
    repair_log_path: Path = Path("outputs/data_analysis/bio_repairs_log.jsonl"),
    batch_size: int = 2000,
) -> tuple[DatasetDict, dict[str, Any]]:
    """Run the full reproducible cleaning pipeline on a loaded DatasetDict.

    Args:
        raw_dataset: Original unmodified Hugging Face DatasetDict.
        train_split_name: Name of the training split.
        val_split_name: Name of the validation split.
        test_split_name: Name of the test split.
        repair_log_path: JSONL output file logging every individual BIO tag repair.
        batch_size: Batch size for memory-conscious `.map()` BIO repair.

    Returns:
        Tuple of (processed_dataset_dict, cleaning_summary_dict).
    """
    raw_train = raw_dataset[train_split_name]
    raw_val = raw_dataset[val_split_name]
    raw_test = raw_dataset[test_split_name]

    token_col, tag_col = detect_ner_columns(raw_train.column_names)
    label_names = extract_label_names(raw_train, tag_col)

    logger.info("Detected columns: token_col='%s', tag_col='%s'", token_col, tag_col)
    logger.info("Detected label_names: %s", label_names)

    # Extract normalized token-only sentences for validation and test (never read test labels!)
    val_sentences = extract_token_sentence_set(raw_val, token_col, val_split_name)
    test_sentences = extract_token_sentence_set(raw_test, token_col, test_split_name)

    # 1. Clean train: structural checks + val/test overlap removal + dedup (keep first)
    keep_indices, train_filter_stats = select_clean_train_indices(
        train_split=raw_train,
        token_col=token_col,
        tag_col=tag_col,
        val_sentences=val_sentences,
        test_sentences=test_sentences,
    )
    filtered_train = raw_train.select(keep_indices)

    # Verify exact row accounting so no training example is silently discarded
    accounted = (
        train_filter_stats["kept_rows"]
        + train_filter_stats["dropped_empty"]
        + train_filter_stats["dropped_length_mismatch"]
        + train_filter_stats["dropped_blank_sentence"]
        + train_filter_stats["removed_total_overlap"]
        + train_filter_stats["removed_duplicates"]
    )
    if accounted != train_filter_stats["input_rows"]:
        raise RuntimeError(
            f"Row accounting mismatch: input={train_filter_stats['input_rows']} != accounted={accounted}"
        )

    # 2. Repair invalid BIO transitions in train and log every repair
    cleaned_train, bio_repair_stats = repair_train_bio_in_batches(
        filtered_train=filtered_train,
        keep_indices=keep_indices,
        tag_col=tag_col,
        label_names=label_names,
        repair_log_path=repair_log_path,
        batch_size=batch_size,
    )

    # 3. Preserve original validation & build leak-free model-selection validation
    val_model_selection, val_stats = build_model_selection_validation(
        val_split=raw_val,
        token_col=token_col,
        test_sentences=test_sentences,
    )

    # 4. Preserve test completely untouched
    processed_dataset = DatasetDict(
        {
            "train": cleaned_train,
            "validation_original": raw_val,
            "validation_model_selection": val_model_selection,
            "test": raw_test,
        }
    )

    summary = {
        "status": "COMPLETED",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema": {
            "token_col": token_col,
            "tag_col": tag_col,
            "label_names": label_names,
        },
        "train_cleaning": train_filter_stats,
        "train_bio_repairs": bio_repair_stats,
        "validation_splits": val_stats,
        "test_split": {
            "input_rows": len(raw_test),
            "output_rows": len(processed_dataset["test"]),
            "modified": False,
            "test_labels_inspected": False,
        },
        "artifacts": {
            "bio_repairs_log_path": str(repair_log_path),
        },
    }
    return processed_dataset, summary


def run_cleaning_pipeline(
    config_path: str | Path = "configs/config.yaml",
    batch_size: int = 2000,
) -> dict[str, Any]:
    """Load config + raw dataset, execute Phase 3 cleaning, and persist outputs."""
    cfg = load_config(config_path)
    hf_name = cfg["dataset"]["hf_name"]
    config_name = cfg["dataset"]["config_name"]
    train_split_name = cfg["dataset"]["train_split"]
    val_split_name = cfg["dataset"]["val_split"]
    test_split_name = cfg["dataset"]["test_split"]

    processed_dir = Path(cfg["data_prep"]["processed_dir"])
    analysis_dir = Path(cfg["outputs"].get("data_analysis_dir", "outputs/data_analysis"))
    analysis_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    repair_log_path = analysis_dir / "bio_repairs_log.jsonl"
    summary_path = analysis_dir / "cleaning_summary.json"

    logger.info("Loading dataset '%s' (config='%s')...", hf_name, config_name)
    raw_dataset = load_dataset(hf_name, config_name, trust_remote_code=True)

    processed_dataset, summary = clean_dataset_splits(
        raw_dataset=raw_dataset,
        train_split_name=train_split_name,
        val_split_name=val_split_name,
        test_split_name=test_split_name,
        repair_log_path=repair_log_path,
        batch_size=batch_size,
    )

    logger.info("Saving processed DatasetDict to '%s' via save_to_disk()...", processed_dir)
    processed_dataset.save_to_disk(str(processed_dir))

    summary["dataset_name"] = hf_name
    summary["config_name"] = config_name
    summary["seed"] = cfg["project"]["seed"]
    summary["artifacts"]["processed_dataset_dir"] = str(processed_dir)
    summary["artifacts"]["cleaning_summary_path"] = str(summary_path)

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("Cleaning complete. Summary saved to '%s'.", summary_path)
    logger.info(
        "Split sizes -> train: %d | validation_original: %d | validation_model_selection: %d | test: %d",
        len(processed_dataset["train"]),
        len(processed_dataset["validation_original"]),
        len(processed_dataset["validation_model_selection"]),
        len(processed_dataset["test"]),
    )
    return summary


def main() -> None:
    """CLI entry point for Phase 3 data cleaning."""
    parser = argparse.ArgumentParser(description="Clean ai4bharat/naamapadam (hi) reproducibly.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000,
        help="Batch size for memory-conscious BIO repair mapping.",
    )
    args = parser.parse_args()
    run_cleaning_pipeline(config_path=args.config, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
