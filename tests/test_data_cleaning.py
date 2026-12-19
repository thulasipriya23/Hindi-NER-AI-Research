"""Unit tests for Phase 3 reproducible data cleaning."""

from __future__ import annotations

from pathlib import Path

from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value, load_from_disk

from src.data_cleaning import (
    clean_dataset_splits,
    repair_bio_tags,
    select_clean_train_indices,
)
from src.utils import decode_tags, is_valid_bio_sequence

LABEL_NAMES = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
TAG_TO_ID = {name: i for i, name in enumerate(LABEL_NAMES)}

TEST_FEATURES = Features(
    {
        "tokens": Sequence(Value("string")),
        "ner_tags": Sequence(ClassLabel(names=LABEL_NAMES)),
    }
)


def _encode(tags: list[str]) -> list[int]:
    return [TAG_TO_ID[t] for t in tags]


def test_repair_bio_tags_fixes_invalid_and_preserves_valid() -> None:
    """I-X at start, after O, or on type mismatch becomes B-X; valid I-X stays I-X."""
    tags = ["I-PER", "I-PER", "O", "I-LOC", "B-ORG", "I-PER", "I-PER"]
    repaired, events = repair_bio_tags(tags)

    assert repaired == ["B-PER", "I-PER", "O", "B-LOC", "B-ORG", "B-PER", "I-PER"]
    assert len(events) == 3
    assert [e["reason"] for e in events] == [
        "i_tag_at_sentence_start",
        "i_tag_after_outside",
        "i_tag_entity_type_mismatch",
    ]
    is_valid, violations = is_valid_bio_sequence(repaired)
    assert is_valid is True
    assert violations == []


def test_repair_bio_tags_preserves_clean_sequence() -> None:
    """Clean BIO sequences should incur zero repairs."""
    tags = ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "B-LOC"]
    repaired, events = repair_bio_tags(tags)
    assert repaired == tags
    assert events == []


def test_select_clean_train_indices_accounts_for_malformed_rows() -> None:
    """Empty and token/tag length-mismatched rows must be counted, not silently dropped."""
    mock_train = [
        {"tokens": [], "ner_tags": []},
        {"tokens": ["अधूरा", "वाक्य"], "ner_tags": [0]},
        {"tokens": ["   ", "  "], "ner_tags": [0, 0]},
        {"tokens": ["दिल्ली", "भारत"], "ner_tags": [3, 3]},
    ]
    keep_indices, stats = select_clean_train_indices(
        train_split=mock_train,
        token_col="tokens",
        tag_col="ner_tags",
        val_sentences=set(),
        test_sentences=set(),
        scan_batch_size=2,
    )
    assert keep_indices == [3]
    assert stats["input_rows"] == 4
    assert stats["dropped_empty"] == 1
    assert stats["dropped_length_mismatch"] == 1
    assert stats["dropped_blank_sentence"] == 1
    assert stats["kept_rows"] == 1


def test_clean_dataset_splits_dedup_overlap_bio_and_test_preservation(tmp_path: Path) -> None:
    """End-to-end test for duplicates, val/test overlap, BIO repair, and test preservation."""
    raw_train_clean_schema = Dataset.from_dict(
        {
            "tokens": [
                ["राम", "शर्मा", "दिल्ली", "गए"],
                ["राम", "शर्मा", "दिल्ली", "गए"],
                ["भारत", "एक", "देश", "है"],
                ["गूगल", "इंडिया", "कार्यालय"],
                ["इसरो", "बेंगलुरु", "में", "है"],
                ["सीता", "ने", "किताब", "पढ़ी"],
            ],
            "ner_tags": [
                _encode(["O", "I-PER", "B-LOC", "O"]),
                _encode(["B-PER", "I-PER", "B-LOC", "O"]),
                _encode(["B-LOC", "O", "O", "O"]),
                _encode(["B-ORG", "I-ORG", "O"]),
                _encode(["B-ORG", "B-LOC", "O", "O"]),
                _encode(["B-PER", "O", "O", "O"]),
            ],
        },
        features=TEST_FEATURES,
    )
    raw_val = Dataset.from_dict(
        {
            "tokens": [
                ["भारत", "एक", "देश", "है"],
                ["गूगल", "इंडिया", "कार्यालय"],  # Also overlaps test -> excluded from model_selection
                ["मुंबई", "बड़ा", "शहर", "है"],
            ],
            "ner_tags": [
                _encode(["B-LOC", "O", "O", "O"]),
                _encode(["B-ORG", "I-ORG", "O"]),
                _encode(["B-LOC", "O", "O", "O"]),
            ],
        },
        features=TEST_FEATURES,
    )
    raw_test = Dataset.from_dict(
        {
            "tokens": [
                ["गूगल", "इंडिया", "कार्यालय"],
                ["इसरो", "बेंगलुरु", "में", "है"],
            ],
            "ner_tags": [
                _encode(["B-ORG", "I-ORG", "O"]),
                _encode(["B-ORG", "B-LOC", "O", "O"]),
            ],
        },
        features=TEST_FEATURES,
    )

    raw_dd = DatasetDict({"train": raw_train_clean_schema, "validation": raw_val, "test": raw_test})
    log_path = tmp_path / "bio_repairs_log.jsonl"

    processed_dd, summary = clean_dataset_splits(
        raw_dataset=raw_dd,
        repair_log_path=log_path,
        batch_size=2,
    )

    # 1. Train filtering & repair checks
    assert summary["train_cleaning"]["input_rows"] == 6
    assert summary["train_cleaning"]["removed_duplicates"] == 1
    assert summary["train_cleaning"]["removed_overlap_val_only"] == 1
    assert summary["train_cleaning"]["removed_overlap_test_only"] == 1
    assert summary["train_cleaning"]["removed_overlap_val_and_test"] == 1
    assert summary["train_cleaning"]["removed_total_overlap"] == 3
    assert summary["train_cleaning"]["kept_rows"] == 2
    assert len(processed_dd["train"]) == 2

    # First occurrence kept & repaired: ["O", "I-PER", "B-LOC", "O"] -> ["O", "B-PER", "B-LOC", "O"]
    repaired_row0 = decode_tags(processed_dd["train"][0]["ner_tags"], LABEL_NAMES)
    assert repaired_row0 == ["O", "B-PER", "B-LOC", "O"]
    assert summary["train_bio_repairs"]["total_tags_repaired"] == 1
    assert log_path.exists()
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 1

    # 2. Validation split checks
    assert len(processed_dd["validation_original"]) == 3
    assert len(processed_dd["validation_model_selection"]) == 2
    assert summary["validation_splits"]["excluded_due_to_test_overlap"] == 1

    # 3. Test split untouched & labels preserved exactly
    assert len(processed_dd["test"]) == 2
    assert processed_dd["test"].to_dict() == raw_test.to_dict()
    assert summary["test_split"]["modified"] is False
    assert summary["test_split"]["test_labels_inspected"] is False

    # 4. Save to disk & reload round-trip check
    save_dir = tmp_path / "processed"
    processed_dd.save_to_disk(str(save_dir))
    reloaded = load_from_disk(str(save_dir))
    assert set(reloaded.keys()) == {"train", "validation_original", "validation_model_selection", "test"}
    assert reloaded["test"].to_dict() == raw_test.to_dict()
