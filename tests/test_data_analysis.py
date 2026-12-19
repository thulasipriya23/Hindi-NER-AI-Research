"""Unit tests for Phase 2 data quality and label-noise analysis helpers."""

from __future__ import annotations

import pytest

from src.data_analysis import (
    analyze_labeled_split,
    analyze_test_structure_only,
    compute_cross_split_overlap,
)
from src.utils import (
    decode_tags,
    detect_ner_columns,
    extract_entities_from_bio,
    is_valid_bio_sequence,
)


def test_detect_ner_columns_variants() -> None:
    """Both standard Hugging Face NER column naming styles should be detected."""
    assert detect_ner_columns(["id", "tokens", "ner_tags"]) == ("tokens", "ner_tags")
    assert detect_ner_columns(["words", "ner"]) == ("words", "ner")
    with pytest.raises(ValueError):
        detect_ner_columns(["text", "label"])


def test_decode_tags() -> None:
    """Integer tag IDs should decode via label_names; strings should pass through."""
    label_names = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
    assert decode_tags([1, 2, 0, 3], label_names) == ["B-PER", "I-PER", "O", "B-LOC"]
    assert decode_tags(["B-ORG", "O"], None) == ["B-ORG", "O"]


def test_is_valid_bio_sequence() -> None:
    """Verify valid sequences and all three BIO transition error classes."""
    valid, violations = is_valid_bio_sequence(["B-PER", "I-PER", "O", "B-LOC"])
    assert valid is True
    assert violations == []

    # I-tag at sentence start
    valid_start, v_start = is_valid_bio_sequence(["I-PER", "O"])
    assert valid_start is False
    assert v_start[0]["reason"] == "i_tag_at_sentence_start"

    # I-tag after O
    valid_after_o, v_after_o = is_valid_bio_sequence(["O", "I-LOC"])
    assert valid_after_o is False
    assert v_after_o[0]["reason"] == "i_tag_after_outside"

    # Entity type mismatch
    valid_mismatch, v_mismatch = is_valid_bio_sequence(["B-PER", "I-ORG"])
    assert valid_mismatch is False
    assert v_mismatch[0]["reason"] == "i_tag_entity_type_mismatch"


def test_extract_entities_from_bio() -> None:
    """Contiguous BIO spans should be grouped into entity dictionaries."""
    tokens = ["नरेंद्र", "मोदी", "नई", "दिल्ली", "में", "हैं"]
    tags = ["B-PER", "I-PER", "B-LOC", "I-LOC", "O", "O"]
    entities = extract_entities_from_bio(tokens, tags)
    assert len(entities) == 2
    assert entities[0]["text"] == "नरेंद्र मोदी"
    assert entities[0]["type"] == "PER"
    assert entities[1]["text"] == "नई दिल्ली"
    assert entities[1]["type"] == "LOC"


def test_analyze_split_duplicates_noise_and_overlap() -> None:
    """Synthetic end-to-end check of noise detection, duplicates, and cross-split leakage."""
    label_names = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
    train_rows = [
        # Valid sentence (repeated later with conflicting tags)
        {"tokens": ["राम", "दिल्ली", "गया"], "ner_tags": [1, 3, 0]},
        # Conflicting duplicate of row 0
        {"tokens": ["राम", "दिल्ली", "गया"], "ner_tags": [0, 3, 0]},
        # Invalid BIO + punctuation tagged as entity
        {"tokens": ["यह", ",", "भारत", "है"], "ner_tags": [0, 2, 3, 0]},
        # Overlaps with test sentence (text-only leakage)
        {"tokens": ["गूगल", "एक", "कंपनी", "है"], "ner_tags": [5, 0, 0, 0]},
    ]
    val_rows = [
        {"tokens": ["राम", "दिल्ली", "गया"], "ner_tags": [1, 3, 0]},
    ]
    test_rows = [
        {"tokens": ["गूगल", "एक", "कंपनी", "है"], "ner_tags": [5, 0, 0, 0]},
    ]

    train_res = analyze_labeled_split(
        split_records=train_rows,
        split_name="train",
        token_col="tokens",
        tag_col="ner_tags",
        label_names=label_names,
        collect_suspicious=True,
    )
    val_res = analyze_labeled_split(
        split_records=val_rows,
        split_name="validation",
        token_col="tokens",
        tag_col="ner_tags",
        label_names=label_names,
        collect_suspicious=False,
    )
    test_res = analyze_test_structure_only(
        test_records=test_rows,
        token_col="tokens",
        tag_col="ner_tags",
    )

    assert train_res["summary"]["num_rows"] == 4
    assert train_res["summary"]["duplicate_extra_rows"] == 1
    assert train_res["summary"]["conflicting_duplicate_sentences"] == 1
    assert train_res["summary"]["invalid_bio_sentence_count"] == 1
    assert len(train_res["suspicious_examples"]) >= 2
    # Test analysis must not expose test label distributions
    assert "bio_tag_counts" not in test_res["summary"]

    overlaps = compute_cross_split_overlap(
        {
            "train": train_res["sentence_counts"],
            "validation": val_res["sentence_counts"],
            "test": test_res["sentence_counts"],
        },
        {
            "train": train_res["token_vocab"],
            "validation": val_res["token_vocab"],
            "test": test_res["token_vocab"],
        },
    )
    assert overlaps["sentence_overlaps"]["train_vs_validation"]["shared_unique_sentences"] == 1
    assert overlaps["sentence_overlaps"]["train_vs_test"]["shared_unique_sentences"] == 1
