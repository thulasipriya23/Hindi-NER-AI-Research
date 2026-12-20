"""Unit tests for src/publish_hf.py."""

from pathlib import Path

from src.publish_hf import upload_dataset_bundle, validate_dataset_bundle


def test_validate_dataset_bundle_missing_files_fails(tmp_path: Path):
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    card = tmp_path / "DATASET_CARD.md"
    card.write_text("# Card\n", encoding="utf-8")

    report = validate_dataset_bundle(
        data_dir=data_dir,
        card_path=card,
        expected_counts={"train.jsonl": 2, "validation.jsonl": 1, "test_gold.jsonl": 1},
    )
    assert report["valid"] is False
    assert len(report["errors"]) == 3


def test_validate_and_dry_run_success(tmp_path: Path):
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    card = tmp_path / "DATASET_CARD.md"
    card.write_text("# Card\n", encoding="utf-8")

    (data_dir / "train.jsonl").write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")
    (data_dir / "validation.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    (data_dir / "test_gold.jsonl").write_text('{"a": 1}\n', encoding="utf-8")

    report = upload_dataset_bundle(
        repo_id="thulasipriyaa/hindi-ner-processed",
        data_dir=data_dir,
        card_path=card,
        dry_run=True,
        expected_counts={"train.jsonl": 2, "validation.jsonl": 1, "test_gold.jsonl": 1},
    )
    assert report["valid"] is True
    assert report["dry_run"] is True
    assert report["uploaded"] is False


def test_validate_dataset_bundle_row_mismatch_fails(tmp_path: Path):
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    card = tmp_path / "DATASET_CARD.md"
    card.write_text("# Card\n", encoding="utf-8")
    (data_dir / "train.jsonl").write_text('{"a": 1}\n', encoding="utf-8")

    report = validate_dataset_bundle(
        data_dir=data_dir,
        card_path=card,
        expected_counts={"train.jsonl": 2},
    )
    assert report["valid"] is False
    assert "mismatch" in report["errors"][0].lower()
