"""Unit tests for CPU-only helpers in src/infer_ner.py."""

import json
from pathlib import Path

import pytest

from src.infer_ner import build_messages, load_completed_indices, verify_predictions_file


def test_build_messages_contains_hindi_sentence():
    msgs = build_messages(["भारत", "में", "दिल्ली"])
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "PER" in msgs[0]["content"]
    assert "भारत में दिल्ली" in msgs[1]["content"]


def test_load_completed_indices_and_verify_valid(tmp_path: Path):
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "preds.jsonl"

    gold_rows = [
        {"tokens": ["दिल्ली", "में"], "target": '{"entities": [{"text": "दिल्ली", "type": "LOC"}]}'},
        {"tokens": ["राम", "आया"], "target": '{"entities": [{"text": "राम", "type": "PER"}]}'},
    ]
    gold_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in gold_rows) + "\n",
        encoding="utf-8",
    )

    pred_rows = [
        {"index": 0, "tokens": ["दिल्ली", "में"], "prediction": '{"entities": [{"text": "दिल्ली", "type": "LOC"}]}'},
        {"index": 1, "tokens": ["राम", "आया"], "prediction": '{"entities": []}'},
    ]
    pred_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n",
        encoding="utf-8",
    )

    completed, count = load_completed_indices(pred_path)
    assert completed == {0, 1}
    assert count == 2

    report = verify_predictions_file(pred_path, gold_path)
    assert report["valid"] is True
    assert report["duplicate_count"] == 0
    assert report["missing_count"] == 0
    assert report["json_validity"]["valid"] == 2
    assert report["json_validity"]["invalid"] == 0


def test_verify_detects_missing_duplicate_and_invalid_json(tmp_path: Path):
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "preds.jsonl"

    gold_rows = [
        {"tokens": ["अ"], "target": '{"entities": []}'},
        {"tokens": ["ब"], "target": '{"entities": []}'},
    ]
    gold_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in gold_rows) + "\n",
        encoding="utf-8",
    )

    pred_rows = [
        {"index": 0, "tokens": ["अ"], "prediction": "{bad json"},
        {"index": 0, "tokens": ["अ"], "prediction": '{"entities": []}'},
    ]
    pred_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n",
        encoding="utf-8",
    )

    report = verify_predictions_file(pred_path, gold_path)
    assert report["valid"] is False
    assert report["duplicate_count"] == 1
    assert report["missing_count"] == 1
    assert report["json_validity"]["invalid"] == 1


def test_load_completed_indices_corrupted_line_raises(tmp_path: Path):
    pred_path = tmp_path / "preds.jsonl"
    pred_path.write_text("{corrupted\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        load_completed_indices(pred_path)
