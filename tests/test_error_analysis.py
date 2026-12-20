"""Unit tests for src/error_analysis.py."""

import json
from pathlib import Path

import pytest

from src.error_analysis import analyze_errors, render_error_markdown, run_error_analysis


def test_analyze_errors_categorizes_all_types():
    gold = [
        # Exact match (no error)
        {
            "tokens": ["दिल्ली", "में"],
            "target": json.dumps({"entities": [{"text": "दिल्ली", "type": "LOC"}]}, ensure_ascii=False),
        },
        # Invalid JSON
        {
            "tokens": ["राम", "आया"],
            "target": json.dumps({"entities": [{"text": "राम", "type": "PER"}]}, ensure_ascii=False),
        },
        # Type confusion
        {
            "tokens": ["भारती", "एयरटेल"],
            "target": json.dumps({"entities": [{"text": "भारती एयरटेल", "type": "ORG"}]}, ensure_ascii=False),
        },
        # Boundary mismatch
        {
            "tokens": ["श्री", "अरविंद", "कुमार"],
            "target": json.dumps({"entities": [{"text": "अरविंद कुमार", "type": "PER"}]}, ensure_ascii=False),
        },
        # Duplicate mismatch
        {
            "tokens": ["दिल्ली", "से", "दिल्ली"],
            "target": json.dumps(
                {"entities": [{"text": "दिल्ली", "type": "LOC"}, {"text": "दिल्ली", "type": "LOC"}]},
                ensure_ascii=False,
            ),
        },
        # Spurious + omitted
        {
            "tokens": ["मुंबई", "के", "लोग"],
            "target": json.dumps({"entities": [{"text": "मुंबई", "type": "LOC"}]}, ensure_ascii=False),
        },
    ]

    preds = [
        {
            "tokens": ["दिल्ली", "में"],
            "prediction": json.dumps({"entities": [{"text": "दिल्ली", "type": "LOC"}]}, ensure_ascii=False),
        },
        {
            "tokens": ["राम", "आया"],
            "prediction": "{bad json",
        },
        {
            "tokens": ["भारती", "एयरटेल"],
            "prediction": json.dumps({"entities": [{"text": "भारती एयरटेल", "type": "PER"}]}, ensure_ascii=False),
        },
        {
            "tokens": ["श्री", "अरविंद", "कुमार"],
            "prediction": json.dumps({"entities": [{"text": "श्री अरविंद कुमार", "type": "PER"}]}, ensure_ascii=False),
        },
        {
            "tokens": ["दिल्ली", "से", "दिल्ली"],
            "prediction": json.dumps({"entities": [{"text": "दिल्ली", "type": "LOC"}]}, ensure_ascii=False),
        },
        {
            "tokens": ["मुंबई", "के", "लोग"],
            "prediction": json.dumps({"entities": [{"text": "लोग", "type": "PER"}]}, ensure_ascii=False),
        },
    ]

    report = analyze_errors(preds, gold, max_examples=10)

    assert report["total_sentences"] == 6
    assert report["sentences_with_errors"] == 5
    assert report["category_counts"]["invalid_json"] == 1
    assert report["category_counts"]["type_confusion"] == 1
    assert report["category_counts"]["boundary_mismatch"] == 1
    assert report["category_counts"]["duplicate_mismatch"] == 1
    assert report["category_counts"]["spurious_entity"] == 1
    assert report["category_counts"]["omitted_entity"] == 1
    assert report["type_confusion_matrix"]["ORG"]["PER"] == 1

    md = render_error_markdown(report)
    assert "## Error Category Counts" in md
    assert "## Type Confusion Matrix" in md
    assert "## Categorized Error Examples" in md


def test_run_error_analysis_cli_files(tmp_path: Path):
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "preds.jsonl"
    out_json = tmp_path / "errors.json"
    out_md = tmp_path / "errors.md"

    gold_path.write_text(
        json.dumps(
            {
                "tokens": ["जयपुर", "सुंदर", "है"],
                "target": json.dumps({"entities": [{"text": "जयपुर", "type": "LOC"}]}, ensure_ascii=False),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    pred_path.write_text(
        json.dumps(
            {
                "tokens": ["जयपुर", "सुंदर", "है"],
                "prediction": json.dumps({"entities": []}, ensure_ascii=False),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    report = run_error_analysis(pred_path, gold_path, out_json, out_md, max_examples=5)
    assert out_json.exists()
    assert out_md.exists()
    assert report["category_counts"]["omitted_entity"] == 1


def test_analyze_errors_length_mismatch_raises():
    with pytest.raises(ValueError, match="mismatch"):
        analyze_errors([], [{"tokens": ["अ"], "target": '{"entities": []}'}])
