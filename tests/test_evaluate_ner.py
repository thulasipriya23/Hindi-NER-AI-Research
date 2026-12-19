"""Unit tests for the general-purpose occurrence-aware NER evaluation script."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluate_ner import evaluate_records, main, parse_entities_json


def _make_record(tokens: list[str], entities: list[dict[str, str]], key: str) -> dict:
    return {
        "tokens": tokens,
        key: json.dumps({"entities": entities}, ensure_ascii=False),
    }


def test_correct_predictions_across_all_entity_types() -> None:
    """Exact matches for PER, ORG, and LOC should yield 1.0 precision, recall, and F1."""
    gold = [
        _make_record(
            ["नरेंद्र", "मोदी", "दिल्ली", "गए"],
            [
                {"text": "नरेंद्र मोदी", "type": "PER"},
                {"text": "दिल्ली", "type": "LOC"},
            ],
            "target",
        ),
        _make_record(
            ["इसरो", "बेंगलुरु", "में", "है"],
            [
                {"text": "इसरो", "type": "ORG"},
                {"text": "बेंगलुरु", "type": "LOC"},
            ],
            "target",
        ),
    ]
    preds = [
        _make_record(
            ["नरेंद्र", "मोदी", "दिल्ली", "गए"],
            [
                {"text": "नरेंद्र मोदी", "type": "PER"},
                {"text": "दिल्ली", "type": "LOC"},
            ],
            "prediction",
        ),
        _make_record(
            ["इसरो", "बेंगलुरु", "में", "है"],
            [
                {"text": "इसरो", "type": "ORG"},
                {"text": "बेंगलुरु", "type": "LOC"},
            ],
            "prediction",
        ),
    ]

    results = evaluate_records(preds, gold)

    assert results["PER"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "TP": 1,
        "FP": 0,
        "FN": 0,
    }
    assert results["ORG"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "TP": 1,
        "FP": 0,
        "FN": 0,
    }
    assert results["LOC"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "TP": 2,
        "FP": 0,
        "FN": 0,
    }
    assert results["overall_micro"]["TP"] == 4
    assert results["overall_micro"]["FP"] == 0
    assert results["overall_micro"]["FN"] == 0
    assert results["overall_micro"]["f1"] == 1.0
    assert results["json_validity"] == {
        "valid": 2,
        "invalid": 0,
        "valid_percentage": 100.0,
        "invalid_percentage": 0.0,
    }


def test_false_positives_and_false_negatives() -> None:
    """Wrong types, extra spans, and missed spans must be counted as FP and FN."""
    gold = [
        _make_record(
            ["राहुल", "टाटा", "गए"],
            [
                {"text": "राहुल", "type": "PER"},
                {"text": "टाटा", "type": "ORG"},
            ],
            "target",
        )
    ]
    preds = [
        _make_record(
            ["राहुल", "टाटा", "गए"],
            [
                {"text": "राहुल", "type": "PER"},  # TP for PER
                {"text": "टाटा", "type": "LOC"},   # FP for LOC, FN for ORG
                {"text": "गए", "type": "PER"},     # FP for PER
            ],
            "prediction",
        )
    ]

    results = evaluate_records(preds, gold)

    assert results["PER"]["TP"] == 1
    assert results["PER"]["FP"] == 1
    assert results["PER"]["FN"] == 0
    assert results["PER"]["precision"] == pytest.approx(0.5)
    assert results["PER"]["recall"] == pytest.approx(1.0)

    assert results["ORG"]["TP"] == 0
    assert results["ORG"]["FP"] == 0
    assert results["ORG"]["FN"] == 1

    assert results["LOC"]["TP"] == 0
    assert results["LOC"]["FP"] == 1
    assert results["LOC"]["FN"] == 0

    assert results["overall_micro"]["TP"] == 1
    assert results["overall_micro"]["FP"] == 2
    assert results["overall_micro"]["FN"] == 1
    assert results["overall_micro"]["precision"] == pytest.approx(1 / 3)
    assert results["overall_micro"]["recall"] == pytest.approx(0.5)
    assert results["overall_micro"]["f1"] == pytest.approx(0.4)


def test_occurrence_aware_repeated_entities() -> None:
    """Repeated identical entities in a sentence must be matched by multiplicity."""
    gold = [
        # Gold has 2 identical ("दिल्ली", "LOC"); pred predicts only 1 -> 1 TP, 1 FN
        _make_record(
            ["दिल्ली", "से", "दिल्ली"],
            [
                {"text": "दिल्ली", "type": "LOC"},
                {"text": "दिल्ली", "type": "LOC"},
            ],
            "target",
        ),
        # Gold has 1 ("भारत", "LOC"); pred predicts 2 -> 1 TP, 1 FP
        _make_record(
            ["भारत", "महान"],
            [{"text": "भारत", "type": "LOC"}],
            "target",
        ),
        # Gold has 2 ("राम", "PER"); pred predicts 2 -> 2 TP, 0 FP, 0 FN
        _make_record(
            ["राम", "और", "राम"],
            [
                {"text": "राम", "type": "PER"},
                {"text": "राम", "type": "PER"},
            ],
            "target",
        ),
    ]
    preds = [
        _make_record(
            ["दिल्ली", "से", "दिल्ली"],
            [{"text": "दिल्ली", "type": "LOC"}],
            "prediction",
        ),
        _make_record(
            ["भारत", "महान"],
            [
                {"text": "भारत", "type": "LOC"},
                {"text": "भारत", "type": "LOC"},
            ],
            "prediction",
        ),
        _make_record(
            ["राम", "और", "राम"],
            [
                {"text": "राम", "type": "PER"},
                {"text": "राम", "type": "PER"},
            ],
            "prediction",
        ),
    ]

    results = evaluate_records(preds, gold)

    assert results["LOC"]["TP"] == 2
    assert results["LOC"]["FP"] == 1
    assert results["LOC"]["FN"] == 1
    assert results["PER"]["TP"] == 2
    assert results["PER"]["FP"] == 0
    assert results["PER"]["FN"] == 0


@pytest.mark.parametrize(
    "bad_prediction",
    [
        "{not valid json",
        "[1, 2, 3]",
        "{}",
        '{"entities": "not-a-list"}',
        '{"entities": [{"text": "राम", "type": "MISC"}]}',
        '{"entities": [{"text": "", "type": "PER"}]}',
        '{"entities": [{"text": 123, "type": "PER"}]}',
        None,
    ],
)
def test_malformed_json_and_invalid_schema_handled_safely(bad_prediction) -> None:
    """Malformed JSON or invalid entity schemas count as invalid and yield empty entities."""
    assert parse_entities_json(bad_prediction) is None

    gold = [
        _make_record(
            ["राम", "गया"],
            [{"text": "राम", "type": "PER"}],
            "target",
        )
    ]
    preds = [{"tokens": ["राम", "गया"], "prediction": bad_prediction}]

    results = evaluate_records(preds, gold)
    assert results["json_validity"]["valid"] == 0
    assert results["json_validity"]["invalid"] == 1
    assert results["json_validity"]["invalid_percentage"] == 100.0
    assert results["PER"]["TP"] == 0
    assert results["PER"]["FP"] == 0
    assert results["PER"]["FN"] == 1


def test_empty_entity_lists_and_empty_string_predictions() -> None:
    """Empty entity lists are valid JSON; empty string predictions are invalid JSON."""
    gold = [
        _make_record(["यह", "अच्छा", "है"], [], "target"),
        _make_record(["सीता", "आई"], [{"text": "सीता", "type": "PER"}], "target"),
    ]
    preds = [
        _make_record(["यह", "अच्छा", "है"], [], "prediction"),
        {"tokens": ["सीता", "आई"], "prediction": ""},
    ]

    results = evaluate_records(preds, gold)
    assert results["json_validity"]["valid"] == 1
    assert results["json_validity"]["invalid"] == 1
    assert results["overall_micro"]["TP"] == 0
    assert results["overall_micro"]["FP"] == 0
    assert results["overall_micro"]["FN"] == 1
    assert results["overall_micro"]["f1"] == 0.0


def test_cli_end_to_end_saves_json_output(tmp_path: Path) -> None:
    """CLI should read prediction/gold JSONL files and write evaluation JSON output."""
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "preds.jsonl"
    out_path = tmp_path / "nested" / "eval.json"

    gold_rows = [
        _make_record(["अमित", "दिल्ली", "गए"], [{"text": "अमित", "type": "PER"}, {"text": "दिल्ली", "type": "LOC"}], "target"),
        _make_record(["आज", "बारिश", "है"], [], "target"),
    ]
    pred_rows = [
        {"index": 0, **_make_record(["अमित", "दिल्ली", "गए"], [{"text": "अमित", "type": "PER"}], "prediction")},
        {"index": 1, **_make_record(["आज", "बारिश", "है"], [], "prediction")},
    ]

    gold_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in gold_rows) + "\n",
        encoding="utf-8",
    )
    pred_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n",
        encoding="utf-8",
    )

    main(
        [
            "--predictions",
            str(pred_path),
            "--gold",
            str(gold_path),
            "--output",
            str(out_path),
        ]
    )

    assert out_path.exists()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["total_sentences"] == 2
    assert saved["matching_mode"] == "occurrence_aware_exact"
    assert saved["overall_micro"]["TP"] == 1
    assert saved["overall_micro"]["FN"] == 1
    assert saved["json_validity"]["valid"] == 2
    assert saved["json_validity"]["invalid"] == 0


def test_mismatched_tokens_and_lengths_raise_value_error() -> None:
    """Mismatched record counts or token sequences should raise ValueError."""
    gold = [_make_record(["राम", "गया"], [], "target")]
    preds_wrong_tokens = [_make_record(["सीता", "गई"], [], "prediction")]

    with pytest.raises(ValueError, match="Token sequence mismatch"):
        evaluate_records(preds_wrong_tokens, gold)

    with pytest.raises(ValueError, match="Record count mismatch"):
        evaluate_records([], gold)
