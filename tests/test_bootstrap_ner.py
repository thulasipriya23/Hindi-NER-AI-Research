"""Deterministic and synthetic unit tests for sentence-level bootstrap CIs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.bootstrap_ner import (
    bootstrap_evaluate_records,
    main,
    percentile_linear,
)
from src.evaluate_ner import evaluate_records


def _make_record(tokens: list[str], entities: list[dict[str, str]], key: str) -> dict:
    return {
        "tokens": tokens,
        key: json.dumps({"entities": entities}, ensure_ascii=False),
    }


def test_percentile_linear_edge_cases() -> None:
    """Linear percentile helper should handle single-element and fractional quantiles."""
    assert percentile_linear([0.5], 0.025) == 0.5
    assert percentile_linear([0.0, 1.0], 0.25) == pytest.approx(0.25)
    assert percentile_linear([0.1, 0.2, 0.3, 0.4, 0.5], 0.5) == pytest.approx(0.3)

    with pytest.raises(ValueError):
        percentile_linear([], 0.5)
    with pytest.raises(ValueError):
        percentile_linear([0.1, 0.2], 1.5)


def test_bootstrap_is_deterministic_for_same_seed() -> None:
    """Repeated runs with the same seed must produce bit-identical CI bounds."""
    gold = [
        _make_record(["राम", "दिल्ली", "गए"], [{"text": "राम", "type": "PER"}, {"text": "दिल्ली", "type": "LOC"}], "target"),
        _make_record(["इसरो", "बेंगलुरु", "में"], [{"text": "इसरो", "type": "ORG"}, {"text": "बेंगलुरु", "type": "LOC"}], "target"),
        _make_record(["सीता", "ने", "पढ़ा"], [{"text": "सीता", "type": "PER"}], "target"),
        _make_record(["टाटा", "कंपनी", "है"], [{"text": "टाटा", "type": "ORG"}], "target"),
    ]
    preds = [
        _make_record(["राम", "दिल्ली", "गए"], [{"text": "राम", "type": "PER"}], "prediction"),
        _make_record(["इसरो", "बेंगलुरु", "में"], [{"text": "इसरो", "type": "ORG"}, {"text": "बेंगलुरु", "type": "LOC"}], "prediction"),
        _make_record(["सीता", "ने", "पढ़ा"], [], "prediction"),
        _make_record(["टाटा", "कंपनी", "है"], [{"text": "टाटा", "type": "ORG"}, {"text": "कंपनी", "type": "ORG"}], "prediction"),
    ]

    run1 = bootstrap_evaluate_records(preds, gold, n_resamples=200, seed=42)
    run2 = bootstrap_evaluate_records(preds, gold, n_resamples=200, seed=42)

    assert run1 == run2
    assert run1["config"]["n_resamples"] == 200
    assert run1["config"]["seed"] == 42
    assert run1["config"]["confidence_level"] == 0.95


def test_bootstrap_constant_dataset_has_collapsed_bounds() -> None:
    """When every sentence has identical TP/FP/FN, CI lower == point == upper."""
    # Each sentence has 1 PER TP, 1 PER FP, 0 FN -> P=0.5, R=1.0, F1 = 2/3
    gold = [
        _make_record(["राम", "आया"], [{"text": "राम", "type": "PER"}], "target")
        for _ in range(5)
    ]
    preds = [
        _make_record(
            ["राम", "आया"],
            [{"text": "राम", "type": "PER"}, {"text": "आया", "type": "PER"}],
            "prediction",
        )
        for _ in range(5)
    ]

    res = bootstrap_evaluate_records(preds, gold, n_resamples=100, seed=42)

    expected_f1 = 2.0 / 3.0
    for key in ("PER_f1", "overall_micro_f1"):
        ci = res["confidence_intervals"][key]
        assert ci["point_estimate"] == pytest.approx(expected_f1)
        assert ci["lower"] == pytest.approx(expected_f1)
        assert ci["upper"] == pytest.approx(expected_f1)

    for unused in ("ORG_f1", "LOC_f1"):
        ci = res["confidence_intervals"][unused]
        assert ci["point_estimate"] == 0.0
        assert ci["lower"] == 0.0
        assert ci["upper"] == 0.0


def test_bootstrap_synthetic_dataset_bounds_and_point_alignment() -> None:
    """Point estimates must match evaluate_records and bounds must bracket point estimates."""
    gold = [
        _make_record(["अमित", "दिल्ली", "में"], [{"text": "अमित", "type": "PER"}, {"text": "दिल्ली", "type": "LOC"}], "target"),
        _make_record(["रवि", "पुणे", "गया"], [{"text": "रवि", "type": "PER"}, {"text": "पुणे", "type": "LOC"}], "target"),
        _make_record(["नासा", "अमेरिका", "में"], [{"text": "नासा", "type": "ORG"}, {"text": "अमेरिका", "type": "LOC"}], "target"),
        _make_record(["गूगल", "इंडिया"], [{"text": "गूगल", "type": "ORG"}], "target"),
        _make_record(["मीरा", "ने", "गीत", "गाया"], [{"text": "मीरा", "type": "PER"}], "target"),
        _make_record(["टीसीएस", "मुंबई", "में"], [{"text": "टीसीएस", "type": "ORG"}, {"text": "मुंबई", "type": "LOC"}], "target"),
    ]
    preds = [
        _make_record(["अमित", "दिल्ली", "में"], [{"text": "अमित", "type": "PER"}, {"text": "दिल्ली", "type": "LOC"}], "prediction"),
        _make_record(["रवि", "पुणे", "गया"], [{"text": "रवि", "type": "LOC"}], "prediction"),
        _make_record(["नासा", "अमेरिका", "में"], [{"text": "नासा", "type": "ORG"}], "prediction"),
        _make_record(["गूगल", "इंडिया"], [{"text": "गूगल", "type": "ORG"}, {"text": "इंडिया", "type": "LOC"}], "prediction"),
        _make_record(["मीरा", "ने", "गीत", "गाया"], [{"text": "मीरा", "type": "PER"}], "prediction"),
        _make_record(["टीसीएस", "मुंबई", "में"], [], "prediction"),
    ]

    direct = evaluate_records(preds, gold)
    boot = bootstrap_evaluate_records(preds, gold, n_resamples=500, seed=42)

    assert boot["point_estimates"]["PER"] == direct["PER"]
    assert boot["point_estimates"]["ORG"] == direct["ORG"]
    assert boot["point_estimates"]["LOC"] == direct["LOC"]
    assert boot["point_estimates"]["overall_micro"] == direct["overall_micro"]
    assert boot["json_validity"] == direct["json_validity"]

    for metric_key in ("PER_f1", "ORG_f1", "LOC_f1", "overall_micro_f1"):
        ci = boot["confidence_intervals"][metric_key]
        assert 0.0 <= ci["lower"] <= ci["point_estimate"] <= ci["upper"] <= 1.0
        assert ci["lower"] < ci["upper"]


def test_bootstrap_uses_occurrence_aware_matching() -> None:
    """Repeated identical entities must affect bootstrap F1 point estimates and CIs."""
    gold = [
        _make_record(
            ["दिल्ली", "से", "दिल्ली"],
            [{"text": "दिल्ली", "type": "LOC"}, {"text": "दिल्ली", "type": "LOC"}],
            "target",
        )
        for _ in range(4)
    ]
    preds = [
        _make_record(
            ["दिल्ली", "से", "दिल्ली"],
            [{"text": "दिल्ली", "type": "LOC"}],
            "prediction",
        )
        for _ in range(4)
    ]

    res = bootstrap_evaluate_records(preds, gold, n_resamples=100, seed=42)
    # Per sentence: TP=1, FP=0, FN=1 -> P=1.0, R=0.5, F1=2/3 (NOT 1.0 as set matching would give)
    expected = 2.0 / 3.0
    assert res["confidence_intervals"]["LOC_f1"]["point_estimate"] == pytest.approx(expected)
    assert res["confidence_intervals"]["LOC_f1"]["lower"] == pytest.approx(expected)
    assert res["confidence_intervals"]["LOC_f1"]["upper"] == pytest.approx(expected)


def test_bootstrap_zero_division_and_malformed_json_safety() -> None:
    """All-empty entities and malformed JSON predictions must not raise ZeroDivisionError."""
    gold = [
        _make_record(["यह", "एक", "वाक्य", "है"], [], "target"),
        _make_record(["कल", "बारिश", "हुई"], [], "target"),
    ]
    preds = [
        _make_record(["यह", "एक", "वाक्य", "है"], [], "prediction"),
        {"tokens": ["कल", "बारिश", "हुई"], "prediction": "{malformed"},
    ]

    res = bootstrap_evaluate_records(preds, gold, n_resamples=100, seed=42)
    assert res["json_validity"]["valid"] == 1
    assert res["json_validity"]["invalid"] == 1
    for metric_key in ("PER_f1", "ORG_f1", "LOC_f1", "overall_micro_f1"):
        ci = res["confidence_intervals"][metric_key]
        assert ci["point_estimate"] == 0.0
        assert ci["lower"] == 0.0
        assert ci["upper"] == 0.0


def test_bootstrap_invalid_arguments_raise() -> None:
    """Invalid resample counts, confidence levels, or misaligned inputs raise ValueError."""
    gold = [_make_record(["राम"], [], "target")]
    preds = [_make_record(["राम"], [], "prediction")]

    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_evaluate_records(preds, gold, n_resamples=0)

    with pytest.raises(ValueError, match="confidence_level"):
        bootstrap_evaluate_records(preds, gold, confidence_level=1.0)

    with pytest.raises(ValueError, match="Token sequence mismatch"):
        bootstrap_evaluate_records(
            [_make_record(["श्याम"], [], "prediction")],
            gold,
        )


def test_bootstrap_cli_saves_json_with_defaults(tmp_path: Path) -> None:
    """CLI should run with default 2000 resamples, seed 42, 95% CI, and save JSON output."""
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "val_preds.jsonl"
    out_path = tmp_path / "out" / "val_bootstrap.json"

    gold_rows = [
        _make_record(["अमित", "दिल्ली"], [{"text": "अमित", "type": "PER"}, {"text": "दिल्ली", "type": "LOC"}], "target"),
        _make_record(["इसरो", "गया"], [{"text": "इसरो", "type": "ORG"}], "target"),
    ]
    pred_rows = [
        {"index": 0, **_make_record(["अमित", "दिल्ली"], [{"text": "अमित", "type": "PER"}], "prediction")},
        {"index": 1, **_make_record(["इसरो", "गया"], [{"text": "इसरो", "type": "ORG"}], "prediction")},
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
    assert saved["config"]["n_resamples"] == 2000
    assert saved["config"]["seed"] == 42
    assert saved["config"]["confidence_level"] == 0.95
    assert saved["config"]["total_sentences"] == 2
    assert set(saved["confidence_intervals"].keys()) == {
        "PER_f1",
        "ORG_f1",
        "LOC_f1",
        "overall_micro_f1",
    }
