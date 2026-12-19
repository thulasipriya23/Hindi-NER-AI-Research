
import json

import pytest

from src.convert_to_json import convert_split


class DummyLabelFeature:
    """Simulate the dataset's BIO label mapping."""

    def int2str(self, tag_id):
        labels = [
            "O",
            "B-PER",
            "I-PER",
            "B-ORG",
            "I-ORG",
            "B-LOC",
            "I-LOC",
        ]
        return labels[tag_id]


def test_convert_split_creates_valid_jsonl(tmp_path):
    dataset = [
        {
            "tokens": ["राहुल", "दिल्ली", "में"],
            "ner_tags": [1, 5, 0],
        },
        {
            "tokens": ["भारत", "अच्छा", "है"],
            "ner_tags": [0, 0, 0],
        },
    ]

    output_path = tmp_path / "test.jsonl"

    count = convert_split(
        dataset,
        DummyLabelFeature(),
        output_path,
    )

    assert count == 2

    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert len(rows) == 2

    first_target = json.loads(rows[0]["target"])
    assert first_target == {
        "entities": [
            {"text": "राहुल", "type": "PER"},
            {"text": "दिल्ली", "type": "LOC"},
        ]
    }

    second_target = json.loads(rows[1]["target"])
    assert second_target == {"entities": []}


def test_convert_split_preserves_row_order(tmp_path):
    dataset = [
        {"tokens": ["पहला"], "ner_tags": [0]},
        {"tokens": ["दूसरा"], "ner_tags": [0]},
    ]

    output_path = tmp_path / "ordered.jsonl"

    convert_split(dataset, DummyLabelFeature(), output_path)

    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert rows[0]["tokens"] == ["पहला"]
    assert rows[1]["tokens"] == ["दूसरा"]


def test_convert_split_rejects_token_tag_length_mismatch(tmp_path):
    dataset = [
        {"tokens": ["राहुल", "दिल्ली"], "ner_tags": [1]}
    ]

    with pytest.raises(ValueError, match="Token/tag length mismatch"):
        convert_split(
            dataset,
            DummyLabelFeature(),
            tmp_path / "invalid.jsonl",
        )
