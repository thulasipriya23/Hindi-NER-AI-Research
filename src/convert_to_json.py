
"""Convert cleaned BIO-tagged Hindi NER data into JSONL targets."""

import argparse
import json
from pathlib import Path

from datasets import load_from_disk

from src.utils import extract_entities_from_bio


def convert_split(dataset, label_feature, output_path):
    """Convert one dataset split into JSONL while preserving row order."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with output_path.open("w", encoding="utf-8") as output_file:
        for example in dataset:
            tokens = example["tokens"]
            tag_ids = example["ner_tags"]

            if len(tokens) != len(tag_ids):
                raise ValueError(
                    f"Token/tag length mismatch at row {count}"
                )

            # Convert numeric ClassLabel IDs into BIO tag strings.
            tags = [
                label_feature.int2str(int(tag))
                for tag in tag_ids
            ]

            extracted = extract_entities_from_bio(tokens, tags)

            # Keep only fields required by the assessment.
            entities = [
                {
                    "text": entity["text"],
                    "type": entity["type"]
                }
                for entity in extracted
            ]

            target = json.dumps(
                {"entities": entities},
                ensure_ascii=False
            )

            record = {
                "tokens": tokens,
                "target": target
            }

            output_file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            count += 1

    print(f"Saved {count} rows to {output_path}")
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Convert Hindi NER BIO labels into JSONL targets."
    )

    parser.add_argument(
        "--dataset-dir",
        default="data/processed"
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed/jsonl"
    )

    args = parser.parse_args()

    dataset = load_from_disk(args.dataset_dir)

    label_feature = (
        dataset["train"].features["ner_tags"].feature
    )

    output_dir = Path(args.output_dir)

    train_count = convert_split(
        dataset["train"],
        label_feature,
        output_dir / "train.jsonl"
    )

    validation_count = convert_split(
        dataset["validation_model_selection"],
        label_feature,
        output_dir / "validation.jsonl"
    )

    # Test gold references are reserved for final evaluation.
    test_count = convert_split(
        dataset["test"],
        label_feature,
        output_dir / "test_gold.jsonl"
    )

    summary = {
        "status": "COMPLETED",
        "train_rows": train_count,
        "validation_rows": validation_count,
        "test_gold_rows": test_count,
        "test_used_for_training": False,
        "test_used_for_model_selection": False,
        "entity_types": ["PER", "ORG", "LOC"],
        "output_format": {
            "tokens": ["Hindi", "sentence", "tokens"],
            "target": "{\"entities\":[]}"
        }
    }

    with (output_dir / "conversion_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\nConversion summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
