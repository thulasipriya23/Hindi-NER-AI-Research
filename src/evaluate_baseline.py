
import json
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(
    "/content/drive/MyDrive/Hindi-NER-AI-Research-Phase3-Results"
)

PREDICTION_FILE = BASE_DIR / "baseline/baseline_predictions.jsonl"
GOLD_FILE = BASE_DIR / "jsonl/test_gold.jsonl"
OUTPUT_FILE = BASE_DIR / "baseline/baseline_evaluation.json"


def extract_entities(raw_json):
    try:
        parsed = json.loads(raw_json)

        if not isinstance(parsed, dict):
            return None

        entities = parsed.get("entities")

        if not isinstance(entities, list):
            return None

        result = set()

        for entity in entities:
            if not isinstance(entity, dict):
                return None

            text = entity.get("text")
            entity_type = entity.get("type")

            if not isinstance(text, str) or entity_type not in {"PER", "ORG", "LOC"}:
                return None

            result.add((text, entity_type))

        return result

    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def main():
    with PREDICTION_FILE.open(encoding="utf-8") as f:
        predictions = [json.loads(line) for line in f]

    with GOLD_FILE.open(encoding="utf-8") as f:
        gold_records = [json.loads(line) for line in f]

    assert len(predictions) == len(gold_records) == 867

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    valid_json = 0
    invalid_json = 0

    for prediction, gold in zip(predictions, gold_records):
        assert prediction["tokens"] == gold["tokens"]

        predicted_entities = extract_entities(prediction["prediction"])
        gold_entities = extract_entities(gold["target"])

        if predicted_entities is None:
            invalid_json += 1
            predicted_entities = set()
        else:
            valid_json += 1

        if gold_entities is None:
            raise ValueError("Invalid gold JSON found.")

        for entity in predicted_entities & gold_entities:
            tp[entity[1]] += 1

        for entity in predicted_entities - gold_entities:
            fp[entity[1]] += 1

        for entity in gold_entities - predicted_entities:
            fn[entity[1]] += 1

    results = {}

    for entity_type in ["PER", "ORG", "LOC"]:
        true_positive = tp[entity_type]
        false_positive = fp[entity_type]
        false_negative = fn[entity_type]

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        results[entity_type] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "TP": true_positive,
            "FP": false_positive,
            "FN": false_negative
        }

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())

    micro_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0
    )

    micro_recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0
    )

    micro_f1 = (
        2 * micro_precision * micro_recall /
        (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0
    )

    results["overall_micro"] = {
        "precision": micro_precision,
        "recall": micro_recall,
        "f1": micro_f1,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn
    }

    results["json_validity"] = {
        "valid": valid_json,
        "invalid": invalid_json,
        "invalid_percentage": round(
            invalid_json / len(predictions) * 100, 2
        )
    }

    results["total_test_sentences"] = len(predictions)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("\nSaved evaluation to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
