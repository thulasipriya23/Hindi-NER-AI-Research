"""Safe Hugging Face Hub uploader for the processed Hindi NER dataset.

Performs strict pre-flight checks before uploading anything:
1. Verifies required local files exist and are non-empty (`train.jsonl`,
   `validation.jsonl`, `test_gold.jsonl`, and dataset card `README.md`).
2. Counts rows in each JSONL file and checks against expected minimums so
   incomplete or placeholder files are never uploaded.
3. Supports `--dry-run` (default-safe inspection without network upload).
4. Uses `HF_TOKEN` from environment or cached `huggingface-cli login` token —
   never hardcodes or writes tokens to disk.

Usage:
    # 1. Verify locally first (no upload):
    python -m src.publish_hf \\
        --repo-id thulasipriyaa/hindi-ner-processed \\
        --data-dir data/processed/jsonl \\
        --card cards/DATASET_CARD.md \\
        --dry-run

    # 2. Upload after `huggingface-cli login`:
    python -m src.publish_hf \\
        --repo-id thulasipriyaa/hindi-ner-processed \\
        --data-dir data/processed/jsonl \\
        --card cards/DATASET_CARD.md
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

EXPECTED_FILES: dict[str, int] = {
    "train.jsonl": 962_615,
    "validation.jsonl": 13_103,
    "test_gold.jsonl": 867,
}


def count_jsonl_rows(path: Path) -> int:
    """Count non-empty JSONL lines in a file without loading all rows into RAM."""
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def validate_dataset_bundle(
    data_dir: Path,
    card_path: Path,
    expected_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Validate that all required dataset files and card exist with expected counts."""
    counts_spec = expected_counts if expected_counts is not None else EXPECTED_FILES
    errors: list[str] = []
    file_stats: dict[str, dict[str, Any]] = {}

    if not card_path.exists() or card_path.stat().st_size == 0:
        errors.append(f"Dataset card missing or empty: {card_path}")

    for filename, expected in counts_spec.items():
        path = data_dir / filename
        if not path.exists():
            errors.append(f"Missing required dataset file: {path}")
            file_stats[filename] = {"exists": False, "rows": 0, "expected": expected}
            continue

        rows = count_jsonl_rows(path)
        size_bytes = path.stat().st_size
        file_stats[filename] = {
            "exists": True,
            "rows": rows,
            "expected": expected,
            "size_bytes": size_bytes,
        }
        if size_bytes == 0:
            errors.append(f"Dataset file is empty: {path}")
        elif rows != expected:
            errors.append(
                f"Row count mismatch for {filename}: found {rows}, expected {expected}."
            )

    return {
        "valid": len(errors) == 0,
        "data_dir": str(data_dir),
        "card_path": str(card_path),
        "files": file_stats,
        "errors": errors,
    }


def upload_dataset_bundle(
    repo_id: str,
    data_dir: Path,
    card_path: Path,
    private: bool = False,
    dry_run: bool = False,
    expected_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Validate and optionally upload the processed dataset + card to Hugging Face Hub."""
    report = validate_dataset_bundle(
        data_dir=data_dir,
        card_path=card_path,
        expected_counts=expected_counts,
    )
    report["repo_id"] = repo_id
    report["dry_run"] = dry_run

    if not report["valid"]:
        report["uploaded"] = False
        return report

    if dry_run:
        report["uploaded"] = False
        return report

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload dataset card for cleaned Hindi Naamapadam NER",
    )

    counts_spec = expected_counts if expected_counts is not None else EXPECTED_FILES
    for filename in counts_spec:
        api.upload_file(
            path_or_fileobj=str(data_dir / filename),
            path_in_repo=filename,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload verified {filename}",
        )

    report["uploaded"] = True
    report["url"] = f"https://huggingface.co/datasets/{repo_id}"
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and upload the processed Hindi NER dataset to Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        default="thulasipriyaa/hindi-ner-processed",
        help="Target Hugging Face dataset repo ID.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed/jsonl"),
        help="Directory containing train.jsonl, validation.jsonl, and test_gold.jsonl.",
    )
    parser.add_argument(
        "--card",
        type=Path,
        default=Path("cards/DATASET_CARD.md"),
        help="Path to dataset card markdown file (uploaded as README.md).",
    )
    parser.add_argument("--private", action="store_true", help="Create repo as private.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all validation checks without uploading.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    result = upload_dataset_bundle(
        repo_id=args.repo_id,
        data_dir=args.data_dir,
        card_path=args.card,
        private=args.private,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
