"""Shared helper functions for configuration, dataset schema inspection, and BIO tag handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load the project YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A dictionary containing all project settings.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def detect_ner_columns(column_names: list[str]) -> tuple[str, str]:
    """Detect the token and NER tag column names dynamically from a dataset split.

    Different Hugging Face NER datasets use either ('tokens', 'ner_tags') or
    ('words', 'ner'). Checking dynamically prevents hardcoding wrong column names.

    Args:
        column_names: List of column names in the dataset split.

    Returns:
        Tuple of (token_column_name, tag_column_name).
    """
    token_candidates = ("tokens", "words")
    tag_candidates = ("ner_tags", "ner")

    token_col = next((c for c in token_candidates if c in column_names), None)
    tag_col = next((c for c in tag_candidates if c in column_names), None)

    if token_col is None or tag_col is None:
        raise ValueError(
            f"Could not find expected token/tag columns in {column_names}. "
            f"Expected one of {token_candidates} and one of {tag_candidates}."
        )
    return token_col, tag_col


def extract_label_names(dataset_split: Any, tag_col: str) -> list[str] | None:
    """Read the BIO label names directly from the Hugging Face dataset schema.

    Args:
        dataset_split: A Hugging Face Dataset object.
        tag_col: Name of the NER tag column.

    Returns:
        List of label strings indexed by integer ID, or None if tags are already strings.
    """
    features = getattr(dataset_split, "features", None)
    if not features or tag_col not in features:
        return None

    tag_feature = features[tag_col]
    # Sequence(ClassLabel) stores names inside tag_feature.feature.names
    inner_feature = getattr(tag_feature, "feature", tag_feature)
    names = getattr(inner_feature, "names", None)
    return list(names) if names is not None else None


def decode_tags(raw_tags: list[int | str], label_names: list[str] | None) -> list[str]:
    """Convert integer NER tag IDs into human-readable BIO strings.

    Args:
        raw_tags: Sequence of integer tag IDs or string tags.
        label_names: Mapping list where index -> BIO tag string.

    Returns:
        List of BIO tag strings (e.g., ['B-PER', 'I-PER', 'O']).
    """
    decoded: list[str] = []
    for tag in raw_tags:
        if isinstance(tag, str):
            decoded.append(tag)
        elif label_names is not None and 0 <= int(tag) < len(label_names):
            decoded.append(label_names[int(tag)])
        else:
            decoded.append(f"UNKNOWN_ID_{tag}")
    return decoded


def normalize_sentence_text(tokens: list[str]) -> str:
    """Join tokens into a normalized whitespace-collapsed sentence string.

    Used to detect exact sentence duplicates within and across splits.

    Args:
        tokens: List of word tokens in a sentence.

    Returns:
        Normalized single-space-joined sentence string.
    """
    cleaned = [str(tok).strip() for tok in tokens if str(tok).strip()]
    return " ".join(cleaned)


def parse_bio_tag(tag: str) -> tuple[str, str | None]:
    """Split a BIO tag string into its prefix ('O', 'B', 'I') and entity type.

    Args:
        tag: A BIO tag string such as 'B-PER', 'I-ORG', or 'O'.

    Returns:
        Tuple of (prefix, entity_type), e.g., ('B', 'PER') or ('O', None).
    """
    if tag == "O":
        return "O", None
    if "-" in tag:
        prefix, entity_type = tag.split("-", 1)
        if prefix in ("B", "I") and entity_type:
            return prefix, entity_type
    return "INVALID", tag


def is_valid_bio_sequence(tags: list[str]) -> tuple[bool, list[dict[str, Any]]]:
    """Check whether a sequence of BIO tags follows valid BIO transition rules.

    Valid BIO rules:
    1. Every tag must be 'O', 'B-<TYPE>', or 'I-<TYPE>'.
    2. An 'I-<TYPE>' tag cannot appear at index 0 (start of sentence).
    3. An 'I-<TYPE>' tag cannot follow 'O'.
    4. An 'I-<TYPE>' tag can only follow 'B-<TYPE>' or 'I-<TYPE>' of the SAME type.

    Args:
        tags: Sequence of BIO tag strings.

    Returns:
        Tuple of (is_valid, violations), where violations is a list of dicts
        describing each invalid transition.
    """
    violations: list[dict[str, Any]] = []
    prev_prefix = "O"
    prev_type: str | None = None

    for idx, tag in enumerate(tags):
        prefix, ent_type = parse_bio_tag(tag)

        if prefix == "INVALID":
            violations.append(
                {
                    "position": idx,
                    "prev_tag": tags[idx - 1] if idx > 0 else None,
                    "curr_tag": tag,
                    "reason": "unrecognized_tag_format",
                }
            )
            prev_prefix, prev_type = "INVALID", ent_type
            continue

        if prefix == "I":
            if idx == 0:
                violations.append(
                    {
                        "position": idx,
                        "prev_tag": None,
                        "curr_tag": tag,
                        "reason": "i_tag_at_sentence_start",
                    }
                )
            elif prev_prefix == "O" or prev_prefix == "INVALID":
                violations.append(
                    {
                        "position": idx,
                        "prev_tag": tags[idx - 1],
                        "curr_tag": tag,
                        "reason": "i_tag_after_outside",
                    }
                )
            elif prev_type != ent_type:
                violations.append(
                    {
                        "position": idx,
                        "prev_tag": tags[idx - 1],
                        "curr_tag": tag,
                        "reason": "i_tag_entity_type_mismatch",
                    }
                )

        prev_prefix, prev_type = prefix, ent_type

    return len(violations) == 0, violations


def extract_entities_from_bio(tokens: list[str], tags: list[str]) -> list[dict[str, Any]]:
    """Extract contiguous entity spans from aligned token and BIO tag lists.

    If an invalid 'I-X' appears without a preceding 'B-X'/'I-X', this helper starts
    a new span defensively so analysis can still inspect the span length and text.

    Args:
        tokens: List of word tokens.
        tags: List of BIO tag strings (same length as tokens).

    Returns:
        List of entity dicts with keys: 'text', 'type', 'start', 'end', 'length'.
    """
    entities: list[dict[str, Any]] = []
    current_tokens: list[str] = []
    current_type: str | None = None
    start_idx = 0

    def _flush(end_idx: int) -> None:
        if current_type is not None and current_tokens:
            entities.append(
                {
                    "text": " ".join(current_tokens),
                    "type": current_type,
                    "start": start_idx,
                    "end": end_idx,
                    "length": len(current_tokens),
                }
            )

    for idx, (tok, tag) in enumerate(zip(tokens, tags)):
        prefix, ent_type = parse_bio_tag(tag)

        if prefix == "B":
            _flush(idx)
            current_tokens = [tok]
            current_type = ent_type
            start_idx = idx
        elif prefix == "I":
            if current_type == ent_type:
                current_tokens.append(tok)
            else:
                # Defensive flush on orphan or mismatched I-tag
                _flush(idx)
                current_tokens = [tok]
                current_type = ent_type
                start_idx = idx
        else:
            _flush(idx)
            current_tokens = []
            current_type = None

    _flush(len(tokens))
    return entities
