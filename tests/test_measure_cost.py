"""Unit tests for src/measure_cost.py."""

import pytest

from src.measure_cost import compute_token_cost_stats, percentile_linear


class DummyTokenizer:
    """Deterministic tokenizer that splits on spaces and punctuation."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        # Simulate subword expansion: 2 subword tokens per whitespace word.
        words = text.split()
        return list(range(len(words) * 2))


def test_percentile_linear_basic():
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile_linear(values, 0.0) == 10.0
    assert percentile_linear(values, 0.5) == 25.0
    assert percentile_linear(values, 1.0) == 40.0


def test_compute_token_cost_stats_basic():
    records = [
        {"tokens": ["अरविंद", "कुमार", "दिल्ली", "गए"]},  # 4 words -> 8 tokens
        {"tokens": ["भारत", "में"]},  # 2 words -> 4 tokens
    ]
    stats = compute_token_cost_stats(records, DummyTokenizer(), model_id="dummy-model")

    assert stats["model_id"] == "dummy-model"
    assert stats["total_sentences"] == 2
    assert stats["total_words"] == 6
    assert stats["total_tokenizer_tokens"] == 12
    assert stats["avg_tokens_per_sentence"] == 6.0
    assert stats["avg_words_per_sentence"] == 3.0
    assert stats["tokens_per_word_ratio"] == 2.0
    assert stats["min_tokens"] == 4
    assert stats["median_tokens"] == 6.0
    assert stats["max_tokens"] == 8


def test_compute_token_cost_stats_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        compute_token_cost_stats([], DummyTokenizer())


def test_compute_token_cost_stats_invalid_tokens_raises():
    with pytest.raises(ValueError, match="tokens"):
        compute_token_cost_stats([{"tokens": "not-a-list"}], DummyTokenizer())
