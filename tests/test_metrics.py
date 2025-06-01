"""Tests for evaluation metrics."""

import pytest
from omnivoice_bench.core.metrics import (
    accuracy,
    choice_accuracy,
    token_f1,
    _extract_choice,
    _normalize_text,
    audio_grounding_score,
)


class TestNormalize:
    def test_basic(self):
        assert _normalize_text("Hello, World!") == "hello world"

    def test_extra_spaces(self):
        assert _normalize_text("  too   many   spaces  ") == "too many spaces"


class TestExtractChoice:
    def test_single_letter(self):
        assert _extract_choice("A") == "A"
        assert _extract_choice("b") == "B"

    def test_parentheses(self):
        assert _extract_choice("(C)") == "C"
        assert _extract_choice("[D]") == "D"

    def test_answer_pattern(self):
        assert _extract_choice("The answer is B") == "B"
        assert _extract_choice("option A") == "A"

    def test_invalid(self):
        assert _extract_choice("hello world") is None


class TestAccuracy:
    def test_perfect(self):
        assert accuracy(["cat", "dog"], ["cat", "dog"]) == 1.0

    def test_half(self):
        assert accuracy(["cat", "bird"], ["cat", "dog"]) == 0.5

    def test_empty(self):
        assert accuracy([], []) == 0.0

    def test_case_insensitive(self):
        assert accuracy(["CAT"], ["cat"]) == 1.0


class TestChoiceAccuracy:
    def test_direct(self):
        assert choice_accuracy(["A", "B"], ["A", "B"]) == 1.0

    def test_with_text(self):
        assert choice_accuracy(["The answer is A", "(B)"], ["A", "B"]) == 1.0


class TestTokenF1:
    def test_perfect(self):
        assert token_f1(["the cat sat"], ["the cat sat"]) == 1.0

    def test_partial(self):
        score = token_f1(["the cat"], ["the cat sat on mat"])
        assert 0.0 < score < 1.0


class TestAudioGrounding:
    def test_positive_gain(self):
        result = audio_grounding_score(
            with_audio_preds=["A", "B", "C", "D"],
            without_audio_preds=["A", "X", "X", "X"],
            references=["A", "B", "C", "D"],
        )
        assert result["audio_gain"] > 0
        assert result["accuracy_with_audio"] > result["accuracy_without_audio"]
