"""Evaluation metrics for OmniVoice-Bench."""

import re
import string
from typing import List, Dict, Optional
from collections import Counter

from omnivoice_bench.core.registry import METRIC_REGISTRY


def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


@METRIC_REGISTRY.register("accuracy")
def accuracy(predictions: List[str], references: List[str]) -> float:
    """Exact match accuracy after normalization."""
    if not predictions:
        return 0.0
    correct = sum(
        1 for p, r in zip(predictions, references)
        if _normalize_text(p) == _normalize_text(r)
    )
    return correct / len(predictions)


@METRIC_REGISTRY.register("choice_accuracy")
def choice_accuracy(predictions: List[str], references: List[str]) -> float:
    """Accuracy for multiple-choice questions.

    Extracts the choice letter (A/B/C/D) from prediction and compares.
    """
    if not predictions:
        return 0.0

    correct = 0
    for pred, ref in zip(predictions, references):
        pred_choice = _extract_choice(pred)
        ref_choice = _extract_choice(ref)
        if pred_choice and pred_choice == ref_choice:
            correct += 1
    return correct / len(predictions)


def _extract_choice(text: str) -> Optional[str]:
    """Extract choice letter from text like 'A', '(B)', 'The answer is C'."""
    text = text.strip()

    # direct letter
    if len(text) == 1 and text.upper() in "ABCD":
        return text.upper()

    # pattern: (A) or [A]
    m = re.search(r'[\(\[]([A-Da-d])[\)\]]', text)
    if m:
        return m.group(1).upper()

    # pattern: "answer is X" or "option X"
    m = re.search(r'(?:answer|option)\s*(?:is\s*)?([A-Da-d])', text, re.I)
    if m:
        return m.group(1).upper()

    # first capital letter
    m = re.match(r'^([A-D])', text)
    if m:
        return m.group(1)

    return None


@METRIC_REGISTRY.register("f1")
def token_f1(predictions: List[str], references: List[str]) -> float:
    """Token-level F1 score."""
    if not predictions:
        return 0.0

    scores = []
    for pred, ref in zip(predictions, references):
        pred_tokens = _normalize_text(pred).split()
        ref_tokens = _normalize_text(ref).split()

        common = Counter(pred_tokens) & Counter(ref_tokens)
        num_common = sum(common.values())

        if num_common == 0:
            scores.append(0.0)
            continue

        precision = num_common / len(pred_tokens)
        recall = num_common / len(ref_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        scores.append(f1)

    return sum(scores) / len(scores)


@METRIC_REGISTRY.register("wer")
def word_error_rate(predictions: List[str], references: List[str]) -> float:
    """Word Error Rate using jiwer."""
    try:
        import jiwer
    except ImportError:
        raise ImportError("pip install jiwer for WER computation")

    preds = [_normalize_text(p) for p in predictions]
    refs = [_normalize_text(r) for r in references]
    return jiwer.wer(refs, preds)


def compute_metrics(
    predictions: List[str],
    references: List[str],
    metric_names: List[str],
) -> Dict[str, float]:
    """Compute multiple metrics at once."""
    results = {}
    for name in metric_names:
        fn = METRIC_REGISTRY.get(name)
        results[name] = fn(predictions, references)
    return results


# -- Audio-grounded metrics --

def audio_grounding_score(
    with_audio_preds: List[str],
    without_audio_preds: List[str],
    references: List[str],
) -> Dict[str, float]:
    """Compute Audio Gain (AG) and Audio Leakage (AL).

    AG measures how much the model benefits from actual audio input.
    AL measures how much a text-only model can answer "audio-required" questions.
    """
    acc_with = accuracy(with_audio_preds, references)
    acc_without = accuracy(without_audio_preds, references)

    ag = acc_with - acc_without  # positive = audio helps
    al = acc_without  # should be low for truly audio-grounded samples

    return {
        "accuracy_with_audio": acc_with,
        "accuracy_without_audio": acc_without,
        "audio_gain": ag,
        "audio_leakage": al,
    }
