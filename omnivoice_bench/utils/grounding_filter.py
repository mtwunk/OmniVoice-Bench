"""Audio-grounding filter logic.

Determines whether evaluation samples truly require audio
understanding, or if they can be answered from text alone.
This is the key insight of OmniVoice-Bench: many "audio"
benchmarks include questions answerable without listening.
"""

import re
from typing import List, Tuple
from omnivoice_bench.core.dataset import AudioSample


# keywords that suggest audio is truly needed
AUDIO_REQUIRED_KEYWORDS = {
    "hear", "listen", "sound", "noise", "voice", "tone",
    "pitch", "accent", "pronunciation", "intonation",
    "speaker", "volume", "loud", "quiet", "whisper",
    "singing", "music", "rhythm", "melody", "beat",
    "background", "echo", "static", "distortion",
}

# patterns that suggest text-only solvability
TEXT_SHORTCUT_PATTERNS = [
    r'said\s*["\']',        # quoted transcript
    r"transcript",            # explicit transcript mention
    r"according to the text", # text reference
    r"the following passage", # reading passage
]


def check_audio_grounding(sample: AudioSample) -> Tuple[bool, str]:
    """Check if a sample requires audio understanding.

    Returns:
        (is_grounded, reason) tuple.
    """
    question = sample.question.lower()

    # check for text shortcuts
    for pattern in TEXT_SHORTCUT_PATTERNS:
        if re.search(pattern, question):
            return False, f"text_shortcut: matches pattern '{pattern}'"

    # check if question references audio characteristics
    found_keywords = [kw for kw in AUDIO_REQUIRED_KEYWORDS if kw in question]
    if found_keywords:
        return True, f"audio_keyword: {found_keywords}"

    # check choices for audio-specific options
    all_choices = " ".join(sample.choices).lower()
    choice_keywords = [kw for kw in AUDIO_REQUIRED_KEYWORDS if kw in all_choices]
    if choice_keywords:
        return True, f"choice_keyword: {choice_keywords}"

    # if the task is inherently audio-grounded
    inherent_tasks = {"voice_grounding", "emotion_recognition", "speaker_analysis", "acoustic_scene"}
    if sample.task in inherent_tasks:
        return True, f"inherent_task: {sample.task}"

    # ambiguous - default to grounded but flag
    return True, "default: no text shortcut detected"


def filter_dataset(
    samples: List[AudioSample],
    strict: bool = False,
) -> Tuple[List[AudioSample], List[AudioSample]]:
    """Split samples into audio-grounded and non-grounded.

    Args:
        samples: List of samples to filter.
        strict: If True, only keep samples with explicit audio keywords.

    Returns:
        (grounded, non_grounded) tuple.
    """
    grounded = []
    non_grounded = []

    for sample in samples:
        is_grounded, reason = check_audio_grounding(sample)
        if strict and reason.startswith("default:"):
            non_grounded.append(sample)
        elif is_grounded:
            grounded.append(sample)
        else:
            non_grounded.append(sample)

    return grounded, non_grounded
