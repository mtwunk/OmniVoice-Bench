"""Prompt templates for different model types and tasks."""

from typing import List, Optional
from jinja2 import Template

# Template for multiple-choice questions
MULTICHOICE_TEMPLATE = Template("""Listen to the audio and answer the following question.

Question: {{ question }}
{% for choice in choices %}{{ loop.index0 | choice_letter }}. {{ choice }}
{% endfor %}
Answer with just the letter (A, B, C, or D).""")

# Template for open-ended questions
OPENENDED_TEMPLATE = Template("""Listen to the audio carefully and answer the following question.

Question: {{ question }}

Provide a concise answer.""")

# Template for text-only baseline (no audio)
TEXT_ONLY_TEMPLATE = Template("""Answer the following question without any audio context. If you cannot answer without hearing audio, say "cannot determine".

Question: {{ question }}
{% if choices %}{% for choice in choices %}{{ loop.index0 | choice_letter }}. {{ choice }}
{% endfor %}Answer with just the letter (A, B, C, or D).{% endif %}""")


def _choice_letter(idx: int) -> str:
    return chr(ord("A") + idx)


def build_prompt(
    question: str,
    choices: Optional[List[str]] = None,
    mode: str = "audio",
) -> str:
    """Build evaluation prompt.

    Args:
        question: The question text.
        choices: List of choices for MC questions.
        mode: 'audio' for with-audio, 'text_only' for baseline.
    """
    env = {"question": question, "choices": choices or []}

    if mode == "text_only":
        tpl = TEXT_ONLY_TEMPLATE
    elif choices:
        tpl = MULTICHOICE_TEMPLATE
    else:
        tpl = OPENENDED_TEMPLATE

    tpl.environment.filters["choice_letter"] = _choice_letter
    return tpl.render(**env).strip()


# Model-specific system prompts
SYSTEM_PROMPTS = {
    "default": "You are a helpful assistant that can understand audio and speech.",
    "qwen_audio": "You are a helpful assistant. You can understand audio content including speech, music, and environmental sounds.",
    "gemini": "Analyze the provided audio and answer questions about its content.",
}


def get_system_prompt(model_type: str) -> str:
    return SYSTEM_PROMPTS.get(model_type, SYSTEM_PROMPTS["default"])
