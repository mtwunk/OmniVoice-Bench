"""Speech understanding evaluation task.

Tests the model's ability to understand speech content:
- Transcript comprehension (what was said)
- Intent recognition
- Key information extraction
- Language identification
"""

from typing import List, Dict
from omnivoice_bench.core.registry import TASK_REGISTRY
from omnivoice_bench.core.dataset import AudioSample


@TASK_REGISTRY.register("speech_understanding")
class SpeechUnderstandingTask:
    """Evaluates speech content understanding.

    Categories:
    - transcript_qa: Questions about what was said
    - intent: Identify speaker intent
    - key_info: Extract specific information (numbers, names, etc.)
    - language_id: Identify the language being spoken
    """

    CATEGORIES = ["transcript_qa", "intent", "key_info", "language_id"]
    METRICS = ["choice_accuracy"]

    def __init__(self):
        self.name = "speech_understanding"

    def prepare_samples(self, samples: List[AudioSample]) -> List[Dict]:
        """Prepare samples for evaluation with task-specific formatting."""
        prepared = []
        for s in samples:
            prepared.append({
                "id": s.id,
                "audio_path": s.audio_path,
                "question": s.question,
                "choices": s.choices,
                "answer": s.answer,
                "category": s.category,
                "requires_audio": True,
            })
        return prepared

    def validate_sample(self, sample: AudioSample) -> bool:
        """Check if sample is valid for this task."""
        if not sample.choices:
            return False  # must be multiple-choice
        if sample.task != self.name:
            return False
        if sample.category not in self.CATEGORIES:
            return False
        return True

    @staticmethod
    def is_audio_grounded(sample: AudioSample) -> bool:
        """Check if this sample truly requires audio understanding.

        Heuristic: if the question contains explicit transcript text,
        it might be answerable without audio.
        """
        q = sample.question.lower()
        # questions with quoted speech likely contain the transcript
        if '"' in q and "said" in q:
            return False
        # questions about the audio content itself
        audio_keywords = ["hear", "listen", "speaker", "voice", "sound", "tone", "accent"]
        return any(kw in q for kw in audio_keywords)
