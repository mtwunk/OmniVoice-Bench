"""Emotion recognition from voice evaluation task.

Fine-grained emotion detection from vocal cues:
- Basic emotions (happy, sad, angry, neutral, surprised, fearful)
- Intensity estimation
- Sentiment polarity
"""

from typing import List, Dict
from omnivoice_bench.core.registry import TASK_REGISTRY
from omnivoice_bench.core.dataset import AudioSample


@TASK_REGISTRY.register("emotion_recognition")
class EmotionRecognitionTask:
    """Evaluates emotion recognition from speech.

    This is one of the most audio-grounded tasks - you simply
    cannot determine voice emotion from text transcripts alone.
    """

    EMOTION_LABELS = ["happy", "sad", "angry", "neutral", "surprised", "fearful", "disgusted"]
    CATEGORIES = ["basic_emotion", "intensity", "sentiment"]
    METRICS = ["choice_accuracy"]

    def __init__(self):
        self.name = "emotion_recognition"

    def prepare_samples(self, samples: List[AudioSample]) -> List[Dict]:
        prepared = []
        for s in samples:
            prepared.append({
                "id": s.id,
                "audio_path": s.audio_path,
                "question": s.question,
                "choices": s.choices,
                "answer": s.answer,
                "category": s.category,
                "emotion_label": s.metadata.get("emotion", "unknown"),
            })
        return prepared

    def validate_sample(self, sample: AudioSample) -> bool:
        return sample.task == self.name

    @staticmethod
    def is_audio_grounded(sample: AudioSample) -> bool:
        return True  # always audio-grounded
