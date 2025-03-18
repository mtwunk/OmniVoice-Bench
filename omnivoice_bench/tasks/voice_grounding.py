"""Voice grounding evaluation task.

Tests the model's ability to ground understanding in actual voice
characteristics rather than just text content:
- Speaker identity
- Emotion from voice
- Prosody understanding (emphasis, rhythm)
- Acoustic environment
"""

from typing import List, Dict
from omnivoice_bench.core.registry import TASK_REGISTRY
from omnivoice_bench.core.dataset import AudioSample


@TASK_REGISTRY.register("voice_grounding")
class VoiceGroundingTask:

    CATEGORIES = ["speaker_id", "emotion", "prosody", "environment"]
    METRICS = ["accuracy", "f1"]

    def __init__(self):
        self.name = "voice_grounding"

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
            })
        return prepared

    def validate_sample(self, sample: AudioSample) -> bool:
        return sample.task == self.name

    @staticmethod
    def is_audio_grounded(sample: AudioSample) -> bool:
        """Voice grounding tasks are inherently audio-grounded.

        You literally cannot determine voice characteristics
        from text alone.
        """
        return True
