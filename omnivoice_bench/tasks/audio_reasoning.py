"""Audio reasoning evaluation task.

Tests higher-order reasoning about audio content:
- Temporal reasoning (order of events, timing)
- Causal reasoning (why did someone say something)
- Comparison (comparing two segments or speakers)
- Multi-step inference
"""

from typing import List, Dict
from omnivoice_bench.core.registry import TASK_REGISTRY
from omnivoice_bench.core.dataset import AudioSample


@TASK_REGISTRY.register("audio_reasoning")
class AudioReasoningTask:
    """Evaluates reasoning about audio content.

    This task goes beyond surface-level understanding to test
    whether models can reason about temporal, causal, and
    comparative aspects of audio.
    """

    CATEGORIES = ["temporal", "causal", "comparison", "multi_step"]
    METRICS = ["choice_accuracy", "f1"]

    def __init__(self):
        self.name = "audio_reasoning"

    def prepare_samples(self, samples: List[AudioSample]) -> List[Dict]:
        prepared = []
        for s in samples:
            entry = {
                "id": s.id,
                "audio_path": s.audio_path,
                "question": s.question,
                "choices": s.choices,
                "answer": s.answer,
                "category": s.category,
                "reasoning_type": s.metadata.get("reasoning_type", "unknown"),
            }
            prepared.append(entry)
        return prepared

    def validate_sample(self, sample: AudioSample) -> bool:
        if sample.task != self.name:
            return False
        return True

    @staticmethod
    def difficulty_score(sample: AudioSample) -> int:
        """Estimate difficulty: 1 (easy) to 3 (hard).

        Based on reasoning type and metadata.
        """
        cat = sample.category
        if cat == "temporal":
            return 1
        elif cat == "causal":
            return 2
        elif cat in ("comparison", "multi_step"):
            return 3
        return 2
