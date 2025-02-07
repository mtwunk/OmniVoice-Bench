"""Base model interface for OmniVoice-Bench."""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

from omnivoice_bench.core.dataset import AudioSample


class BaseModel(ABC):
    """Abstract base class for all model wrappers.

    Subclasses must implement generate() which takes an AudioSample
    and returns a string prediction.
    """

    def __init__(self, model_name: str, **kwargs):
        self.name = model_name
        self.config = kwargs

    @abstractmethod
    def generate(self, sample: AudioSample, **kwargs) -> str:
        """Generate prediction for a single sample.

        Args:
            sample: AudioSample with audio_path, question, choices.

        Returns:
            String prediction.
        """
        raise NotImplementedError

    def generate_text_only(self, sample: AudioSample, **kwargs) -> str:
        """Generate prediction without audio (text-only baseline).

        By default, calls generate with a flag. Override if the model
        has a specific text-only mode.
        """
        return self.generate(sample, audio_mode="none", **kwargs)

    def batch_generate(self, samples, batch_size: int = 8, **kwargs):
        """Generate predictions in batches. Override for efficiency."""
        return [self.generate(s, **kwargs) for s in samples]

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "config": self.config,
        }
