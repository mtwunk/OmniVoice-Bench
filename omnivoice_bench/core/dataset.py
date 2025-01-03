"""Dataset loading and management for OmniVoice-Bench."""

import json
import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

import soundfile as sf
import numpy as np


@dataclass
class AudioSample:
    """Single audio evaluation sample."""
    id: str
    audio_path: str
    task: str
    question: str
    choices: List[str] = field(default_factory=list)
    answer: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    # populated lazily
    _waveform: Optional[np.ndarray] = field(default=None, repr=False)
    _sr: Optional[int] = field(default=None, repr=False)

    def load_audio(self, target_sr: int = 16000) -> np.ndarray:
        if self._waveform is None:
            wav, sr = sf.read(self.audio_path, dtype="float32")
            if sr != target_sr:
                # basic resampling - should use librosa for production
                import librosa
                wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
            self._waveform = wav
            self._sr = target_sr
        return self._waveform

    @property
    def duration(self) -> float:
        """Duration in seconds."""
        info = sf.info(self.audio_path)
        return info.duration


class OVBenchDataset:
    """Main dataset class for OmniVoice-Bench.

    Loads evaluation samples from a metadata JSON file.
    Each sample contains an audio file path, a question,
    and expected answer(s).
    """

    def __init__(self, data_dir: str, split: str = "test"):
        self.data_dir = data_dir
        self.split = split
        self.samples: List[AudioSample] = []
        self._load()

    def _load(self):
        meta_path = os.path.join(self.data_dir, f"{self.split}_metadata.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata not found: {meta_path}")

        with open(meta_path, "r") as f:
            entries = json.load(f)

        for entry in entries:
            audio_path = os.path.join(self.data_dir, "audio", entry["audio_file"])
            sample = AudioSample(
                id=entry["id"],
                audio_path=audio_path,
                task=entry["task"],
                question=entry["question"],
                choices=entry.get("choices", []),
                answer=entry.get("answer", ""),
                metadata=entry.get("metadata", {}),
            )
            self.samples.append(sample)

    def filter_by_task(self, task: str) -> List[AudioSample]:
        return [s for s in self.samples if s.task == task]

    def get_tasks(self) -> List[str]:
        return sorted(set(s.task for s in self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    def __iter__(self):
        return iter(self.samples)
