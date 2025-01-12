"""Dataset loading and management for OmniVoice-Bench."""

import json
import os
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from pathlib import Path

import soundfile as sf
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AudioSample:
    """Single audio evaluation sample."""
    id: str
    audio_path: str
    task: str
    category: str
    question: str
    choices: List[str] = field(default_factory=list)
    answer: str = ""
    audio_grounded: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    _waveform: Optional[np.ndarray] = field(default=None, repr=False)
    _sr: Optional[int] = field(default=None, repr=False)

    def load_audio(self, target_sr: int = 16000) -> np.ndarray:
        if self._waveform is None:
            wav, sr = sf.read(self.audio_path, dtype="float32")
            if len(wav.shape) > 1:
                wav = wav.mean(axis=1)
            if sr != target_sr:
                import librosa
                wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
            self._waveform = wav
            self._sr = target_sr
        return self._waveform

    @property
    def duration(self) -> float:
        try:
            info = sf.info(self.audio_path)
            return info.duration
        except Exception:
            return 0.0

    @property
    def is_multichoice(self) -> bool:
        return len(self.choices) > 0


class OVBenchDataset:
    """Main dataset class for OmniVoice-Bench.

    Loads evaluation samples from metadata JSON. Each sample
    contains an audio file, a question requiring audio understanding,
    and ground truth answer(s).

    The key idea: every sample is "audio-grounded", meaning the
    question cannot be answered without actually listening to the audio.
    This filters out samples where text-only shortcuts suffice.
    """

    TASKS = [
        "speech_understanding",
        "audio_reasoning",
        "voice_grounding",
        "emotion_recognition",
        "speaker_analysis",
        "acoustic_scene",
    ]

    def __init__(
        self,
        data_dir: str,
        split: str = "test",
        tasks: Optional[List[str]] = None,
        audio_grounded_only: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.task_filter = tasks
        self.audio_grounded_only = audio_grounded_only
        self.samples: List[AudioSample] = []
        self._load()

    def _load(self):
        meta_path = self.data_dir / f"{self.split}_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata not found: {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            entries = json.load(f)

        loaded, skipped = 0, 0
        for entry in entries:
            audio_path = str(self.data_dir / "audio" / entry["audio_file"])
            sample = AudioSample(
                id=entry["id"],
                audio_path=audio_path,
                task=entry["task"],
                category=entry.get("category", "general"),
                question=entry["question"],
                choices=entry.get("choices", []),
                answer=entry.get("answer", ""),
                audio_grounded=entry.get("audio_grounded", True),
                metadata=entry.get("metadata", {}),
            )

            if self.audio_grounded_only and not sample.audio_grounded:
                skipped += 1
                continue
            if self.task_filter and sample.task not in self.task_filter:
                skipped += 1
                continue

            self.samples.append(sample)
            loaded += 1

        logger.info(f"Loaded {loaded} samples, skipped {skipped} (split={self.split})")

    def filter_by_task(self, task: str) -> List[AudioSample]:
        return [s for s in self.samples if s.task == task]

    def filter_by_category(self, category: str) -> List[AudioSample]:
        return [s for s in self.samples if s.category == category]

    def get_tasks(self) -> List[str]:
        return sorted(set(s.task for s in self.samples))

    def get_categories(self) -> List[str]:
        return sorted(set(s.category for s in self.samples))

    def stats(self) -> Dict[str, int]:
        """Return sample counts per task."""
        counts = {}
        for s in self.samples:
            counts[s.task] = counts.get(s.task, 0) + 1
        return counts

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    def __iter__(self):
        return iter(self.samples)

    def __repr__(self):
        return f"OVBenchDataset(split={self.split}, n={len(self)}, tasks={self.get_tasks()})"
