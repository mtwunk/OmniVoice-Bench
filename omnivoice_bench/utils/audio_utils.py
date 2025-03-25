"""Audio processing utilities."""

import numpy as np
import torch
import torchaudio
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def load_audio(
    path: str,
    target_sr: int = 16000,
    mono: bool = True,
    max_duration: Optional[float] = None,
) -> Tuple[torch.Tensor, int]:
    """Load and preprocess audio file.

    Args:
        path: Path to audio file.
        target_sr: Target sample rate.
        mono: Convert to mono if True.
        max_duration: Truncate to max_duration seconds.

    Returns:
        Tuple of (waveform tensor, sample_rate).
    """
    try:
        waveform, sr = torchaudio.load(path)
    except Exception as e:
        logger.error(f"Failed to load audio: {path}, error: {e}")
        # return silence
        return torch.zeros(1, target_sr), target_sr

    if waveform.numel() == 0:
        logger.warning(f"Empty audio file: {path}")
        return torch.zeros(1, target_sr), target_sr

    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)
        sr = target_sr

    if max_duration is not None:
        max_samples = int(max_duration * sr)
        if waveform.shape[-1] > max_samples:
            waveform = waveform[:, :max_samples]

    # clamp to prevent overflow
    waveform = waveform.clamp(-1.0, 1.0)

    return waveform, sr


def compute_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """Compute Signal-to-Noise Ratio in dB."""
    sig_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power < 1e-10:
        return float("inf")
    return 10 * np.log10(sig_power / (noise_power + 1e-10))


def normalize_audio(waveform: torch.Tensor, target_db: float = -20.0) -> torch.Tensor:
    """Normalize audio to target dB level."""
    rms = torch.sqrt(torch.mean(waveform ** 2))
    if rms < 1e-8:
        return waveform
    target_rms = 10 ** (target_db / 20)
    return waveform * (target_rms / rms)


def get_audio_duration(path: str) -> float:
    """Get audio duration in seconds without loading full file."""
    try:
        info = torchaudio.info(path)
        return info.num_frames / info.sample_rate
    except Exception:
        return 0.0


def chunk_audio(
    waveform: torch.Tensor,
    sr: int,
    chunk_seconds: float = 30.0,
    overlap_seconds: float = 0.0,
):
    """Split audio into overlapping chunks."""
    chunk_len = int(chunk_seconds * sr)
    overlap_len = int(overlap_seconds * sr)
    step = max(chunk_len - overlap_len, 1)

    chunks = []
    for start in range(0, waveform.shape[-1], step):
        end = start + chunk_len
        chunk = waveform[..., start:end]
        if chunk.shape[-1] < chunk_len // 2:
            break
        chunks.append(chunk)

    return chunks
