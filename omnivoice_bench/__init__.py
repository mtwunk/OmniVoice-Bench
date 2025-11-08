"""OmniVoice-Bench: Audio-Grounded Evaluation for Multimodal LLMs."""

__version__ = "0.3.0"

from omnivoice_bench.core.dataset import OVBenchDataset
from omnivoice_bench.core.evaluator import Evaluator
from omnivoice_bench.core.registry import MODEL_REGISTRY, TASK_REGISTRY

__all__ = ["OVBenchDataset", "Evaluator", "MODEL_REGISTRY", "TASK_REGISTRY"]
