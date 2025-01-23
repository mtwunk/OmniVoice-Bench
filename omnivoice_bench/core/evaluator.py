"""Core evaluation orchestrator."""

import json
import logging
import time
from typing import Dict, List, Optional, Any
from pathlib import Path
from dataclasses import dataclass, field

from omnivoice_bench.core.dataset import OVBenchDataset, AudioSample
from omnivoice_bench.core.metrics import compute_metrics, audio_grounding_score

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """Result container for a single evaluation run."""
    model_name: str
    task: str
    metrics: Dict[str, float]
    num_samples: int
    predictions: List[str] = field(default_factory=list)
    references: List[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0


class Evaluator:
    """Main evaluation orchestrator.

    Runs a model on benchmark samples and computes metrics per task.
    """

    DEFAULT_METRICS = {
        "speech_understanding": ["choice_accuracy"],
        "audio_reasoning": ["choice_accuracy", "f1"],
        "voice_grounding": ["accuracy", "f1"],
        "emotion_recognition": ["choice_accuracy"],
        "speaker_analysis": ["choice_accuracy"],
        "acoustic_scene": ["choice_accuracy"],
    }

    def __init__(
        self,
        dataset: OVBenchDataset,
        output_dir: str = "./results",
        metrics_override: Optional[Dict[str, List[str]]] = None,
    ):
        self.dataset = dataset
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_map = metrics_override or self.DEFAULT_METRICS

    def evaluate(self, model, model_name: str = None) -> Dict[str, EvalResult]:
        """Run full evaluation across all tasks.

        Args:
            model: A model instance with .generate(sample) -> str method.
            model_name: Display name for results.

        Returns:
            Dict mapping task name to EvalResult.
        """
        model_name = model_name or getattr(model, "name", "unknown")
        logger.info(f"Starting evaluation for {model_name}")
        logger.info(f"Dataset: {len(self.dataset)} samples across {self.dataset.get_tasks()}")

        results = {}
        for task in self.dataset.get_tasks():
            task_samples = self.dataset.filter_by_task(task)
            if not task_samples:
                continue

            logger.info(f"  Task: {task} ({len(task_samples)} samples)")
            result = self._evaluate_task(model, model_name, task, task_samples)
            results[task] = result

        self._save_results(model_name, results)
        return results

    def _evaluate_task(
        self,
        model,
        model_name: str,
        task: str,
        samples: List[AudioSample],
    ) -> EvalResult:
        predictions = []
        references = []
        t0 = time.time()

        for i, sample in enumerate(samples):
            try:
                pred = model.generate(sample)
                predictions.append(pred)
                references.append(sample.answer)
            except Exception as e:
                logger.warning(f"Error on sample {sample.id}: {e}")
                predictions.append("")
                references.append(sample.answer)

            if (i + 1) % 50 == 0:
                logger.info(f"    Progress: {i+1}/{len(samples)}")

        elapsed = time.time() - t0
        metric_names = self.metrics_map.get(task, ["accuracy"])
        metrics = compute_metrics(predictions, references, metric_names)

        return EvalResult(
            model_name=model_name,
            task=task,
            metrics=metrics,
            num_samples=len(samples),
            predictions=predictions,
            references=references,
            elapsed_seconds=elapsed,
        )

    def evaluate_grounding(
        self,
        model_with_audio,
        model_text_only,
        model_name: str,
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate audio grounding: compare with-audio vs text-only.

        This is the key evaluation in OmniVoice-Bench - it measures
        whether the model actually uses audio information or just
        relies on text shortcuts.
        """
        results = {}
        for task in self.dataset.get_tasks():
            samples = self.dataset.filter_by_task(task)
            if not samples:
                continue

            preds_audio = [model_with_audio.generate(s) for s in samples]
            preds_text = [model_text_only.generate(s) for s in samples]
            refs = [s.answer for s in samples]

            scores = audio_grounding_score(preds_audio, preds_text, refs)
            results[task] = scores
            logger.info(f"  {task}: AG={scores['audio_gain']:.3f}, AL={scores['audio_leakage']:.3f}")

        return results

    def _save_results(self, model_name: str, results: Dict[str, EvalResult]):
        out_path = self.output_dir / f"{model_name}_results.json"
        data = {}
        for task, res in results.items():
            data[task] = {
                "metrics": res.metrics,
                "num_samples": res.num_samples,
                "elapsed_seconds": round(res.elapsed_seconds, 2),
            }

        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Results saved to {out_path}")
