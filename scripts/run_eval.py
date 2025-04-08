#!/usr/bin/env python3
"""Main evaluation script for OmniVoice-Bench."""

import argparse
import logging
import yaml
from pathlib import Path

from omnivoice_bench.core.dataset import OVBenchDataset
from omnivoice_bench.core.evaluator import Evaluator
from omnivoice_bench.core.registry import MODEL_REGISTRY

# register all models
import omnivoice_bench.models.qwen_audio  # noqa
import omnivoice_bench.models.api_model  # noqa

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="OmniVoice-Bench Evaluation")
    parser.add_argument("--config", type=str, default="configs/eval_default.yaml")
    parser.add_argument("--model-config", type=str, required=True, help="Model config YAML")
    parser.add_argument("--data-dir", type=str, default=None, help="Override data directory")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--tasks", nargs="+", default=None, help="Specific tasks to run")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--grounding-eval", action="store_true",
                        help="Run audio grounding evaluation (with vs without audio)")
    args = parser.parse_args()

    # load configs
    eval_cfg = load_config(args.config)
    model_cfg = load_config(args.model_config)

    data_dir = args.data_dir or eval_cfg["data"]["data_dir"]
    output_dir = args.output_dir or eval_cfg["output"]["output_dir"]
    tasks = args.tasks or eval_cfg["evaluation"].get("tasks")

    # load dataset
    dataset = OVBenchDataset(
        data_dir=data_dir,
        split=eval_cfg["data"]["split"],
        tasks=tasks,
        audio_grounded_only=eval_cfg["data"].get("audio_grounded_only", True),
    )
    logger.info(f"Dataset loaded: {dataset}")

    # limit samples if requested
    if args.max_samples:
        dataset.samples = dataset.samples[:args.max_samples]
        logger.info(f"Limited to {args.max_samples} samples")

    # instantiate model
    model_type = model_cfg["model"]["type"]
    model_kwargs = {k: v for k, v in model_cfg["model"].items() if k != "type"}
    model_cls = MODEL_REGISTRY.get(model_type)
    model = model_cls(**model_kwargs)

    # run evaluation
    evaluator = Evaluator(dataset, output_dir=output_dir)
    results = evaluator.evaluate(model)

    # print summary
    print("\n" + "=" * 60)
    print(f"Results for {model.name}")
    print("=" * 60)
    for task, result in results.items():
        metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in result.metrics.items())
        print(f"  {task} (n={result.num_samples}): {metrics_str}")
    print("=" * 60)


if __name__ == "__main__":
    main()
