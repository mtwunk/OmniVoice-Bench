"""Simple result caching to avoid re-running inference."""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional


class ResultCache:
    """File-based cache for model predictions.

    Useful when evaluation crashes mid-run and you want to
    resume without re-running already completed samples.
    """

    def __init__(self, cache_dir: str = ".cache/omnivoice"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, model_name: str, sample_id: str) -> str:
        raw = f"{model_name}:{sample_id}"
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, model_name: str, sample_id: str) -> Optional[str]:
        key = self._key(model_name, sample_id)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            return data.get("prediction")
        return None

    def put(self, model_name: str, sample_id: str, prediction: str):
        key = self._key(model_name, sample_id)
        path = self.cache_dir / f"{key}.json"
        with open(path, "w") as f:
            json.dump({
                "model": model_name,
                "sample_id": sample_id,
                "prediction": prediction,
            }, f)

    def has(self, model_name: str, sample_id: str) -> bool:
        return self.get(model_name, sample_id) is not None

    def clear(self):
        import shutil
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def stats(self):
        n = len(list(self.cache_dir.glob("*.json")))
        return {"cached_predictions": n}
