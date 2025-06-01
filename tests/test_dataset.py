"""Tests for dataset loading."""

import json
import os
import tempfile
import pytest
from omnivoice_bench.core.dataset import OVBenchDataset, AudioSample


@pytest.fixture
def sample_data_dir():
    """Create a temporary data directory with sample metadata."""
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_dir = os.path.join(tmpdir, "audio")
        os.makedirs(audio_dir)

        metadata = [
            {
                "id": "test_001",
                "task": "speech_understanding",
                "category": "transcript_qa",
                "audio_file": "test_001.wav",
                "question": "What is being discussed?",
                "choices": ["A", "B", "C", "D"],
                "answer": "A",
                "audio_grounded": True,
            },
            {
                "id": "test_002",
                "task": "audio_reasoning",
                "category": "causal",
                "audio_file": "test_002.wav",
                "question": "Why does the tone change?",
                "choices": ["A", "B", "C", "D"],
                "answer": "B",
                "audio_grounded": True,
            },
            {
                "id": "test_003",
                "task": "speech_understanding",
                "category": "intent",
                "audio_file": "test_003.wav",
                "question": "What is the speaker intent?",
                "choices": [],
                "answer": "greeting",
                "audio_grounded": False,
            },
        ]

        with open(os.path.join(tmpdir, "test_metadata.json"), "w") as f:
            json.dump(metadata, f)

        yield tmpdir


class TestOVBenchDataset:
    def test_load(self, sample_data_dir):
        ds = OVBenchDataset(sample_data_dir, split="test", audio_grounded_only=False)
        assert len(ds) == 3

    def test_audio_grounded_filter(self, sample_data_dir):
        ds = OVBenchDataset(sample_data_dir, split="test", audio_grounded_only=True)
        assert len(ds) == 2  # test_003 filtered out

    def test_task_filter(self, sample_data_dir):
        ds = OVBenchDataset(
            sample_data_dir, split="test",
            tasks=["speech_understanding"],
            audio_grounded_only=False,
        )
        assert len(ds) == 2

    def test_get_tasks(self, sample_data_dir):
        ds = OVBenchDataset(sample_data_dir, split="test", audio_grounded_only=False)
        tasks = ds.get_tasks()
        assert "speech_understanding" in tasks
        assert "audio_reasoning" in tasks

    def test_stats(self, sample_data_dir):
        ds = OVBenchDataset(sample_data_dir, split="test", audio_grounded_only=False)
        stats = ds.stats()
        assert stats["speech_understanding"] == 2
        assert stats["audio_reasoning"] == 1
