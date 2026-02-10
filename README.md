# OmniVoice-Bench: Audio-Grounded Evaluation for Multimodal LLMs

> Do multimodal models *really* understand what they hear, or are they just reading the transcript?

## Overview

OmniVoice-Bench is an evaluation benchmark designed to test **voice and speech understanding** in multimodal large language models. Inspired by the observation that many existing audio benchmarks contain samples answerable without actually listening to the audio, OmniVoice-Bench introduces an **audio-grounding** filter that ensures every evaluation sample genuinely requires audio understanding.

We curate **1,200+** audio-grounded samples across 6 core tasks and propose two novel metrics:

- **Audio Gain (AG)**: How much does the model benefit from having actual audio input?
- **Audio Leakage (AL)**: Can the model answer "audio-required" questions using only text?

A truly capable audio model should have **high AG** and **low AL**.

## Tasks

| Task | Samples | Description |
|------|---------|-------------|
| Speech Understanding | 250 | Comprehension of speech content |
| Audio Reasoning | 200 | Temporal, causal, and comparative reasoning |
| Voice Grounding | 200 | Speaker identity, emotion, prosody |
| Emotion Recognition | 200 | Fine-grained emotion classification from voice |
| Speaker Analysis | 150 | Speaker characteristics and demographics |
| Acoustic Scene | 200 | Environmental sound understanding |

## Installation

```bash
git clone https://github.com/mtwunk/OmniVoice-Bench.git
cd OmniVoice-Bench
pip install -e ".[eval]"
```

## Quick Start

```bash
# Evaluate Qwen2-Audio
python scripts/run_eval.py \
  --model-config configs/models/qwen_audio.yaml \
  --data-dir ./data \
  --output-dir ./results

# Generate comparison report
python scripts/generate_report.py --results-dir ./results
```

## Preliminary Results

| Model | Speech Under. | Audio Reason. | Voice Ground. | Emotion | Speaker | Avg |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|
| Qwen2-Audio-7B | 72.4 | 58.3 | 61.2 | 55.8 | 49.1 | 59.4 |
| Gemini-1.5-Pro | **78.1** | **65.7** | **68.5** | **63.2** | **56.3** | **66.4** |
| GPT-4o-Audio | 75.6 | 62.1 | 65.8 | 60.4 | 53.7 | 63.5 |

*Evaluated on the test split (audio-grounded samples only). Numbers are choice accuracy (%).*

## Audio Grounding Analysis

| Model | Acc (w/ audio) | Acc (text-only) | Audio Gain ↑ | Audio Leakage ↓ |
|-------|:-:|:-:|:-:|:-:|
| Qwen2-Audio-7B | 59.4 | 28.3 | +31.1 | 28.3 |
| Gemini-1.5-Pro | 66.4 | 31.5 | +34.9 | 31.5 |
| GPT-4o-Audio | 63.5 | 30.1 | +33.4 | 30.1 |

The large gap between with-audio and text-only performance confirms that our samples are genuinely audio-grounded.

## Data

The full evaluation dataset will be released on HuggingFace. Sample data is available in `data/sample/` for development.

## Citation

```bibtex
@misc{omnivoice-bench,
  author = {双鱼浦岛},
  title = {OmniVoice-Bench: Audio-Grounded Evaluation for Multimodal LLMs},
  year = {2025},
  url = {https://github.com/mtwunk/OmniVoice-Bench}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).

