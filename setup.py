from setuptools import setup, find_packages

setup(
    name="omnivoice-bench",
    version="0.2.0",
    description="Benchmark for evaluating voice/speech understanding in multimodal LLMs",
    author="双鱼浦岛",
    url="https://github.com/mtwunk/OmniVoice-Bench",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "transformers>=4.36.0",
        "soundfile>=0.12.1",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "jinja2>=3.1.0",
        "tabulate>=0.9.0",
        "fire>=0.5.0",
    ],
    extras_require={
        "eval": ["jiwer>=3.0.0", "evaluate>=0.4.0"],
        "api": ["requests>=2.28.0"],
    },
    entry_points={
        "console_scripts": [
            "ovbench-eval=scripts.run_eval:main",
        ],
    },
)
