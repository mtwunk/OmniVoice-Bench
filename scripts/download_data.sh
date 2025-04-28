#!/bin/bash
# Download OmniVoice-Bench evaluation data
# Usage: bash scripts/download_data.sh [output_dir]

OUTPUT_DIR=${1:-"./data"}
mkdir -p "$OUTPUT_DIR"

echo "OmniVoice-Bench data download"
echo "=============================="
echo ""
echo "The full evaluation dataset will be released on HuggingFace."
echo "For now, use the sample data in data/sample/ for testing."
echo ""
echo "Expected structure:"
echo "  data/"
echo "  ├── test_metadata.json"
echo "  └── audio/"
echo "      ├── su_001.wav"
echo "      ├── ar_001.wav"
echo "      └── ..."
echo ""
echo "Stay tuned for the full release!"
