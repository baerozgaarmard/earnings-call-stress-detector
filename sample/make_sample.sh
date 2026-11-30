#!/bin/bash
# Regenerate the bundled synthetic sample clip (sample_call.wav).
# The wav itself is NOT committed to the repo — it is a generated artifact.
# Voice: Piper TTS en_US-lessac-medium (auto-downloaded on first run).
# Script: sample_script.txt — an earnings-style script read by a synthetic
# voice. It is NOT a real CEO and says nothing about any real executive.
set -euo pipefail
cd "$(dirname "$0")"

pip install -q piper-tts 2>/dev/null || pip install piper-tts
python -m piper.download_voices en_US-lessac-medium
piper --model en_US-lessac-medium --output_file sample_call.wav < sample_script.txt

echo "Wrote sample_call.wav ($(stat -c%s sample_call.wav) bytes)"
