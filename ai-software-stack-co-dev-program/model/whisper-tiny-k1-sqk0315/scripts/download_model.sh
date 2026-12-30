#!/usr/bin/env bash
# Fetch the pinned ONNX model used by this project.
# Source model: openai/whisper-tiny, ONNX export repo onnx-community/whisper-tiny
# Pinned revision: ff4177021cc41f7db950912b73ea4fdf7d01d8e7
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/models/whisper-tiny}"
REV="ff4177021cc41f7db950912b73ea4fdf7d01d8e7"
BASE="https://huggingface.co/onnx-community/whisper-tiny/resolve/$REV"
mkdir -p "$DEST/onnx"
for f in config.json generation_config.json preprocessor_config.json \
         tokenizer.json tokenizer_config.json vocab.json merges.txt \
         added_tokens.json special_tokens_map.json normalizer.json; do
  [ -s "$DEST/$f" ] || curl -fSL --retry 5 -o "$DEST/$f" "$BASE/$f"
done
for f in encoder_model.onnx decoder_model.onnx decoder_with_past_model.onnx; do
  [ -s "$DEST/onnx/$f" ] || curl -fSL --retry 5 -C - -o "$DEST/onnx/$f" "$BASE/onnx/$f"
done
# mel_filters_80.npy is derived from openai/whisper-tiny's feature extractor;
# regenerate if missing (needs Hugging Face transformers on the host).
if [ ! -s "$DEST/mel_filters_80.npy" ]; then
  python3 "$ROOT/scripts/make_mel_filters.py" --out "$DEST/mel_filters_80.npy" || {
    echo "missing $DEST/mel_filters_80.npy and could not generate it (install transformers)"; exit 1; }
fi
if [ -f "$DEST/SHA256SUMS" ]; then
  (cd "$DEST" && sha256sum -c SHA256SUMS)
fi
echo "model ready at $DEST (revision $REV)"
