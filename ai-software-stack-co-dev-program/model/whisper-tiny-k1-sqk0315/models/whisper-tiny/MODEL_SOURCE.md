# Whisper tiny ONNX source

- Base model: `openai/whisper-tiny` (MIT), reference revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`.
- ONNX export repository: `onnx-community/whisper-tiny`, pinned revision `ff4177021cc41f7db950912b73ea4fdf7d01d8e7`.
- Files used by this project: `onnx/encoder_model.onnx`, `onnx/decoder_model.onnx`, `onnx/decoder_with_past_model.onnx`, plus config/tokenizer files and `mel_filters_80.npy` (derived from `WhisperFeatureExtractor`).
- SHA-256 checksums are in `SHA256SUMS`. The ONNX weights are not committed here; run `scripts/download_model.sh` to fetch the pinned files and verify checksums.
- The repository also contains `onnx/decoder_model_merged.onnx`; it is not used by this implementation. This project uses `decoder_model.onnx` + `decoder_with_past_model.onnx` for explicit KV-cache decoding.
