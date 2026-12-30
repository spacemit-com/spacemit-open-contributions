# Test audio

All clips are mono, 16-bit PCM, 16 kHz WAV.

| File | Source | License/notes |
| --- | --- | --- |
| `jfk.flac` / `jfk_16k.wav` | <https://github.com/openai/whisper/raw/main/tests/jfk.flac> | JFK inaugural address excerpt, public-domain speech; resampled to 16 kHz mono |
| `zh_0.wav`, `zh_1.wav`, `zh_2.wav` | `test_wavs/0.wav`, `1.wav`, `2.wav` from <https://huggingface.co/csukuangfj/sherpa-onnx-paraformer-zh-2023-03-28> | Chinese speech clips, from the public test_wavs directory |
| `long_zh.wav` | concatenation of `zh_0..zh_2` twice with 0.8 s silence between clips (35.4 s) | for long-audio chunking test |
| `long_mix.wav` | concatenation of Chinese clips and `jfk_16k.wav` with pauses (41.9 s) | exploratory mixed-language clip; not used in the main table |

`jfk.flac` is converted on the host with scipy's `resample_poly` and peak-normalized;
the Chinese clips are copied unchanged.

SHA-256 hashes are listed in `audio/SHA256SUMS`.
