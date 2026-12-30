# Upstream issue draft for spacemit-com/spacemit-ep

**Title (suggested)**  
`[K1][Default] Whisper tiny encoder numeric deviation on fused subgraphs (cos 0.98); excluding Erf/Add/Mul/Div restores match`

**Body**

Environment:
- Board: Muse Pi Pro (SpacemiT K1, 8× X60, 7.7 GiB RAM)
- OS: Bianbu 2.3.5 (Noble Numbat), kernel 6.6.63, glibc 2.39
- ORT: `onnxruntime==1.31.1+spacemit.a0` (riscv64 wheel from SpacemiT index)
- EP: `onnxruntime-ep-spacemit==2.1.0a4` (release `spacemit-ort.riscv64.2.1.0-a4`), SpeRT 0.7.6
- Model: `onnx-community/whisper-tiny` at revision `ff4177021cc41f7db950912b73ea4fdf7d01d8e7`, `onnx/encoder_model.onnx`
  SHA256 `6642befb640f950d4a8cbbd17834d59e7e75f575b81ccf213e06b050623ab1dd`

What I run:
- Same fixed input features `[1, 80, 3000]` (Whisper log-mel of `audio/jfk_16k.wav`, extracted with a NumPy implementation checked against `WhisperFeatureExtractor._np_extract_fbank_features`, max diff 1.2e-7).
- `encoder_model.onnx` with ORT CPU vs SpacemiT EP Default (`SPACEMIT_EP_IMPL_BACKEND=default`), same session options.

Observed:
- ORT CPU vs PyTorch `WhisperModel` encoder (`openai/whisper-tiny`): max abs diff `5.6e-4`, cosine `1.0000`.
- EP Default (`SPACEMIT_EP_IMPL_BACKEND=default`, `SPACEMIT_EP_DENSE_ACCURACY_LEVEL=0`) vs ORT CPU: max abs diff `13.72`, mean abs `0.185`, cosine `0.9799`, relative L2 `0.206`. Setting `SPACEMIT_EP_DENSE_ACCURACY_LEVEL=1` (factory default) gives the same encoder output on this input.
- Full greedy transcripts on K1:
  - `jfk_16k.wav` (English, 11 s): EP baseline drops the final period; CPU matches reference exactly.
  - `zh_0.wav`, `zh_1.wav`, `zh_2.wav`: EP baseline CER 20.8%, 8.3%, 15.8% vs reference; CPU 0%.
  - concatenated long Chinese clip (35.4 s, 2 chunks): EP baseline CER 103.7%; CPU 0%.

Isolation (same encoder input, same machine):
- Excluding `Erf` from EP partitioning with `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=Erf` changes encoder max abs diff to `0.0106`, cosine `1.0000`; full transcripts then match the reference token-for-token on all 5 clips (CER 0%).
- Excluding `Add`, `Mul`, or `Div` likewise restores near-exact encoder output; excluding `Softmax`, `MatMul`, `Conv`, `ReduceMean`, `Sqrt`, `Pow`, `Transpose`, `Reshape`, etc. does not.
- `SPACEMIT_EP_DENSE_ACCURACY_LEVEL=0` and `SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE=1` did not change the result.
- Standalone minimal `Erf` and GELU-shaped (`0.5*x*(1+erf(x/sqrt(2)))`) ONNX models match exactly between CPU and EP (max abs 0.0), so the deviation appears tied to EP's fused subgraph / partition handling of these elementwise ops rather than a standalone Erf kernel.

EP execution placement (ORT profile, one jfk run):
- Encoder: 5 SpacemiT EP fused nodes + 12 CPU `Reshape` nodes.
- Decoder first step: 22 EP nodes + 74 CPU nodes (mostly shape/control ops).
- Decoder with past: 9 unique EP nodes + 34 unique CPU nodes (2 steps profiled).
- `session.disable_cpu_ep_fallback=1` fails (not full-graph EP), as expected from the CPU shape nodes.

Workaround used:
```python
provider_options = {
    "SPACEMIT_EP_IMPL_BACKEND": "default",
    "SPACEMIT_EP_DENSE_ACCURACY_LEVEL": "0",
    "SPACEMIT_EP_DISABLE_OP_TYPE_FILTER": "Erf",
}
```
With this filter, Whisper tiny is token-exact vs CPU/PyTorch on all clips; jfk end-to-end is ~5.3 s vs 9.7 s for ORT CPU (4 threads, frontend included) and vs 6.15 s for ORT CPU with 8 threads.

Reproduction materials (will be attached in the contest PR): `scripts/compare_precision.py`, `scripts/evaluate.py`, `scripts/run_whisper.py`, `results/precision_isolation.json`, `results/eval.json`, `results/profile_host/` (default) and `results/profile_erf_host/` (with Erf filter).

Question: is this deviation expected for the current K1 Default fused path? If there is a recommended option to keep strict FP32 through these subgraphs (beyond the op-type filter workaround), it would be good to document it. Happy to provide the mel `.npy`, CPU encoder output, and any additional logs.
