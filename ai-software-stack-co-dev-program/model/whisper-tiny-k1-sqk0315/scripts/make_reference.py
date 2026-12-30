#!/usr/bin/env python3
"""Build reference transcripts with PyTorch/Transformers on the host (x86_64).

Also validates the NumPy log-mel front-end against WhisperFeatureExtractor.
Run on the host, then copy results/reference.json to the board if needed.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import transformers
from transformers import WhisperForConditionalGeneration, WhisperProcessor, WhisperFeatureExtractor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from whisper_frontend import find_chunk_ranges, log_mel_spectrogram, read_wav  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-tiny")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "whisper-tiny"))
    ap.add_argument("--manifest", default=str(ROOT / "audio" / "manifest.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "reference.json"))
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()
    proc = WhisperProcessor.from_pretrained(args.model, revision=args.revision)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, revision=args.revision).eval()
    fe = WhisperFeatureExtractor.from_pretrained(args.model, revision=args.revision)
    filters = np.load(Path(args.model_dir) / "mel_filters_80.npy")
    manifest = json.loads(Path(args.manifest).read_text())
    out = {
        "reference_model": args.model,
        "reference_revision": args.revision,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "items": [],
    }
    for item in manifest["items"]:
        path = ROOT / item["path"]
        x, sr = read_wav(path)
        ranges = find_chunk_ranges(x)
        chunks = []
        for start, end in ranges:
            seg = np.pad(x[start:end], (0, max(0, 480000 - (end - start))))[:480000].astype(np.float32)
            # Validate NumPy frontend against HF's NumPy path on this exact chunk.
            mel_np = log_mel_spectrogram(seg, filters)
            mel_hf = fe._np_extract_fbank_features(seg[None, :], "cpu")
            if mel_hf.ndim == 3:
                mel_hf = mel_hf[0]
            mel_diff = float(np.abs(mel_np[0] - mel_hf).max())
            feats = proc(seg, sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                t0 = time.perf_counter()
                ids = model.generate(
                    feats, language=item["lang"], task="transcribe",
                    return_timestamps=False, max_new_tokens=args.max_new_tokens,
                )
                gen_ms = (time.perf_counter() - t0) * 1000.0
            tokens = [int(t) for t in ids[0].tolist()]
            text = proc.batch_decode(ids, skip_special_tokens=True)[0]
            chunks.append({
                "start_s": start / 16000, "end_s": end / 16000,
                "tokens": tokens, "text": text, "torch_generate_ms": gen_ms,
                "mel_max_abs_diff_vs_hf_numpy": mel_diff,
            })
        text = " ".join(c["text"].strip() for c in chunks if c["text"].strip())
        out["items"].append({
            "id": item["id"], "path": item["path"], "lang": item["lang"],
            "duration_s": len(x) / 16000, "text": text, "chunks": chunks,
        })
        print(item["id"], item["lang"], len(chunks), "chunks", repr(text[:100]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)

if __name__ == "__main__":
    main()
