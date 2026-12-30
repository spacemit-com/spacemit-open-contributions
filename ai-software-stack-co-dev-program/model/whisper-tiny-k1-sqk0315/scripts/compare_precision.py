#!/usr/bin/env python3
"""Isolate the EP fused-subgraph numeric deviation on Whisper's encoder.

Runs the encoder with CPU and EP (default and with selected ops excluded from
EP partitioning) and reports max/mean absolute error and cosine similarity.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from whisper_frontend import read_wav, log_mel_spectrogram  # noqa: E402
from run_whisper import WhisperSessions  # noqa: E402

def stats(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    d = np.abs(a - b)
    denom = np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel())
    return {
        "max_abs": float(d.max()), "mean_abs": float(d.mean()),
        "p99_abs": float(np.percentile(d, 99)),
        "cosine": float(np.dot(a.ravel(), b.ravel()) / denom) if denom else None,
        "relative_l2": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default=str(ROOT / "audio" / "jfk_16k.wav"))
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "whisper-tiny"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "precision_isolation.json"))
    args = ap.parse_args()
    md = Path(args.model_dir)
    x, sr = read_wav(args.audio)
    mel = log_mel_spectrogram(x, np.load(md / "mel_filters_80.npy"))
    cpu = WhisperSessions(md, "cpu", args.threads)
    t = time.perf_counter()
    base = cpu.encoder.run(None, {"input_features": mel})[0]
    base_ms = (time.perf_counter() - t) * 1000
    out = {
        "audio": args.audio, "threads": args.threads, "cpu_encoder_ms": base_ms,
        "cpu_output": {"shape": list(base.shape), "norm": float(np.linalg.norm(base)),
                       "min": float(base.min()), "max": float(base.max())},
        "cases": [],
    }
    cases = [("ep_default", None)] + [(f"exclude_{op}", op) for op in ("Erf", "Add", "Mul", "Div", "Softmax", "MatMul", "Conv")]
    for name, op in cases:
        extra = {"SPACEMIT_EP_DISABLE_OP_TYPE_FILTER": op} if op else None
        sess = WhisperSessions(md, "ep", args.threads, extra_ep_options=extra, dense_accuracy_level=0)
        t = time.perf_counter()
        y = sess.encoder.run(None, {"input_features": mel})[0]
        dt = (time.perf_counter() - t) * 1000
        rec = {"case": name, "excluded_op_type": op, "encoder_ms": dt, **stats(y, base)}
        out["cases"].append(rec)
        print(f"{name:14s} max_abs={rec['max_abs']:.4g} mean_abs={rec['mean_abs']:.5g} "
              f"cos={rec['cosine']:.6f} rel_l2={rec['relative_l2']:.4f} time={dt:.0f}ms", flush=True)
        del sess
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("wrote", args.out)

if __name__ == "__main__":
    main()
