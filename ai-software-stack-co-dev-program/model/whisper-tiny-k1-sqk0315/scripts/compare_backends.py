#!/usr/bin/env python3
"""Compare ORT CPU and SpacemiT-EP numerically on the same Whisper inputs."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from whisper_frontend import log_mel_spectrogram, read_wav, WhisperTokenizerLite  # noqa: E402
from run_whisper import WhisperSessions, load_model_meta  # noqa: E402

def diff_stats(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    denom = np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel())
    cos = float(np.dot(a.ravel(), b.ravel()) / denom) if denom else None
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "cosine": cos,
        "a_norm": float(np.linalg.norm(a.ravel())),
        "b_norm": float(np.linalg.norm(b.ravel())),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default=str(ROOT / "audio" / "jfk_16k.wav"))
    ap.add_argument("--lang", default="en")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "whisper-tiny"))
    ap.add_argument("--out", default=str(ROOT / "results" / "compare_backends.json"))
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    config, generation = load_model_meta(model_dir)
    filters = np.load(model_dir / "mel_filters_80.npy")
    x, sr = read_wav(args.audio)
    mel = log_mel_spectrogram(x, filters)
    cpu = WhisperSessions(model_dir, "cpu", args.threads)
    ep = WhisperSessions(model_dir, "ep", args.threads, dense_accuracy_level=0)
    out = {"audio": args.audio, "lang": args.lang, "threads": args.threads, "model_dir": str(model_dir)}
    out["enc_cpu_ms"] = None; out["enc_ep_ms"] = None
    t = time.perf_counter(); enc_cpu = cpu.encoder.run(None, {"input_features": mel})[0]; out["enc_cpu_ms"] = (time.perf_counter()-t)*1000
    t = time.perf_counter(); enc_ep = ep.encoder.run(None, {"input_features": mel})[0]; out["enc_ep_ms"] = (time.perf_counter()-t)*1000
    out["encoder_cpu_vs_ep"] = diff_stats(enc_cpu, enc_ep)
    sot = int(generation["decoder_start_token_id"]); langs = generation["lang_to_id"]
    notime = int(generation.get("no_timestamps_token_id", 50363)); trans = int(generation["task_to_id"]["transcribe"])
    prompt = np.array([[sot, langs[f"<|{args.lang}|>"], trans, notime]], dtype=np.int64)
    # first decoder step with each encoder output
    logits = {}
    for label, sess, enc in [("cpu_cpu", cpu, enc_cpu), ("ep_ep", ep, enc_ep), ("cpu_epenc", cpu, enc_ep), ("ep_cpuenc", ep, enc_cpu)]:
        t = time.perf_counter()
        o = sess.decoder.run(None, {"input_ids": prompt, "encoder_hidden_states": enc})
        logits[label] = o[0][0, -1].astype(np.float64)
        out[f"{label}_first_step_ms"] = (time.perf_counter()-t)*1000
    out["logits_diff"] = {
        "ep_ep_vs_cpu_cpu": diff_stats(logits["cpu_cpu"], logits["ep_ep"]),
        "cpu_epenc_vs_cpu_cpu": diff_stats(logits["cpu_cpu"], logits["cpu_epenc"]),
        "ep_cpuenc_vs_cpu_cpu": diff_stats(logits["cpu_cpu"], logits["ep_cpuenc"]),
    }
    out["first_token"] = {k: int(np.argmax(v)) for k, v in logits.items()}
    # Full greedy transcript for both, with max tokens 200
    from run_whisper import transcribe_chunk
    tok = WhisperTokenizerLite(model_dir)
    for name, sess in [("cpu", cpu), ("ep", ep)]:
        r = transcribe_chunk(x, sess, tok, model_dir, config, generation, args.lang, 200)
        out[f"transcript_{name}"] = {"text": r["text"], "tokens": r["tokens"], "num_tokens": r["num_tokens"]}
    out["same_tokens"] = out["transcript_cpu"]["tokens"] == out["transcript_ep"]["tokens"]
    out["same_text"] = out["transcript_cpu"]["text"] == out["transcript_ep"]["text"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("transcript_cpu", "transcript_ep")}, ensure_ascii=False, indent=2))
    print("CPU:", out["transcript_cpu"]["text"])
    print("EP :", out["transcript_ep"]["text"])

if __name__ == "__main__":
    main()
