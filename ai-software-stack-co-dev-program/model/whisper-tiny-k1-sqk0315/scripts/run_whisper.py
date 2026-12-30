#!/usr/bin/env python3
"""Run Whisper tiny ONNX on K1 (or any Linux host) with SpacemiT-EP or ORT CPU.

Usage examples:
  python3 scripts/run_whisper.py --audio audio/jfk_16k.wav --lang en --backend ep --threads 4
  python3 scripts/run_whisper.py --audio audio/zh_0.wav --lang zh --backend cpu --threads 4 --json-out out.json
  python3 scripts/run_whisper.py --audio audio/long_zh.wav --lang zh --backend ep --threads 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from whisper_frontend import (  # noqa: E402
    SAMPLE_RATE,
    WhisperTokenizerLite,
    find_chunk_ranges,
    log_mel_spectrogram,
    read_wav,
)

MODEL_DIR_DEFAULT = Path(__file__).resolve().parent.parent / "models" / "whisper-tiny"
_EP_REGISTERED = False


def load_model_meta(model_dir: Path) -> Tuple[dict, dict]:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    generation = json.loads((model_dir / "generation_config.json").read_text(encoding="utf-8"))
    return config, generation


def make_session_options(
    backend: str,
    threads: int,
    disable_fallback: bool = False,
    profile_prefix: Optional[str] = None,
    ep_threads: Optional[int] = None,
    dense_accuracy_level: int = 0,
    disable_fp16_epilogue: bool = False,
    extra_ep_options: Optional[Dict[str, str]] = None,
) -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # EP's own worker count is controlled by the provider option. ORT intra-op
    # is kept at 1 for EP so the comparison reflects the EP worker pool.
    opts.intra_op_num_threads = threads if backend == "cpu" else 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.qdqisint8allowed", "1")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
    if disable_fallback:
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if profile_prefix:
        opts.enable_profiling = True
        opts.profile_file_prefix = profile_prefix
    if backend == "ep":
        global _EP_REGISTERED
        import onnxruntime_ep_spacemit as ep

        if not _EP_REGISTERED:
            ort.register_execution_provider_library("spacemit_ep", ep.get_library_path())
            _EP_REGISTERED = True
        devices = [d for d in ort.get_ep_devices() if d.ep_name == ep.get_ep_name()]
        if not devices:
            raise RuntimeError("SpacemiT EP reported no usable device")
        provider_options = {
            "SPACEMIT_EP_IMPL_BACKEND": "default",
            "SPACEMIT_EP_INTRA_THREAD_NUM": str(ep_threads if ep_threads is not None else threads),
            "SPACEMIT_EP_INTER_THREAD_NUM": "1",
            "SPACEMIT_EP_DENSE_ACCURACY_LEVEL": str(dense_accuracy_level),
        }
        if disable_fp16_epilogue:
            provider_options["SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE"] = "1"
        if extra_ep_options:
            provider_options.update(extra_ep_options)
        opts.add_provider_for_devices(devices[:1], provider_options)
    return opts


class WhisperSessions:
    def __init__(self, model_dir: Path, backend: str, threads: int, disable_fallback: bool = False,
                 profile_prefix: Optional[str] = None, dense_accuracy_level: int = 0,
                 disable_fp16_epilogue: bool = False,
                 extra_ep_options: Optional[Dict[str, str]] = None):
        self.model_dir = Path(model_dir)
        self.backend = backend
        self.threads = threads
        self.encoder = None
        self.decoder = None
        self.decoder_with_past = None
        providers = ["CPUExecutionProvider"] if backend == "cpu" else None
        for role, fname in (
            ("encoder", "encoder_model.onnx"),
            ("decoder", "decoder_model.onnx"),
            ("decoder_with_past", "decoder_with_past_model.onnx"),
        ):
            prefix = f"{profile_prefix}_{role}" if profile_prefix else None
            opts = make_session_options(backend, threads, disable_fallback, prefix,
                                        dense_accuracy_level=dense_accuracy_level,
                                        disable_fp16_epilogue=disable_fp16_epilogue,
                                        extra_ep_options=extra_ep_options)
            path = str(self.model_dir / "onnx" / fname)
            sess = ort.InferenceSession(path, sess_options=opts, providers=providers) if providers else ort.InferenceSession(path, sess_options=opts)
            setattr(self, role, sess)
        self.decoder_outputs = [o.name for o in self.decoder.get_outputs()]
        self.decoder_past_outputs = [o.name for o in self.decoder_with_past.get_outputs()]


def select_language(decoder: ort.InferenceSession, encoder_hidden_states: np.ndarray,
                    generation: dict, sot_token: int) -> int:
    """Whisper language detection: argmax over language tokens from SOT logits."""
    out = decoder.run(None, {
        "input_ids": np.array([[sot_token]], dtype=np.int64),
        "encoder_hidden_states": encoder_hidden_states,
    })
    logits = out[0][0, -1]
    lang_ids = list(generation["lang_to_id"].values())
    return int(lang_ids[int(np.argmax(logits[lang_ids]))])


def transcribe_chunk(
    waveform: np.ndarray,
    sessions: Optional[WhisperSessions],
    tokenizer: WhisperTokenizerLite,
    model_dir: Path,
    config: dict,
    generation: dict,
    lang: str = "en",
    max_new_tokens: int = 200,
    precomputed_mel: Optional[np.ndarray] = None,
    precomputed_encoder: Optional[np.ndarray] = None,
) -> Dict:
    """Run front-end → encoder → greedy decoder for one <=30 s chunk.

    If sessions is None, the front-end is still timed but model stages are skipped
    (used for preprocessing/front-end benchmarks).
    """
    t0 = time.perf_counter()
    filters = np.load(model_dir / "mel_filters_80.npy")
    if precomputed_mel is None:
        mel = log_mel_spectrogram(waveform, filters)
    else:
        mel = precomputed_mel
    t1 = time.perf_counter()

    result: Dict = {
        "frontend_ms": (t1 - t0) * 1000.0,
        "input_features_shape": list(mel.shape),
        "lang": lang,
        "tokens": [],
        "text": "",
        "encoder_ms": None,
        "decoder_first_ms": None,
        "decoder_steps_ms": [],
        "decoder_total_ms": None,
        "total_ms": None,
        "eos": False,
        "num_tokens": 0,
    }
    if sessions is None:
        return result

    if precomputed_encoder is None:
        t2 = time.perf_counter()
        enc_out = sessions.encoder.run(None, {"input_features": mel})[0]
        result["encoder_ms"] = (time.perf_counter() - t2) * 1000.0
    else:
        enc_out = precomputed_encoder
        result["encoder_ms"] = 0.0

    sot = int(generation["decoder_start_token_id"])
    eos = int(generation["eos_token_id"])
    transcribe_id = int(generation["task_to_id"]["transcribe"])
    notimestamps_id = int(generation.get("no_timestamps_token_id", 50363))
    suppress = set(int(x) for x in generation.get("suppress_tokens", []))
    begin_suppress = set(int(x) for x in generation.get("begin_suppress_tokens", []))

    if lang == "auto":
        lang_id = select_language(sessions.decoder, enc_out, generation, sot)
    else:
        key = f"<|{lang}|>"
        if key not in generation["lang_to_id"]:
            raise ValueError(f"unsupported language {lang!r}")
        lang_id = int(generation["lang_to_id"][key])

    prompt = [sot, lang_id, transcribe_id, notimestamps_id]

    t3 = time.perf_counter()
    outs = sessions.decoder.run(None, {
        "input_ids": np.array([prompt], dtype=np.int64),
        "encoder_hidden_states": enc_out,
    })
    result["decoder_first_ms"] = (time.perf_counter() - t3) * 1000.0
    logits = outs[0][0, -1].copy()
    for tok in suppress | begin_suppress:
        if 0 <= tok < logits.shape[0]:
            logits[tok] = -np.inf
    next_id = int(np.argmax(logits))

    past: Dict[str, np.ndarray] = {}
    for name, value in zip(sessions.decoder_outputs[1:], outs[1:]):
        past[name.replace("present.", "past_key_values.")] = value

    tokens: List[int] = []
    for _ in range(max_new_tokens):
        if next_id == eos:
            result["eos"] = True
            break
        tokens.append(next_id)
        t4 = time.perf_counter()
        outs = sessions.decoder_with_past.run(None, {"input_ids": np.array([[next_id]], dtype=np.int64), **past})
        result["decoder_steps_ms"].append((time.perf_counter() - t4) * 1000.0)
        logits = outs[0][0, -1].copy()
        for tok in suppress:
            if 0 <= tok < logits.shape[0]:
                logits[tok] = -np.inf
        next_id = int(np.argmax(logits))
        for name, value in zip(sessions.decoder_past_outputs[1:], outs[1:]):
            past[name.replace("present.", "past_key_values.")] = value

    result["tokens"] = tokens
    result["text"] = tokenizer.decode(tokens, skip_special_tokens=True)
    result["num_tokens"] = len(tokens)
    result["decoder_total_ms"] = result["decoder_first_ms"] + float(sum(result["decoder_steps_ms"]))
    result["total_ms"] = result["frontend_ms"] + result["encoder_ms"] + result["decoder_total_ms"]
    return result


def run_file(
    audio_path: str,
    lang: str,
    backend: str,
    threads: int,
    model_dir: Path = MODEL_DIR_DEFAULT,
    max_new_tokens: int = 200,
    disable_fallback: bool = False,
    profile_prefix: Optional[str] = None,
    chunk: bool = True,
    sessions: Optional[WhisperSessions] = None,
    dense_accuracy_level: int = 0,
    disable_fp16_epilogue: bool = False,
    extra_ep_options: Optional[Dict[str, str]] = None,
) -> Dict:
    config, generation = load_model_meta(model_dir)
    tokenizer = WhisperTokenizerLite(model_dir)
    waveform, sr = read_wav(audio_path)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{audio_path}: expected 16 kHz, got {sr}")

    own_sessions = sessions is None
    if own_sessions and backend and backend != "frontend":
        sessions = WhisperSessions(model_dir, backend, threads, disable_fallback, profile_prefix,
                                   dense_accuracy_level, disable_fp16_epilogue, extra_ep_options)

    ranges = find_chunk_ranges(waveform) if chunk else [(0, len(waveform))]
    chunks = []
    parts = []
    for start, end in ranges:
        seg = waveform[start:end]
        r = transcribe_chunk(seg, sessions, tokenizer, model_dir, config, generation, lang, max_new_tokens)
        r["start_sample"] = int(start)
        r["end_sample"] = int(end)
        r["start_s"] = start / SAMPLE_RATE
        r["end_s"] = end / SAMPLE_RATE
        chunks.append(r)
        if r["text"]:
            parts.append(r["text"].strip())
    text = " ".join(parts)
    total_ms = sum(c["total_ms"] or 0.0 for c in chunks)
    duration_s = len(waveform) / SAMPLE_RATE
    return {
        "audio": audio_path,
        "audio_duration_s": duration_s,
        "lang": lang,
        "backend": backend,
        "threads": threads,
        "dense_accuracy_level": dense_accuracy_level,
        "disable_fp16_epilogue": disable_fp16_epilogue,
        "extra_ep_options": extra_ep_options or {},
        "model_dir": str(model_dir),
        "text": text,
        "chunks": chunks,
        "total_ms": total_ms,
        "rtf": total_ms / 1000.0 / duration_s if duration_s else None,
        "eos": all(c["eos"] for c in chunks),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--lang", default="en", help="language code (en, zh, ...) or auto")
    ap.add_argument("--backend", choices=["ep", "cpu", "frontend"], default="ep")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model-dir", default=str(MODEL_DIR_DEFAULT))
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--disable-fallback", action="store_true")
    ap.add_argument("--profile-prefix", default=None)
    ap.add_argument("--dense-accuracy-level", type=int, choices=[0, 1], default=0)
    ap.add_argument("--disable-fp16-epilogue", action="store_true")
    ap.add_argument("--ep-option", action="append", default=[], metavar="KEY=VALUE",
                    help="extra SpacemiT EP provider option (repeatable)")
    ap.add_argument("--no-chunk", action="store_true", help="force a single <=30s window instead of chunking long audio")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    extra_ep_options = {}
    for item in args.ep_option:
        if "=" not in item:
            ap.error(f"--ep-option expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        extra_ep_options[k] = v
    sessions = None
    if args.backend != "frontend":
        sessions = WhisperSessions(Path(args.model_dir), args.backend, args.threads,
                                   args.disable_fallback, args.profile_prefix, args.dense_accuracy_level,
                                   args.disable_fp16_epilogue, extra_ep_options)
    out = run_file(args.audio, args.lang, args.backend, args.threads, Path(args.model_dir),
                   args.max_new_tokens, args.disable_fallback, args.profile_prefix, not args.no_chunk,
                   sessions, args.dense_accuracy_level, args.disable_fp16_epilogue, extra_ep_options)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "audio": out["audio"], "backend": out["backend"], "threads": out["threads"],
        "text": out["text"], "num_tokens": sum(c["num_tokens"] for c in out["chunks"]),
        "encoder_ms": [round(c["encoder_ms"], 2) if c["encoder_ms"] is not None else None for c in out["chunks"]],
        "decoder_total_ms": [round(c["decoder_total_ms"], 2) if c["decoder_total_ms"] is not None else None for c in out["chunks"]],
        "total_ms": round(out["total_ms"], 2), "rtf": round(out["rtf"], 3) if out["rtf"] else None,
        "num_chunks": len(out["chunks"]),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
