#!/usr/bin/env python3
"""Whisper tiny front-end for the K1/EP port.

Only depends on Python's standard library and NumPy, so the exact same code can
run on the RISC-V board without transformers/torch.

Components:
  * 16 kHz mono PCM16 WAV reader
  * Whisper log-mel front-end (80 bins, 30 s window), matching
    transformers.WhisperFeatureExtractor's NumPy path
  * long-audio chunking at low-energy points (<= 30 s per chunk)
  * dependency-free Whisper tokenizer decoder (GPT-2 byte-level BPE)
"""
from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

SAMPLE_RATE = 16000
N_SAMPLES = 30 * SAMPLE_RATE
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
MEL_FLOOR = 1e-10


def read_wav(path: str | Path) -> Tuple[np.ndarray, int]:
    """Read a mono PCM16/PCM32 WAV file as float32 in [-1, 1)."""
    with wave.open(str(path), "rb") as w:
        channels = w.getnchannels()
        width = w.getsampwidth()
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    if channels != 1:
        raise ValueError(f"{path}: expected mono, got {channels} channels")
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path}: unsupported sample width {width} bytes")
    return x, sr


def pad_or_truncate(x: np.ndarray, n_samples: int = N_SAMPLES) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.shape[0] >= n_samples:
        return x[:n_samples]
    return np.pad(x, (0, n_samples - x.shape[0]))


def log_mel_spectrogram(
    waveform: np.ndarray,
    mel_filters: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Return float32 input_features of shape (1, 80, 3000).

    Mirrors transformers.audio_utils.spectrogram + WhisperFeatureExtractor:
    reflect-pad by n_fft/2, periodic Hann window, power=2, log10, drop the
    last STFT frame, clamp at max-8, then (x + 4) / 4.
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {sample_rate}")
    x = pad_or_truncate(waveform, N_SAMPLES)
    x = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect").astype(np.float64)
    window = np.hanning(N_FFT + 1)[:-1].astype(np.float64)  # periodic Hann
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP_LENGTH]
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2  # (3001, 201)
    mel = np.maximum(MEL_FLOOR, power @ mel_filters.astype(np.float64))
    log_spec = np.log10(mel).T[:, :-1]  # (80, 3000)
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)[None, ...]


def find_chunk_ranges(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    max_seconds: float = 30.0,
    search_from_seconds: float = 20.0,
) -> List[Tuple[int, int]]:
    """Split long audio at low-energy points so every chunk is <= max_seconds."""
    max_len = int(max_seconds * sample_rate)
    n = waveform.shape[0]
    if n <= max_len:
        return [(0, n)]
    ranges: List[Tuple[int, int]] = []
    pos = 0
    win = int(0.02 * sample_rate)
    step = int(0.01 * sample_rate)
    while n - pos > max_len:
        lo = pos + int(search_from_seconds * sample_rate)
        hi = pos + max_len
        # Pick the center of the lowest-RMS 20 ms frame in [lo, hi).
        best_energy = math.inf
        best_center = (lo + hi) // 2
        for start in range(lo, max(lo + 1, hi - win + 1), step):
            seg = waveform[start : start + win].astype(np.float64)
            energy = float(np.mean(seg * seg))
            if energy < best_energy:
                best_energy = energy
                best_center = start + win // 2
        cut = min(max(best_center, lo), hi)
        ranges.append((pos, cut))
        pos = cut
    if pos < n:
        ranges.append((pos, n))
    return ranges


# ---------------------------------------------------------------------------
# Whisper tokenizer decoding (GPT-2 byte-level BPE), no external dependency.
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class WhisperTokenizerLite:
    def __init__(self, model_dir: str | Path) -> None:
        d = Path(model_dir)
        self._byte_decoder = {v: k for k, v in _bytes_to_unicode().items()}
        vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        self._id_to_token = {int(v): k for k, v in vocab.items()}
        self._special_ids = set()
        added = d / "added_tokens.json"
        if added.exists():
            extra = json.loads(added.read_text(encoding="utf-8"))
            items = extra.items() if isinstance(extra, dict) else [(x["content"], x["id"]) for x in extra]
            for token, idx in items:
                idx = int(idx)
                self._id_to_token[idx] = token
                if token.startswith("<|") and token.endswith("|>"):
                    self._special_ids.add(idx)

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        out: List[int] = []
        for idx in ids:
            idx = int(idx)
            tok = self._id_to_token.get(idx)
            if tok is None:
                continue
            if skip_special_tokens and (idx in self._special_ids or (tok.startswith("<|") and tok.endswith("|>"))):
                continue
            for ch in tok:
                b = self._byte_decoder.get(ch)
                if b is not None:
                    out.append(b)
        return bytes(out).decode("utf-8", errors="replace")
