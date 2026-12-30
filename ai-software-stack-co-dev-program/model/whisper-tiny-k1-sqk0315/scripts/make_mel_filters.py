#!/usr/bin/env python3
"""Regenerate mel_filters_80.npy from Transformers (host-only step).

The generated array is committed with the model assets; the board runtime only
loads the .npy file and needs no transformers dependency.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from transformers import WhisperFeatureExtractor

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-tiny")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "models" / "whisper-tiny" / "mel_filters_80.npy"))
    args = ap.parse_args()
    fe = WhisperFeatureExtractor.from_pretrained(args.model)
    np.save(args.out, fe.mel_filters)
    print("saved", args.out, fe.mel_filters.shape, fe.mel_filters.dtype)

if __name__ == "__main__":
    main()
