#!/usr/bin/env python3
"""Create a small board-side model directory: tokenizer/config files + embed_tokens.npy."""
import json, os, shutil, sys
from pathlib import Path
import numpy as np

def st_header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n)), 8 + n

def extract_embed(src_model: str, out_npy: str):
    src = Path(src_model) / "model.safetensors"
    hdr, base = st_header(src)
    cand = sorted(k for k in hdr if k.endswith("embed_tokens.weight"))
    if not cand:
        raise SystemExit("no embed_tokens.weight")
    e = hdr[cand[0]]
    shape = tuple(e["shape"]); dt = e["dtype"]
    start, end = e["data_offsets"]
    np_dt = {"F16": np.float16, "BF16": np.uint16, "F32": np.float32}[dt]
    mm = np.memmap(src, dtype=np_dt, mode="r", offset=base + start, shape=shape)
    tmp_npy = out_npy + ".tmp"
    out = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.float16, shape=shape)
    step = 4096
    for i in range(0, shape[0], step):
        blk = np.array(mm[i:i + step])
        if dt == "BF16":
            blk = (blk.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
        elif dt == "F32":
            blk = blk.astype(np.float16)
        out[i:i + step] = blk
    out.flush(); del out
    os.replace(tmp_npy, out_npy)
    print("embed", cand[0], shape, dt, "->", out_npy, os.path.getsize(out_npy) / 1e6, "MB")

def main():
    model_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for f in ["config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
              "tokenizer_config.json", "chat_template.json", "merges.txt", "vocab.json"]:
        p = Path(model_dir) / f
        if p.exists():
            shutil.copy2(p, Path(out_dir) / f)
    extract_embed(model_dir, os.path.join(out_dir, "embed_tokens.npy"))

if __name__ == "__main__":
    main()
