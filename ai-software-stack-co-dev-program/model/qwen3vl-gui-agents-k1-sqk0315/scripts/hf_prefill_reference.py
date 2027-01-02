#!/usr/bin/env python3
"""Compare ONNX prefill hidden states/logits against the HF Qwen3-VL text model.

The script loads only the language model weights, tensor by tensor, and runs a
single prefill with an explicit all-ones attention mask.  The mask is important:
with no mask, HF's packed-sequence detection treats repeated mRoPE positions as
sequence breaks.  Deepstack inputs, positions and embeddings come from the same
.npz that was fed to the ONNX prefill.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel


def load_text_model(model_dir, threads=4):
    cfg = AutoConfig.from_pretrained(model_dir)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    torch.set_num_threads(threads)
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    hf = Qwen3VLTextModel(cfg.text_config)
    torch.set_default_dtype(old_dtype)
    loaded = []
    with safe_open(str(Path(model_dir) / "model.safetensors"), framework="pt") as f:
        all_keys = set(f.keys())
        for k in f.keys():
            if not k.startswith("model.language_model."):
                continue
            name = k[len("model.language_model."):]
            try:
                p = hf.get_parameter(name)
            except AttributeError:
                try:
                    p = dict(hf.named_buffers())[name]
                except KeyError as e:
                    raise RuntimeError(f"no parameter/buffer {name}") from e
            with torch.no_grad():
                p.copy_(f.get_tensor(k).to(p.dtype))
            loaded.append(name)
    expected = set(hf.state_dict().keys())
    missing = sorted(expected - set(loaded))
    unexpected = sorted(set(loaded) - expected)
    hf = hf.eval()
    return hf, missing, unexpected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    d = np.load(a.inputs)
    n = int(d["n"])
    ed = int(d["ed"])
    ids = d["ids"]
    pos = d["pos"][:, :n]
    x = torch.from_numpy(d["inputs"][0, :n]).to(torch.float16).unsqueeze(0)
    onnx_h = d["hidden"][0, :n].astype(np.float32)
    t0 = time.time()
    hf, missing, unexpected = load_text_model(a.model_dir, a.threads)
    load_s = time.time() - t0
    image_token_id = int(json.loads((Path(a.model_dir) / "config.json").read_text())["image_token_id"])
    pmask = torch.from_numpy(ids == image_token_id).unsqueeze(0)
    dss = [torch.from_numpy(d[f"deepstack{k}"]).to(torch.float16) for k in range(3)]
    am = torch.ones(1, n, dtype=torch.long)
    with torch.no_grad():
        t0 = time.time()
        out = hf(inputs_embeds=x, attention_mask=am,
                 position_ids=torch.from_numpy(pos).unsqueeze(1),
                 visual_pos_masks=pmask, deepstack_visual_embeds=dss,
                 use_cache=False)
        fwd_s = time.time() - t0
    h = out.last_hidden_state[0].float().numpy()
    diff = np.abs(h - onnx_h)
    # Use the checkpoint's tied embedding matrix to compare next-token logits.
    emb = hf.embed_tokens.weight.detach().float().numpy()
    l_hf = emb @ h[-1]
    l_on = emb @ onnx_h[-1]
    top_hf = np.argsort(l_hf)[::-1][:5]
    top_on = np.argsort(l_on)[::-1][:5]
    res = {
        "model_dir": a.model_dir, "inputs": a.inputs, "n": n,
        "hf_load_seconds": round(load_s, 2), "hf_forward_seconds": round(fwd_s, 2),
        "missing_keys": missing, "unexpected_keys": unexpected,
        "hidden_max_abs_diff": float(diff.max()),
        "hidden_mean_abs_diff": float(diff.mean()),
        "last_token_hidden_max_abs_diff": float(diff[-1].max()),
        "logit_max_abs_diff": float(np.abs(l_hf - l_on).max()),
        "onnx_top1": int(top_on[0]), "hf_top1": int(top_hf[0]),
        "top1_match": bool(top_on[0] == top_hf[0]),
        "onnx_top5": [[int(i), float(l_on[i])] for i in top_on],
        "hf_top5": [[int(i), float(l_hf[i])] for i in top_hf],
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
