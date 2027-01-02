#!/usr/bin/env python3
"""Build the exact LLM inputs used by vlm_runtime.py and save them as .npz.

The script runs the ONNX vision encoder and the ONNX prefill graph on the host,
so the same tensors can then be fed to the Hugging Face text model for a
numeric reference comparison.  It does not run the decode graph.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_runtime import VlmRuntime, build_messages, patchify_image, prompt_positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--onnx-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--instruction", default="Click on Bluetooth.")
    ap.add_argument("--agent", default="ui_venus_web",
                    choices=["ui_venus_web", "ui_venus_mobile", "gui_owl"])
    ap.add_argument("--grid", default="1,28,44")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    grid = tuple(int(x) for x in a.grid.split(","))
    rt = VlmRuntime(a.model_dir, a.onnx_dir, "cpu", a.threads, grid, a.seq, a.seq,
                    low_memory=True, graph_opt="disable", mem_arena=False)
    img = Image.open(a.image).convert("RGB")
    ids, ed, n, cos, sin, delta = rt.build_inputs(
        img, build_messages(a.agent, a.instruction, ""))
    pos, delta2 = prompt_positions(ids, rt.image_token_id, grid, rt.merge)
    assert delta == delta2
    N = rt._image_token_count
    E = rt.hidden
    S = a.seq
    t0 = time.time()
    px = patchify_image(img, grid, rt.patch, rt.temporal, merge=rt.merge)
    vis = rt._session("vision")
    vout = vis.run(None, {"pixel_values": px})
    vmap = dict(zip([o.name for o in vis.get_outputs()], vout))
    image_embeds = vmap["image_embeds"].reshape(N, E).astype(np.float16)
    deepstacks = [vmap[k].reshape(N, E).astype(np.float16)
                  for k in sorted(vmap) if k.startswith("deepstack_")]
    if len(deepstacks) != 3:
        raise RuntimeError(f"expected 3 deepstack outputs, got {len(deepstacks)}")
    del vis, vout, vmap
    gc.collect()
    emb = rt.embedder.rows(ids)
    emb[ed:ed + N] = image_embeds
    inputs = np.zeros((1, S, E), dtype=np.float16)
    inputs[0, :n] = emb
    cosp = np.zeros((1, S, rt.head_dim), dtype=np.float16)
    sinp = np.zeros_like(cosp)
    cosp[0, :n] = cos.astype(np.float16)
    sinp[0, :n] = sin.astype(np.float16)
    ds_inputs = []
    for k in range(3):
        d = np.zeros((1, S, E), dtype=np.float16)
        d[0, ed:ed + N] = deepstacks[k]
        ds_inputs.append(d)
    mask = rt.causal_mask(S)
    pre = rt._session("llm_prefill")
    names = {i.name for i in pre.get_inputs()}
    feeds = {"inputs_embeds": inputs, "cos": cosp, "sin": sinp, "attn_mask": mask}
    for k in range(3):
        feeds[f"deepstack_{k}"] = ds_inputs[k]
    feeds = {k: v for k, v in feeds.items() if k in names}
    t = time.time()
    pout = pre.run(None, feeds)
    pmap = dict(zip([o.name for o in pre.get_outputs()], pout))
    hidden = pmap["hidden"]
    dt = time.time() - t
    np.savez_compressed(
        a.out, inputs=inputs, cosp=cosp, sinp=sinp,
        ds0=ds_inputs[0], ds1=ds_inputs[1], ds2=ds_inputs[2],
        hidden=hidden, ids=ids, pos=pos, ed=np.array(ed), n=np.array(n),
        delta=np.array(delta), image_embeds=image_embeds,
        deepstack0=deepstacks[0], deepstack1=deepstacks[1], deepstack2=deepstacks[2],
    )
    print(json.dumps({
        "model_dir": a.model_dir, "onnx_dir": a.onnx_dir, "image": a.image,
        "agent": a.agent, "instruction": a.instruction, "prompt_tokens": n,
        "image_tokens": N, "seq": S, "image_token_start": ed, "rope_delta": int(delta),
        "total_wall_seconds": round(time.time() - t0, 2),
        "prefill_seconds": round(dt, 2), "out": a.out,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
