#!/usr/bin/env python3
"""Compare the exported vision_encoder.onnx against the HF Qwen3VLVisionModel.

Only the vision tower is loaded, so this runs in a few GB of host RAM.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_runtime import patchify_image, make_session


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--onnx-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--grid", default="1,28,44")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    grid = tuple(int(x) for x in a.grid.split(","))
    cfg = AutoConfig.from_pretrained(a.model_dir)
    vcfg = cfg.vision_config
    torch.set_num_threads(a.threads)
    t = time.time()
    vis = Qwen3VLVisionModel(vcfg).to(torch.float16).eval()
    sd = {}
    with safe_open(str(Path(a.model_dir) / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            if k.startswith("model.visual."):
                sd[k[len("model.visual."):]] = f.get_tensor(k).to(torch.float16)
    missing, unexpected = vis.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"state_dict mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")
    img = Image.open(a.image).convert("RGB")
    merge = int(vcfg.spatial_merge_size)
    px = patchify_image(img, grid, vcfg.patch_size, vcfg.temporal_patch_size,
                        merge=merge)
    pxt = torch.from_numpy(px).to(torch.float16)
    grid_t = torch.tensor([list(grid)], dtype=torch.long)
    with torch.no_grad():
        out = vis(hidden_states=pxt, grid_thw=grid_t)
    hf_feats = [out[0]] + list(out[1])

    sess = make_session(str(Path(a.onnx_dir) / "vision_encoder.onnx"), "cpu", a.threads,
                        graph_opt="all")
    out_names = [o.name for o in sess.get_outputs()]
    onnx_outs = sess.run(None, {"pixel_values": px})

    res = {"model_dir": a.model_dir, "onnx_dir": a.onnx_dir, "image": a.image,
           "grid": list(grid), "hf_threads": a.threads, "outputs": {}}
    for name, hf, o in zip(out_names, hf_feats, onnx_outs):
        hf_a = hf.float().numpy().reshape(-1, hf.shape[-1])
        on_a = o.astype(np.float32).reshape(-1, o.shape[-1])
        res["outputs"][name] = {
            "shape": list(o.shape),
            "max_abs_diff": float(np.abs(hf_a - on_a).max()),
            "mean_abs_diff": float(np.abs(hf_a - on_a).mean()),
            "hf_abs_max": float(np.abs(hf_a).max()),
        }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
