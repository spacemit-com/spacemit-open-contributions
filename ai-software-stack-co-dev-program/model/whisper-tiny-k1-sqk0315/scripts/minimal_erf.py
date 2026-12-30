#!/usr/bin/env python3
"""Run the minimal Erf/GELU ONNX models on CPU and EP, to show that the
standalone Erf kernel matches while the fused Whisper subgraph does not."""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
import onnxruntime_ep_spacemit as ep

ROOT = Path(__file__).resolve().parent.parent

def cpu_opts():
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
    o.add_session_config_entry("session.qdqisint8allowed", "1")
    o.add_session_config_entry("session.inter_op.allow_spinning", "0")
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    o.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
    return o

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "test" / "erf"))
    ap.add_argument("--out", default=str(ROOT / "results" / "minimal_erf.json"))
    args = ap.parse_args()
    ort.register_execution_provider_library("spacemit_ep", ep.get_library_path())
    devs = [d for d in ort.get_ep_devices() if d.ep_name == ep.get_ep_name()]
    x = np.load(Path(args.model_dir) / "input.npy")
    out = {"input": {"shape": list(x.shape), "min": float(x.min()), "max": float(x.max())}, "models": []}
    for name in ("erf", "gelu"):
        m = str(Path(args.model_dir) / f"{name}.onnx")
        y_cpu = ort.InferenceSession(m, sess_options=cpu_opts(), providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
        o = cpu_opts()
        o.add_provider_for_devices(devs[:1], {"SPACEMIT_EP_IMPL_BACKEND": "default",
                                              "SPACEMIT_EP_INTRA_THREAD_NUM": "1",
                                              "SPACEMIT_EP_INTER_THREAD_NUM": "1"})
        y_ep = ort.InferenceSession(m, sess_options=o).run(None, {"X": x})[0]
        d = np.abs(y_cpu - y_ep)
        rec = {"model": name, "max_abs": float(d.max()), "mean_abs": float(d.mean())}
        out["models"].append(rec)
        print(name, rec)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("wrote", args.out)

if __name__ == "__main__":
    main()
