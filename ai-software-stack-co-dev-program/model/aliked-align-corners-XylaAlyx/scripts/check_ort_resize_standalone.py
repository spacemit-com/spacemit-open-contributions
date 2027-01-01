#!/usr/bin/env python3
"""Standalone ORT Conv1x1 -> Resize(align_corners) admission & accuracy check.

Constructs the 5 positive + 3 negative ONNX test cases verifying:
- Negative cases (3D linear align_corners, 2D nearest align_corners, 2D linear non-integer 1.5x)
  are rejected when session.disable_cpu_ep_fallback=1.
- Positive cases (ALIKED u2/u32 FP16, 1x1->1x1 FP32, 1x1->5x7 FP16, odd 3x5->6x15 C=35 FP32)
  execute with 0 CPU fallback, match ORT CPU within tolerance, and preserve exact corner pixels.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


def _build_conv_resize_model(
    *,
    in_shape: list[int],
    scales: list[float],
    dtype_str: str,
    mode: str,
    coord_mode: str,
    nearest_mode: str = "floor",
    seed: int = 2026,
) -> tuple[onnx.ModelProto, np.ndarray]:
    rng = np.random.default_rng(seed)
    np_dtype = np.float16 if dtype_str == "float16" else np.float32
    onnx_dtype = TensorProto.FLOAT16 if dtype_str == "float16" else TensorProto.FLOAT

    rank = len(in_shape)
    c = in_shape[1]
    out_shape = [int(round(d * s)) for d, s in zip(in_shape, scales)]

    # Identity-like 1x1 Conv keeps the graph inside NHWC/NDHWC layout propagation
    # without altering channel values, matching real feature-pyramid subgraphs.
    kernel_spatial = [1] * (rank - 2)
    w_arr = np.zeros([c, c] + kernel_spatial, dtype=np_dtype)
    for idx in range(c):
        w_arr[(idx, idx) + tuple(0 for _ in kernel_spatial)] = np_dtype(1.0)
    scales_arr = np.array(scales, dtype=np.float32)

    x_vi = helper.make_tensor_value_info("x", onnx_dtype, in_shape)
    y_vi = helper.make_tensor_value_info("y", onnx_dtype, out_shape)
    w_init = numpy_helper.from_array(w_arr, name="conv_w")
    s_init = numpy_helper.from_array(scales_arr, name="scales")

    conv_node = helper.make_node(
        "Conv",
        inputs=["x", "conv_w"],
        outputs=["conv_out"],
        kernel_shape=kernel_spatial,
        strides=kernel_spatial,
    )
    resize_attrs: dict[str, Any] = {
        "mode": mode,
        "coordinate_transformation_mode": coord_mode,
    }
    if mode == "nearest":
        resize_attrs["nearest_mode"] = nearest_mode
    resize_node = helper.make_node(
        "Resize",
        inputs=["conv_out", "", "scales"],
        outputs=["y"],
        **resize_attrs,
    )

    graph = helper.make_graph(
        [conv_node, resize_node],
        "conv_resize_align_corners_check",
        [x_vi],
        [y_vi],
        initializer=[w_init, s_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    inp = rng.uniform(-2.0, 2.0, size=in_shape).astype(np_dtype)
    return model, inp


def _make_ep_session(model_path: Path, ep_lib: str, threads: int, backend: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    so.add_session_config_entry("session.qdqisint8allowed", "1")
    so.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")

    devices = [d for d in ort.get_ep_devices() if d.ep_name == "SpacemiTExecutionProvider"]
    if not devices:
        raise RuntimeError(f"SpacemiTExecutionProvider not found after registering {ep_lib}")
    so.add_provider_for_devices(
        devices[:1],
        {
            "SPACEMIT_EP_IMPL_BACKEND": backend,
            "SPACEMIT_EP_INTRA_THREAD_NUM": str(threads),
        },
    )
    return ort.InferenceSession(str(model_path), sess_options=so)


def _make_cpu_session(model_path: Path, threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


CASES: list[dict[str, Any]] = [
    {
        "case": "neg_3d_linear_align_f32",
        "expect_admit": False,
        "in_shape": [1, 4, 2, 3, 4],
        "scales": [1.0, 1.0, 2.0, 2.0, 2.0],
        "dtype": "float32",
        "mode": "linear",
        "coord_mode": "align_corners",
        "seed": 101,
    },
    {
        "case": "neg_nearest_align_f32",
        "expect_admit": False,
        "in_shape": [1, 4, 4, 4],
        "scales": [1.0, 1.0, 2.0, 2.0],
        "dtype": "float32",
        "mode": "nearest",
        "coord_mode": "align_corners",
        "nearest_mode": "floor",
        "seed": 102,
    },
    {
        "case": "neg_nonint_linear_align_f32",
        "expect_admit": False,
        "in_shape": [1, 4, 4, 4],
        "scales": [1.0, 1.0, 1.5, 1.5],
        "dtype": "float32",
        "mode": "linear",
        "coord_mode": "align_corners",
        "seed": 103,
    },
    {
        "case": "pos_aliked_u2_f16",
        "expect_admit": True,
        "in_shape": [1, 16, 256, 256],
        "scales": [1.0, 1.0, 2.0, 2.0],
        "dtype": "float16",
        "mode": "linear",
        "coord_mode": "align_corners",
        "max_tol": 4e-3,
        "seed": 201,
    },
    {
        "case": "pos_aliked_u32_f16",
        "expect_admit": True,
        "in_shape": [1, 16, 16, 16],
        "scales": [1.0, 1.0, 32.0, 32.0],
        "dtype": "float16",
        "mode": "linear",
        "coord_mode": "align_corners",
        "max_tol": 4e-3,
        "seed": 202,
    },
    {
        "case": "pos_i1_o1_c1_f32",
        "expect_admit": True,
        "in_shape": [1, 1, 1, 1],
        "scales": [1.0, 1.0, 1.0, 1.0],
        "dtype": "float32",
        "mode": "linear",
        "coord_mode": "align_corners",
        "max_tol": 1e-5,
        "seed": 203,
    },
    {
        "case": "pos_i1_o5x7_c1_f16",
        "expect_admit": True,
        "in_shape": [1, 1, 1, 1],
        "scales": [1.0, 1.0, 5.0, 7.0],
        "dtype": "float16",
        "mode": "linear",
        "coord_mode": "align_corners",
        "max_tol": 4e-3,
        "seed": 204,
    },
    {
        "case": "pos_odd_3x5_to_6x15_c35_f32",
        "expect_admit": True,
        "in_shape": [1, 35, 3, 5],
        "scales": [1.0, 1.0, 2.0, 3.0],
        "dtype": "float32",
        "mode": "linear",
        "coord_mode": "align_corners",
        "max_tol": 1e-5,
        "seed": 205,
    },
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone ORT Resize(align_corners) admission & accuracy check.")
    ap.add_argument("--ep-lib", default=None, help="Path to libonnxruntime_ep_spacemit.so (or set SPACEMIT_EP_LIB)")
    ap.add_argument("--ep-backend", default="default")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON report")
    ap.add_argument(
        "--cpu-smoke-only",
        action="store_true",
        help="Offline mode: validate ONNX graph construction & ORT CPU reference execution without SpacemiT EP",
    )
    args = ap.parse_args()

    ep_lib = args.ep_lib or os.environ.get("SPACEMIT_EP_LIB")
    if not args.cpu_smoke_only:
        if not ep_lib:
            raise RuntimeError("Missing --ep-lib / SPACEMIT_EP_LIB (or pass --cpu-smoke-only for offline check)")
        ort.register_execution_provider_library("spacemit_ep", ep_lib)

    results: list[dict[str, Any]] = []
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="ort_resize_align_check_") as tmpdir:
        tmp = Path(tmpdir)
        for spec in CASES:
            model, inp = _build_conv_resize_model(
                in_shape=spec["in_shape"],
                scales=spec["scales"],
                dtype_str=spec["dtype"],
                mode=spec["mode"],
                coord_mode=spec["coord_mode"],
                nearest_mode=spec.get("nearest_mode", "floor"),
                seed=spec["seed"],
            )
            mpath = tmp / f"{spec['case']}.onnx"
            onnx.save(model, str(mpath))

            cpu_sess = _make_cpu_session(mpath, args.threads)
            cpu_out = cpu_sess.run(["y"], {"x": inp})[0]

            if args.cpu_smoke_only:
                results.append(
                    {
                        "case": spec["case"],
                        "status": "CPU_SMOKE_OK",
                        "expect_admit": spec["expect_admit"],
                        "shape": list(cpu_out.shape),
                        "finite": bool(np.isfinite(cpu_out).all()),
                    }
                )
                continue

            if not spec["expect_admit"]:
                try:
                    _ = _make_ep_session(mpath, ep_lib, args.threads, args.ep_backend)
                    all_ok = False
                    results.append({"case": spec["case"], "status": "UNEXPECTED_ADMIT"})
                except Exception as exc:
                    results.append(
                        {
                            "case": spec["case"],
                            "status": "REJECTED_AS_EXPECTED",
                            "error": str(exc).splitlines()[0][:140],
                        }
                    )
            else:
                ep_sess = _make_ep_session(mpath, ep_lib, args.threads, args.ep_backend)
                ep_out = ep_sess.run(["y"], {"x": inp})[0]
                max_abs = float(np.max(np.abs(ep_out.astype(np.float64) - cpu_out.astype(np.float64))))
                top_left_exact = bool(np.array_equal(ep_out[:, :, 0, 0], cpu_out[:, :, 0, 0]))
                bottom_right_exact = bool(np.array_equal(ep_out[:, :, -1, -1], cpu_out[:, :, -1, -1]))
                passed = (
                    bool(np.isfinite(ep_out).all())
                    and max_abs <= spec["max_tol"]
                    and top_left_exact
                    and bottom_right_exact
                )
                if not passed:
                    all_ok = False
                results.append(
                    {
                        "case": spec["case"],
                        "status": "PASS_NO_FALLBACK" if passed else "FAIL_ACCURACY",
                        "shape": list(ep_out.shape),
                        "max_abs_vs_ort_cpu": max_abs,
                        "top_left_exact": top_left_exact,
                        "bottom_right_exact": bottom_right_exact,
                    }
                )

    text = json.dumps(results, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
