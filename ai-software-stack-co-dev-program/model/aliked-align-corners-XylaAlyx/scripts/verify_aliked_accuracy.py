#!/usr/bin/env python3
"""Self-contained ALIKED-T16 accuracy runner & analyzer.

Two modes:
1. --mode run (pure numpy + onnxruntime; no OpenCV needed on target board):
   Runs a single execution arm in an isolated process (profiling OFF), dumps raw
   output .npy tensors for the 4 diagnostic cases and 10 synthetic scene pairs,
   and records /proc/self/maps loaded .so SHA-256 checksums into arm_meta.json.
2. --mode analyze (numpy + opencv-python):
   Reproduces exact elementwise cosine/max-abs metrics, strict unambiguous 1-to-1
   spatial alignment with ambiguity gating, direct truth_H (H13 / H_syn)
   reprojection errors, conservative full-union lower-bound IoU, and
   supplementary fixed-seed RANSAC checks.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from typing import Any

import numpy as np

SIZE = 512
EXPECTED_MODEL_SHA = "4f9a9508e61f43eec4ccdf33be9624c93284f48127b86b0b9de349f24804e939"
BJT = timezone(timedelta(hours=8))

DEFAULT_ARMS = [
    "cpu_t8",
    "baseline_ep_t8",
    "patched_ep_t8",
    "cpu_t4",
    "baseline_ep_t4",
    "patched_ep_t4",
]
CASE_NAMES = [
    ("test_case_0", "noise"),
    ("test_case_1", "checkerboard_32"),
    ("test_case_2", "graf1"),
    ("test_case_3", "graf3"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _read_first_line(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[0]
    except Exception:
        return None


def _loaded_runtime_libs() -> dict[str, dict[str, str]]:
    maps_path = Path("/proc/self/maps")
    if not maps_path.exists():
        return {}
    keywords = ("libonnxruntime", "libspacemit", "libspert", "libspine")
    found: dict[str, dict[str, str]] = {}
    for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        path = parts[-1]
        if not path.startswith("/"):
            continue
        base = os.path.basename(path)
        if any(k in base for k in keywords) and path not in found:
            p = Path(path)
            found[path] = {
                "basename": base,
                "realpath": str(p.resolve()),
                "sha256": sha256_file(p) if p.exists() else "missing",
            }
    return found


def _collect_env_info(ort: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "timestamp_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "onnxruntime": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "numpy": np.__version__,
    }
    cpu_freqs = {}
    cpufreq_root = Path("/sys/devices/system/cpu")
    if cpufreq_root.exists():
        for p in sorted(cpufreq_root.glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
            val = _read_first_line(p)
            if val is not None:
                cpu_freqs[p.parent.parent.name] = val
    if cpu_freqs:
        info["cpu_freq_khz"] = cpu_freqs
    model_dt = _read_first_line(Path("/proc/device-tree/model"))
    if model_dt:
        info["device_tree_model"] = model_dt.rstrip("\x00")
    try:
        info["uname"] = subprocess.check_output(["uname", "-a"], text=True, timeout=3).strip()
    except Exception:
        pass
    return info


def _pred_hashes(pred: tuple[np.ndarray, np.ndarray, np.ndarray]) -> dict[str, Any]:
    kpt, desc, score = pred
    return {
        "shapes": [list(kpt.shape), list(desc.shape), list(score.shape)],
        "finite": bool(np.isfinite(kpt).all() and np.isfinite(desc).all() and np.isfinite(score).all()),
        "sha256": {
            "keypoints": sha256_array(kpt.astype(np.float32)),
            "descriptors": sha256_array(desc.astype(np.float32)),
            "kpt_scores": sha256_array(score.astype(np.float32)),
        },
    }


def run_arm(args: argparse.Namespace) -> None:
    import onnxruntime as ort

    if not args.model or not args.cases_dir or not args.out_dir or not args.arm or not args.provider:
        raise RuntimeError("--mode run requires --arm, --provider, --threads, --model, --cases-dir, --out-dir")

    model_sha = sha256_file(args.model)
    if not args.skip_model_sha_check and model_sha != EXPECTED_MODEL_SHA:
        raise RuntimeError(f"Model SHA mismatch: {model_sha} != {EXPECTED_MODEL_SHA}")

    cpu_threads = args.cpu_threads if args.cpu_threads is not None else args.threads
    so = ort.SessionOptions()
    so.intra_op_num_threads = cpu_threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    so.enable_profiling = False

    ep_opts: dict[str, str] = {}
    if args.provider == "cpu":
        sess = ort.InferenceSession(str(args.model), sess_options=so, providers=["CPUExecutionProvider"])
    else:
        lib_path = args.ep_lib or os.environ.get("SPACEMIT_EP_LIB")
        if not lib_path:
            raise RuntimeError("Missing --ep-lib / SPACEMIT_EP_LIB for spacemit provider")
        ort.register_execution_provider_library("spacemit_ep", lib_path)
        devices = [d for d in ort.get_ep_devices() if d.ep_name == "SpacemiTExecutionProvider"]
        if not devices:
            raise RuntimeError(f"No SpacemiTExecutionProvider device registered from {lib_path}")
        so.add_session_config_entry("session.qdqisint8allowed", "1")
        so.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        ep_opts = {
            "SPACEMIT_EP_IMPL_BACKEND": args.ep_backend,
            "SPACEMIT_EP_INTRA_THREAD_NUM": str(args.threads),
        }
        if args.disable_op_filter:
            ep_opts["SPACEMIT_EP_DISABLE_OP_TYPE_FILTER"] = args.disable_op_filter
        so.add_provider_for_devices(devices[:1], ep_opts)
        sess = ort.InferenceSession(str(args.model), sess_options=so)

    def _extract(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out = sess.run(["keypoints", "descriptors", "kpt_scores"], {"image": tensor})
        return out[0], out[1], out[2]

    arm_dir = args.out_dir / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    loaded_libs = _loaded_runtime_libs()

    case_dirs = sorted(p for p in args.cases_dir.glob("test_case_*") if p.is_dir())
    cases_meta: dict[str, Any] = {}
    for cdir in case_dirs:
        in_path = cdir / "input_0.npy"
        pred = _extract(np.load(in_path))
        dump_dir = arm_dir / "cases" / cdir.name
        dump_dir.mkdir(parents=True, exist_ok=True)
        for idx, arr in enumerate(pred):
            np.save(dump_dir / f"output_{idx}.npy", arr, allow_pickle=False)
        cases_meta[cdir.name] = {
            "input_sha256": sha256_file(in_path),
            "outputs": _pred_hashes(pred),
        }

    scenes_meta: dict[str, Any] = {}
    if args.scene_inputs_dir is not None:
        manifest = json.loads((args.scene_inputs_dir / "manifest.json").read_text(encoding="utf-8"))
        for item in manifest["scenes"]:
            stem = item["stem"]
            s_in_dir = args.scene_inputs_dir / stem
            src_p = s_in_dir / "src_input.npy"
            dst_p = s_in_dir / "dst_input.npy"
            src_sha = sha256_file(src_p)
            dst_sha = sha256_file(dst_p)
            if src_sha != item["src_input_sha256"] or dst_sha != item["dst_input_sha256"]:
                raise RuntimeError(f"Scene input SHA mismatch for {stem}")
            src_pred = _extract(np.load(src_p))
            dst_pred = _extract(np.load(dst_p))
            s_out_dir = arm_dir / "scenes" / stem
            s_out_dir.mkdir(parents=True, exist_ok=True)
            for idx, arr in enumerate(src_pred):
                np.save(s_out_dir / f"src_output_{idx}.npy", arr, allow_pickle=False)
            for idx, arr in enumerate(dst_pred):
                np.save(s_out_dir / f"dst_output_{idx}.npy", arr, allow_pickle=False)
            scenes_meta[stem] = {
                "name": item["name"],
                "src_input_sha256": src_sha,
                "dst_input_sha256": dst_sha,
                "src_outputs": _pred_hashes(src_pred),
                "dst_outputs": _pred_hashes(dst_pred),
            }

    meta = {
        "arm": args.arm,
        "provider": args.provider,
        "threads": args.threads,
        "cpu_threads": cpu_threads,
        "ep_backend": args.ep_backend,
        "ep_lib_arg": args.ep_lib,
        "ep_options": ep_opts,
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
        "model_path": str(args.model),
        "model_sha256": model_sha,
        "loaded_runtime_libs": loaded_libs,
        "env": _collect_env_info(ort),
        "cases": cases_meta,
        "scenes": scenes_meta,
    }
    (arm_dir / "arm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    ep_shas = [v["sha256"][:8] for k, v in loaded_libs.items() if "ep_spacemit" in k]
    core_shas = [v["sha256"][:8] for k, v in loaded_libs.items() if "spacemit_core" in k]
    print(f"[DONE] {args.arm}: cases={len(cases_meta)}, scenes={len(scenes_meta)}, ep={ep_shas}, core={core_shas}")


# ---------------------------------------------------------------------------
# Offline analysis functions (exact match to board_kit/analyze_outputs.py)
# ---------------------------------------------------------------------------


def _flatten_cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return float("nan")
    fa = a.astype(np.float64).ravel()
    fb = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(fa))
    nb = float(np.linalg.norm(fb))
    if na == 0.0 or nb == 0.0 or not (np.isfinite(na) and np.isfinite(nb)):
        return float("nan")
    return float(np.dot(fa, fb) / (na * nb))


def _squeeze_pred(pred: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kpt, desc, score = pred
    if kpt.ndim == 3:
        kpt = kpt[0]
    if desc.ndim == 3:
        desc = desc[0]
    if score.ndim == 2:
        score = score[0]
    return kpt.astype(np.float32), desc.astype(np.float32), score.astype(np.float32)


def ordering(points: np.ndarray, scores: np.ndarray | None = None) -> np.ndarray:
    if len(points) == 0:
        return np.array([], dtype=np.int64)
    if scores is not None:
        return np.lexsort((scores, points[:, 1], points[:, 0]))
    return np.lexsort((points[:, 1], points[:, 0]))


def ordered_rows(pred: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kpt, desc, score = _squeeze_pred(pred)
    order = ordering(kpt, score)
    return kpt[order], desc[order], score[order]


def inspect_single_prediction(pred: tuple[np.ndarray, np.ndarray, np.ndarray]) -> dict[str, Any]:
    kpt, desc, score = _squeeze_pred(pred)
    finite = bool(np.isfinite(kpt).all() and np.isfinite(desc).all() and np.isfinite(score).all())
    if len(kpt) > 0:
        _, exact_counts = np.unique(kpt, axis=0, return_counts=True)
        _, pix_counts = np.unique(np.rint(kpt).astype(np.int32), axis=0, return_counts=True)
        s_sorted = np.sort(score)[::-1]
        uniq_scores, s_counts = np.unique(score, return_counts=True)
        min_score = float(s_sorted[-1])
        max_score = float(s_sorted[0])
        near_min_ties = int(np.sum(np.abs(score - min_score) <= 1e-4))
        exact_min_ties = int(np.sum(score == min_score))
        desc_norms = np.linalg.norm(desc.astype(np.float64), axis=1)
        scores_monotone_desc = bool(np.all(score[:-1] >= score[1:])) if len(score) > 1 else True
    else:
        exact_counts = np.array([], dtype=np.int64)
        pix_counts = np.array([], dtype=np.int64)
        uniq_scores = np.array([], dtype=np.float32)
        s_counts = np.array([], dtype=np.int64)
        min_score = max_score = float("nan")
        near_min_ties = exact_min_ties = 0
        desc_norms = np.array([], dtype=np.float64)
        scores_monotone_desc = True

    return {
        "count": int(len(kpt)),
        "finite": finite,
        "sha256": {
            "keypoints": sha256_array(kpt),
            "descriptors": sha256_array(desc),
            "kpt_scores": sha256_array(score),
        },
        "exact_duplicate_kpts": int(np.sum(exact_counts > 1)) if len(exact_counts) else 0,
        "pixel_duplicate_kpts": int(np.sum(pix_counts > 1)) if len(pix_counts) else 0,
        "desc_norm_min": float(desc_norms.min()) if len(desc_norms) else float("nan"),
        "desc_norm_max": float(desc_norms.max()) if len(desc_norms) else float("nan"),
        "output_kpt_scores_distribution": {
            "note": "Resampled at subpixel keypoints via /dkd/GridSample; NOT the internal /dkd/TopK sort input.",
            "scores_monotone_desc": scores_monotone_desc,
            "unique_scores": int(len(uniq_scores)),
            "score_tie_groups": int(np.sum(s_counts > 1)) if len(s_counts) else 0,
            "max_score_tie_multiplicity": int(s_counts.max()) if len(s_counts) else 0,
            "score_min": min_score,
            "score_max": max_score,
            "exact_ties_at_min_output_score": exact_min_ties,
            "near_1e4_ties_at_min_output_score": near_min_ties,
        },
        "topk_input_boundary_status": "unobserved_requires_internal_topk_input_tensor",
    }


def align_predictions_1to1(
    ref: tuple[np.ndarray, np.ndarray, np.ndarray],
    cand: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rk, _, _ = _squeeze_pred(ref)
    ck, _, _ = _squeeze_pred(cand)
    if len(rk) == 0 or len(ck) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    dmat = np.linalg.norm(rk[:, None, :] - ck[None, :, :], axis=-1)
    fwd = dmat.argmin(axis=1)
    bwd = dmat.argmin(axis=0)
    mnn_ref_idx = np.where(bwd[fwd] == np.arange(len(rk)))[0]
    mnn_cand_idx = fwd[mnn_ref_idx]
    mnn_dists = dmat[mnn_ref_idx, mnn_cand_idx]
    return mnn_ref_idx, mnn_cand_idx, mnn_dists


def align_predictions_strict(
    ref: tuple[np.ndarray, np.ndarray, np.ndarray],
    cand: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    align_thresh_px: float = 1.0,
    ambiguity_margin_px: float = 0.5,
) -> dict[str, Any]:
    rk, _, _ = _squeeze_pred(ref)
    ck, _, _ = _squeeze_pred(cand)
    n_ref, n_cand = len(rk), len(ck)
    if n_ref == 0 or n_cand == 0:
        return {
            "ref_count": n_ref,
            "cand_count": n_cand,
            "align_thresh_px": align_thresh_px,
            "ambiguity_margin_px": ambiguity_margin_px,
            "reliable_aligned_count": 0,
            "raw_mnn_within_thresh_count": 0,
            "ambiguous_mnn_rejected_count": 0,
            "ambiguous_ref_points_count": 0,
            "ambiguous_cand_points_count": 0,
            "unaligned_ref_count": n_ref,
            "unaligned_cand_count": n_cand,
            "coverage_ref": 0.0,
            "coverage_cand": 0.0,
            "complete_reliable_bijection": False,
            "max_reliable_align_px": None,
            "reliable_ref_idx": np.array([], dtype=np.int64),
            "reliable_cand_idx": np.array([], dtype=np.int64),
            "reliable_dists": np.array([], dtype=np.float64),
        }

    dmat = np.linalg.norm(rk[:, None, :] - ck[None, :, :], axis=-1)
    fwd = dmat.argmin(axis=1)
    bwd = dmat.argmin(axis=0)
    d1_fwd = dmat[np.arange(n_ref), fwd]
    d1_bwd = dmat[bwd, np.arange(n_cand)]

    if n_cand >= 2:
        d2_fwd = np.partition(dmat, 1, axis=1)[:, 1]
    else:
        d2_fwd = np.full(n_ref, np.inf, dtype=np.float64)

    if n_ref >= 2:
        d2_bwd = np.partition(dmat, 1, axis=0)[1, :]
    else:
        d2_bwd = np.full(n_cand, np.inf, dtype=np.float64)

    amb_ref = (d2_fwd <= align_thresh_px) | (
        (d2_fwd <= 2.0 * align_thresh_px) & ((d2_fwd - d1_fwd) <= ambiguity_margin_px)
    )
    amb_cand = (d2_bwd <= align_thresh_px) | (
        (d2_bwd <= 2.0 * align_thresh_px) & ((d2_bwd - d1_bwd) <= ambiguity_margin_px)
    )

    mnn_mask = bwd[fwd] == np.arange(n_ref)
    within_mask = mnn_mask & (d1_fwd <= align_thresh_px)
    reliable_mask = within_mask & (~amb_ref) & (~amb_cand[fwd])

    rel_ref = np.where(reliable_mask)[0]
    rel_cand = fwd[rel_ref]
    rel_dists = d1_fwd[rel_ref]

    raw_within = int(np.sum(within_mask))
    rel_count = int(len(rel_ref))
    amb_rejected = raw_within - rel_count
    amb_ref_cnt = int(np.sum(amb_ref))
    amb_cand_cnt = int(np.sum(amb_cand))
    complete_bijection = bool(
        n_ref == n_cand and rel_count == n_ref and amb_ref_cnt == 0 and amb_cand_cnt == 0
    )
    return {
        "ref_count": n_ref,
        "cand_count": n_cand,
        "align_thresh_px": align_thresh_px,
        "ambiguity_margin_px": ambiguity_margin_px,
        "reliable_aligned_count": rel_count,
        "raw_mnn_within_thresh_count": raw_within,
        "ambiguous_mnn_rejected_count": amb_rejected,
        "ambiguous_ref_points_count": amb_ref_cnt,
        "ambiguous_cand_points_count": amb_cand_cnt,
        "unaligned_ref_count": n_ref - rel_count,
        "unaligned_cand_count": n_cand - rel_count,
        "coverage_ref": float(rel_count / n_ref),
        "coverage_cand": float(rel_count / n_cand),
        "complete_reliable_bijection": complete_bijection,
        "max_reliable_align_px": float(rel_dists.max()) if rel_count else None,
        "reliable_ref_idx": rel_ref,
        "reliable_cand_idx": rel_cand,
        "reliable_dists": rel_dists,
    }


def _serialize_align_summary(a: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in a.items() if not isinstance(v, np.ndarray)}


def compare_predictions(
    ref: tuple[np.ndarray, np.ndarray, np.ndarray],
    cand: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, Any]:
    rk, rd, rs = _squeeze_pred(ref)
    ck, cd, cs = _squeeze_pred(cand)
    names = ("keypoints", "descriptors", "kpt_scores")
    elem: dict[str, Any] = {}
    for name, a, b in zip(names, (rk, rd, rs), (ck, cd, cs)):
        same_shape = list(a.shape) == list(b.shape)
        if same_shape and a.size > 0:
            diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
            elem[name] = {
                "shape_match": True,
                "ref_shape": list(a.shape),
                "cand_shape": list(b.shape),
                "exact_equal": bool(np.array_equal(a, b)),
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "allclose_1e3": bool(np.allclose(a, b, rtol=1e-3, atol=1e-3)),
                "allclose_1e4": bool(np.allclose(a, b, rtol=1e-4, atol=1e-4)),
                "cosine": _flatten_cosine(a, b),
            }
        else:
            elem[name] = {
                "shape_match": same_shape,
                "ref_shape": list(a.shape),
                "cand_shape": list(b.shape),
                "exact_equal": bool(same_shape and a.size == 0),
                "max_abs_diff": None,
                "mean_abs_diff": None,
                "allclose_1e3": False,
                "allclose_1e4": False,
                "cosine": float("nan"),
            }

    same_count = len(rk) == len(ck)
    srk, srd, srs = ordered_rows(ref)
    sck, scd, scs = ordered_rows(cand)
    sorted_exact = bool(
        same_count and np.array_equal(srk, sck) and np.array_equal(srd, scd) and np.array_equal(srs, scs)
    )
    sorted_allclose_1e3 = bool(
        same_count
        and len(rk) > 0
        and np.allclose(srk, sck, rtol=1e-3, atol=1e-3)
        and np.allclose(srd, scd, rtol=1e-3, atol=1e-3)
        and np.allclose(srs, scs, rtol=1e-3, atol=1e-3)
    )

    mnn_ref_idx, mnn_cand_idx, mnn_dists = align_predictions_1to1(ref, cand)
    strict_1px = align_predictions_strict(ref, cand, align_thresh_px=1.0, ambiguity_margin_px=0.5)

    def _subset_stats(thresh_px: float) -> dict[str, Any]:
        if len(mnn_dists) == 0:
            return {"count": 0}
        mask = mnn_dists <= thresh_px
        ri = mnn_ref_idx[mask]
        ci = mnn_cand_idx[mask]
        if len(ri) == 0:
            return {"count": 0}
        r_d = rd[ri].astype(np.float64)
        c_d = cd[ci].astype(np.float64)
        r_n = np.maximum(np.linalg.norm(r_d, axis=1), 1e-12)
        c_n = np.maximum(np.linalg.norm(c_d, axis=1), 1e-12)
        cos = np.sum(r_d * c_d, axis=1) / (r_n * c_n)
        desc_l2 = np.linalg.norm(r_d - c_d, axis=1)
        desc_max = np.max(np.abs(r_d - c_d), axis=1)
        score_diff = np.abs(rs[ri].astype(np.float64) - cs[ci].astype(np.float64))
        same_slot = int(np.sum(ri == ci))
        return {
            "count": int(len(ri)),
            "same_row_index_count": same_slot,
            "permuted_row_count": int(len(ri) - same_slot),
            "coord_l2_median_px": float(np.median(mnn_dists[mask])),
            "coord_l2_max_px": float(np.max(mnn_dists[mask])),
            "nonzero_coord_rows": int(np.sum(mnn_dists[mask] > 0)),
            "desc_cos_min": float(np.min(cos)),
            "desc_cos_median": float(np.median(cos)),
            "desc_l2_median": float(np.median(desc_l2)),
            "desc_l2_max": float(np.max(desc_l2)),
            "desc_abs_max": float(np.max(desc_max)),
            "nonzero_desc_rows": int(np.sum(desc_max > 0)),
            "score_abs_max": float(np.max(score_diff)),
            "nonzero_score_rows": int(np.sum(score_diff > 0)),
        }

    n_ref, n_cand = len(rk), len(ck)
    n_max = max(n_ref, n_cand, 1)
    rel_ri = strict_1px["reliable_ref_idx"]
    rel_ci = strict_1px["reliable_cand_idx"]
    rel_dists = strict_1px["reliable_dists"]
    full_bijection = bool(strict_1px["complete_reliable_bijection"])
    order_changed = bool(full_bijection and not np.array_equal(rel_ri, rel_ci))
    aligned_exact = bool(
        full_bijection
        and np.array_equal(rk[rel_ri], ck[rel_ci])
        and np.array_equal(rd[rel_ri], cd[rel_ci])
        and np.array_equal(rs[rel_ri], cs[rel_ci])
    )
    aligned_allclose_1e3 = bool(
        full_bijection
        and np.allclose(rk[rel_ri], ck[rel_ci], rtol=1e-3, atol=1e-3)
        and np.allclose(rd[rel_ri], cd[rel_ci], rtol=1e-3, atol=1e-3)
        and np.allclose(rs[rel_ri], cs[rel_ci], rtol=1e-3, atol=1e-3)
    )

    swapped_rows_detail = []
    if full_bijection and order_changed:
        for ri, ci, dist in zip(rel_ri.tolist(), rel_ci.tolist(), rel_dists.tolist()):
            if ri != ci:
                swapped_rows_detail.append(
                    {
                        "ref_idx": ri,
                        "cand_idx": ci,
                        "ref_kpt": [float(rk[ri, 0]), float(rk[ri, 1])],
                        "cand_kpt": [float(ck[ci, 0]), float(ck[ci, 1])],
                        "ref_output_score": float(rs[ri]),
                        "cand_output_score": float(cs[ci]),
                        "aligned_kpt_l2_px": float(dist),
                        "aligned_desc_l2": float(np.linalg.norm(rd[ri].astype(np.float64) - cd[ci].astype(np.float64))),
                        "aligned_output_score_abs": float(abs(float(rs[ri]) - float(cs[ci]))),
                    }
                )
                if len(swapped_rows_detail) >= 32:
                    break

    matched_rel_ref = set(rel_ri.tolist())
    unmatched_ref = [i for i in range(n_ref) if i not in matched_rel_ref]
    unmatched_ref_output_ranks = []
    if unmatched_ref and n_ref > 0:
        rank_order = np.argsort(-rs)
        inv_rank = np.empty_like(rank_order)
        inv_rank[rank_order] = np.arange(n_ref)
        unmatched_ref_output_ranks = [int(inv_rank[i]) for i in unmatched_ref]

    orig_exact = all(elem[n]["exact_equal"] for n in names)
    orig_allclose_1e3 = all(elem[n]["allclose_1e3"] for n in names)
    m_1px = _subset_stats(1.0)
    m_3px = _subset_stats(3.0)
    rel_cov = strict_1px["reliable_aligned_count"] / n_max
    amb_present = (strict_1px["ambiguous_ref_points_count"] > 0) or (strict_1px["ambiguous_cand_points_count"] > 0)

    if orig_exact:
        diagnosis = "exact_elementwise_match"
    elif orig_allclose_1e3:
        diagnosis = "elementwise_match_1e3_no_permutation"
    elif aligned_exact and order_changed:
        diagnosis = "pure_joint_row_permutation"
    elif full_bijection and order_changed and (
        aligned_allclose_1e3
        or (
            m_1px["count"] == n_ref
            and m_1px.get("coord_l2_max_px", 999.0) <= 0.05
            and m_1px.get("desc_cos_min", 0.0) >= 0.999
        )
    ):
        diagnosis = "row_permutation_with_small_drift"
    elif full_bijection and not order_changed and m_1px.get("desc_cos_median", 0.0) >= 0.99:
        diagnosis = "numeric_drift_without_permutation"
    elif m_1px["count"] >= int(0.80 * n_max) and m_1px.get("desc_cos_median", 0.0) < 0.95:
        diagnosis = "descriptor_drift_or_mismatch"
    elif amb_present and rel_cov < 1.0:
        diagnosis = "incomplete_alignment_with_spatial_ambiguity"
    elif rel_cov >= 0.90 and m_1px.get("desc_cos_median", 0.0) >= 0.99:
        diagnosis = "partial_spatial_match_with_consistent_descriptors"
    elif rel_cov >= 0.50 and m_1px.get("desc_cos_median", 0.0) >= 0.95:
        diagnosis = "partial_spatial_match_requires_inspection"
    else:
        diagnosis = "substantial_keypoint_or_descriptor_divergence"

    return {
        "diagnosis": diagnosis,
        "full_1to1_bijection": full_bijection,
        "order_changed": order_changed,
        "aligned_exact_match": aligned_exact,
        "aligned_allclose_1e3": aligned_allclose_1e3,
        "sorted_exact_match": sorted_exact,
        "sorted_allclose_1e3": sorted_allclose_1e3,
        "strict_alignment_1px": _serialize_align_summary(strict_1px),
        "elementwise": elem,
        "swapped_rows_detail": swapped_rows_detail,
        "correspondence_0_01px": _subset_stats(0.01),
        "correspondence_0_5px": _subset_stats(0.5),
        "correspondence_1_0px": m_1px,
        "correspondence_3_0px": m_3px,
        "unaligned_ref_output_score_summary": {
            "note": "Ranks are over resampled output kpt_scores, NOT internal /dkd/TopK inputs.",
            "topk_input_boundary_status": "unobserved_requires_internal_topk_input_tensor",
            "unaligned_ref_count": len(unmatched_ref),
            "output_score_rank_min": min(unmatched_ref_output_ranks) if unmatched_ref_output_ranks else None,
            "output_score_rank_median": float(np.median(unmatched_ref_output_ranks))
            if unmatched_ref_output_ranks
            else None,
        },
        "ref_diagnostics": inspect_single_prediction(ref),
        "cand_diagnostics": inspect_single_prediction(cand),
    }


def compute_mnn_matches(
    src: tuple[np.ndarray, np.ndarray, np.ndarray],
    dst: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    sort_rows: bool = False,
) -> dict[str, Any]:
    k1, d1, s1 = _squeeze_pred(src)
    k2, d2, s2 = _squeeze_pred(dst)
    if len(k1) == 0 or len(k2) == 0:
        empty_i = np.array([], dtype=np.int64)
        empty_p = np.zeros((0, 2), dtype=np.float32)
        return {
            "order1": empty_i,
            "order2": empty_i,
            "idx1_local": empty_i,
            "idx2_local": empty_i,
            "idx1_orig": empty_i,
            "idx2_orig": empty_i,
            "pts1": empty_p,
            "pts2": empty_p,
            "ambiguity": {"mnn_count": 0},
        }
    if sort_rows:
        o1 = ordering(k1, s1)
        o2 = ordering(k2, s2)
        k1, d1, s1 = k1[o1], d1[o1], s1[o1]
        k2, d2, s2 = k2[o2], d2[o2], s2[o2]
    else:
        o1 = np.arange(len(k1))
        o2 = np.arange(len(k2))

    sim = d1 @ d2.T
    fwd = sim.argmax(axis=1)
    bwd = sim.argmax(axis=0)

    if len(k2) >= 2:
        part_fwd = np.partition(sim, -2, axis=1)
        fwd_margin = part_fwd[:, -1] - part_fwd[:, -2]
        fwd_top2 = part_fwd[:, -2]
    else:
        fwd_margin = np.full(len(k1), np.inf, dtype=np.float64)
        fwd_top2 = np.full(len(k1), -np.inf, dtype=np.float64)

    if len(k1) >= 2:
        part_bwd = np.partition(sim, -2, axis=0)
        bwd_margin = part_bwd[-1, :] - part_bwd[-2, :]
    else:
        bwd_margin = np.full(len(k2), np.inf, dtype=np.float64)

    keep = bwd[fwd] == np.arange(len(fwd))
    idx1 = np.where(keep)[0]
    idx2 = fwd[idx1]
    a, b = k1[idx1], k2[idx2]

    mnn_top1 = sim[idx1, idx2]
    mnn_fwd_margin = fwd_margin[idx1]
    mnn_bwd_margin = bwd_margin[idx2]
    mnn_fwd_top2 = fwd_top2[idx1]
    mnn_ratio = np.divide(mnn_fwd_top2, np.maximum(mnn_top1, 1e-12))

    return {
        "order1": o1,
        "order2": o2,
        "idx1_local": idx1,
        "idx2_local": idx2,
        "idx1_orig": o1[idx1],
        "idx2_orig": o2[idx2],
        "pts1": a,
        "pts2": b,
        "ambiguity": {
            "fwd_exact_ties_all": int(np.sum(fwd_margin == 0.0)),
            "bwd_exact_ties_all": int(np.sum(bwd_margin == 0.0)),
            "fwd_near_ties_1e4_all": int(np.sum(fwd_margin <= 1e-4)),
            "bwd_near_ties_1e4_all": int(np.sum(bwd_margin <= 1e-4)),
            "mnn_count": int(len(idx1)),
            "mnn_fwd_exact_ties": int(np.sum(mnn_fwd_margin == 0.0)),
            "mnn_bwd_exact_ties": int(np.sum(mnn_bwd_margin == 0.0)),
            "mnn_fwd_near_ties_1e4": int(np.sum(mnn_fwd_margin <= 1e-4)),
            "mnn_bwd_near_ties_1e4": int(np.sum(mnn_bwd_margin <= 1e-4)),
            "mnn_margin_min": float(mnn_fwd_margin.min()) if len(idx1) else float("nan"),
            "mnn_margin_median": float(np.median(mnn_fwd_margin)) if len(idx1) else float("nan"),
            "mnn_ratio_max": float(mnn_ratio.max()) if len(idx1) else float("nan"),
            "mnn_ratio_gt_0_95_count": int(np.sum(mnn_ratio > 0.95)) if len(idx1) else 0,
        },
    }


def evaluate_direct_homography_errors(
    pts1: np.ndarray,
    pts2: np.ndarray,
    truth_H: np.ndarray,
    *,
    pixel_thresh: float = 3.0,
) -> dict[str, Any]:
    import cv2

    if len(pts1) == 0:
        return {
            "mnn_count": 0,
            "correct_1px": 0,
            "correct_2px": 0,
            "correct_3px": 0,
            "correct_5px": 0,
            "correct_rate_3px": 0.0,
            "err_median_px": float("inf"),
            "err_p75_px": float("inf"),
            "err_p90_px": float("inf"),
            "err_mean_px": float("inf"),
            "err_max_px": float("inf"),
        }
    coord_pred = cv2.perspectiveTransform(pts1[None].astype(np.float32), truth_H)[0]
    errs = np.linalg.norm(coord_pred - pts2, axis=1)
    c3 = int((errs <= pixel_thresh).sum())
    return {
        "mnn_count": int(len(pts1)),
        "correct_1px": int((errs <= 1.0).sum()),
        "correct_2px": int((errs <= 2.0).sum()),
        "correct_3px": c3,
        "correct_5px": int((errs <= 5.0).sum()),
        "correct_rate_3px": float(c3 / len(pts1)),
        "err_median_px": float(np.median(errs)),
        "err_p75_px": float(np.percentile(errs, 75)),
        "err_p90_px": float(np.percentile(errs, 90)),
        "err_mean_px": float(np.mean(errs)),
        "err_max_px": float(np.max(errs)),
    }


def evaluate_ransac_homography(
    pts1: np.ndarray,
    pts2: np.ndarray,
    truth_H: np.ndarray,
    *,
    pixel_thresh: float = 3.0,
    max_iters: int = 3000,
    confidence: float = 0.999,
    rng_seed: int = 17,
) -> dict[str, Any]:
    import cv2

    meta = {
        "opencv_version": cv2.__version__,
        "solver": "cv2.RANSAC",
        "reproj_thresh_px": pixel_thresh,
        "max_iters": max_iters,
        "confidence": confidence,
        "rng_seed": rng_seed,
    }
    if len(pts1) < 4:
        return {**meta, "homography_ok": False, "inliers": 0, "four_corner_mean_px": float("inf")}
    cv2.setRNGSeed(rng_seed)
    H, inliers = cv2.findHomography(
        pts1, pts2, cv2.RANSAC, pixel_thresh, maxIters=max_iters, confidence=confidence
    )
    if H is None:
        return {**meta, "homography_ok": False, "inliers": 0, "four_corner_mean_px": float("inf")}
    corners = np.float32([[[0, 0], [SIZE - 1, 0], [SIZE - 1, SIZE - 1], [0, SIZE - 1]]])
    predicted = cv2.perspectiveTransform(corners, H)
    actual = cv2.perspectiveTransform(corners, truth_H)
    corner_err = float(np.linalg.norm(predicted - actual, axis=-1).mean())
    return {
        **meta,
        "homography_ok": True,
        "inliers": int(inliers.sum()) if inliers is not None else 0,
        "four_corner_mean_px": corner_err,
    }


def evaluate_pair_geometry(
    src: tuple[np.ndarray, np.ndarray, np.ndarray],
    dst: tuple[np.ndarray, np.ndarray, np.ndarray],
    truth_H: np.ndarray,
    *,
    sort_for_ransac: bool = True,
    pixel_thresh: float = 3.0,
) -> dict[str, Any]:
    m = compute_mnn_matches(src, dst, sort_rows=sort_for_ransac)
    direct = evaluate_direct_homography_errors(m["pts1"], m["pts2"], truth_H, pixel_thresh=pixel_thresh)
    ransac = evaluate_ransac_homography(m["pts1"], m["pts2"], truth_H, pixel_thresh=pixel_thresh)
    return {
        "mnn_count": direct["mnn_count"],
        "mnn_correct_3px": direct["correct_3px"],
        "homography_ok": ransac["homography_ok"],
        "inliers": ransac["inliers"],
        "four_corner_mean_px": ransac["four_corner_mean_px"],
        "empty_match": direct["mnn_count"] == 0,
        "direct_truth_H": direct,
        "ransac_supplementary": ransac,
        "ambiguity": m["ambiguity"],
    }


def compare_pair_match_sets(
    ref_src: tuple[np.ndarray, np.ndarray, np.ndarray],
    ref_dst: tuple[np.ndarray, np.ndarray, np.ndarray],
    cand_src: tuple[np.ndarray, np.ndarray, np.ndarray],
    cand_dst: tuple[np.ndarray, np.ndarray, np.ndarray],
    truth_H: np.ndarray,
    *,
    align_thresh_px: float = 1.0,
    ambiguity_margin_px: float = 0.5,
    pixel_thresh: float = 3.0,
) -> dict[str, Any]:
    import cv2

    src_align = align_predictions_strict(
        ref_src, cand_src, align_thresh_px=align_thresh_px, ambiguity_margin_px=ambiguity_margin_px
    )
    dst_align = align_predictions_strict(
        ref_dst, cand_dst, align_thresh_px=align_thresh_px, ambiguity_margin_px=ambiguity_margin_px
    )

    ref_m = compute_mnn_matches(ref_src, ref_dst, sort_rows=False)
    cand_m = compute_mnn_matches(cand_src, cand_dst, sort_rows=False)
    ref_direct = evaluate_direct_homography_errors(ref_m["pts1"], ref_m["pts2"], truth_H, pixel_thresh=pixel_thresh)
    cand_direct = evaluate_direct_homography_errors(cand_m["pts1"], cand_m["pts2"], truth_H, pixel_thresh=pixel_thresh)

    def _pair_errors(m: dict[str, Any]) -> np.ndarray:
        if len(m["pts1"]) == 0:
            return np.array([], dtype=np.float64)
        pred_b = cv2.perspectiveTransform(m["pts1"][None].astype(np.float32), truth_H)[0]
        return np.linalg.norm(pred_b - m["pts2"], axis=1)

    ref_errs = _pair_errors(ref_m)
    cand_errs = _pair_errors(cand_m)

    src_ref_reliable = set(src_align["reliable_ref_idx"].tolist())
    dst_ref_reliable = set(dst_align["reliable_ref_idx"].tolist())
    src_cand_to_phys = {
        int(ci): int(ri)
        for ri, ci in zip(src_align["reliable_ref_idx"].tolist(), src_align["reliable_cand_idx"].tolist())
    }
    dst_cand_to_phys = {
        int(ci): int(ri)
        for ri, ci in zip(dst_align["reliable_ref_idx"].tolist(), dst_align["reliable_cand_idx"].tolist())
    }

    ref_mapped_all: set[tuple[int, int]] = set()
    ref_mapped_ok3: set[tuple[int, int]] = set()
    ref_unmapped_all = 0
    ref_unmapped_ok3 = 0
    for i1, i2, e in zip(ref_m["idx1_orig"].tolist(), ref_m["idx2_orig"].tolist(), ref_errs.tolist()):
        if i1 in src_ref_reliable and i2 in dst_ref_reliable:
            ref_mapped_all.add((i1, i2))
            if e <= pixel_thresh:
                ref_mapped_ok3.add((i1, i2))
        else:
            ref_unmapped_all += 1
            if e <= pixel_thresh:
                ref_unmapped_ok3 += 1

    cand_mapped_all: set[tuple[int, int]] = set()
    cand_mapped_ok3: set[tuple[int, int]] = set()
    cand_unmapped_all = 0
    cand_unmapped_ok3 = 0
    for i1, i2, e in zip(cand_m["idx1_orig"].tolist(), cand_m["idx2_orig"].tolist(), cand_errs.tolist()):
        if i1 in src_cand_to_phys and i2 in dst_cand_to_phys:
            pid = (src_cand_to_phys[i1], dst_cand_to_phys[i2])
            cand_mapped_all.add(pid)
            if e <= pixel_thresh:
                cand_mapped_ok3.add(pid)
        else:
            cand_unmapped_all += 1
            if e <= pixel_thresh:
                cand_unmapped_ok3 += 1

    inter_all = len(ref_mapped_all & cand_mapped_all)
    inter_ok3 = len(ref_mapped_ok3 & cand_mapped_ok3)
    ref_total = ref_direct["mnn_count"]
    cand_total = cand_direct["mnn_count"]
    ref_ok3_total = ref_direct["correct_3px"]
    cand_ok3_total = cand_direct["correct_3px"]

    determinable = bool(src_align["complete_reliable_bijection"] and dst_align["complete_reliable_bijection"])
    if determinable:
        union_all = len(ref_mapped_all | cand_mapped_all)
        union_ok3 = len(ref_mapped_ok3 | cand_mapped_ok3)
        full_iou_all: float | None = float(inter_all / union_all) if union_all else 1.0
        full_iou_ok3: float | None = float(inter_ok3 / union_ok3) if union_ok3 else 1.0
        status = "determinable"
        reason = None
    else:
        full_iou_all = None
        full_iou_ok3 = None
        status = "indeterminable"
        reasons = []
        if not src_align["complete_reliable_bijection"]:
            reasons.append(
                f"src incomplete/ambiguous (reliable={src_align['reliable_aligned_count']}/"
                f"ref={src_align['ref_count']},cand={src_align['cand_count']},"
                f"amb_ref={src_align['ambiguous_ref_points_count']},amb_cand={src_align['ambiguous_cand_points_count']})"
            )
        if not dst_align["complete_reliable_bijection"]:
            reasons.append(
                f"dst incomplete/ambiguous (reliable={dst_align['reliable_aligned_count']}/"
                f"ref={dst_align['ref_count']},cand={dst_align['cand_count']},"
                f"amb_ref={dst_align['ambiguous_ref_points_count']},amb_cand={dst_align['ambiguous_cand_points_count']})"
            )
        reason = "; ".join(reasons)

    denom_all_lb = ref_total + cand_total - inter_all
    denom_ok3_lb = ref_ok3_total + cand_ok3_total - inter_ok3
    lb_iou_all = float(inter_all / denom_all_lb) if denom_all_lb > 0 else 1.0
    lb_iou_ok3 = float(inter_ok3 / denom_ok3_lb) if denom_ok3_lb > 0 else 1.0

    return {
        "ref_direct_truth_H": ref_direct,
        "cand_direct_truth_H": cand_direct,
        "ref_ambiguity": ref_m["ambiguity"],
        "cand_ambiguity": cand_m["ambiguity"],
        "src_alignment": _serialize_align_summary(src_align),
        "dst_alignment": _serialize_align_summary(dst_align),
        "full_match_set_iou_status": status,
        "indeterminable_reason": reason,
        "full_all_pairs": {
            "ref_count": ref_total,
            "cand_count": cand_total,
            "reliable_intersection": inter_all,
            "union": (ref_total + cand_total - inter_all) if determinable else None,
            "iou": full_iou_all,
            "ref_unmapped_match_count": ref_unmapped_all,
            "cand_unmapped_match_count": cand_unmapped_all,
            "ref_match_endpoint_coverage": float((ref_total - ref_unmapped_all) / ref_total) if ref_total else 0.0,
            "cand_match_endpoint_coverage": float((cand_total - cand_unmapped_all) / cand_total) if cand_total else 0.0,
            "conservative_full_lower_bound_iou": lb_iou_all,
        },
        "full_correct3px_pairs": {
            "ref_count": ref_ok3_total,
            "cand_count": cand_ok3_total,
            "reliable_intersection": inter_ok3,
            "union": (ref_ok3_total + cand_ok3_total - inter_ok3) if determinable else None,
            "iou": full_iou_ok3,
            "ref_unmapped_match_count": ref_unmapped_ok3,
            "cand_unmapped_match_count": cand_unmapped_ok3,
            "ref_match_endpoint_coverage": float((ref_ok3_total - ref_unmapped_ok3) / ref_ok3_total)
            if ref_ok3_total
            else 0.0,
            "cand_match_endpoint_coverage": float((cand_ok3_total - cand_unmapped_ok3) / cand_ok3_total)
            if cand_ok3_total
            else 0.0,
            "conservative_full_lower_bound_iou": lb_iou_ok3,
        },
    }


def _load_h13(raw_dir: Path | None, h13_npy: Path | None) -> np.ndarray:
    if h13_npy is not None:
        return np.load(h13_npy)
    if raw_dir is None:
        raise RuntimeError("--mode analyze requires --raw-dir or --h13-npy to load H13")
    import cv2

    def _scale_mat(img_path: Path) -> np.ndarray:
        raw = cv2.imread(str(img_path))
        if raw is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        h, w = raw.shape[:2]
        sx, sy = SIZE / w, SIZE / h
        return np.array([[sx, 0.0, (sx - 1.0) / 2.0], [0.0, sy, (sy - 1.0) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    storage = cv2.FileStorage(str(raw_dir / "H1to3p.xml"), cv2.FILE_STORAGE_READ)
    truth = storage.getNode("H13").mat()
    storage.release()
    return _scale_mat(raw_dir / "graf3.png") @ truth @ np.linalg.inv(_scale_mat(raw_dir / "scenes" / "graf1.png"))


def _load_pred(base_dir: Path, prefix: str = "") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = f"{prefix}output_"
    return (
        np.load(base_dir / f"{p}0.npy"),
        np.load(base_dir / f"{p}1.npy"),
        np.load(base_dir / f"{p}2.npy"),
    )


def _compact_cmp(c: dict[str, Any]) -> dict[str, Any]:
    elem = c["elementwise"]
    st = c["strict_alignment_1px"]
    c1 = c["correspondence_1_0px"]
    n_cnt = c1.get("count", 0)
    moved_frac = (c1.get("permuted_row_count", 0) / n_cnt) if n_cnt else 0.0
    return {
        "kpt_cos": round(elem["keypoints"]["cosine"], 6),
        "desc_cos": round(elem["descriptors"]["cosine"], 6),
        "score_cos": round(elem["kpt_scores"]["cosine"], 6),
        "kpt_max_abs": elem["keypoints"]["max_abs_diff"],
        "desc_max_abs": elem["descriptors"]["max_abs_diff"],
        "score_max_abs": elem["kpt_scores"]["max_abs_diff"],
        "cosine_0999_pass": bool(
            elem["keypoints"]["cosine"] >= 0.999
            and elem["descriptors"]["cosine"] >= 0.999
            and elem["kpt_scores"]["cosine"] >= 0.999
        ),
        "reliable_aligned": f"{st['reliable_aligned_count']}/{st['ref_count']}",
        "raw_mnn_le_1px": st["raw_mnn_within_thresh_count"],
        "ambiguous_rejected": st["ambiguous_mnn_rejected_count"],
        "complete_bijection": st["complete_reliable_bijection"],
        "aligned_kpt_med_px": c1.get("coord_l2_median_px"),
        "aligned_kpt_max_px": c1.get("coord_l2_max_px"),
        "aligned_desc_cos_med": c1.get("desc_cos_median"),
        "aligned_desc_cos_min": c1.get("desc_cos_min"),
        "aligned_score_max_abs": c1.get("score_abs_max"),
        "rows_moved_fraction": round(moved_frac, 4),
        "diagnosis": c["diagnosis"],
    }


def _compact_match_cmp(m: dict[str, Any]) -> dict[str, Any]:
    fa = m["full_all_pairs"]
    fc = m["full_correct3px_pairs"]
    return {
        "src_reliable": f"{m['src_alignment']['reliable_aligned_count']}/{m['src_alignment']['ref_count']}",
        "dst_reliable": f"{m['dst_alignment']['reliable_aligned_count']}/{m['dst_alignment']['ref_count']}",
        "full_iou_status": m["full_match_set_iou_status"],
        "full_all_iou": fa["iou"],
        "full_correct3px_iou": fc["iou"],
        "shared_reliable_all_overlap": fa["reliable_intersection"],
        "shared_reliable_correct3px_overlap": fc["reliable_intersection"],
        "ref_total_all": fa["ref_count"],
        "cand_total_all": fa["cand_count"],
        "ref_total_correct3px": fc["ref_count"],
        "cand_total_correct3px": fc["cand_count"],
        "conservative_lb_all_iou": fa["conservative_full_lower_bound_iou"],
        "conservative_lb_correct3px_iou": fc["conservative_full_lower_bound_iou"],
    }


def run_analyze(args: argparse.Namespace) -> None:
    if not args.accuracy_dir or not args.out_dir:
        raise RuntimeError("--mode analyze requires --accuracy-dir and --out-dir")

    acc_dir: Path = args.accuracy_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = args.arms if args.arms else [a for a in DEFAULT_ARMS if (acc_dir / a).is_dir()]
    if not arms:
        arms = sorted(p.name for p in acc_dir.iterdir() if p.is_dir() and (p / "cases").is_dir())
    if not arms:
        raise RuntimeError(f"No arm directories found under {acc_dir}")

    lib_audit: dict[str, Any] = {}
    for arm in arms:
        meta_path = acc_dir / arm / "arm_meta.json"
        if meta_path.exists():
            m = json.loads(meta_path.read_text(encoding="utf-8"))
            libs = m.get("loaded_runtime_libs", {})
            lib_audit[arm] = {
                "provider": m.get("provider"),
                "threads": m.get("threads"),
                "model_sha256": m.get("model_sha256"),
                "ep_libs": {k: v["sha256"] for k, v in libs.items() if "ep_spacemit" in k},
                "core_libs": {k: v["sha256"] for k, v in libs.items() if "spacemit_core" in k},
                "ort_libs": {k: v["sha256"] for k, v in libs.items() if "libonnxruntime.so" in k},
                "spert_libs": {k: v["sha256"] for k, v in libs.items() if "spert" in k},
            }

    case_preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {arm: {} for arm in arms}
    single_inspections: dict[str, dict[str, Any]] = {arm: {} for arm in arms}
    for arm in arms:
        for cid, cname in CASE_NAMES:
            pred = _load_pred(acc_dir / arm / "cases" / cid)
            case_preds[arm][cid] = pred
            single_inspections[arm][cname] = inspect_single_prediction(pred)

    all_cmp_pairs = [
        ("patched_t8_vs_baseline_t8", "baseline_ep_t8", "patched_ep_t8"),
        ("patched_t4_vs_baseline_t4", "baseline_ep_t4", "patched_ep_t4"),
        ("baseline_t8_vs_cpu_t8", "cpu_t8", "baseline_ep_t8"),
        ("patched_t8_vs_cpu_t8", "cpu_t8", "patched_ep_t8"),
        ("baseline_t4_vs_cpu_t4", "cpu_t4", "baseline_ep_t4"),
        ("patched_t4_vs_cpu_t4", "cpu_t4", "patched_ep_t4"),
        ("patched_t4_vs_patched_t8", "patched_ep_t8", "patched_ep_t4"),
        ("baseline_t4_vs_baseline_t8", "baseline_ep_t8", "baseline_ep_t4"),
    ]
    arm_set = set(arms)
    cmp_pairs = [(lbl, r, c) for lbl, r, c in all_cmp_pairs if r in arm_set and c in arm_set]

    diagnostic_full: dict[str, dict[str, Any]] = {}
    diagnostic_compact: dict[str, dict[str, Any]] = {}
    for label, ref_arm, cand_arm in cmp_pairs:
        diagnostic_full[label] = {}
        diagnostic_compact[label] = {}
        for cid, cname in CASE_NAMES:
            res = compare_predictions(case_preds[ref_arm][cid], case_preds[cand_arm][cid])
            diagnostic_full[label][cname] = res
            diagnostic_compact[label][cname] = _compact_cmp(res)

    H13 = _load_h13(args.raw_dir, args.h13_npy)
    graf_per_arm: dict[str, Any] = {}
    for arm in arms:
        graf_per_arm[arm] = {
            "sorted": evaluate_pair_geometry(
                case_preds[arm]["test_case_2"], case_preds[arm]["test_case_3"], H13, sort_for_ransac=True
            ),
            "unsorted": evaluate_pair_geometry(
                case_preds[arm]["test_case_2"], case_preds[arm]["test_case_3"], H13, sort_for_ransac=False
            ),
        }

    graf_match_cmp_full: dict[str, Any] = {}
    graf_match_cmp_compact: dict[str, Any] = {}
    for label, ref_arm, cand_arm in cmp_pairs:
        mc = compare_pair_match_sets(
            case_preds[ref_arm]["test_case_2"],
            case_preds[ref_arm]["test_case_3"],
            case_preds[cand_arm]["test_case_2"],
            case_preds[cand_arm]["test_case_3"],
            H13,
        )
        graf_match_cmp_full[label] = mc
        graf_match_cmp_compact[label] = _compact_match_cmp(mc)

    syn_summary: dict[str, Any] = {}
    syn_pair_cmp: dict[str, Any] = {}
    csv_rows: list[list[Any]] = []
    if args.scene_inputs_dir is not None and (args.scene_inputs_dir / "manifest.json").exists():
        H_syn = np.load(args.scene_inputs_dir / "H_syn.npy")
        scene_manifest = json.loads((args.scene_inputs_dir / "manifest.json").read_text(encoding="utf-8"))
        scene_stems = [s["stem"] for s in scene_manifest["scenes"]]
        scene_preds: dict[str, dict[str, tuple[Any, Any]]] = {arm: {} for arm in arms}
        for arm in arms:
            for stem in scene_stems:
                sdir = acc_dir / arm / "scenes" / stem
                scene_preds[arm][stem] = (_load_pred(sdir, prefix="src_"), _load_pred(sdir, prefix="dst_"))

        for arm in arms:
            tot_ok = 0
            tot_mnn = 0
            direct_meds = []
            ransac_pass_sorted = 0
            ransac_pass_unsorted = 0
            ransac_errs_sorted = []
            for item in scene_manifest["scenes"]:
                stem = item["stem"]
                src, dst = scene_preds[arm][stem]
                gs = evaluate_pair_geometry(src, dst, H_syn, sort_for_ransac=True)
                gu = evaluate_pair_geometry(src, dst, H_syn, sort_for_ransac=False)
                tot_ok += gs["mnn_correct_3px"]
                tot_mnn += gs["mnn_count"]
                direct_meds.append(gs["direct_truth_H"]["err_median_px"])
                ransac_pass_sorted += int(gs["homography_ok"] and gs["four_corner_mean_px"] <= 3.0)
                ransac_pass_unsorted += int(gu["homography_ok"] and gu["four_corner_mean_px"] <= 3.0)
                ransac_errs_sorted.append(gs["four_corner_mean_px"])
                csv_rows.append(
                    [
                        arm,
                        item["name"],
                        gs["mnn_count"],
                        gs["mnn_correct_3px"],
                        round(gs["direct_truth_H"]["err_median_px"], 4),
                        gs["homography_ok"],
                        gs["inliers"],
                        round(gs["four_corner_mean_px"], 4),
                        round(gu["four_corner_mean_px"], 4),
                    ]
                )
            syn_summary[arm] = {
                "pairs": len(scene_stems),
                "mnn_correct_3px": int(tot_ok),
                "mnn_total": int(tot_mnn),
                "mnn_precision_3px": round(tot_ok / tot_mnn, 6) if tot_mnn else 0.0,
                "direct_gt_median_px_median_across_scenes": round(float(np.median(direct_meds)), 6),
                "direct_gt_median_px_max_across_scenes": round(float(np.max(direct_meds)), 6),
                "ransac_pass_3px_sorted": f"{ransac_pass_sorted}/{len(scene_stems)}",
                "ransac_pass_3px_unsorted": f"{ransac_pass_unsorted}/{len(scene_stems)}",
                "ransac_median_corner_px_sorted": round(float(np.median(ransac_errs_sorted)), 6),
                "ransac_max_corner_px_sorted": round(float(np.max(ransac_errs_sorted)), 6),
            }

        syn_cmp_specs = [
            ("patched_t8_vs_baseline_t8", "baseline_ep_t8", "patched_ep_t8"),
            ("patched_t4_vs_baseline_t4", "baseline_ep_t4", "patched_ep_t4"),
            ("patched_t8_vs_cpu_t8", "cpu_t8", "patched_ep_t8"),
            ("baseline_t8_vs_cpu_t8", "cpu_t8", "baseline_ep_t8"),
            ("patched_t4_vs_cpu_t4", "cpu_t4", "patched_ep_t4"),
            ("baseline_t4_vs_cpu_t4", "cpu_t4", "baseline_ep_t4"),
        ]
        for label, ref_arm, cand_arm in syn_cmp_specs:
            if ref_arm not in arm_set or cand_arm not in arm_set:
                continue
            kpt_max_px_list = []
            desc_cos_med_list = []
            rel_cov_list = []
            lb_corr_list = []
            per_scene_cmp = {}
            for item in scene_manifest["scenes"]:
                stem = item["stem"]
                r_src, r_dst = scene_preds[ref_arm][stem]
                c_src, c_dst = scene_preds[cand_arm][stem]
                cs = compare_predictions(r_src, c_src)
                cd = compare_predictions(r_dst, c_dst)
                mc = compare_pair_match_sets(r_src, r_dst, c_src, c_dst, H_syn)
                for c in (cs, cd):
                    rel_cov_list.append(c["strict_alignment_1px"]["coverage_ref"])
                    c1 = c["correspondence_1_0px"]
                    if c1.get("coord_l2_max_px") is not None:
                        kpt_max_px_list.append(c1["coord_l2_max_px"])
                    if c1.get("desc_cos_median") is not None:
                        desc_cos_med_list.append(c1["desc_cos_median"])
                lb_corr_list.append(mc["full_correct3px_pairs"]["conservative_full_lower_bound_iou"])
                per_scene_cmp[item["name"]] = _compact_match_cmp(mc)
            syn_pair_cmp[label] = {
                "min_reliable_coverage_20imgs": round(float(min(rel_cov_list)), 6),
                "median_reliable_coverage_20imgs": round(float(np.median(rel_cov_list)), 6),
                "max_aligned_kpt_dist_px_20imgs": round(float(max(kpt_max_px_list)), 6),
                "min_aligned_desc_cos_median_20imgs": round(float(min(desc_cos_med_list)), 6),
                "min_conservative_lb_correct3px_iou_10pairs": round(float(min(lb_corr_list)), 6),
                "median_conservative_lb_correct3px_iou_10pairs": round(float(np.median(lb_corr_list)), 6),
                "per_scene": per_scene_cmp,
            }

    summary = {
        "runtime_library_audit": lib_audit,
        "single_inspections_duplicate_summary": {
            arm: {
                cname: {
                    "finite": single_inspections[arm][cname]["finite"],
                    "exact_dup": single_inspections[arm][cname]["exact_duplicate_kpts"],
                    "pixel_dup": single_inspections[arm][cname]["pixel_duplicate_kpts"],
                    "score_ties": single_inspections[arm][cname]["output_kpt_scores_distribution"]["score_tie_groups"],
                }
                for _, cname in CASE_NAMES
            }
            for arm in arms
        },
        "diagnostic_4cases_compact": diagnostic_compact,
        "graf1_to_graf3_per_arm": {
            arm: {
                "mnn_count": graf_per_arm[arm]["sorted"]["mnn_count"],
                "mnn_correct_3px": graf_per_arm[arm]["sorted"]["mnn_correct_3px"],
                "direct_err_median_px": round(graf_per_arm[arm]["sorted"]["direct_truth_H"]["err_median_px"], 6),
                "direct_err_p90_px": round(graf_per_arm[arm]["sorted"]["direct_truth_H"]["err_p90_px"], 6),
                "ransac_ok_sorted": graf_per_arm[arm]["sorted"]["homography_ok"],
                "ransac_inliers_sorted": graf_per_arm[arm]["sorted"]["inliers"],
                "ransac_corner_px_sorted": round(graf_per_arm[arm]["sorted"]["four_corner_mean_px"], 6),
                "ransac_corner_px_unsorted": round(graf_per_arm[arm]["unsorted"]["four_corner_mean_px"], 6),
            }
            for arm in arms
        },
        "graf1_to_graf3_match_set_compact": graf_match_cmp_compact,
        "synthetic_10_pairs_summary": syn_summary,
        "synthetic_10_pairs_comparison": syn_pair_cmp,
    }
    (out_dir / "accuracy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "accuracy_full_details.json").write_text(
        json.dumps(
            {
                "single_inspections": single_inspections,
                "diagnostic_full": diagnostic_full,
                "graf1_to_graf3_full": graf_per_arm,
                "graf1_to_graf3_match_set_full": graf_match_cmp_full,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if csv_rows:
        with (out_dir / "synthetic_10_pairs.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "arm",
                    "scene",
                    "mnn_count",
                    "mnn_correct_3px",
                    "direct_err_median_px",
                    "ransac_ok",
                    "ransac_inliers",
                    "ransac_corner_px_sorted",
                    "ransac_corner_px_unsorted",
                ]
            )
            w.writerows(csv_rows)
    print(f"[OK] Wrote accuracy_summary.json, accuracy_full_details.json, synthetic_10_pairs.csv to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="ALIKED-T16 accuracy runner (--mode run) and analyzer (--mode analyze).")
    ap.add_argument("--mode", choices=["run", "analyze"], required=True)
    # --mode run options
    ap.add_argument("--arm", default=None)
    ap.add_argument("--provider", choices=["cpu", "spacemit"], default=None)
    ap.add_argument("--threads", type=int, default=8, help="EP intra threads (and default CPU intra threads)")
    ap.add_argument("--cpu-threads", type=int, default=None, help="Override ORT intra_op_num_threads")
    ap.add_argument("--ep-lib", default=None)
    ap.add_argument("--ep-backend", default="default")
    ap.add_argument("--disable-op-filter", default=None)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--cases-dir", type=Path, default=None)
    ap.add_argument("--scene-inputs-dir", type=Path, default=None)
    ap.add_argument("--skip-model-sha-check", action="store_true")
    # --mode analyze options
    ap.add_argument("--accuracy-dir", type=Path, default=None)
    ap.add_argument("--raw-dir", type=Path, default=None, help="Directory with H1to3p.xml, scenes/graf1.png, graf3.png")
    ap.add_argument("--h13-npy", type=Path, default=None, help="Optional precomputed H13_512.npy")
    ap.add_argument("--arms", nargs="*", default=None)
    # shared
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "run":
        run_arm(args)
    else:
        run_analyze(args)


if __name__ == "__main__":
    main()
