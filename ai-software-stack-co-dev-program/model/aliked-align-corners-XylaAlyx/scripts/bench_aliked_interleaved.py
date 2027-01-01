#!/usr/bin/env python3
"""Unprofiled AB/BA interleaved timing orchestrator + worker + independent profiler for ALIKED-T16.

Single self-contained file supporting 3 modes (pure numpy + onnxruntime):
1. Default (orchestrator):
   Spawns isolated subprocesses (`--worker`) in strictly balanced AB / BA blocks
   with per-arm LD_LIBRARY_PATH so baseline and patched libraries never mix.
   Supports both official `-x 1` (`--cpu-threads 1`) and matched-CPU-thread
   (`--cpu-threads match`) protocols, plus optional `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=Resize`
   ablation and CPU control blocks.
2. `--worker`:
   Runs a single unprofiled timing block (`enable_profiling=False`), recording
   loaded `.so` SHA-256 via `/proc/self/maps`, CPU frequency and loadavg before/after,
   output finiteness sanity check, and per-iteration latencies (ms).
3. `--profile`:
   Runs an independent node-assignment and fallback attribution session
   (`enable_profiling=True`) for one arm (attribution only; never used for E2E timing).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

EXPECTED_MODEL_SHA = "4f9a9508e61f43eec4ccdf33be9624c93284f48127b86b0b9de349f24804e939"
BJT = timezone(timedelta(hours=8))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_cpu_freqs() -> dict[str, str]:
    freqs: dict[str, str] = {}
    root = Path("/sys/devices/system/cpu")
    if root.exists():
        for p in sorted(root.glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
            try:
                freqs[p.parent.parent.name] = p.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                pass
    return freqs


def read_loadavg() -> str:
    p = Path("/proc/loadavg")
    try:
        return p.read_text(encoding="utf-8", errors="ignore").strip() if p.exists() else ""
    except Exception:
        return ""


def loaded_runtime_libs() -> dict[str, str]:
    maps_path = Path("/proc/self/maps")
    if not maps_path.exists():
        return {}
    keywords = ("libonnxruntime", "libspacemit", "libspert", "libspine")
    found: dict[str, str] = {}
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
            found[path] = sha256_file(p) if p.exists() else "missing"
    return found


def summarize_samples(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0,
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def _create_session(
    model_path: Path,
    *,
    provider: str,
    cpu_threads: int,
    ep_threads: int,
    ep_backend: str,
    ep_lib: str | None,
    disable_op_filter: str | None,
    enable_profiling: bool,
    profile_prefix: Path | None = None,
) -> tuple[Any, dict[str, str]]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = cpu_threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    so.enable_profiling = enable_profiling
    if enable_profiling and profile_prefix is not None:
        so.profile_file_prefix = str(profile_prefix)

    ep_opts: dict[str, str] = {}
    if provider == "cpu":
        return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"]), ep_opts

    lib = ep_lib or os.environ.get("SPACEMIT_EP_LIB")
    if not lib:
        raise RuntimeError("Missing --ep-lib / SPACEMIT_EP_LIB")
    ort.register_execution_provider_library("spacemit_ep", lib)
    devices = [d for d in ort.get_ep_devices() if d.ep_name == "SpacemiTExecutionProvider"]
    if not devices:
        raise RuntimeError(f"No SpacemiTExecutionProvider registered from {lib}")
    so.add_session_config_entry("session.qdqisint8allowed", "1")
    so.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    ep_opts = {
        "SPACEMIT_EP_IMPL_BACKEND": ep_backend,
        "SPACEMIT_EP_INTRA_THREAD_NUM": str(ep_threads),
    }
    if disable_op_filter:
        ep_opts["SPACEMIT_EP_DISABLE_OP_TYPE_FILTER"] = disable_op_filter
    so.add_provider_for_devices(devices[:1], ep_opts)
    return ort.InferenceSession(str(model_path), sess_options=so), ep_opts


def run_worker_mode(args: argparse.Namespace) -> None:
    model_sha = sha256_file(args.model)
    if not args.skip_model_sha_check and model_sha != EXPECTED_MODEL_SHA:
        raise RuntimeError(f"Model SHA mismatch: {model_sha} != {EXPECTED_MODEL_SHA}")

    cpu_threads = args.ep_threads_worker if args.cpu_threads == "match" else int(args.cpu_threads)
    sess, ep_opts = _create_session(
        args.model,
        provider=args.provider,
        cpu_threads=cpu_threads,
        ep_threads=args.ep_threads_worker,
        ep_backend=args.ep_backend,
        ep_lib=args.ep_lib,
        disable_op_filter=args.disable_op_filter,
        enable_profiling=False,
    )

    arr = np.load(args.input_npy)
    input_sha = sha256_file(args.input_npy)
    libs = loaded_runtime_libs()

    for _ in range(args.warmup):
        sess.run(["keypoints", "descriptors", "kpt_scores"], {"image": arr})

    freq_before = read_cpu_freqs()
    load_before = read_loadavg()
    t0_wall = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00")

    raw_ms: list[float] = []
    out = None
    for _ in range(args.iters):
        t0 = time.perf_counter_ns()
        out = sess.run(["keypoints", "descriptors", "kpt_scores"], {"image": arr})
        t1 = time.perf_counter_ns()
        raw_ms.append((t1 - t0) / 1e6)

    freq_after = read_cpu_freqs()
    load_after = read_loadavg()
    out_ok = bool(out is not None and all(np.isfinite(x).all() for x in out) and out[0].shape == (1, 512, 2))

    rec: dict[str, Any] = {
        "arm": args.arm,
        "provider": args.provider,
        "cpu_threads": cpu_threads,
        "ep_threads": args.ep_threads_worker,
        "ep_lib": args.ep_lib,
        "ep_options": ep_opts,
        "timestamp_bjt": t0_wall,
        "model_sha256": model_sha,
        "input_sha256": input_sha,
        "warmup": args.warmup,
        "iters": args.iters,
        "profiling_enabled": False,
        "output_sanity_ok": out_ok,
        "loaded_runtime_libs": libs,
        "loadavg_before": load_before,
        "loadavg_after": load_after,
        "cpu_freq_before_khz": freq_before,
        "cpu_freq_after_khz": freq_after,
        "raw_ms": raw_ms,
        "block_p50_ms": float(np.median(raw_ms)),
        "block_min_ms": float(np.min(raw_ms)),
        "block_max_ms": float(np.max(raw_ms)),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")


def _summarize_profile_json(profile_path: Path) -> dict[str, Any]:
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    by_provider_nodes: dict[str, Counter[str]] = defaultdict(Counter)
    node_durs: dict[str, list[float]] = defaultdict(list)
    node_meta: dict[str, dict[str, Any]] = {}
    model_runs_us: list[float] = []

    for ev in events:
        if ev.get("cat") == "Session" and ev.get("name") == "model_run":
            model_runs_us.append(float(ev.get("dur", 0.0)))
        if ev.get("cat") != "Node":
            continue
        dur = float(ev.get("dur", 0.0))
        ev_args = ev.get("args", {})
        prov = str(ev_args.get("provider", "unknown"))
        op_name = str(ev_args.get("op_name", "unknown"))
        name = str(ev.get("name", ""))
        node_key = name[: -len("_kernel_time")] if name.endswith("_kernel_time") else name
        by_provider_nodes[prov][op_name] += 1
        node_durs[node_key].append(dur)
        node_meta[node_key] = {"provider": prov, "op_name": op_name}

    num_runs = max(1, len(model_runs_us))
    per_run_nodes = []
    for k, vals in node_durs.items():
        steady = vals[1:] if len(vals) > 2 else vals
        per_run_nodes.append(
            {
                "node": k,
                "op_name": node_meta[k]["op_name"],
                "provider": node_meta[k]["provider"],
                "steady_median_ms": round(float(np.median(steady)) / 1000.0, 4),
                "all_median_ms": round(float(np.median(vals)) / 1000.0, 4),
                "count": len(vals),
            }
        )
    per_run_nodes.sort(key=lambda x: x["steady_median_ms"], reverse=True)

    ep_nodes = [n for n in per_run_nodes if "SpacemiT" in n["provider"]]
    cpu_nodes = [n for n in per_run_nodes if n["provider"] == "CPUExecutionProvider"]
    resize_cpu = [n for n in cpu_nodes if n["op_name"] == "Resize"]
    cast_cpu = [n for n in cpu_nodes if n["op_name"] == "Cast"]

    return {
        "profile_file": str(profile_path),
        "profiled_runs": len(model_runs_us),
        "ep_partition_count": len(ep_nodes),
        "cpu_node_count": len(cpu_nodes),
        "cpu_resize_count": len(resize_cpu),
        "cpu_cast_count": len(cast_cpu),
        "cpu_resize_steady_ms_sum": round(sum(n["steady_median_ms"] for n in resize_cpu), 4),
        "cpu_cast_steady_ms_sum": round(sum(n["steady_median_ms"] for n in cast_cpu), 4),
        "cpu_total_steady_ms_sum": round(sum(n["steady_median_ms"] for n in cpu_nodes), 4),
        "ep_total_steady_ms_sum": round(sum(n["steady_median_ms"] for n in ep_nodes), 4),
        "provider_node_exec_counts_per_run": {
            prov: {op: cnt // num_runs for op, cnt in c.most_common()} for prov, c in by_provider_nodes.items()
        },
        "ep_partitions": ep_nodes,
        "cpu_nodes": cpu_nodes,
    }


def run_profile_mode(args: argparse.Namespace) -> None:
    model_sha = sha256_file(args.model)
    if not args.skip_model_sha_check and model_sha != EXPECTED_MODEL_SHA:
        raise RuntimeError(f"Model SHA mismatch: {model_sha} != {EXPECTED_MODEL_SHA}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arm_name = args.arm or f"profile_t{args.ep_threads_worker}"
    cpu_threads = args.ep_threads_worker if args.cpu_threads == "match" else int(args.cpu_threads)
    sess, ep_opts = _create_session(
        args.model,
        provider=args.provider,
        cpu_threads=cpu_threads,
        ep_threads=args.ep_threads_worker,
        ep_backend=args.ep_backend,
        ep_lib=args.ep_lib,
        disable_op_filter=args.disable_op_filter,
        enable_profiling=True,
        profile_prefix=args.out_dir / f"{arm_name}_prof",
    )
    arr = np.load(args.input_npy)
    for _ in range(args.profile_runs):
        sess.run(["keypoints", "descriptors", "kpt_scores"], {"image": arr})
    prof_file = Path(sess.end_profiling())
    summary = _summarize_profile_json(prof_file)
    report = {
        "arm": arm_name,
        "note": "Independent profiling for node assignment/attribution only; never used for official E2E timing.",
        "cpu_threads": cpu_threads,
        "ep_threads": args.ep_threads_worker,
        "ep_lib": args.ep_lib,
        "ep_options": ep_opts,
        "model_sha256": model_sha,
        "input_sha256": sha256_file(args.input_npy),
        "loaded_runtime_libs": loaded_runtime_libs(),
        "profile_summary": summary,
    }
    (args.out_dir / f"{arm_name}_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[PROFILE] {arm_name}: ep_parts={summary['ep_partition_count']}, "
        f"cpu_nodes={summary['cpu_node_count']} (Resize={summary['cpu_resize_count']}, Cast={summary['cpu_cast_count']}), "
        f"cpu_ms={summary['cpu_total_steady_ms_sum']}, ep_ms={summary['ep_total_steady_ms_sum']}"
    )


def _spawn_worker(
    args: argparse.Namespace,
    *,
    arm: str,
    provider: str,
    ep_threads: int,
    ld_path: str | None,
    ep_lib: str | None,
    disable_op_filter: str | None,
    out_json: Path,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    if ld_path is not None:
        env["LD_LIBRARY_PATH"] = ld_path
    if ep_lib:
        env["SPACEMIT_EP_LIB"] = ep_lib
    else:
        env.pop("SPACEMIT_EP_LIB", None)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--arm",
        arm,
        "--provider",
        provider,
        "--ep-threads-worker",
        str(ep_threads),
        "--cpu-threads",
        str(args.cpu_threads),
        "--ep-backend",
        args.ep_backend,
        "--model",
        str(args.model),
        "--input-npy",
        str(args.input_npy),
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
        "--out-json",
        str(out_json),
    ]
    if ep_lib:
        cmd += ["--ep-lib", ep_lib]
    if disable_op_filter:
        cmd += ["--disable-op-filter", disable_op_filter]
    if args.skip_model_sha_check:
        cmd += ["--skip-model-sha-check"]

    subprocess.run(cmd, env=env, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_orchestrator_mode(args: argparse.Namespace) -> None:
    if not args.baseline_ep_lib or not args.patched_ep_lib:
        raise RuntimeError("Orchestrator mode requires --baseline-ep-lib and --patched-ep-lib")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overall: dict[str, Any] = {}
    tag_prefix = "x1_" if str(args.cpu_threads) == "1" else ""

    for ep_threads in args.ep_threads:
        tdir = args.out_dir / f"t{ep_threads}"
        tdir.mkdir(parents=True, exist_ok=True)

        arm_specs: dict[str, tuple[str, str | None, str | None, str | None]] = {
            "baseline_ep": ("spacemit", args.baseline_ld_path, args.baseline_ep_lib, None),
            "patched_ep": ("spacemit", args.patched_ld_path, args.patched_ep_lib, None),
            "patched_ep_no_resize": (
                "spacemit",
                args.patched_ld_path,
                args.patched_ep_lib,
                args.disable_op_filter or "Resize",
            ),
            "cpu": ("cpu", args.baseline_ld_path, None, None),
        }

        samples: dict[str, list[float]] = {k: [] for k in arm_specs}
        rows: list[list[Any]] = []
        block_recs: list[dict[str, Any]] = []
        deltas: list[float] = []
        ratios: list[float] = []

        print(
            f"\n=== Interleaved Main Suite t{ep_threads} (cpu_threads={args.cpu_threads}, "
            f"{args.blocks} AB/BA blocks x {args.iters} iters) ==="
        )
        for blk in range(args.blocks):
            order = ["baseline_ep", "patched_ep"] if blk % 2 == 0 else ["patched_ep", "baseline_ep"]
            blk_d: dict[str, Any] = {}
            for pos, k in enumerate(order):
                prov, ld, eplib, filt = arm_specs[k]
                rec = _spawn_worker(
                    args,
                    arm=f"{k}_{tag_prefix}t{ep_threads}",
                    provider=prov,
                    ep_threads=ep_threads,
                    ld_path=ld,
                    ep_lib=eplib,
                    disable_op_filter=filt,
                    out_json=tdir / f"main_blk{blk:02d}_pos{pos}_{k}.json",
                )
                blk_d[k] = rec
                samples[k].extend(rec["raw_ms"])
                for it_idx, ms in enumerate(rec["raw_ms"]):
                    rows.append(["main", ep_threads, blk, pos, k, it_idx, round(ms, 4), rec["loadavg_before"]])
                if args.sleep_sec > 0:
                    time.sleep(args.sleep_sec)
            bm = blk_d["baseline_ep"]["block_p50_ms"]
            pm = blk_d["patched_ep"]["block_p50_ms"]
            deltas.append(bm - pm)
            ratios.append(bm / pm)
            block_recs.append(
                {
                    "block": blk,
                    "order": order,
                    "baseline_p50_ms": round(bm, 4),
                    "patched_p50_ms": round(pm, 4),
                    "delta_ms": round(bm - pm, 4),
                    "speedup": round(bm / pm, 4),
                }
            )
            print(
                f"  [t{ep_threads} blk {blk:02d} {'->'.join(order)}] "
                f"base={bm:.2f} ms, patched={pm:.2f} ms, delta=-{bm - pm:.2f} ms ({bm / pm:.3f}x)"
            )

        if args.include_cpu_ctrl and args.ctrl_blocks > 0:
            ctrl_order_base = ["cpu", "patched_ep_no_resize", "patched_ep"]
            for blk in range(args.ctrl_blocks):
                shift = blk % len(ctrl_order_base)
                order = ctrl_order_base[shift:] + ctrl_order_base[:shift]
                for pos, k in enumerate(order):
                    prov, ld, eplib, filt = arm_specs[k]
                    rec = _spawn_worker(
                        args,
                        arm=f"{k}_{tag_prefix}t{ep_threads}",
                        provider=prov,
                        ep_threads=ep_threads,
                        ld_path=ld,
                        ep_lib=eplib,
                        disable_op_filter=filt,
                        out_json=tdir / f"ctrl_blk{blk:02d}_pos{pos}_{k}.json",
                    )
                    if k in ("cpu", "patched_ep_no_resize"):
                        samples[k].extend(rec["raw_ms"])
                    for it_idx, ms in enumerate(rec["raw_ms"]):
                        rows.append(["ctrl", ep_threads, blk, pos, k, it_idx, round(ms, 4), rec["loadavg_before"]])
                    if args.sleep_sec > 0:
                        time.sleep(args.sleep_sec)
        elif args.ablation_blocks > 0:
            for blk in range(args.ablation_blocks):
                prov, ld, eplib, filt = arm_specs["patched_ep_no_resize"]
                rec = _spawn_worker(
                    args,
                    arm=f"patched_ep_no_resize_{tag_prefix}t{ep_threads}",
                    provider=prov,
                    ep_threads=ep_threads,
                    ld_path=ld,
                    ep_lib=eplib,
                    disable_op_filter=filt,
                    out_json=tdir / f"ablation_blk{blk:02d}.json",
                )
                samples["patched_ep_no_resize"].extend(rec["raw_ms"])
                for it_idx, ms in enumerate(rec["raw_ms"]):
                    rows.append(
                        ["ablation", ep_threads, blk, 0, "patched_ep_no_resize", it_idx, round(ms, 4), rec["loadavg_before"]]
                    )
                if args.sleep_sec > 0:
                    time.sleep(args.sleep_sec)

        csv_path = tdir / f"raw_samples_{tag_prefix}t{ep_threads}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["suite", "ep_threads", "block", "pos", "arm", "iter", "latency_ms", "loadavg_before"])
            w.writerows(rows)

        bs = summarize_samples(samples["baseline_ep"])
        ps = summarize_samples(samples["patched_ep"])
        summary: dict[str, Any] = {
            "cpu_threads": ep_threads if args.cpu_threads == "match" else int(args.cpu_threads),
            "ep_threads": ep_threads,
            "timestamp_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
            "profiling_enabled": False,
            "baseline_ep": bs,
            "patched_ep": ps,
            "p50_delta_ms": round(bs["p50_ms"] - ps["p50_ms"], 4),
            "p50_reduction_pct": round((bs["p50_ms"] - ps["p50_ms"]) / bs["p50_ms"] * 100.0, 2),
            "p50_speedup_vs_baseline": round(bs["p50_ms"] / ps["p50_ms"], 4),
            "paired_block_median_delta_ms": round(float(np.median(deltas)), 4),
            "paired_block_min_delta_ms": round(float(np.min(deltas)), 4),
            "paired_block_max_delta_ms": round(float(np.max(deltas)), 4),
            "paired_block_median_speedup": round(float(np.median(ratios)), 4),
            "all_blocks_faster": bool(all(d > 0 for d in deltas)),
            "blocks": block_recs,
        }
        if samples["patched_ep_no_resize"]:
            ns = summarize_samples(samples["patched_ep_no_resize"])
            summary["patched_ep_disable_resize"] = ns
            summary["p50_speedup_vs_disable_resize"] = round(ns["p50_ms"] / ps["p50_ms"], 4)
        if samples["cpu"]:
            cs = summarize_samples(samples["cpu"])
            summary["cpu"] = cs
            summary["p50_speedup_vs_cpu"] = round(cs["p50_ms"] / ps["p50_ms"], 4)

        (tdir / f"timing_summary_{tag_prefix}t{ep_threads}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        overall[f"t{ep_threads}"] = summary

    (args.out_dir / f"timing_summary_{tag_prefix}all.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")
    print(f"\n[OK] Interleaved timing complete. Summaries written to {args.out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="ALIKED-T16 AB/BA interleaved timing & profiling tool.")
    ap.add_argument("--worker", action="store_true", help="Internal single-block unprofiled worker mode")
    ap.add_argument("--profile", action="store_true", help="Independent node-assignment profiling mode")

    ap.add_argument("--model", type=Path, required=True, help="Path to aliked.onnx")
    ap.add_argument("--input-npy", type=Path, required=True, help="Path to fixed input .npy (e.g. test_case_2/input_0.npy)")
    ap.add_argument("--ep-backend", default="default")
    ap.add_argument("--cpu-threads", default="1", help="ORT intra_op_num_threads: integer (e.g. 1) or 'match'")
    ap.add_argument("--disable-op-filter", default=None, help="Optional SPACEMIT_EP_DISABLE_OP_TYPE_FILTER (e.g. Resize)")
    ap.add_argument("--skip-model-sha-check", action="store_true")

    # Orchestrator options
    ap.add_argument("--ep-threads", type=int, nargs="+", default=[8, 4], help="EP thread counts to benchmark")
    ap.add_argument("--baseline-ep-lib", default=None)
    ap.add_argument("--patched-ep-lib", default=None)
    ap.add_argument("--baseline-ld-path", default=None)
    ap.add_argument("--patched-ld-path", default=None)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--ablation-blocks", type=int, default=3)
    ap.add_argument("--include-cpu-ctrl", action="store_true")
    ap.add_argument("--ctrl-blocks", type=int, default=4)
    ap.add_argument("--sleep-sec", type=float, default=0.3)
    ap.add_argument("--out-dir", type=Path, default=None)

    # Worker / profile options
    ap.add_argument("--arm", default=None)
    ap.add_argument("--provider", choices=["cpu", "spacemit"], default="spacemit")
    ap.add_argument("--ep-threads-worker", type=int, default=8)
    ap.add_argument("--ep-lib", default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--profile-runs", type=int, default=6)

    args = ap.parse_args()
    if args.worker:
        if not args.arm or not args.out_json:
            raise RuntimeError("--worker requires --arm and --out-json")
        run_worker_mode(args)
    elif args.profile:
        if not args.out_dir:
            raise RuntimeError("--profile requires --out-dir")
        run_profile_mode(args)
    else:
        if not args.out_dir:
            raise RuntimeError("Orchestrator mode requires --out-dir")
        run_orchestrator_mode(args)


if __name__ == "__main__":
    main()
