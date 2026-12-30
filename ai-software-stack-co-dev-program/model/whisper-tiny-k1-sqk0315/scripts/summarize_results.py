#!/usr/bin/env python3
"""Render markdown tables from the raw result files (host-side convenience)."""
from __future__ import annotations
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

def read_csv(p):
    with open(p) as f: return list(csv.DictReader(f))

def fnum(x, nd=1):
    return f"{float(x):.{nd}f}"

def eval_table():
    ev = json.loads((RES / "eval.json").read_text())["results"]
    clips = []
    for r in ev:
        if r["id"] not in clips: clips.append(r["id"])
    out = ["| 音频 | 时长 s | 参考 tokens | CPU 逐 token | EP 基线逐 token | EP 基线 CER | EP+Erf 逐 token | EP+Erf CER |",
           "| --- | ---: | ---: | --- | --- | ---: | --- | ---: |"]
    for clip in clips:
        cpu = next(r for r in ev if r["id"] == clip and r["config"] == "cpu")
        ep = next(r for r in ev if r["id"] == clip and r["config"] == "ep")
        erf = next(r for r in ev if r["id"] == clip and r["config"] == "ep_erf_filter")
        def tok(r): return "是" if all(c["tokens_exact"] for c in r["comparison"]["chunks"]) else "否"
        ref_tokens = sum(c["ref_num_tokens"] for c in ep["comparison"]["chunks"])
        out.append(f"| {clip} | {cpu['duration_s']:.2f} | {ref_tokens} | {tok(cpu)} | {tok(ep)} | {ep['comparison']['cer']*100:.2f}% | {tok(erf)} | {erf['comparison']['cer']*100:.2f}% |")
    return "\n".join(out)

def speed_table(csv_name, threads="4"):
    rows = read_csv(RES / csv_name)
    clips = []
    for r in rows:
        if r["clip"] not in clips: clips.append(r["clip"])
    out = ["| 音频 | 配置 | 总耗时中位数 ms (min–max) | 编码器中位数 ms | 解码器中位数 ms | 前端中位数 ms | RTF | 相对 CPU 4T |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for clip in clips:
        base = float(next(r for r in rows if r["clip"] == clip and r["config"] == "cpu" and r["threads"] == threads)["total_ms_median"])
        for cfg in ("cpu", "ep", "ep_erf"):
            r = next(r for r in rows if r["clip"] == clip and r["config"] == cfg and r["threads"] == threads)
            sp = base / float(r["total_ms_median"])
            out.append(f"| {clip} | {cfg} | {fnum(r['total_ms_median'])} ({fnum(r['total_ms_min'])}–{fnum(r['total_ms_max'])}) | "
                       f"{fnum(r['encoder_ms_median'])} | {fnum(r['decoder_ms_median'])} | {fnum(r['frontend_ms_median'])} | "
                       f"{float(r['rtf_median']):.3f} | {sp:.2f}x |")
    return "\n".join(out)

def sweep_table():
    rows = read_csv(RES / "bench_sweep_summary.csv")
    out = ["| 配置 | 线程 | 总耗时中位数 ms | 编码器 ms | 解码器 ms | RTF |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for cfg in ("cpu", "ep", "ep_erf"):
        for thr in ("1", "2", "4", "8"):
            r = next((x for x in rows if x["config"] == cfg and x["threads"] == thr), None)
            if not r: continue
            out.append(f"| {cfg} | {thr} | {fnum(r['total_ms_median'])} | {fnum(r['encoder_ms_median'])} | {fnum(r['decoder_ms_median'])} | {float(r['rtf_median']):.3f} |")
    return "\n".join(out)

def precision_table():
    p = RES / "precision_isolation.json"
    if not p.exists(): return ""
    d = json.loads(p.read_text())
    out = ["| 从 EP 排除的 op type | 编码器 max abs | mean abs | cosine | 相对 L2 | 编码器耗时 ms |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for c in d["cases"]:
        out.append(f"| {c['excluded_op_type'] or '无（EP 基线）'} | {c['max_abs']:.4g} | {c['mean_abs']:.5g} | {c['cosine']:.6f} | {c['relative_l2']:.4f} | {c['encoder_ms']:.0f} |")
    return "\n".join(out)

if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "eval"): print("## EVAL\n" + eval_table())
    if which in ("all", "allclips") and (RES / "bench_all_summary.csv").exists(): print("## ALL\n" + speed_table("bench_all_summary.csv"))
    if which in ("all", "sweep"): print("## SWEEP\n" + sweep_table())
    if which in ("all", "precision") and (RES / "precision_isolation.json").exists(): print("## PRECISION\n" + precision_table())
