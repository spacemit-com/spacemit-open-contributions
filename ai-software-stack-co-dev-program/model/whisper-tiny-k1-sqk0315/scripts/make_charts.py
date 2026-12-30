#!/usr/bin/env python3
"""Create report charts from benchmark/eval results (run on the host)."""
from __future__ import annotations
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "charts"
OUT.mkdir(exist_ok=True)
COLORS = {"cpu": "#4c72b0", "ep": "#dd8452", "ep_erf": "#55a868"}
LABELS = {"cpu": "ORT CPU", "ep": "EP baseline (L0)", "ep_erf": "EP + Erf filter"}

def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def plot_thread_scaling():
    rows = read_csv(RES / "bench_sweep_summary.csv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for cfg in ("cpu", "ep", "ep_erf"):
        pts = []
        for r in rows:
            if r["config"] != cfg: continue
            thr = int(r["threads"])
            if cfg.startswith("ep") and thr > 4: continue  # clamped to 4 CC cores
            pts.append((thr, float(r["total_ms_median"])))
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=COLORS[cfg], label=LABELS[cfg])
    ax.set_xlabel("Threads / EP workers"); ax.set_ylabel("End-to-end latency (ms)")
    ax.set_title("Whisper tiny on K1 (jfk, median of 3); EP workers clamp at 4")
    ax.set_xticks([1, 2, 4, 8]); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "thread_scaling.png", dpi=150); plt.close(fig)

def plot_stage_breakdown():
    rows = read_csv(RES / "bench_sweep_summary.csv")
    cfgs = ["cpu", "ep", "ep_erf"]
    stage = {"frontend": [], "encoder": [], "decoder": []}
    for cfg in cfgs:
        r = next(x for x in rows if x["config"] == cfg and x["threads"] == "4")
        for s in stage:
            stage[s].append(float(r[f"{s}_ms_median"]))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bottom = [0, 0, 0]
    for s, color in (("frontend", "#999999"), ("encoder", "#4c72b0"), ("decoder", "#dd8452")):
        ax.bar([LABELS[c] for c in cfgs], stage[s], bottom=bottom, label=s, color=color)
        bottom = [a + b for a, b in zip(bottom, stage[s])]
    ax.set_ylabel("Latency (ms)"); ax.set_title("Stage breakdown on K1, jfk, 4 threads (median)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "stage_breakdown.png", dpi=150); plt.close(fig)

def plot_accuracy():
    ev = json.loads((RES / "eval.json").read_text())["results"]
    clips = []
    for r in ev:
        if r["id"] not in clips: clips.append(r["id"])
    series = {"ep": [], "ep_erf_filter": []}
    for clip in clips:
        for cfg in series:
            row = next(r for r in ev if r["id"] == clip and r["config"] == cfg)
            series[cfg].append(row["comparison"]["cer"] * 100)
    x = range(len(clips)); width = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar([i - width/2 for i in x], series["ep"], width, label=LABELS["ep"], color=COLORS["ep"])
    ax.bar([i + width/2 for i in x], series["ep_erf_filter"], width, label=LABELS["ep_erf"], color=COLORS["ep_erf"])
    ax.set_xticks(list(x)); ax.set_xticklabels(clips)
    ax.set_ylabel("Character error rate vs reference (%)")
    ax.set_title("Accuracy on K1 (ORT CPU = 0% on all clips)")
    ax.legend(); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    fig.savefig(OUT / "accuracy_cer.png", dpi=150); plt.close(fig)

def plot_all_clips():
    path = RES / "bench_all_summary.csv"
    if not path.exists(): return
    rows = read_csv(path)
    clips = []
    for r in rows:
        if r["clip"] not in clips: clips.append(r["clip"])
    cfgs = ["cpu", "ep", "ep_erf"]
    import numpy as np
    x = np.arange(len(clips)); width = 0.27
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, cfg in enumerate(cfgs):
        vals = []
        for clip in clips:
            r = next(x for x in rows if x["config"] == cfg and x["clip"] == clip and x["threads"] == "4")
            vals.append(float(r["total_ms_median"]))
        ax.bar(x + (i - 1) * width, vals, width, label=LABELS[cfg], color=COLORS[cfg])
    ax.set_xticks(x); ax.set_xticklabels(clips); ax.set_ylabel("End-to-end latency (ms)")
    ax.set_title("All clips on K1, 4 threads (median of 3; long_zh = 2 chunks)")
    ax.legend(); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    fig.savefig(OUT / "all_clips.png", dpi=150); plt.close(fig)

if __name__ == "__main__":
    plot_thread_scaling(); plot_stage_breakdown(); plot_accuracy(); plot_all_clips()
    print("charts written to", OUT)
