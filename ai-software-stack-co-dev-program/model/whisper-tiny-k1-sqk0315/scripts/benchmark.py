#!/usr/bin/env python3
"""Repeated end-to-end benchmark: CPU vs EP vs EP+Erf-filter on K1.

Times are wall-clock per full request after the sessions are created. Each
request re-reads the WAV and recomputes the log-mel frontend, so the numbers
include frontend + encoder + greedy decoder. Session creation time is recorded
separately and excluded from per-request timings.
"""
from __future__ import annotations
import argparse, csv, gc, json, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_whisper import WhisperSessions, run_file  # noqa: E402

CONFIGS = {
    "cpu": ("cpu", None),
    "ep": ("ep", None),
    "ep_erf": ("ep", {"SPACEMIT_EP_DISABLE_OP_TYPE_FILTER": "Erf"}),
}

def summarize(rows, key):
    vals = [r[key] for r in rows]
    vals = [v for v in vals if v is not None]
    if not vals: return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals), "n": len(vals)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "audio" / "manifest.json"))
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "whisper-tiny"))
    ap.add_argument("--clips", default="", help="comma-separated clip ids; default all")
    ap.add_argument("--backends", default="cpu,ep,ep_erf")
    ap.add_argument("--threads", default="4", help="comma-separated thread counts")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out-prefix", default=str(ROOT / "results" / "bench"))
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    items = manifest["items"]
    if args.clips:
        wanted = set(args.clips.split(","))
        items = [x for x in items if x["id"] in wanted]
    threads_list = [int(x) for x in args.threads.split(",")]
    out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model_dir": args.model_dir,
           "runs": [], "session_init_ms": {}}
    raw_path = Path(args.out_prefix + "_raw.json")
    for cfg_name in args.backends.split(","):
        if cfg_name not in CONFIGS:
            raise SystemExit(f"unknown backend {cfg_name}")
        backend, extra = CONFIGS[cfg_name]
        for threads in threads_list:
            key = f"{cfg_name}_t{threads}"
            t0 = time.perf_counter()
            sessions = WhisperSessions(Path(args.model_dir), backend, threads,
                                       extra_ep_options=extra, dense_accuracy_level=0)
            init_ms = (time.perf_counter() - t0) * 1000.0
            out["session_init_ms"][key] = init_ms
            print(f"[{key}] session init {init_ms:.0f} ms", flush=True)
            for item in items:
                # Warmup (not recorded).
                for _ in range(args.warmup):
                    run_file(item["path"], item["lang"], backend, threads, Path(args.model_dir),
                             sessions=sessions, extra_ep_options=extra, dense_accuracy_level=0)
                for rep in range(args.repeats):
                    r = run_file(item["path"], item["lang"], backend, threads, Path(args.model_dir),
                                 sessions=sessions, extra_ep_options=extra, dense_accuracy_level=0)
                    encoder = sum(c["encoder_ms"] or 0.0 for c in r["chunks"])
                    decoder = sum(c["decoder_total_ms"] or 0.0 for c in r["chunks"])
                    frontend = sum(c["frontend_ms"] or 0.0 for c in r["chunks"])
                    row = {
                        "config": cfg_name, "backend": backend, "extra_ep_options": extra or {},
                        "threads": threads, "clip": item["id"], "lang": item["lang"],
                        "repeat": rep, "duration_s": r["audio_duration_s"],
                        "num_chunks": len(r["chunks"]),
                        "num_tokens": sum(c["num_tokens"] for c in r["chunks"]),
                        "frontend_ms": frontend, "encoder_ms": encoder,
                        "decoder_ms": decoder, "total_ms": r["total_ms"], "rtf": r["rtf"],
                        "tokens": [t for c in r["chunks"] for t in c["tokens"]],
                        "text": r["text"],
                    }
                    out["runs"].append(row)
                    print(f"  {item['id']:8s} rep{rep} total={r['total_ms']:.1f}ms "
                          f"enc={encoder:.1f} dec={decoder:.1f} rtf={r['rtf']:.3f}", flush=True)
            del sessions
            gc.collect()
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    # Summary CSV.
    summary_rows = []
    groups = {}
    for r in out["runs"]:
        groups.setdefault((r["config"], r["threads"], r["clip"]), []).append(r)
    for (cfg, thr, clip), rows in groups.items():
        rec = {"config": cfg, "threads": thr, "clip": clip, "n": len(rows),
               "duration_s": rows[0]["duration_s"], "num_chunks": rows[0]["num_chunks"],
               "num_tokens": rows[0]["num_tokens"]}
        for key in ("frontend_ms", "encoder_ms", "decoder_ms", "total_ms", "rtf"):
            s = summarize(rows, key)
            rec[f"{key}_median"] = s["median"]; rec[f"{key}_min"] = s["min"]; rec[f"{key}_max"] = s["max"]
        summary_rows.append(rec)
    summary_doc = {k: v for k, v in out.items() if k != "runs"}
    summary_doc["summary"] = summary_rows
    Path(args.out_prefix + "_summary.json").write_text(
        json.dumps(summary_doc, ensure_ascii=False, indent=2))
    with open(args.out_prefix + "_raw.csv", "w", newline="") as f:
        fields = ["config", "threads", "clip", "repeat", "duration_s", "num_chunks", "num_tokens",
                  "frontend_ms", "encoder_ms", "decoder_ms", "total_ms", "rtf"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out["runs"]:
            w.writerow({k: r[k] for k in fields})
    with open(args.out_prefix + "_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    # Keep raw JSON small: omit full text per repeat? It is useful for verification; keep one copy per config/clip.
    compact = {k: v for k, v in out.items() if k != "runs"}
    compact["runs"] = [{k: v for k, v in r.items() if k not in ("text", "tokens")} for r in out["runs"]]
    raw_path.write_text(json.dumps(compact, ensure_ascii=False, indent=2))
    print("wrote", args.out_prefix + "_summary.csv")

if __name__ == "__main__":
    main()
