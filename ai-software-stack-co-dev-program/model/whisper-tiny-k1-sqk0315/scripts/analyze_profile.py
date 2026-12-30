#!/usr/bin/env python3
"""Summarize ORT profile JSON by execution provider and op type."""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

def analyze(path):
    events = json.loads(Path(path).read_text())
    by_provider = defaultdict(lambda: {"nodes": 0, "total_us": 0.0})
    by_op = defaultdict(lambda: {"nodes": 0, "total_us": 0.0})
    for e in events:
        if e.get("cat") != "Node":
            continue
        args = e.get("args", {})
        prov = args.get("provider", "unknown")
        op = args.get("op_name", "unknown")
        dur = float(e.get("dur", 0))
        by_provider[prov]["nodes"] += 1
        by_provider[prov]["total_us"] += dur
        key = f"{prov}::{op}"
        by_op[key]["nodes"] += 1
        by_op[key]["total_us"] += dur
    return {
        "file": str(path),
        "by_provider": {k: {"nodes": v["nodes"], "total_ms": round(v["total_us"] / 1000.0, 3)} for k, v in by_provider.items()},
        "by_provider_op": {k: {"nodes": v["nodes"], "total_ms": round(v["total_us"] / 1000.0, 3)} for k, v in sorted(by_op.items(), key=lambda kv: -kv[1]["total_us"])},
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = [analyze(p) for p in args.paths]
    for r in out:
        print("==", Path(r["file"]).name)
        for prov, v in r["by_provider"].items():
            print(f"  {prov:28s} nodes={v['nodes']:3d} total={v['total_ms']:.2f} ms")
        for k, v in list(r["by_provider_op"].items())[:12]:
            print(f"    {k:65s} n={v['nodes']:3d} {v['total_ms']:.3f} ms")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
