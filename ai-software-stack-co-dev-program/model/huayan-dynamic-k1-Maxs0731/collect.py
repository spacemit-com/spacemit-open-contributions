"""Reduce K1 run directories to auditable rows and unique FP32 tensors."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

MODES = ("cpu", "ep", "fixed")
BASIC = "ABASALA"
EXTRA = "abcdefghijklmnopqrst"


def plan(quick):
    for m in MODES:
        yield "isolated_" + m, m, 1, 0, 2, "A"
    if quick:
        return
    for m in MODES:
        yield m + "4", m, 4, 1, 3, BASIC
    for m in reversed(MODES):
        yield "repeat_" + m, m, 4, 1, 7, BASIC
    for m in MODES[1:]:
        yield "trace_" + m, m, 4, 0, 1, "ABA"
    for m in MODES:
        yield "tap_" + m, m, 4, 0, 1, BASIC
        yield "held_" + m, m, 4, 0, 1, EXTRA
        yield "ht_" + m, m, 4, 0, 1, EXTRA


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def trace(folder, batch, mode, writer):
    path, = folder.glob("ort*.json")
    events = json.loads(path.read_text(encoding="utf-8"))
    runs = [e for e in events if e["name"] == "model_run"]
    require(len(runs) == 3, "expected an ABA trace")
    for e in events:
        args = e.get("args", {})
        if "provider" not in args:
            continue
        step, = [i for i, r in enumerate(runs) if r["ts"] <= e["ts"] < r["ts"] + r["dur"]]
        writer.writerow([batch, mode, step, args["provider"], args["op_name"],
                         e["name"], e["ts"], e["dur"]])


def collect(out, roots, quick=False):
    out.mkdir()
    records, sessions, arrays = [], [], {}
    with gzip.open(out / "events.csv.gz", "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("batch mode step provider op node ts_us dur_us".split())
        for batch, root in enumerate(roots, 1):
            for name, mode, threads, warm, repeats, order in plan(quick):
                folder = root / name
                log = (root / (name + ".log")).read_text(encoding="utf-8").splitlines()
                version, = [s for s in log if s.startswith("ORT=")]
                load, = [s for s in log if s.startswith("load_ms=")]
                sessions.append(dict(batch=batch, run=name, config=version, load_ms=load[8:]))
                if name.startswith("trace_"):
                    trace(folder, batch, mode, writer)
                for row in read_csv(folder / "runs.csv"):
                    prefix = "{round}_{step}_{case_id}_".format(**row)
                    rec = dict(batch=batch, run=name, **row, wave="", pre="", post="")
                    keys = ("wave", "pre", "post") if name.startswith(("tap_", "ht_")) else ("wave",)
                    for i, key in enumerate(keys):
                        raw = (folder / f"{prefix}{i}.f32").read_bytes()
                        digest = hashlib.sha256(raw).hexdigest()
                        rec[key] = digest
                        if digest not in arrays:
                            arrays[digest] = np.frombuffer(raw, dtype="<f4")
                    records.append(rec)
    write_csv(out / "runs.csv", records)
    write_csv(out / "sessions.csv", sessions)
    np.savez_compressed(out / "tensors.npz", **arrays)
    print(f"{len(records)} runs, {len(arrays)} distinct FP32 tensors")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="single-thread A only")
    p.add_argument("out", type=Path, help="new directory")
    p.add_argument("roots", type=Path, nargs="+", help="one or more run.sh output directories")
    args = p.parse_args()
    collect(args.out, args.roots, args.quick)
