"""Audit a collected Huayan run, optionally writing fresh summaries to a NEW directory."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np

from collect import EXTRA, MODES, plan, read_csv, require, write_csv
from heldout import TEXT
from inputs import CASES

HERE = Path(__file__).resolve().parent


def read_inputs():
    cases = dict(CASES)
    for line in (HERE / "heldout.txt").read_text(encoding="utf-8").splitlines():
        key, scale, n, *ids = line.split()
        require(len(ids) == int(n), key)
        cases[key] = (list(map(int, ids)), float(scale))
    return cases


def check_runs(rows, tensors, quick):
    cases = read_inputs()
    waves, pre, post = {}, {}, {}
    groups = defaultdict(list)
    for row in rows:
        groups[row["run"]].append(row)
    require(set(groups) == {p[0] for p in plan(quick)}, "missing/unexpected run")
    for name, m, threads, warm, reps, order in plan(quick):
        expected = [(r, i, k) for r in range(-warm, reps) for i, k in enumerate(order)]
        observed = [(int(x["round"]), int(x["step"]), x["case_id"]) for x in groups[name]]
        require(observed == expected, name + " incomplete sequence")
        for x in groups[name]:
            k = x["case_id"]
            ids, scale = cases[k]
            phase = "warmup" if int(x["round"]) < 0 else "measure"
            require(x["mode"] == m and int(x["threads"]) == threads and x["phase"] == phase, name)
            require(int(x["ids"]) == len(ids) and float(x["scale"]) == scale, name + k)
            w = tensors[x["wave"]]
            require(len(w) == int(x["samples"]) > 0 and x["shape"] == f"1x1x1x{len(w)}", name)
            ms = float(x["ms"])
            require(ms > 0 and abs(ms * 16 / len(w) - float(x["rtf"])) < 1e-6, "timing " + name)
            # Same key includes warmup, switched inputs, tracing, taps and isolated A.
            for field, dest in (("wave", waves), ("pre", pre), ("post", post)):
                if field != "wave" and not name.startswith(("tap_", "ht_")):
                    continue
                arr = tensors[x[field]]
                prev = dest.setdefault((m, k), arr)
                require(prev.tobytes() == arr.tobytes(), f"{name} {k} {field} changed")
            if name.startswith(("tap_", "ht_")):
                a, b = pre[m, k], post[m, k]
                require(len(a) == len(b) == len(ids) and np.array_equal(np.ceil(a), b), name + k)
                require(256 * b.sum() == len(w), "frame count " + name + k)
    return waves, pre, post


def compare(ref, test):
    if len(ref) != len(test):
        return dict(cosine="", rmse="", max_abs="")
    a, b = ref.astype(np.float64), test.astype(np.float64)
    cosine = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
    return dict(cosine=f"{cosine:.10f}", rmse=f"{np.sqrt(np.mean((a-b)**2)):.10f}",
                max_abs=f"{np.max(np.abs(a-b)):.10f}")


def accuracy(batch, waves, pre, post, tables, quick):
    keys = "A" if quick else "ABSL" + EXTRA
    labels = dict(zip(EXTRA, TEXT))
    errors = []
    for m in MODES[1:]:
        off_length, off_duration = [], []
        for k in keys:
            ref, w = waves["cpu", k], waves[m, k]
            metric = compare(ref, w)
            if len(ref) != len(w):
                off_length.append(k)
            if m == "fixed" and (len(ref) != len(w) or float(metric["cosine"]) < 0.99999):
                errors.append(k + " adjusted waveform")
            diff = []
            if not quick:
                diff = np.flatnonzero(post[m, k] != post["cpu", k]).tolist()
                if diff:
                    off_duration.append(k)
                for i in diff:
                    r = dict(batch=batch, case_id=k, compared=m, index=i)
                    for backend in MODES:
                        r[backend + "_pre"] = f"{pre[backend,k][i]:.8f}"
                        r[backend + "_ceil"] = int(post[backend, k][i])
                    tables["crossings"].append(r)
            tables["accuracy"].append(dict(batch=batch, case_id=k, text=labels.get(k, ""),
                mode=m, cpu_samples=len(ref), samples=len(w), delta=len(w)-len(ref),
                changed_indices=" ".join(map(str, diff)), **metric))
        print(f"batch {batch} {m}: length mismatches {off_length},",
              "no taps" if quick else f"duration mismatches {off_duration}")
        if m == "fixed" and off_duration:
            errors.append(f"adjusted durations {off_duration}")
    print("A samples (cpu/ep/fixed)", [len(waves[m, "A"]) for m in MODES])
    return errors


def timings(batch, rows, tables):
    for k in "ABSL":
        for m in MODES:
            selected = [x for x in rows if x["run"] in (m + "4", "repeat_" + m)
                        and x["phase"] == "measure" and x["case_id"] == k]
            v = [float(x["ms"]) for x in selected]
            med = np.median(v)
            if m == "cpu":
                baseline = med
            rtf = np.median([float(x["rtf"]) for x in selected])
            tables["timing"].append(dict(batch=batch, case_id=k, mode=m, n=len(v),
                median_ms=f"{med:.3f}", p95_ms=f"{np.percentile(v,95):.3f}",
                median_rtf=f"{rtf:.5f}", speedup=f"{baseline/med:.3f}" if m == "fixed" else ""))
        print(f"{k} adjusted {med:.2f} ms, {baseline/med:.3f}x")


def placement(batch, events, tables):
    for m in MODES[1:]:
        counts = Counter((e["step"], e["provider"]) for e in events
                         if e["batch"] == batch and e["mode"] == m)
        for i, k in enumerate("ABA"):
            cpu = counts[str(i), "CPUExecutionProvider"]
            ep = counts[str(i), "SpacemiTExecutionProvider"]
            require(ep > 0 and cpu > 0, "expected mixed placement")
            tables["placement"].append(dict(batch=batch, mode=m, step=i, case_id=k,
                                            ep_events=ep, cpu_events=cpu))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path, nargs="?", default=HERE / "evidence")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = read_csv(args.pack / "runs.csv")
    with np.load(args.pack / "tensors.npz", allow_pickle=False) as data:
        tensors = dict(data)
    for key, t in tensors.items():
        require(t.ndim == 1 and t.dtype == "<f4" and np.isfinite(t).all(), key)
        require(hashlib.sha256(t.tobytes()).hexdigest() == key, "bad digest " + key)
    with gzip.open(args.pack / "events.csv.gz", "rt", encoding="utf-8") as f:
        events = list(csv.DictReader(f))
    tables, errors = defaultdict(list), []
    previous = None
    for batch in sorted({x["batch"] for x in rows}):
        group = [x for x in rows if x["batch"] == batch]
        results = check_runs(group, tensors, args.quick)
        if previous:
            for old, new in zip(previous, results):
                require(all(old[key].tobytes() == val.tobytes() for key, val in new.items()),
                        "outputs changed across batches")
        previous = results
        errors.extend(accuracy(batch, *results, tables, args.quick))
        if not args.quick:
            timings(batch, group, tables)
            placement(batch, events, tables)
    require(previous is not None, "empty pack")
    if args.out:
        args.out.mkdir()
        for key, records in tables.items():
            write_csv(args.out / (key + ".csv"), records)
    require(not errors, str(errors))
    print(f"PASS: {len(rows)} calls, {len(tensors)} unique tensors, adjusted checks passed")


if __name__ == "__main__":
    main()
