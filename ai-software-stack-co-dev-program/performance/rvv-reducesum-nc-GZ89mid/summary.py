# SPDX-License-Identifier: MIT
"""Summarize raw three-way measurements with the Python 3.9+ standard library."""
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
from statistics import geometric_mean as geo, median
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
widths = (16,17,32,33,64,128,1024)
grid = set(product(widths,(8,9,16,17,32,33,128,256,1024,2048)))
extras = {(c,128) for c in (1,3,4,5,6,7,8,9,12,13,15,20,21,31,36,37,63,65,68,69,127,129,132,133,255,256,257,511,512,513,789)}
devices = {"X100": (2,64), "A100": (8,256)}
measurements = defaultdict(list)
for run in (1,2,3):
    log = (root / f"check{run}.log").read_text()
    for dev, (cpu,cap) in devices.items():
        if f"{dev} core={cpu} capacity={cap} PASS" not in log:
            raise ValueError(f"Missing {dev} validation in run {run}")
    grouped = defaultdict(dict)
    with (root / f"run{run}.csv").open(encoding="utf-8-sig",newline="") as src:
        for r in csv.DictReader(src):
            dev = r.pop("device")
            row = {k:int(v) for k,v in r.items()}
            key = dev,row["c"],row["n"]
            rounds = grouped[key]
            if (row["cpu"],row["capacity"]) != devices[dev] or row["round"] in rounds:
                raise ValueError((run,key,row))
            if min(row[k] for k in ("base_ns","previous_ns","new_ns","reps")) <= 0:
                raise ValueError(row)
            rounds[row["round"]] = [row[k]/row["reps"]/1000 for k in ("base_ns","previous_ns","new_ns")]
    if set(grouped) != {(d,c,n) for d in devices for c,n in grid | extras}:
        raise ValueError(f"Wrong shape grid in run {run}")
    for key,rounds in grouped.items():
        if set(rounds) != set(range(12)):
            raise ValueError((run,key))
        measurements[key].append(tuple(map(median,zip(*rounds.values()))))

summary = {key:tuple(map(median,zip(*runs))) for key,runs in measurements.items()}
with (root / "shapes.csv").open("w",encoding="utf8",newline="") as out:
    w = csv.writer(out)
    w.writerow(["device","set","C","N","upstream_us","adaptive_us","k3_us",
                "upstream_vs_adaptive","upstream_vs_k3","adaptive_vs_k3",
                "adaptive_vs_k3_run1","adaptive_vs_k3_run2","adaptive_vs_k3_run3"])
    for dev in devices:
        for c,n in sorted(grid)+sorted(extras):
            a,b,k = summary[dev,c,n]
            ratios = [v[1]/v[2] for v in measurements[dev,c,n]]
            w.writerow([dev,"grid" if (c,n) in grid else "extra",c,n] +
                       [f"{v:.7f}" for v in (a,b,k,a/b,a/k,b/k,*ratios)])

for dev in devices:
    print(dev, "geometric mean speedup / per-run medians")
    for run in range(3):
        data = [measurements[dev,c,n][run] for c,n in sorted(grid)]
        print(run+1, "upstream/new %.4f previous/new %.4f" %
              (geo(a/k for a,b,k in data),geo(b/k for a,b,k in data)))
    print("C | upstream/previous | upstream/new | previous/new | totals in ms")
    for group,shapes in [(c,sorted((v,n) for v,n in grid if v==c)) for c in widths] + [
        ("all",sorted(grid)), ("extra",sorted(extras))]:
        data = [summary[dev,c,n] for c,n in shapes]
        totals = [sum(col)/1000 for col in zip(*data)]
        print(group, *(f"{value:.5f}" for value in
            (geo(a/b for a,b,k in data),geo(a/k for a,b,k in data),geo(b/k for a,b,k in data),*totals)))
        if group in ("all","extra"):
            for idx in (0,1):
                ratios = [(row[idx]/row[2],key) for row,key in zip(data,shapes)]
                print(("upstream","previous")[idx], "faster",sum(r>1 for r,_ in ratios),
                      "worst",min(ratios),"best",max(ratios),
                      "total change",f"{totals[2]/totals[idx]-1:+.2%}")
