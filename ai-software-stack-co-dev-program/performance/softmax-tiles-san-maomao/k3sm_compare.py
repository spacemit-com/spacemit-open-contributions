"""Read independent JSONL records; no torch or Triton required."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
import k3sm_bench as b


def check(ok, why):
    if not ok:
        raise ValueError(why)


def within(v, limit):
    return type(v) in (float, int) and math.isfinite(v) and 0 <= v <= limit


def read_run(path):
    data = [json.loads(line) for line in Path(path).read_text("utf-8").splitlines()]
    check(len(data) >= 3, "truncated")
    h, *records, end = data
    run = h["run"]
    check(h["mode"] in ("full", "smoke", "matched") and run in (1, 2), "run")
    smoke = h["mode"] == "smoke"
    cases = b.shapes(smoke, run, h["mode"]=="matched")
    rounds = 2 if smoke else b.CYCLES
    check(h["machine"] in ("riscv64","riscv64gc") and type(h["allowed_cpu"]) is int
          and h["allowed_cpu"] >= 0, "platform")
    for k in ("model","system","numpy","triton","kernel","python"):
        check(h[k] and h[k] != "unknown", "missing "+k)
    check(set(h["runtime"]) == {"cpu_arch","current_arch_id","num_cores","num_of_stream_threads"}
          and isinstance(h["cpu"],dict), "missing driver details")
    check(h["threads"] == dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                         "MKL_NUM_THREADS", "OMP_THREAD_LIMIT"), "1"), "threads")
    check(h.get("layout","tile") in ("tile","serial"), "layout")
    sources = ["k3sm_bench.py","k3sm_kernels.py"]
    if h.get("layout") == "serial":
        sources += ["k3sm_loop.py","k3sm_serial.py"]
    expect = dict(kind="header", dtype="fp32", driver="SpineTriton CPUDriver",
                  cycles=rounds, guard=b.GUARD, max_loops=b.MAX_REPEATS, input_seed=b.PER_SHAPE_SEED,
                  warm=b.WARM, target_ns=b.TARGET_NS, shuffle_seed=b.ORDER_SEED, cases=len(cases),
                  unit="ns per loop batch",
                  sources={f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                           for f in sources})
    for k,v in expect.items():
        check(h[k] == v, "inconsistent "+k)
    check(end["kind"] == "done" and len(records) == len(cases) == end["cases"] and
          datetime.fromisoformat(end["utc"]) >= datetime.fromisoformat(h["utc"]), "incomplete")
    results = {}
    for i, (row, (n,c)) in enumerate(zip(records, cases)):
        check(row["kind"] == "shape" and (row["n"],row["c"]) == (n,c)
              and row["width"] == 1 << (c-1).bit_length(), "shape")
        check(re.fullmatch("[a-f0-9]{64}",row["input_sha256"]), "input hash")
        check(row["thread_masks"] and all(type(x) is int and x>0 for x in
                                         row["thread_masks"].values()), "missing thread snapshot")
        check(len(row["align64"]) == 2 and all(type(v) is int and 0 <= v < 64
                                               for v in row["align64"]), "alignment")
        loops = row["loops"]
        check(type(loops) is int and 1 <= loops <= b.MAX_REPEATS, "loops")
        check(len(row["blocks"]) == rounds, "rounds")
        for k in "124":
            a, mass, tail = row["checks"][k]
            check(within(a,2e-6) and within(mass,1e-5) and within(tail,a)
                  and within(row["deltas"][k],3e-6), "numerical check")
        ns = {k:[] for k in "124"}
        for j,(order, times) in enumerate(row["blocks"]):
            slot = i if run == 1 else len(cases)-1-i
            check(order == b.schedule(slot,j,run) and len(times) == 6 and
                  all(type(t) is int and t>0 for t in times), "order/timing")
            for k in ns:
                ns[k].append(sum(t for key,t in zip(order,times) if key==k)/(2*loops))
        results[n,c] = row, ns
    return h, results


def direction(q):
    m = median(q)
    if m >= 1.05 and sum(x>1 for x in q)*4 >= 3*len(q):
        return "gain"
    if m <= 1/1.05 and sum(x<1 for x in q)*4 >= 3*len(q):
        return "regression"
    return "unclear"


def compare(first, second):
    one, a = first
    two, b2 = second
    key = lambda h:{k:v for k,v in h.items() if k not in ("utc","run")}
    check(one["run"]==1 and two["run"]==2 and one["mode"] in ("full","matched") and key(one)==key(two),
          "need paired runs 1 and 2 from same setup")
    for (n,c) in sorted(a):
        u,x = a[n,c]
        v,y = b2[n,c]
        check(u["input_sha256"]==v["input_sha256"] and u["align64"]==v["align64"], "input changed")
        for ref, candidate in (("1","4"),("1","2"),("2","4")):
            ratios = [[l/r for l,r in zip(z[ref],z[candidate])] for z in (x,y)]
            flags = list(map(direction,ratios))
            result = flags[0] if flags[0]==flags[1] else "unclear"
            flat = ratios[0]+ratios[1]
            yield dict(rows=n,cols=c,width=u["width"],base=ref,tile=candidate,
                       extra_rows=(-n)%int(candidate),
                       ref_ns=round(median(x[ref]+y[ref]),2),
                       tile_ns=round(median(x[candidate]+y[candidate]),2),
                       speedup_run1=round(median(ratios[0]),6),speedup_run2=round(median(ratios[1]),6),
                       speedup=round(median(flat),6),wins=sum(r>1 for r in flat),
                       ratio_mad=round(median(abs(r-median(flat)) for r in flat),6),
                       conclusion=result,
                       peak_error=max(row["checks"][candidate][0] for row in (u,v)),
                       peak_mass=max(row["checks"][candidate][1] for row in (u,v)),
                       peak_tail=max(row["checks"][candidate][2] for row in (u,v)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("first")
    p.add_argument("second",nargs="?")
    args=p.parse_args()
    a=read_run(args.first)
    if not args.second:
        print("Validated",a[0]["mode"],len(a[1]),"shapes. No cross-run conclusions.")
        return
    rows=list(compare(a,read_run(args.second)))
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
