"""Offline review of all board logs using only Python's standard library."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path

import k3sm_bench as bench
import k3sm_compare as c
import k3sm_plot
import k3sm_summary
import k3sm_cross as cross
from statistics import median
from datetime import datetime


def paired_cross(folder, fixed, inputs):
    """Independently pair B (one row), T (2D) and L (loop); always one launch."""
    measured = {}
    for run in (1,2):
        path = folder/f"cross{run}.jsonl"
        head,*records,done = [json.loads(s) for s in path.read_text("utf-8").splitlines()]
        cases = cross.cases(run)
        expected = dict(fixed, run=run, cases=len(cases), shuffle_seed=cross.SEED,
                        mode="cross", cycles=bench.CYCLES, sources=cross.digests())
        del expected["driver"]
        c.check({k:v for k,v in head.items() if k!="utc"}==expected,"cross settings or sources")
        c.check(len(records)==len(cases)==done["cases"] and done["kind"]=="done"
                and datetime.fromisoformat(done["utc"])>=datetime.fromisoformat(head["utc"]),"cross incomplete")
        for i,(shape,row) in enumerate(zip(cases,records)):
            loops = row["loops"]
            c.check((row["n"],row["c"])==shape and row["align64"]==[0,0] and row["thread_masks"]
                    and type(loops) is int and 1<=loops<=bench.MAX_REPEATS,"cross shape")
            digest = row["input_sha256"]
            c.check(len(digest)==64 and inputs.setdefault(shape,digest)==digest,"cross input changed")
            ns = {k:[] for k in "BTL"}
            for key in ns:
                a,m,t,d = row["checks"][key]
                c.check(c.within(a,2e-6) and c.within(m,1e-5) and c.within(t,a)
                        and c.within(d,3e-6),"cross error")
            slot = i if run==1 else len(cases)-1-i
            c.check(len(row["blocks"])==bench.CYCLES,"cross cycles")
            for j,(order,times) in enumerate(row["blocks"]):
                c.check(order==cross.order(slot,j,run) and len(times)==6
                        and all(type(t) is int and t>0 for t in times),"cross order or time")
                for key in ns:
                    ns[key].append(sum(t for k,t in zip(order,times) if k==key)/(2*loops))
            measured[shape,run] = ns
    for n,k in sorted(cross.cases(1)):
        x,y = (measured[(n,k),run] for run in (1,2))
        for ref,alt in ("BL","BT","TL"):
            a,z = [[s/t for s,t in zip(v[ref],v[alt])] for v in (x,y)]
            ratios = a+z
            mid = median(ratios)
            flag = c.direction(a) if c.direction(a)==c.direction(z) else "unclear"
            yield dict(rows=n,cols=k,base=ref,variant=alt,
                       ref_ns=round(median(x[ref]+y[ref]),2),variant_ns=round(median(x[alt]+y[alt]),2),
                       speedup_run1=round(median(a),6),speedup_run2=round(median(z),6),speedup=round(mid,6),
                       wins=sum(t>1 for t in ratios),ratio_mad=round(median(abs(t-mid) for t in ratios),6),
                       conclusion=flag)


def boundaries(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {(r,n,k,mode,s) for r in (1,2,4)
                for n in {511*r,512*r,512*r+1,513*r} for k in (33,129)
                for mode in ("raw","sliced") if mode=="raw" or n>512*r
                for s in (42.,-7.)}
    counts = Counter()
    for row in rows:
        r,n,k,grid,num,count = (int(row[x]) for x in
            ("tile","n","c","requested_grid_x","unchanged","count"))
        mode,s,status = row["mode"],float(row["sentinel"]),row["status"]
        key = r,n,k,mode,s
        c.check(key in expected, "extra boundary record")
        expected.remove(key)
        c.check(grid==(n+r-1)//r and count==n*k and row["input_ok"]==row["guards_ok"]=="1",
                "boundary metadata or guard")
        if status=="unwritten":
            c.check(mode=="raw" and num==count and not row["peak_abs"] and not row["peak_mass"],
                    "inconsistent sentinel result")
        else:
            c.check(status=="pass" and num==0 and c.within(float(row["peak_abs"]),2e-6)
                    and c.within(float(row["peak_mass"]),1e-5), "bad boundary result")
        counts[mode,grid,status] += 1
    c.check(not expected,"missing boundary cases")
    print("Sentinel checks:", sorted(counts.items()))


def emit(folder, name, content, verify):
    path = folder/name
    if verify:
        c.check(path.read_text("utf-8")==content, "regenerated result differs: "+name)
    else:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)


def review(folder, verify):
    boundaries(folder/"boundary.csv")
    probe = json.JSONDecoder().raw_decode((folder/"probe.txt").read_text("utf-8"))[0]
    fixed = None
    inputs = {}
    total = 0

    def read(name, mode, serial):
        nonlocal fixed, total
        data = c.read_run(folder/(name+".jsonl"))
        h, records = data
        c.check(h["mode"]==mode and h.get("layout","tile")==("serial" if serial else "tile"),
                "incorrect dataset: "+name)
        c.check(h["allowed_cpu"] in probe["allowed"] and
                all(probe[k]==h[k] for k in ("model","machine","kernel","python","system"))
                and probe["packages"]["numpy"]==h["numpy"]
                and probe["packages"]["triton"].split("+")[0]==h["triton"], "probe mismatch")
        current = {k:v for k,v in h.items() if k not in
                   ("run","utc","mode","layout","sources","cases","cycles")}
        if fixed is None:
            fixed = current
        c.check(fixed==current, "settings changed: "+name)
        for (n,k),(row,_) in records.items():
            stamp = row["input_sha256"]
            c.check(inputs.setdefault((n,k),stamp)==stamp and row["align64"]==[0,0],
                    "input or alignment differs across experiments")
            if mode!="smoke":
                total += sum(len(times) for _,times in row["blocks"])
        return data

    for serial in (False,True):
        read("pilot" if serial else "smoke","smoke",serial)
        for control in (False,True):
            prefix = ("pair" if control else "serial") if serial else ("eq" if control else "run")
            label = ("serial-matched" if control else "serial") if serial else ("matched" if control else "timings")
            a,z = (read(prefix+str(j),"matched" if control else "full",serial) for j in (1,2))
            rows = list(c.compare(a,z))
            buf = StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            emit(folder,label+".csv",buf.getvalue(),verify)
            buf = StringIO()
            with redirect_stdout(buf):
                k3sm_summary.tables(a,z)
            emit(folder,"tables-"+label+".md",buf.getvalue(),verify)
            print(label, "1 to 4:", dict(Counter(r["conclusion"] for r in rows
                                                if r["base"]=="1" and r["tile"]=="4")))
        svg = k3sm_plot.draw(folder,serial)+"\n"
        emit(folder,"serial.svg" if serial else "tile.svg",svg,verify)
    c.check(len(inputs)==len(bench.shapes(False)), "incomplete shape set")
    rows = list(paired_cross(folder,fixed,inputs))
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    emit(folder,"cross.csv",buf.getvalue(),verify)
    emit(folder,"cross.svg",k3sm_plot.cross_chart(rows)+"\n",verify)
    total += 2*len(cross.cases(1))*bench.CYCLES*6
    print("PASS",len(inputs),"unique shapes,",total,"timed batches (excluding smoke).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify",action="store_true",help="compare regenerated outputs without writing")
    args = parser.parse_args()
    review(args.folder,args.verify)
