"""One launch each: row baseline B, 2D tile T and serial loop L. T and L both use R=4."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys

import k3sm_bench as b

ROWS = (8,12,16,24,32,48,64,80,96,112,127,128,511,512)
COLS = (32,33,64,65,128,129)
SEED = 346971
SOURCES = ("k3sm_bench.py","k3sm_kernels.py","k3sm_serial.py","k3sm_cross.py")
THREADS = dict.fromkeys(("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_THREAD_LIMIT"),"1")


def cases(run):
    x = [(n,k) for n in ROWS for k in COLS]
    random.Random(SEED).shuffle(x)
    return x if run==1 else x[::-1]


def order(slot,j,run):
    return b.schedule(slot,j,run).translate(str.maketrans("124","BTL"))


def digests():
    return {f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in SOURCES}


def sample(np,tile,serial,n,k,slot,run):
    src,x = b.region(np,n,k)
    x[:] = b.synthetic(np,n,k)
    saved = src.copy()
    full,y = b.region(np,n,k)
    ref = np.asarray(x,dtype=np.float64)
    ref = np.exp(ref-ref.max(axis=1,keepdims=True))
    ref /= ref.sum(axis=1,keepdims=True)
    calls = {"B":b.launcher(tile,x,y,1),"T":b.launcher(tile,x,y,4),"L":b.launcher(serial,x,y,4)}
    checks = {}
    def validate():
        base = None
        for key,fn in calls.items():
            y.fill(np.nan)
            fn()
            metrics = b.verify(np,full,y,ref)
            if base is None:
                base = y.copy()
            delta = float(np.max(np.abs(y-base)))
            if delta>3e-6 or not np.array_equal(saved,src):
                raise RuntimeError((key,n,k,"input or output mismatch"))
            metrics.append(delta)
            checks[key] = list(map(max,metrics,checks.get(key,metrics)))
    validate()
    for a in (src,saved):
        a[:b.GUARD].fill(12400.)
        a[-b.GUARD:].fill(12400.)
    validate()
    for j in range(b.WARM):
        for key in order(slot,j,run)[:3]:
            calls[key]()
    fastest = max(1,min(b.timed(fn,4) for fn in calls.values()))
    loops = min(b.MAX_REPEATS,max(1,(b.TARGET_NS*4+fastest-1)//fastest))
    blocks = []
    for j in range(b.CYCLES):
        seq = order(slot,j,run)
        blocks.append([seq,[b.timed(calls[key],loops) for key in seq]])
    validate()
    return dict(n=n,c=k,loops=loops,blocks=blocks,checks=checks,thread_masks=b.thread_snapshot(),
                input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),align64=[x.data_ptr()%64,y.data_ptr()%64])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--run",type=int,choices=(1,2),required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if not sys.platform.startswith("linux") or platform.machine() not in ("riscv64","riscv64gc"):
        p.error("K3 only")
    if args.out.exists() or args.cpu not in os.sched_getaffinity(0):
        p.error("use a new path and an allowed core")
    os.sched_setaffinity(0,{args.cpu})
    os.environ.update(THREADS)
    import numpy as np
    import triton
    from triton.backends.spine_triton.driver import CPUDriver
    driver = CPUDriver()
    triton.runtime.driver.set_active(driver)
    import k3sm_kernels as tile
    import k3sm_serial as serial
    shapes = cases(args.run)
    def now():
        return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with args.out.open("x",encoding="utf-8",newline="\n") as out:
        def emit(obj):
            print(json.dumps(obj,separators=(",",":"),allow_nan=False),file=out,flush=True)
        emit(dict(kind="header",run=args.run,mode="cross",utc=now(),model=b.cpu_info(),cpu=b.cpu_details(args.cpu),
                  python=platform.python_version(),numpy=np.__version__,triton=triton.__version__,
                  machine=platform.machine(),kernel=platform.release(),system=b.system_info(),runtime=b.runtime_details(driver),
                  allowed_cpu=args.cpu,threads=THREADS,dtype="fp32",unit="ns per loop batch",cycles=b.CYCLES,
                  warm=b.WARM,guard=b.GUARD,target_ns=b.TARGET_NS,max_loops=b.MAX_REPEATS,
                  input_seed=b.PER_SHAPE_SEED,shuffle_seed=SEED,cases=len(shapes),sources=digests()))
        for j,(n,k) in enumerate(shapes):
            row = sample(np,tile,serial,n,k,j if args.run==1 else len(shapes)-1-j,args.run)
            if os.sched_getaffinity(0)!={args.cpu}:
                raise RuntimeError("CPU affinity changed")
            emit(row)
            print(args.run,j+1,"/",len(shapes),n,k,"checked",flush=True)
        emit(dict(kind="done",cases=len(shapes),utc=now()))


if __name__=="__main__":
    main()
