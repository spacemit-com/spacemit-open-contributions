"""Follow-up: group the same rows but reduce one vector at a time."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import k3sm_bench as b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--mode", choices=("smoke","full","matched"), required=True)
    p.add_argument("--run", type=int, choices=(1,2), default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not sys.platform.startswith("linux") or platform.machine() not in ("riscv64","riscv64gc"):
        p.error("run on K3 only")
    if args.out.exists() or args.cpu not in os.sched_getaffinity(0):
        p.error("use a new path and an allowed core")
    os.sched_setaffinity(0,{args.cpu})
    env = dict.fromkeys(("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_THREAD_LIMIT"),"1")
    os.environ.update(env)

    import numpy as np
    import triton
    from triton.backends.spine_triton.driver import CPUDriver
    driver = CPUDriver()
    triton.runtime.driver.set_active(driver)
    import k3sm_serial as kernels

    smoke = args.mode == "smoke"
    matched = args.mode == "matched"
    cases = b.shapes(smoke, args.run, matched)
    def now():
        return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    files = ("k3sm_bench.py","k3sm_kernels.py","k3sm_loop.py","k3sm_serial.py")
    meta = dict(kind="header", layout="serial", run=args.run, mode=args.mode,
                utc=now(), system=b.system_info(), machine=platform.machine(),
                model=b.cpu_info(), kernel=platform.release(), cpu=b.cpu_details(args.cpu),
                threads=env, runtime=b.runtime_details(driver), python=platform.python_version(),
                numpy=np.__version__, triton=triton.__version__, driver="SpineTriton CPUDriver",
                allowed_cpu=args.cpu, dtype="fp32", unit="ns per loop batch", guard=b.GUARD,
                warm=b.WARM, cycles=2 if smoke else b.CYCLES, max_loops=b.MAX_REPEATS,
                target_ns=b.TARGET_NS, input_seed=b.PER_SHAPE_SEED, shuffle_seed=b.ORDER_SEED,
                cases=len(cases), sources={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                           for f in files})
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        def emit(row):
            print(json.dumps(row,separators=(",",":"),allow_nan=False), file=out, flush=True)
        emit(meta)
        for j,(n,c) in enumerate(cases):
            slot = j if args.run==1 else len(cases)-1-j
            row = b.run_shape(np,kernels,n,c,slot,smoke,args.run,matched)
            if os.sched_getaffinity(0)!={args.cpu}:
                raise RuntimeError("CPU affinity changed")
            emit(row)
            print(args.mode, args.run, j+1, "/", len(cases), n,c,"checked",flush=True)
        emit(dict(kind="done", cases=len(cases), utc=now()))


if __name__ == "__main__":
    main()
