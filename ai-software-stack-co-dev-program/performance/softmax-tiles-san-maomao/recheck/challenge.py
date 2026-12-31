"""Additional same-launch experiments. Run from the submission root."""
import argparse
import datetime as dt
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import k3sm_bench as b

ROWS = (8,24,32,48,64,96,127,129,191,255,257,384,511,512,513,514,767,1025,2047)
COLS = (31,32,33,63,64,65,127,128,129)
KEYS = "BLPQ"
SOURCES = ("k3sm_bench.py","k3sm_kernels.py","k3sm_serial.py","recheck/stride.py","recheck/challenge.py")
SEEDS = (140541,240541)
THREADS = dict.fromkeys(("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_THREAD_LIMIT","MKL_NUM_THREADS"),"1")


def digests():
    return {x:sha256((ROOT/x).read_bytes()).hexdigest() for x in SOURCES}


def shapes(run):
    order = [(n,c) for n in ROWS for c in COLS]
    random.Random(398120).shuffle(order)
    return order if run==1 else order[::-1]


def orders(run,n,c):
    # Each kernel occurs three times in each position, including the reverse half.
    rng = random.Random(SEEDS[run-1]+4096*n+c)
    for _ in range(3):
        first = "".join(rng.sample(KEYS,4))
        for i in rng.sample(range(4),4):
            s = first[i:]+first[:i]
            yield s+s[::-1]


def settings():
    return dict(dtype="fp32",unit="ns per batch",warm=b.WARM,target_ns=b.TARGET_NS,
                threads=THREADS,rounds=b.CYCLES,guard=b.GUARD,sources=digests())


def runtime(driver_module):
    code = inspect.getsource(driver_module)
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        part = line.split()[-1]
        if part.startswith("/") and re.match(r"^lib(?:spert|[Ss]pine[Rr]untime|spine[-_]runtime).*\.so",Path(part).name):
            paths.add(Path(part))
    libs = {}
    for path in paths:
        if path.is_file():
            libs[path.name] = sha256(path.read_bytes()).hexdigest()
    cmd = ["dpkg-query","-W","-f=${Package} ${Version}\\n","*spine*","*spert*"]
    packages = subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,timeout=10)
    return dict(driver_sha256=sha256(code.encode()).hexdigest(),
                launch_sync="fut.sync()" in code and "stream.launch(" in code,loaded=libs,
                packages=[l for l in packages.stdout.splitlines() if re.fullmatch(r"[a-z0-9.+-]+ [A-Za-z0-9.:+~-]+",l)])


def inputs(np,n,c,run):
    seed = SEEDS[run-1]+n*4096+c
    rng = np.random.default_rng(seed)
    if run==1:
        return rng.normal(0,2.5,size=(n,c)).astype(np.float32)
    # Larger spread and non-zero per-row offset. Some near ties at the edge.
    arr = rng.uniform(-16,16,(n,c))+rng.uniform(-110,110,(n,1))
    arr[::7,-1] = arr[::7].max(axis=1)
    return arr.astype(np.float32)


def sample(np,base,serial,stride,n,c,run,smoke):
    src,x = b.region(np,n,c)
    x[:] = inputs(np,n,c,run)
    saved = src.copy()
    whole,y = b.region(np,n,c)
    ref = np.asarray(x,dtype=np.float64)
    ref = np.exp(ref-ref.max(axis=1,keepdims=True))
    ref /= ref.sum(axis=1,keepdims=True)
    width = 1 << (c-1).bit_length()
    grids = dict(B=min(n,512),L=(n+3)//4,P=min(n,8),Q=min(n,32))
    if grids["L"]>512:
        raise ValueError("only N<=2048 for the original serial kernel")
    def bind(g):
        fn = stride.cyclic[(g,)]
        return lambda:fn(x,y,n,c,W=width)
    calls = {"B":b.launcher(base,x,y,1) if n<=512 else bind(512),
             "L":b.launcher(serial,x,y,4),"P":bind(grids["P"]),"Q":bind(grids["Q"])}
    checks = {}
    gold = {}
    def check():
        for key,fn in calls.items():
            y.fill(np.nan)
            fn()
            stats = b.verify(np,whole,y,ref)
            if key not in gold:
                gold[key] = y.copy()
            diff = float(np.max(np.abs(y-gold["B"])))
            if diff>3e-6 or not np.array_equal(y,gold[key]) or not np.array_equal(src,saved):
                raise ValueError((n,c,key,"repeat or guard mismatch"))
            vals = stats+[diff]
            checks[key] = list(map(max,checks.get(key,vals),vals))
    check()
    for a in (src,saved):
        a[:b.GUARD].fill(12400.)
        a[-b.GUARD:].fill(12400.)
    check()
    seq = list(orders(run,n,c))
    blocks = []
    loops = 0
    if not smoke:
        for order in seq[:b.WARM]:
            for key in order[:4]:
                calls[key]()
        best = max(1,min(b.timed(fn,4) for fn in calls.values()))
        loops = min(b.MAX_REPEATS,max(1,(4*b.TARGET_NS+best-1)//best))
        for order in seq:
            ns = []
            for key in order:
                y.fill(np.nan)
                ns.append(b.timed(calls[key],loops))
                if not np.array_equal(y,gold[key]):
                    raise RuntimeError((n,c,key,"timed batch output"))
            blocks.append([order,ns])
        if not np.array_equal(src,saved):
            raise RuntimeError("input changed during timing")
        check()
    return dict(n=n,c=c,loops=loops,grids=grids,input_sha256=sha256(x.tobytes()).hexdigest(),
                checks=checks,blocks=blocks,thread_masks=b.thread_snapshot(),align64=[x.data_ptr()%64,y.data_ptr()%64])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu",required=True,type=int)
    p.add_argument("--run",type=int,choices=(1,2),required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if platform.machine()!="riscv64" or sys.platform!="linux":
        p.error("K3 only")
    if args.out.exists() or args.cpu not in os.sched_getaffinity(0):
        p.error("new path and permitted CPU required")
    os.sched_setaffinity(0,{args.cpu})
    os.environ.update(THREADS)
    import numpy as np
    import triton
    from triton.backends.spine_triton import driver as module
    driver=module.CPUDriver()
    triton.runtime.driver.set_active(driver)
    import k3sm_kernels as base
    import k3sm_serial as serial
    import stride
    all_cases = [(8,32),(127,65),(512,129),(513,33),(2047,127)] if args.smoke else shapes(args.run)
    now = lambda:dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    meta = dict(settings(),kind="header",mode="smoke" if args.smoke else "challenge",
                run=args.run,utc=now(),seed=SEEDS[args.run-1],cases=len(all_cases),cpu=b.cpu_details(args.cpu),
                allowed_cpu=args.cpu,model=b.cpu_info(),kernel=platform.release(),system=b.system_info(),
                python=platform.python_version(),triton=triton.__version__,numpy=np.__version__,runtime=b.runtime_details(driver))
    with args.out.open("x",encoding="utf-8",newline="\n") as out:
        def emit(obj):
            print(json.dumps(obj,separators=(",",":"),allow_nan=False),file=out,flush=True)
        emit(meta)
        for i,(n,c) in enumerate(all_cases):
            row = sample(np,base,serial,stride,n,c,args.run,args.smoke)
            if os.sched_getaffinity(0)!={args.cpu}:
                raise RuntimeError("affinity changed")
            emit(row)
            print(args.run,i+1,"/",len(all_cases),n,c,"checked",flush=True)
        diag = runtime(module)
        print(diag)
        emit(dict(kind="done",cases=len(all_cases),utc=now(),runtime_check=diag))


if __name__=="__main__":
    main()
