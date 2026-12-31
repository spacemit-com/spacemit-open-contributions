"""Board run only. Use python3 -B k3sm_bench.py --smoke or --full, in a clean directory."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import sys
from time import perf_counter_ns

ROWS = (3, 4, 5, 6, 127, 128, 129, 130, 511, 512, 513, 514)
COLS = (31, 32, 33, 37, 63, 64, 65, 127, 128, 129)
ORDER_SEED = 93051
PER_SHAPE_SEED = 7109
GUARD = 1024
PAD = -12345.25
WARM = 6
CYCLES = 12
TARGET_NS = 4_000_000
MAX_REPEATS = 512


PERMS = ("142", "214", "421", "241", "124", "412")


def schedule(slot, j, run):
    first = PERMS[(slot+j) % 6]
    if run == 2:
        first = first[::-1]
    return first + first[::-1]


def shapes(smoke, run=1, matched=False):
    if smoke:
        return [(3, 31), (5, 33), (128, 64), (6, 65), (513, 129)]
    pairs = [(n, c) for n in ROWS for c in COLS if not matched or n>512]
    random.Random(ORDER_SEED).shuffle(pairs)
    return pairs if run == 1 else pairs[::-1]


def cpu_info():
    model = Path("/proc/device-tree/model")
    text = model.read_bytes().decode("ascii", "ignore").strip("\x00") if model.is_file() else ""
    return re.sub(r"[^A-Za-z0-9., +/_()-]", "", text)[:80] or "not exposed"


def cpu_details(core):
    # Only public processor descriptors, never serials or host names.
    path = Path("/proc/cpuinfo")
    if not path.is_file():
        return {}
    for group in re.split(r"\n\s*\n", path.read_text(errors="replace")):
        kv = dict((k.strip().lower(), v.strip()) for k, v in
                  (s.split(":",1) for s in group.splitlines() if ":" in s))
        if kv.get("processor") == str(core):
            return {k:kv[k][:120] for k in ("processor", "uarch", "marchid", "mvendorid",
                                            "vlenb", "vlen", "model name") if k in kv}
    return {}


def runtime_details(driver):
    if getattr(driver, "rpc_mode", False) or os.environ.get("SPINE_TRITON_RPC_HOST"):
        raise RuntimeError("use the local driver on the K3, not RPC")
    return {key:str(getattr(driver, key, "unavailable")) for key in
            ("cpu_arch", "current_arch_id", "num_cores", "num_of_stream_threads")}


def thread_snapshot():
    # Snapshot outside the timed region. Do not publish task IDs.
    counts = {}
    for item in Path("/proc/self/task").iterdir():
        try:
            cpus = sorted(os.sched_getaffinity(int(item.name)))
        except ProcessLookupError:
            continue
        label = ",".join(map(str, cpus))
        counts[label] = counts.get(label,0)+1
    return counts


def synthetic(np, n, c):
    gen = np.random.default_rng(PER_SHAPE_SEED + n * 4096 + c)
    x = (gen.normal(size=(n, c))*3.).astype(np.float32)
    x[0] = -12.
    x[1] = np.linspace(-130.,-110.,c)
    x[2,-1] = 110.
    if n > 3:
        x[3,[0,-1]] = 65.
    if n > 4:
        x[-1] = np.linspace(85.,-102.,c)
    return x


def region(np, n, c):
    class Buffer(np.ndarray):
        def data_ptr(self):
            return self.ctypes.data
    raw = np.empty(n*c+2*GUARD+16, dtype=np.float32)
    skip = ((-raw.ctypes.data)%64)//4
    whole = raw[skip:skip+n*c+2*GUARD]
    whole.fill(PAD)
    return whole, whole[GUARD:-GUARD].reshape(n,c).view(Buffer)


def verify(np, whole, out, reference):
    out = np.asarray(out)
    if not np.isfinite(out).all() or out.min() < 0 or out.max() > 1:
        raise RuntimeError("invalid probabilities or unfilled output")
    if not (whole[:GUARD] == PAD).all() or not (whole[-GUARD:] == PAD).all():
        raise RuntimeError("output canary changed")
    diff = np.abs(out - reference)
    absolute = float(diff.max())
    mass = float(np.abs(out.sum(axis=1,dtype=np.float64)-1).max())
    if absolute > 2e-6 or mass > 1e-5:
        raise RuntimeError(f"absolute error {absolute}, sum error {mass}")
    return [absolute, mass, float(diff[-4:].max())]


def timed(fn, loops):
    t = perf_counter_ns()
    for _ in range(loops):
        fn()
    return perf_counter_ns() - t


def launcher(backend, x, y, r, matched=False, raw=False):
    # Tested on the specified image. Do not silently benchmark an unwritten buffer.
    n, c = x.shape
    width = 1 << (c-1).bit_length()
    def bind(a, z):
        rows = a.shape[0]
        grid = ((rows + r - 1)//r,)
        if r == 1:
            call = backend.by_row[grid]
            return lambda: call(a,z,rows,c,W=width)
        call = backend.by_tile[grid]
        return lambda: call(a,z,rows,c,W=width,R=r)
    if raw or (n <= 512*r and not (matched and n>512)):
        return bind(x, y)
    # 512 is a multiple of all tile heights and keeps every slice 64 B aligned.
    parts = [bind(x[i:i+512],y[i:i+512]) for i in range(0,n,512)]
    def sliced():
        for part in parts:
            part()
    return sliced


def run_shape(np, backend, n, c, slot, smoke, run, matched=False):
    width = 1 << (c - 1).bit_length()
    source, x = region(np, n, c)
    x[:] = synthetic(np,n,c)
    xhash = hashlib.sha256(x.tobytes()).hexdigest()
    immutable = source.copy()
    whole, y = region(np,n,c)
    ref = np.array(x,dtype=np.float64)
    ref = np.exp(ref-ref.max(axis=1,keepdims=True))
    ref /= ref.sum(axis=1,keepdims=True)
    if not np.isfinite(ref).all():
        raise RuntimeError(f"bad reference {n}x{c}")
    calls = {str(r):launcher(backend,x,y,r,matched) for r in (1,2,4)}
    checks, deltas = {}, {}
    base = None

    def check():
        nonlocal base
        for k, fn in calls.items():
            y.fill(float("nan"))
            try:
                fn()
                vals = verify(np, whole, y, ref)
            except Exception as error:
                raise RuntimeError(f"shape {n}x{c} variant {k}: {error}") from error
            if not np.array_equal(source, immutable):
                raise RuntimeError("input modified")
            if base is None:
                base = y.copy()
            delta = float(np.abs(base - y).max())
            if delta > 3e-6:
                raise RuntimeError("different outputs")
            deltas[k] = max(deltas.get(k, 0.), delta)
            checks[k] = [max(a,b) for a,b in zip(checks.get(k, vals), vals)]

    check()
    # An accidental unmasked read may be invisible with a large negative guard.
    for buf in (source, immutable):
        buf[:GUARD].fill(12400.)
        buf[-GUARD:].fill(12400.)
    check()
    for j in range(WARM):
        for k in schedule(slot, j, run)[:3]:
            calls[k]()
    fastest = max(1, min(timed(fn, 4) for fn in calls.values()))
    loops = min(MAX_REPEATS, max(1, (TARGET_NS*4+fastest-1)//fastest))
    blocks = []
    for j in range(2 if smoke else CYCLES):
        order = schedule(slot, j, run)
        times = [timed(calls[k], loops) for k in order]
        if min(times) < 1:
            raise RuntimeError("invalid timer")
        blocks.append([order, times])
    check()
    return dict(kind="shape", n=n, c=c, width=width, loops=loops, checks=checks,
                deltas=deltas, blocks=blocks, input_sha256=xhash, thread_masks=thread_snapshot(),
                align64=[x.data_ptr() % 64, y.data_ptr() % 64])


def system_info():
    import subprocess
    def version(cmd):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True,
                                           timeout=4).splitlines()[0][:120]
        except (OSError, subprocess.SubprocessError, IndexError):
            return "unavailable"
    release = platform.freedesktop_os_release()
    return dict(os=release.get("PRETTY_NAME", "unknown"), gcc=version(["gcc","--version"]),
                gxx=version(["g++","--version"]), libc=platform.libc_ver(),
                clock_ns=__import__("time").get_clock_info("perf_counter").resolution*1e9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--full", action="store_true")
    modes.add_argument("--matched", action="store_true", help="force two launches for all N>512 comparisons")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=int, choices=[1,2], default=1)
    parser.add_argument("--cpu", required=True, type=int, help="One CPU in the current allowed set")
    args = parser.parse_args()
    if platform.machine().lower() not in ("riscv64", "riscv64gc") or sys.platform != "linux":
        parser.error("For a K3 board only. Host arithmetic checks are in k3sm_host.py.")
    if args.out.exists():
        parser.error("Use a new output name to preserve prior runs.")
    allowed = sorted(os.sched_getaffinity(0))
    core = args.cpu
    if core not in allowed:
        parser.error("--cpu is outside the assigned CPU set")
    os.sched_setaffinity(0, {core})
    thread_env = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_THREAD_LIMIT")
    for name in thread_env:
        os.environ[name] = "1"

    import numpy as np
    import triton
    from triton.backends.spine_triton.driver import CPUDriver
    driver = CPUDriver()
    triton.runtime.driver.set_active(driver)
    import k3sm_kernels as kernels
    cases = shapes(args.smoke, args.run, args.matched)
    now = lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    meta = dict(kind="header", run=args.run, system=system_info(), mode="smoke" if args.smoke else ("matched" if args.matched else "full"), utc=now(),
                machine=platform.machine(), model=cpu_info(), kernel=platform.release(),
                cpu=cpu_details(core), threads={key:os.environ[key] for key in thread_env},
                runtime=runtime_details(driver),
                python=platform.python_version(), numpy=np.__version__,
                triton=getattr(triton, "__version__", "unknown"),
                driver="SpineTriton CPUDriver", allowed_cpu=core,
                dtype="fp32", unit="ns per loop batch",
                guard=GUARD, warm=WARM, cycles=2 if args.smoke else CYCLES,
                max_loops=MAX_REPEATS, target_ns=TARGET_NS, input_seed=PER_SHAPE_SEED,
                shuffle_seed=ORDER_SEED, cases=len(cases),
                sources={q.name: hashlib.sha256(q.read_bytes()).hexdigest()
                         for q in (Path(__file__), Path(kernels.__file__))})
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        def emit(obj):
            print(json.dumps(obj, separators=(",", ":"), allow_nan=False), file=out, flush=True)
        emit(meta)
        for i, (n, c) in enumerate(cases):
            row = run_shape(np, kernels, n, c, i if args.run == 1 else len(cases)-1-i, args.smoke, args.run, args.matched)
            if os.sched_getaffinity(0) != {core}:
                raise RuntimeError("CPU affinity changed")
            emit(row)
            print(f"{i + 1}/{len(cases)}  {n} x {c}  checked", flush=True)
        emit({"kind": "done", "cases": len(cases), "utc": now()})


if __name__ == "__main__":
    main()
