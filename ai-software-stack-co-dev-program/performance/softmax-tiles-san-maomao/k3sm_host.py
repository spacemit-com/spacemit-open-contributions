"""Host-only numerical & indexing check of the kernel bodies, using NumPy.

This tiny interpreter implements only the handful of operations used here.
It deliberately reports NO device timing and does not validate the compiler.
"""
from pathlib import Path
from types import SimpleNamespace
import ast
import math
import numpy as np
import k3sm_bench as bench


class Block(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype, copy=False).view(Block)


class Pointer:
    def __init__(self, data, writes=None, index=None, reads=None):
        self.data = data
        self.writes = writes
        self.index = index
        self.reads = reads

    def __add__(self, idx):
        return Pointer(self.data, self.writes, np.asarray(idx), self.reads)

    def active(self, mask):
        pos = self.index[mask]
        if (pos < 0).any() or (pos >= self.data.size).any():
            raise IndexError("mask allows an out-of-range memory operation")
        return pos


class Ops:
    float32 = np.float32
    constexpr = int
    pid = 0
    arange = staticmethod(np.arange)
    minimum = staticmethod(min)

    @classmethod
    def program_id(cls, axis):
        assert axis == 0
        return cls.pid

    @staticmethod
    def load(ptr, mask, other):
        result = np.full(ptr.index.shape, other, dtype=np.float32)
        positions = ptr.active(mask)
        np.add.at(ptr.reads, positions, 1)
        result[mask] = ptr.data[positions]
        return result.view(Block)

    @staticmethod
    def store(ptr, value, mask):
        j = ptr.active(mask)
        np.add.at(ptr.writes, j, 1)
        ptr.data[j] = value[mask]

    @staticmethod
    def where(cond, x, y):
        return np.where(cond, x, y).astype(np.float32).view(Block)

    @staticmethod
    def max(x, axis):
        return np.max(x, axis=axis)

    @staticmethod
    def sum(x, axis):
        return np.sum(x, dtype=np.float32, axis=axis)

    @staticmethod
    def exp(x):
        return np.exp(x, dtype=np.float32)


def bodies(serial=False):
    source = Path(__file__).with_name("k3sm_kernels.py")
    root = ast.parse(source.read_text("utf-8"))
    defs = [item for item in root.body if isinstance(item, ast.FunctionDef)]
    assert [f.name for f in defs] == ["by_row", "by_tile"]
    if serial:
        other = source.with_name("k3sm_serial.py")
        tree = ast.parse(other.read_text("utf-8"))
        defs[1], = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name=="by_tile"]
    for fn in defs:
        fn.decorator_list = []
    env = {"tl": Ops, "__builtins__": {"float": float, "range": range}}
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(source), "exec"), env)
    return SimpleNamespace(**{f.name: env[f.name] for f in defs})


def host(shape, funcs):
    n, c = shape
    rand = np.random.default_rng(bench.PER_SHAPE_SEED + n * 4096 + c)
    x = (rand.normal(size=(n, c)) * 3).astype(np.float32)
    x[0] = -12.0
    if n > 1:
        x[1] = np.linspace(-130, -110, c)
    if n > 2:
        x[2, -1] = 110.0
    if n > 3:
        x[3, [0, -1]] = 65.0
    if n > 4:
        x[-1] = np.linspace(85, -102, c)
    saved = x.copy()
    ref = x.astype(np.float64)
    ref -= np.max(ref, axis=1, keepdims=True)
    ref = np.exp(ref)
    ref /= ref.sum(axis=1, keepdims=True)
    errors = []
    outputs = []
    for fn, step in ((funcs.by_row, 1), (funcs.by_tile, 2), (funcs.by_tile, 4)):
        y = np.full((n, c), np.nan, dtype=np.float32)
        written = np.zeros(n * c, dtype=np.uint16)
        reads = np.zeros(n*c, dtype=np.uint16)
        arg_x, arg_y = Pointer(x.ravel(), reads=reads), Pointer(y.ravel(), written)
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            for i in range((n + step - 1) // step):
                Ops.pid = i
                args = (arg_x, arg_y, n, c, 1 << (c - 1).bit_length())
                fn(*args) if step == 1 else fn(*args, step)
        assert np.array_equal(saved, x)
        assert (reads == 1).all(), "a logical input was missed or read repeatedly"
        assert (written == 1).all(), "an element was missed or written repeatedly"
        assert np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1
        ab = float(np.max(np.abs(y - ref)))
        mass = float(np.max(np.abs(y.astype(np.float64).sum(axis=1) - 1)))
        assert ab <= 2e-6 and mass <= 1e-5, (n, c, step, ab, mass)
        errors.append([ab, mass])
        outputs.append(y)
    delta = max(float(np.max(np.abs(outputs[0] - y))) for y in outputs[1:])
    assert delta <= 3e-6
    return [max(v[0] for v in errors), max(v[1] for v in errors), delta]


def main():
    if not __debug__:
        raise RuntimeError("run without -O so assertions are active")
    import sys
    serial = "--serial" in sys.argv
    print("serial" if serial else "tile")
    funcs = bodies(serial)
    primary = bench.shapes(False)
    extra = [(n, c) for n in (1, 2, 7, 34, 35) for c in (1, 2, 7, 31, 32, 33, 37, 63, 64, 65, 127, 128, 129, 255)]
    sizes = primary + extra
    assert len(primary) == len(set(primary)) == 120
    assert len(extra) == 70 and len(set(sizes)) == 190
    assert set(bench.shapes(True)) <= set(primary)
    for group, cases in [("board_shapes", primary), ("extra_boundaries", extra)]:
        metrics = [host(t, funcs) for t in cases]
        assert all(math.isfinite(z) for v in metrics for z in v)
        print(group, "shapes", len(cases), "rows", sum(n for n, c in cases),
              "outputs_per_variant", sum(n*c for n, c in cases),
              "peak_abs,peak_mass,peak_delta", np.max(metrics, axis=0).tolist())
    print("PASS / NumPy host model only / no board measurements")


if __name__ == "__main__":
    main()
