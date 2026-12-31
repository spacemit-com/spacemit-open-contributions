"""Unit tests only. All timing fixtures are artificial, in memory, never evidence."""
import hashlib
import io
import json
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch
import k3sm_bench as b
import k3sm_compare as c


def sample(run):
    # Artificial schema fixtures. They never leave this process.
    shapes = b.shapes(False,run)
    h = dict(kind="header", run=run, mode="full", utc="2000-01-01T00:00:00+00:00",
             system={"os":"test-only"}, model="TEST ONLY", machine="riscv64",
             python="test",kernel="test",numpy="test",triton="test",
             cpu={},runtime=dict.fromkeys(("cpu_arch","current_arch_id","num_cores",
                                            "num_of_stream_threads"),"test"),
             threads=dict.fromkeys(("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS",
                                    "MKL_NUM_THREADS","OMP_THREAD_LIMIT"),"1"),
             allowed_cpu=1, dtype="fp32", driver="SpineTriton CPUDriver",
             cycles=b.CYCLES, guard=b.GUARD, max_loops=b.MAX_REPEATS, input_seed=b.PER_SHAPE_SEED,
             warm=b.WARM, target_ns=b.TARGET_NS, shuffle_seed=b.ORDER_SEED, cases=len(shapes),
             unit="ns per loop batch",
             sources={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                      for f in ("k3sm_bench.py","k3sm_kernels.py")})
    yield h
    for i,(n,col) in enumerate(shapes):
        slot = i if run==1 else len(shapes)-1-i
        blocks=[]
        for j in range(b.CYCLES):
            seq=b.schedule(slot,j,run)
            blocks.append([seq,[{"1":100,"2":200,"4":50}[k] for k in seq]])
        yield dict(kind="shape",n=n,c=col,width=1<<(col-1).bit_length(),loops=2,thread_masks={"1":1},
                   blocks=blocks,checks={k:[0,0,0] for k in "124"},align64=[0,0],
                   input_sha256="0"*64,deltas={k:0 for k in "124"})
    yield dict(kind="done",cases=len(shapes),utc=h["utc"])


def read(rows):
    mock = io.StringIO()
    for row in rows:
        print(json.dumps(row),file=mock)
    with patch.object(Path,"read_text",return_value=mock.getvalue()):
        return c.read_run("never-written")


class Checks(TestCase):
    def test_summary(self):
        from contextlib import redirect_stdout
        from k3sm_summary import tables
        buf = io.StringIO()
        with redirect_stdout(buf):
            tables(read(sample(1)),read(sample(2)))
        s=buf.getvalue()
        self.assertEqual(s.count("↑2.000"),120)
        self.assertEqual(s.count("↓0.500"),120)
        self.assertIn("|128→129|1.000|1.000|",s)

    def test_balance(self):
        for i in range(120):
            for j in range(b.CYCLES):
                s = b.schedule(i,j,1)
                self.assertEqual(s, s[::-1])
                self.assertEqual(s[:3], b.schedule(i,j,2)[3:])
            for pos in range(6):
                self.assertEqual(sorted(b.schedule(i,j,1)[pos] for j in range(12)),
                                 sorted("124"*4))

    def test_correct_ratios(self):
        rows = list(c.compare(read(sample(1)),read(sample(2))))
        self.assertEqual(len(rows),360)
        self.assertEqual([r["speedup"] for r in rows[:3]],[2,.5,4])
        self.assertEqual([r["conclusion"] for r in rows[:3]],["gain","regression","gain"])
        self.assertEqual(rows[0]["ref_ns"],50)
        self.assertEqual(c.direction([.8]*5+[2]*7),"unclear")
        self.assertEqual(c.direction([1.01]*12),"unclear")

    def test_reject_invalid(self):
        for edit in (lambda d:d.pop(),lambda d:d.pop(10),
                     lambda d:d[0]["threads"].__setitem__("OMP_NUM_THREADS","2"),
                     lambda d:d[1]["thread_masks"].clear(),
                     lambda d:d[0]["sources"].clear(),
                     lambda d:d[1]["blocks"][0].__setitem__(0,"111111"),
                     lambda d:d[1]["blocks"][0][1].__setitem__(2,0),
                     lambda d:d[1]["checks"]["4"].__setitem__(0,.001),
                     lambda d:d[1]["checks"]["4"].__setitem__(1,float("nan")),
                     lambda d:d[1]["checks"]["2"].__setitem__(2,.1),
                     lambda d:d[1].__setitem__("loops",0)):
            rows=list(sample(1))
            edit(rows)
            with self.assertRaises(ValueError):
                read(rows)

    def test_mismatched_runs(self):
        a=read(sample(1))
        for edit in (lambda d:d[0].__setitem__("allowed_cpu",2),
                     lambda d:d[0]["runtime"].__setitem__("num_of_stream_threads","2"),
                     lambda d:d[1][3,31][0].__setitem__("input_sha256","a"*64)):
            other=read(sample(2))
            edit(other)
            with self.assertRaises(ValueError):
                list(c.compare(a,other))


class EvidenceChecks(TestCase):
    folder = Path(__file__).with_name("evidence")

    def test_reject_truncated_boundary_and_wrong_sentinel_count(self):
        from k3sm_review import boundaries
        lines = (self.folder/"boundary.csv").read_text("utf-8").splitlines()
        with self.assertRaises(ValueError), patch.object(Path, "open", return_value=io.StringIO("\n".join(lines[:-1]))):
            boundaries(Path("unused"))
        i = next(j for j,line in enumerate(lines) if line.endswith(",unwritten"))
        fields = lines[i].split(",")
        fields[6] = "1"
        lines[i] = ",".join(fields)
        with self.assertRaises(ValueError), patch.object(Path, "open", return_value=io.StringIO("\n".join(lines))):
            boundaries(Path("unused"))

    def test_no_mixing_layouts(self):
        with self.assertRaises(ValueError):
            list(c.compare(c.read_run(self.folder/"run1.jsonl"),c.read_run(self.folder/"serial2.jsonl")))

    def test_cross_rejects_corrupted_first_batch(self):
        from k3sm_review import paired_cross
        h,_ = c.read_run(self.folder/"run1.jsonl")
        fixed = {k:v for k,v in h.items() if k not in ("run","utc","mode","layout","sources","cases","cycles")}
        lines = (self.folder/"cross1.jsonl").read_text("utf-8").splitlines()
        row = json.loads(lines[1])
        row["blocks"][0][1][0] = -1
        lines[1] = json.dumps(row)
        with self.assertRaisesRegex(ValueError, "cross order or time"):
            with patch.object(Path, "read_text", return_value="\n".join(lines)):
                list(paired_cross(self.folder,fixed,{}))


if __name__ == "__main__":
    main()
