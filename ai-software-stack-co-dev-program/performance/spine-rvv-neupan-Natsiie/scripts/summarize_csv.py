#!/usr/bin/env python3
"""Zero-dependency verifier/summarizer for all 12 raw 20-round AB/BA CSVs in data/.

Quantile convention (unified across all modules):
  nearest-rank percentile: sorted_vals[ceil(p * N) - 1]
"""
import csv
import math
import pathlib
import statistics


def pct_nearest_rank(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return s[idx]


def summarize_layernorm(path: pathlib.Path, label: str) -> None:
    by_shape: dict[str, list[tuple[float, float, float, float]]] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            by_shape.setdefault(r["shape"], []).append((
                float(r["base_ca3f8b0_us"]),
                float(r["opt_pr21_f5495f4_us"]),
                float(r["err_base"]),
                float(r["err_opt"]),
            ))
    print(f"\n=== Module 1: LayerNorm ({label}, {path.name}) ===")
    print(f"{'Shape':<10s} | {'Base Mean/P50/P99 (us)':>26s} | {'Opt Mean/P50/P99 (us)':>26s} | {'Speedup':>7s} | {'MaxErr(base/opt)':>17s}")
    for shape, vals in by_shape.items():
        b = [v[0] for v in vals]
        o = [v[1] for v in vals]
        bp50 = pct_nearest_rank(b, 0.50)
        op50 = pct_nearest_rank(o, 0.50)
        be = max(v[2] for v in vals)
        oe = max(v[3] for v in vals)
        print(
            f"{shape:<10s} | {statistics.mean(b):7.2f} / {bp50:7.2f} / {pct_nearest_rank(b, 0.99):7.2f} | "
            f"{statistics.mean(o):7.2f} / {op50:7.2f} / {pct_nearest_rank(o, 0.99):7.2f} | "
            f"{bp50 / op50:6.2f}x | {be:.1e} / {oe:.1e}"
        )


def summarize_tanh_ablation(path: pathlib.Path, label: str, opt_col: str) -> None:
    by_size: dict[int, list[dict[str, float]]] = {}
    cols = ["base_m8_div_us", "v1_m2_div_us", "v2_m2_nr2_us", "v3_m1x4_nr2_us", "v5_m4_vf_nr2_us"]
    with path.open() as f:
        for r in csv.DictReader(f):
            by_size.setdefault(int(r["size"]), []).append({c: float(r[c]) for c in cols})
    print(f"\n=== Module 2a: Tanh 6-Variant Ablation ({label}, {path.name}, opt={opt_col}) ===")
    print(f"{'Size':>10s} | {'base_m8':>8s} {'v1_m2div':>8s} {'v2_m2nr2':>8s} {'v3_m1x4':>8s} {'v5_m4vf':>8s} | {'Speedup':>7s}")
    for sz, rows in by_size.items():
        p = {c: pct_nearest_rank([r[c] for r in rows], 0.50) for c in cols}
        print(
            f"{sz:10d} | {p['base_m8_div_us']:8.2f} {p['v1_m2_div_us']:8.2f} "
            f"{p['v2_m2_nr2_us']:8.2f} {p['v3_m1x4_nr2_us']:8.2f} {p['v5_m4_vf_nr2_us']:8.2f} | "
            f"{p['base_m8_div_us'] / p[opt_col]:6.2f}x"
        )


def summarize_tanh_pr22(path: pathlib.Path, label: str) -> None:
    by_size: dict[int, list[tuple[float, float, float]]] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            by_size.setdefault(int(r["size"]), []).append((
                float(r["base_m8_div_us"]),
                float(r["head_2tier_us"]),
                float(r["head_3tier_pr22_us"]),
            ))
    print(f"\n=== Module 2b: PR #22 Final 3-Tier Tanh ({label}, {path.name}) ===")
    print(f"{'Size':>10s} | {'Base P50 (us)':>13s} | {'2-Tier P50':>10s} ({'Gain':>5s}) | {'3-Tier PR22':>11s} ({'Gain':>5s})")
    for sz, vals in by_size.items():
        b = pct_nearest_rank([v[0] for v in vals], 0.50)
        t2 = pct_nearest_rank([v[1] for v in vals], 0.50)
        t3 = pct_nearest_rank([v[2] for v in vals], 0.50)
        print(f"{sz:10d} | {b:13.3f} | {t2:10.3f} ({b / t2:4.2f}x) | {t3:11.3f} ({b / t3:4.2f}x)")


def summarize_fusion(path: pathlib.Path, label: str) -> None:
    by_n: dict[int, list[tuple[float, float]]] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            by_n.setdefault(int(r["N"]), []).append((float(r["m2_lntanh"]), float(r["m3_lntanh"])))
    print(f"\n=== Module 3: LN+Tanh Fusion Boundary ({label}, {path.name}) ===")
    print(f"{'N':>6s} | {'Unfused 3x(LN+Tanh) P50':>24s} | {'Fused 3x(LN+Tanh) P50':>22s} | {'Ratio':>7s}")
    for n, vals in by_n.items():
        u = pct_nearest_rank([v[0] for v in vals], 0.50)
        fu = pct_nearest_rank([v[1] for v in vals], 0.50)
        print(f"{n:6d} | {u:21.1f} us | {fu:19.1f} us | {u / fu:6.2f}x")


def summarize_linear(path: pathlib.Path, label: str, best_col: str) -> None:
    by_shape: dict[str, list[tuple[float, float]]] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            k = f"{r['N']}x{r['K']}x{r['Out']}"
            by_shape.setdefault(k, []).append((float(r["L0_us"]), float(r[best_col])))
    print(f"\n=== Module 4a: Narrow Linear Tiling ({label}, {path.name}, opt={best_col}) ===")
    print(f"{'Shape':<12s} | {'L0 Base P50 (us)':>16s} | {'Opt P50 (us)':>13s} | {'Speedup':>7s}")
    for shape, vals in by_shape.items():
        b = pct_nearest_rank([v[0] for v in vals], 0.50)
        o = pct_nearest_rank([v[1] for v in vals], 0.50)
        print(f"{shape:<12s} | {b:16.2f} | {o:13.2f} | {b / o:6.2f}x")


def summarize_dune(path: pathlib.Path, label: str) -> None:
    by_ns: dict[tuple[int, int], list[tuple[float, float, float, float, float]]] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            key = (int(r["N"]), int(r["stage"]))
            by_ns.setdefault(key, []).append((
                float(r["tot_us"]),
                float(r["lin_us"]),
                float(r["ln_us"]),
                float(r["tanh_us"]),
                float(r["relu_us"]),
            ))
    print(f"\n=== Module 4b: NeuPAN 6-Layer DUNE Ladder ({label}, {path.name}, N=1100) ===")
    print(f"{'Stage':>5s} | {'Tot P50 / P99 (us)':>20s} | {'Linear':>8s} | {'3xLN':>8s} | {'3xTanh':>8s} | {'ReLU':>6s} | {'Step':>6s} | {'CumGain':>7s}")
    s0 = pct_nearest_rank([v[0] for v in by_ns[(1100, 0)]], 0.50)
    prev = s0
    for st in (0, 1, 2, 3):
        vals = by_ns[(1100, st)]
        tot = [v[0] for v in vals]
        tp50 = pct_nearest_rank(tot, 0.50)
        print(
            f"   S{st} | {tp50:8.1f} / {pct_nearest_rank(tot, 0.99):8.1f} | "
            f"{pct_nearest_rank([v[1] for v in vals], 0.50):8.1f} | "
            f"{pct_nearest_rank([v[2] for v in vals], 0.50):8.1f} | "
            f"{pct_nearest_rank([v[3] for v in vals], 0.50):8.1f} | "
            f"{pct_nearest_rank([v[4] for v in vals], 0.50):6.1f} | "
            f"{prev / tp50:5.2f}x | {s0 / tp50:6.2f}x"
        )
        prev = tp50


def main() -> None:
    data_dir = pathlib.Path(__file__).resolve().parent.parent / "data"
    summarize_layernorm(data_dir / "layernorm_abba_a100.csv", "A100 VLEN=1024")
    summarize_layernorm(data_dir / "layernorm_abba_x100.csv", "X100 VLEN=256")
    summarize_tanh_ablation(data_dir / "tanh_abba_a100.csv", "A100 VLEN=1024", "v3_m1x4_nr2_us")
    summarize_tanh_ablation(data_dir / "tanh_abba_x100.csv", "X100 VLEN=256", "v2_m2_nr2_us")
    summarize_tanh_pr22(data_dir / "tanh_pr22_abba_a100.csv", "A100 VLEN=1024")
    summarize_tanh_pr22(data_dir / "tanh_pr22_abba_x100.csv", "X100 VLEN=256")
    summarize_fusion(data_dir / "dune_tanh_fusion_a100.csv", "A100 VLEN=1024")
    summarize_fusion(data_dir / "dune_tanh_fusion_x100.csv", "X100 VLEN=256")
    summarize_linear(data_dir / "linear_abba_a100.csv", "A100 VLEN=1024", "L2_us")
    summarize_linear(data_dir / "linear_abba_x100.csv", "X100 VLEN=256", "L5_us")
    summarize_dune(data_dir / "dune_full_ladder_a100.csv", "A100 VLEN=1024")
    summarize_dune(data_dir / "dune_full_ladder_x100.csv", "X100 VLEN=256")


if __name__ == "__main__":
    main()
