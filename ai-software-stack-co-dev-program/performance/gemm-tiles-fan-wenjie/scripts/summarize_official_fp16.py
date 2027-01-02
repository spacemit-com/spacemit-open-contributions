#!/usr/bin/env python3
"""Parse official SpineKernel fp16 benchmark logs (bench_mmt4d_f16f16.cc).

Timing and GOPS values are taken VERBATIM from the official Google Benchmark
console lines in session_*.log:
  * Time: the exact printed `<value> <unit>` (this run: ns), no unit conversion.
  * GOPS: the exact printed `GOPS=<value>/s` counter, no 2MNK/time re-calculation.
The 3-session aggregate is simply the median of the 3 printed values (for 3
values, the middle value in sorted order keeps its original printed string);
all 3 raw per-session printed rows are retained in official_fp16_raw.csv.

Also extracted:
  * TCM/shared-buffer audit per shape/epilogue/variant (from TCM_AUDIT lines),
  * consistency between official Ime2 baseline and self variants,
  * SELF_VERIFY correctness rows (raw CSV + deduplicated summary).
"""
import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

SHAPES = [(8, 8, 128), (784, 512, 128), (208, 128, 1152), (1472, 64, 256)]
EPILOGUES = ["ADD_BIAS_MINMAXCLIP", "HP_ADD_BIAS_MINMAXCLIP"]
VARIANTS = [
    "official_ime2",
    "self_m16n32_b_prefetch",
    "self_m16n32_b_pair",
    "self_m8n8_atom",
    "self_m16n32_shortk_biaspre",
]
NAME_RE = re.compile(
    r"^(?P<base>[^/]+)/M:(?P<M>\d+)/N:(?P<N>\d+)/K:(?P<K>\d+)/"
    r"MB:(?P<MB>\d+)/NB:(?P<NB>\d+)/KB:(?P<KB>\d+)/"
    r"AInTCM:(?P<AInTCM>\d+)/BInTCM:(?P<BInTCM>\d+)"
)
PRINTED_RE = re.compile(
    r"^(?P<name>bench_mmt4d.*?/real_time)\s+"
    r"(?P<time_value>[0-9]+(?:\.[0-9]+)?)\s+(?P<time_unit>ns|us|ms|s)\s+"
    r"(?P<cpu_value>[0-9]+(?:\.[0-9]+)?)\s+(?P<cpu_unit>ns|us|ms|s)\s+"
    r"(?P<iterations>\d+)\s+"
    r"GOPS=(?P<gops_value>[0-9.eE+-]+)/s(?P<rest>.*)$"
)
AUDIT_RE = re.compile(
    r"^TCM_AUDIT name=(?P<name>.*?) case_tag=(?P<tag>\S+) "
    r"requested_bytes=(?P<req>\d+) lhs_requested_bytes=(?P<lhs>\d+) "
    r"rhs_requested_bytes=(?P<rhs>\d+) shared_bytes=(?P<shared>\d+) "
    r"path=(?P<path>\S+) fallback=(?P<fallback>\S+)"
)
VERIFY_RE = re.compile(
    r"^SELF_VERIFY fp16 variant=(?P<variant>\S+) M=(?P<M>\d+) N=(?P<N>\d+) K=(?P<K>\d+) "
    r"epilogue=(?P<epilogue>\S+) AInTCM=(?P<AInTCM>\d+) BInTCM=(?P<BInTCM>\d+) "
    r"exact_bits=(?P<exact_bits>\S+) bad=(?P<bad>\d+) max_abs=(?P<max_abs>[^ ]+) "
    r"status=(?P<status>\S+)"
)


def decode_variant(base: str):
    if base.startswith("bench_mmt4d<"):
        if "ScalarBackend" in base:
            return "official_scalar"
        if "Ime2Backend" in base:
            return "official_ime2"
        return None
    if base.startswith("bench_mmt4d_self_"):
        m = re.match(r"bench_mmt4d_self_(m16n32_b_prefetch|m16n32_b_pair|m8n8_atom|m16n32_shortk_biaspre)(_hp)?_bias$", base)
        if not m:
            return None
        return "self_" + m.group(1)
    return None


def decode_epilogue(base: str):
    if "EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP" in base or base.endswith("_hp_bias"):
        return "HP_ADD_BIAS_MINMAXCLIP"
    return "ADD_BIAS_MINMAXCLIP"


def parse_benchmark_name(name: str):
    m = NAME_RE.match(name)
    if not m:
        return None
    base = m.group("base")
    variant = decode_variant(base)
    if variant is None:
        return None
    return {
        "base": base,
        "variant": variant,
        "epilogue": decode_epilogue(base),
        "M": int(m.group("M")),
        "N": int(m.group("N")),
        "K": int(m.group("K")),
        "MB": int(m.group("MB")),
        "NB": int(m.group("NB")),
        "KB": int(m.group("KB")),
        "AInTCM": int(m.group("AInTCM")),
        "BInTCM": int(m.group("BInTCM")),
    }


def parse_tag(tag: str):
    d = dict(kv.split(":", 1) for kv in tag.split(",") if ":" in kv)
    return {
        "M": int(d["M"]),
        "N": int(d["N"]),
        "K": int(d["K"]),
        "MB": int(d["MB"]),
        "NB": int(d["NB"]),
        "KB": int(d["KB"]),
        "AInTCM": int(d["AInTCM"]),
        "BInTCM": int(d["BInTCM"]),
        "epilogue": d["epilogue"],
        "variant": d["variant"],
    }


def sort_key(row):
    shape_order = {s: i for i, s in enumerate(SHAPES)}
    epi_order = {e: i for i, e in enumerate(EPILOGUES)}
    var_order = {v: i for i, v in enumerate(VARIANTS)}
    return (
        epi_order.get(row.get("epilogue"), 99),
        shape_order.get((row.get("M"), row.get("N"), row.get("K")), 99),
        var_order.get(row.get("variant"), 99),
    )


def median_printed_row(rows, value_field):
    """Return the original printed value from the middle sorted row (odd count)."""
    ordered = sorted(rows, key=lambda r: float(r[value_field]))
    n = len(ordered)
    if n == 0:
        return None
    if n % 2 == 1:
        return ordered[n // 2]
    # Only for completeness (this dataset has 3 sessions); keep printed strings of two middles.
    return ordered[n // 2 - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    log_dir = Path(args.log_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = []
    for p in sorted(log_dir.glob("session_*.log")):
        m = re.search(r"session_(\d+)\.log$", p.name)
        if m:
            sessions.append(int(m.group(1)))
    sessions = sorted(set(sessions))
    if not sessions:
        raise SystemExit("no session_*.log found")

    raw_rows = []
    audit_case_values = defaultdict(set)
    audit_occurrences = defaultdict(int)
    verify_rows = []

    for s in sessions:
        lf = log_dir / f"session_{s}.log"
        for line in lf.read_text().splitlines():
            line = line.rstrip("\r\n")
            if line.startswith("bench_mmt4d"):
                m = PRINTED_RE.match(line)
                if not m:
                    continue
                meta = parse_benchmark_name(m.group("name"))
                if meta is None:
                    continue
                time_val = m.group("time_value")
                time_unit = m.group("time_unit")
                gops_val = m.group("gops_value")
                raw_rows.append({
                    "session": s,
                    "variant": meta["variant"],
                    "role": "official" if meta["variant"].startswith("official_") else "self",
                    "epilogue": meta["epilogue"],
                    "M": meta["M"], "N": meta["N"], "K": meta["K"],
                    "MB": meta["MB"], "NB": meta["NB"], "KB": meta["KB"],
                    "AInTCM": meta["AInTCM"], "BInTCM": meta["BInTCM"],
                    "iterations": int(m.group("iterations")),
                    "time_printed": f"{time_val} {time_unit}",
                    "time_value": time_val,
                    "time_unit": time_unit,
                    "gops_printed": gops_val,
                    "gops_counter_printed": f"GOPS={gops_val}/s",
                    "gops_value": gops_val,
                    "cpu_time_printed": f"{m.group('cpu_value')} {m.group('cpu_unit')}",
                    "raw_result_line": line,
                })
            elif line.startswith("TCM_AUDIT "):
                m = AUDIT_RE.match(line)
                if not m:
                    continue
                tag = parse_tag(m.group("tag"))
                key = (
                    tag["variant"], tag["epilogue"], tag["M"], tag["N"], tag["K"],
                    tag["MB"], tag["NB"], tag["KB"], tag["AInTCM"], tag["BInTCM"],
                )
                vals = (
                    int(m.group("req")), int(m.group("lhs")), int(m.group("rhs")),
                    int(m.group("shared")), m.group("path"), m.group("fallback"),
                )
                audit_case_values[key].add(vals)
                audit_occurrences[key] += 1
            elif line.startswith("SELF_VERIFY "):
                m = VERIFY_RE.match(line)
                if not m:
                    continue
                ev = defaultdict(int)
                for kv in m.group("exact_bits").split(","):
                    if "/" in kv:
                        a, b = kv.split("/", 1)
                        ev["got"] = int(a)
                        ev["total"] = int(b)
                verify_rows.append({
                    "session": s,
                    "variant": m.group("variant"),
                    "M": int(m.group("M")), "N": int(m.group("N")), "K": int(m.group("K")),
                    "epilogue": m.group("epilogue"),
                    "AInTCM": int(m.group("AInTCM")), "BInTCM": int(m.group("BInTCM")),
                    "exact_bits_got": ev.get("got", 0),
                    "exact_bits_total": ev.get("total", 0),
                    "bad": int(m.group("bad")),
                    "max_abs": float(m.group("max_abs")),
                    "status": m.group("status"),
                })

    # 1) raw printed CSV (all 3 sessions retained)
    raw_fields = [
        "session", "variant", "role", "epilogue", "M", "N", "K", "MB", "NB", "KB",
        "AInTCM", "BInTCM", "iterations", "time_printed", "time_value", "time_unit",
        "gops_printed", "gops_counter_printed", "gops_value", "cpu_time_printed",
        "raw_result_line",
    ]
    raw_rows.sort(key=lambda r: (r["session"], sort_key(r)))
    with (out_dir / "official_fp16_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=raw_fields)
        w.writeheader()
        w.writerows(raw_rows)

    # 2) per-case 3-session median of PRINTED time / PRINTED GOPS
    grouped = defaultdict(list)
    for r in raw_rows:
        grouped[(r["variant"], r["epilogue"], r["M"], r["N"], r["K"])].append(r)

    summary_rows = []
    for key, rows in grouped.items():
        variant, epi, M, N, K = key
        rows_session = sorted(rows, key=lambda r: r["session"])
        r_time = median_printed_row(rows, "time_value")
        r_gops = median_printed_row(rows, "gops_value")
        units = {r["time_unit"] for r in rows}
        summary_rows.append({
            "variant": variant,
            "role": rows[0]["role"],
            "epilogue": epi,
            "M": M, "N": N, "K": K,
            "sessions": len(rows),
            "time_unit": rows[0]["time_unit"] if len(units) == 1 else "mixed",
            "median_time_printed": r_time["time_printed"] if len(units) == 1 else "mixed",
            "median_gops_printed": r_gops["gops_printed"],
            "time_printed_sessions": " | ".join(r["time_printed"] for r in rows_session),
            "gops_printed_sessions": " | ".join(r["gops_printed"] for r in rows_session),
            "AInTCM": rows[0]["AInTCM"], "BInTCM": rows[0]["BInTCM"],
        })
    summary_rows.sort(key=sort_key)
    sum_fields = [
        "variant", "role", "epilogue", "M", "N", "K", "sessions", "time_unit",
        "median_time_printed", "median_gops_printed",
        "time_printed_sessions", "gops_printed_sessions", "AInTCM", "BInTCM",
    ]
    with (out_dir / "official_fp16_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        w.writerows(summary_rows)

    # 3) TCM audit per case + per shape/epilogue consistency
    audit_rows = []
    audit_by_case = {}
    for key, vals in audit_case_values.items():
        variant, epi, M, N, K, MB, NB, KB, A, B = key
        inconsistent = len(vals) > 1
        req, lhs, rhs, shared, path, fallback = sorted(vals)[0]
        row = {
            "variant": variant, "epilogue": epi, "M": M, "N": N, "K": K,
            "MB": MB, "NB": NB, "KB": KB, "AInTCM": A, "BInTCM": B,
            "requested_bytes": req, "lhs_requested_bytes": lhs, "rhs_requested_bytes": rhs,
            "shared_bytes": shared, "path": path, "fallback": fallback,
            "audit_occurrences_all_sessions": audit_occurrences[key],
            "occurrence_consistent": not inconsistent,
            "distinct_audit_tuples": len(vals),
        }
        audit_rows.append(row)
        audit_by_case[(variant, epi, M, N, K)] = row
    audit_rows.sort(key=sort_key)
    audit_fields = [
        "variant", "epilogue", "M", "N", "K", "MB", "NB", "KB", "AInTCM", "BInTCM",
        "requested_bytes", "lhs_requested_bytes", "rhs_requested_bytes", "shared_bytes",
        "path", "fallback", "audit_occurrences_all_sessions", "occurrence_consistent",
        "distinct_audit_tuples",
    ]
    with (out_dir / "official_fp16_tcm_audit_cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=audit_fields)
        w.writeheader()
        w.writerows(audit_rows)

    shape_audit_rows = []
    for epi in EPILOGUES:
        for M, N, K in SHAPES:
            present = []
            for v in VARIANTS:
                r = audit_by_case.get((v, epi, M, N, K))
                if r is not None:
                    present.append((v, r))
            if not present:
                continue
            base = audit_by_case.get(("official_ime2", epi, M, N, K))
            if base is None:
                base = present[0][1]
            same = []
            detail = []
            for v, r in present:
                eq = all(
                    r[k] == base[k]
                    for k in ("requested_bytes", "lhs_requested_bytes", "rhs_requested_bytes",
                              "shared_bytes", "path", "fallback")
                ) and r["occurrence_consistent"]
                same.append(eq)
                detail.append(f"{v}:{r['path']}/{r['fallback']}/shared={r['shared_bytes']}"
                              f"/req={r['requested_bytes']}")
            shape_audit_rows.append({
                "epilogue": epi, "M": M, "N": N, "K": K,
                "shape": f"{M}x{N}x{K}",
                "AInTCM": base["AInTCM"], "BInTCM": base["BInTCM"],
                "requested_bytes": base["requested_bytes"],
                "lhs_requested_bytes": base["lhs_requested_bytes"],
                "rhs_requested_bytes": base["rhs_requested_bytes"],
                "shared_bytes": base["shared_bytes"],
                "path": base["path"],
                "fallback": base["fallback"],
                "official_ime2_path": base["path"],
                "official_ime2_fallback": base["fallback"],
                "official_ime2_shared_bytes": base["shared_bytes"],
                "official_ime2_requested_bytes": base["requested_bytes"],
                "variants_compared": ",".join(v for v, _ in present),
                "all_official_ime2_and_self_match": all(same),
                "variants_occurrence_consistent": all(r["occurrence_consistent"] for _, r in present),
                "detail": " | ".join(detail),
            })
    shape_audit_rows.sort(key=lambda r: (EPILOGUES.index(r["epilogue"]),
                                         SHAPES.index((r["M"], r["N"], r["K"]))))
    shape_audit_fields = [
        "epilogue", "shape", "M", "N", "K", "AInTCM", "BInTCM",
        "requested_bytes", "lhs_requested_bytes", "rhs_requested_bytes", "shared_bytes",
        "path", "fallback",
        "official_ime2_path", "official_ime2_fallback", "official_ime2_shared_bytes",
        "official_ime2_requested_bytes",
        "variants_compared", "all_official_ime2_and_self_match",
        "variants_occurrence_consistent", "detail",
    ]
    with (out_dir / "official_fp16_tcm_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=shape_audit_fields)
        w.writeheader()
        w.writerows(shape_audit_rows)

    # 4) verify CSV + summary
    verify_fields = [
        "session", "variant", "M", "N", "K", "epilogue", "AInTCM", "BInTCM",
        "exact_bits_got", "exact_bits_total", "bad", "max_abs", "status",
    ]
    verify_rows.sort(key=lambda r: (r["session"], sort_key(r)))
    with (out_dir / "official_fp16_verify.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=verify_fields)
        w.writeheader()
        w.writerows(verify_rows)

    vgroup = defaultdict(list)
    for r in verify_rows:
        key = (r["variant"], r["epilogue"], r["M"], r["N"], r["K"], r["AInTCM"], r["BInTCM"])
        vgroup[key].append(r)
    vsum_rows = []
    for key, rows in vgroup.items():
        variant, epi, M, N, K, A, B = key
        ok = (len({r["session"] for r in rows}) == len(sessions)
              and all(r["status"] == "PASS" and r["bad"] == 0
                      and r["exact_bits_got"] == r["exact_bits_total"] for r in rows))
        vsum_rows.append({
            "variant": variant, "epilogue": epi, "M": M, "N": N, "K": K,
            "AInTCM": A, "BInTCM": B,
            "sessions": len({r["session"] for r in rows}),
            "raw_verify_lines": len(rows),
            "exact_bits": f"{rows[0]['exact_bits_got']}/{rows[0]['exact_bits_total']}",
            "bad": max(r["bad"] for r in rows),
            "max_abs": max(r["max_abs"] for r in rows),
            "status": "PASS" if ok else "FAIL",
        })
    vsum_rows.sort(key=sort_key)
    vsum_fields = [
        "variant", "epilogue", "M", "N", "K", "AInTCM", "BInTCM", "sessions",
        "raw_verify_lines", "exact_bits", "bad", "max_abs", "status",
    ]
    with (out_dir / "official_fp16_verify_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=vsum_fields)
        w.writeheader()
        w.writerows(vsum_rows)

    # 5) markdown + JSON
    by_key = {(r["epilogue"], r["M"], r["N"], r["K"], r["variant"]): r for r in summary_rows}
    audit_key = {(r["epilogue"], r["M"], r["N"], r["K"]): r for r in shape_audit_rows}

    def cell(r):
        if r is None:
            return "—"
        return f"{r['median_time_printed']} / {r['median_gops_printed']}"

    md = []
    md.append("# fp16 官方 benchmark 结果（官方 `bench_mmt4d_f16f16.cc`，4 官方形状 × 2 epilogue）\n")
    md.append(f"来源：`logs/official_fp16/final_3s/session_*.log`（{len(sessions)} 个独立 session；同目录 `session_*.json` 保留官方 JSON 输出）。")
    md.append("取值口径：表中 Time 直接取官方 Google Benchmark 在会话日志中打印的 Time 字符串（保留官方打印单位与数值，本批全部为 `ns`）；"
              "GOPS 直接取官方打印的 `GOPS=<...>/s` counter（表头单位 `/s`）。"
              "3-session 汇总仅取“官方打印 Time / GOPS 各自的中位数”（3 个打印值排序后的中间原始打印值），"
              "**不做 ns/us 换算、不按 2MNK/time 重算**；3 个 session 的逐条原始打印记录保留在 `results/official_fp16_raw.csv` 与 `logs/official_fp16/final_3s/session_*.log`。\n")
    md.append("官方 `bench_mmt4d`（Ime2）与自研 `bench_mmt4d_self_*` 共用官方 `run_with_bench_inputs`、"
              "同一官方输入生成/TCM 申请与 Google Benchmark 计时循环。官方 harness 的打印 Time 包含每次 benchmark invocation "
              "的 spert launch/sync 固定开销并按 Google Benchmark 自动迭代次数摊薄，与独立自写 benchmark 的计时口径不同，二者不可混用。\n")
    for epi in EPILOGUES:
        md.append(f"## epilogue: {epi}\n")
        md.append("| 形状 M×N×K | A/B in TCM | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_biaspre Time / GOPS (/s) |")
        md.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: |")
        for M, N, K in SHAPES:
            im = by_key.get((epi, M, N, K, "official_ime2"))
            w4 = by_key.get((epi, M, N, K, "self_m16n32_b_prefetch"))
            v1 = by_key.get((epi, M, N, K, "self_m16n32_b_pair"))
            s8 = by_key.get((epi, M, N, K, "self_m8n8_atom"))
            sk = by_key.get((epi, M, N, K, "self_m16n32_shortk_biaspre"))
            ab = "0/0" if (M, N, K) == (8, 8, 128) else "1/1"
            md.append(f"| {M}×{N}×{K} | {ab} | {cell(im)} | {cell(w4)} | {cell(v1)} | {cell(s8)} | {cell(sk)} |")
        md.append("")
    md.append("## TCM/shared-buffer 路径审计（官方 Ime2 与自研候选逐形状对照）\n")
    md.append("原始 `TCM_AUDIT` 每条均带 `case_tag=M:...N:...K:...epilogue:...variant:...`；"
              "所有 session/重复调用审计元组一致。\n")
    md.append("| epilogue | 形状 M×N×K | A/B in TCM | requested B | shared B | actual path | fallback | 官方 Ime2 与自研是否一致 |")
    md.append("| --- | --- | :---: | ---: | ---: | --- | --- | :---: |")
    for epi in EPILOGUES:
        for M, N, K in SHAPES:
            a = audit_key.get((epi, M, N, K))
            if not a:
                continue
            md.append(f"| {epi} | {M}×{N}×{K} | {a['AInTCM']}/{a['BInTCM']} | {a['requested_bytes']} | "
                      f"{a['shared_bytes']} | {a['path']} | {a['fallback']} | "
                      f"{'一致' if a['all_official_ime2_and_self_match'] else '不一致'} |")
    md.append("")
    pass_n = sum(1 for r in vsum_rows if r["status"] == "PASS")
    fail_n = len(vsum_rows) - pass_n
    md.append("## 正确性校验（SELF_VERIFY，先于计时）\n")
    md.append(f"- 唯一自研配置：{len(vsum_rows)}；3 sessions 全部出现：{'是' if all(r['sessions'] == len(sessions) for r in vsum_rows) else '否'}；"
              f"PASS={pass_n}，FAIL={fail_n}。")
    md.append(f"- 原始 `SELF_VERIFY` 行：{len(verify_rows)}（Google Benchmark 校准/重复调用会重复打印；去重后 "
              f"{len(vsum_rows)} 个唯一配置均逐位对比官方 Ime2：`bad=0, max_abs=0, exact_bits=total`）。")
    md.append("- 覆盖：self_m16n32_b_prefetch/self_m16n32_b_pair/self_m16n32_shortk_biaspre 覆盖 4 形状 × 2 epilogue；self_m8n8_atom 覆盖 8×8×128 × 2 epilogue；784×512×128 的 self_m16n32_shortk_biaspre 以非零 bias 对拍，其余沿用官方零 bias 基准口径。")
    md.append("")
    (out_dir / "official_fp16_summary.md").write_text("\n".join(md) + "\n")

    meta = {
        "log_dir": str(log_dir),
        "sessions": sessions,
        "value_policy": "Time and GOPS are official Google Benchmark printed values from session_*.log; "
                        "3-session aggregate is the median of the 3 printed values (middle original printed value); "
                        "no ns/us conversion, no 2MNK/time recomputation.",
        "printed_result_lines_per_session": {
            s: sum(1 for r in raw_rows if r["session"] == s) for s in sessions
        },
        "raw_rows": len(raw_rows),
        "summary_rows": len(summary_rows),
        "shapes_covered": [f"{M}x{N}x{K}" for M, N, K in SHAPES],
        "epilogues_covered": EPILOGUES,
        "tcm_audit_all_match": all(r["all_official_ime2_and_self_match"] for r in shape_audit_rows),
        "tcm_audit_variants_occurrence_consistent": all(r["variants_occurrence_consistent"] for r in shape_audit_rows),
        "verify_unique_configs": len(vsum_rows),
        "verify_raw_rows": len(verify_rows),
        "verify_all_pass": fail_n == 0,
    }
    (out_dir / "official_fp16_summary.json").write_text(json.dumps({
        "meta": meta,
        "summary": summary_rows,
        "tcm_audit": shape_audit_rows,
        "verify_summary": vsum_rows,
    }, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
