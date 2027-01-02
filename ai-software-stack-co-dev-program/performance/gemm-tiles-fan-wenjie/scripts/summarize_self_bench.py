#!/usr/bin/env python3
"""Parse raw self_bench session logs and build raw/summary tables.

Input: logs containing session_1.log, session_2.log, session_3.log produced by
scripts/run_self_bench.sh (self_bench --session N --rounds 3 --filter all).

Outputs:
  self_timing_raw.csv      every TIMING row (one row per session/round/variant)
  self_timing_summary.csv  per shape+epilogue+variant median over all rounds
  self_verify.csv         every VERIFY row
  self_verify_summary.csv unique verify config across sessions (worst status/max errors)
  self_fp16_summary.csv    fp16 per shape+epilogue official vs self table
  self_fp32_summary.csv    fp32 per shape official fallback vs self table
  self_summary.json        metadata + structured summary
  self_summary.md          human-readable tables

Median definition: statistics.median over all raw TIMING samples for the same
(group, M, N, K, epilogue, variant), i.e. all sessions x all rounds pooled
(3 sessions x 3 rounds = 9 samples per variant unless noted).
GOPS = 2*M*N*K / per_call_ns (same formula as emitted by self_bench).
"""

import argparse
import csv
import glob
import json
import os
import statistics
import sys
from collections import OrderedDict, defaultdict


def parse_kv(line):
    d = {}
    for tok in line.strip().split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            d[k] = v
    return d


def median(vals):
    return statistics.median(vals) if vals else float("nan")


def fmt(x, nd=3):
    if isinstance(x, float):
        if x != x:
            return "nan"
        if abs(x) >= 1e6:
            return f"{x:.0f}"
        return f"{x:.{nd}f}"
    return str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    timing_rows = []
    verify_rows = []
    input_rows = []
    tcm_rows = []
    pack_rows = []
    dispatch_lines = []
    session_meta = []

    files = sorted(glob.glob(os.path.join(args.log_dir, "session_*.log")))
    if not files:
        print("no session logs in " + args.log_dir, file=sys.stderr)
        return 1
    for path in files:
        log_name = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("TIMING "):
                    d = parse_kv(line)
                    timing_rows.append(d)
                elif line.startswith("VERIFY "):
                    d = parse_kv(line)
                    d["_log"] = log_name
                    verify_rows.append(d)
                elif line.startswith("INPUT "):
                    input_rows.append(parse_kv(line))
                elif line.startswith("TCM_ALLOC "):
                    tcm_rows.append(parse_kv(line))
                elif line.startswith("PACK "):
                    pack_rows.append(parse_kv(line))
                elif line.startswith("DISPATCH "):
                    dispatch_lines.append(line)
                elif line.startswith("SESSION_") or line.startswith("SELF_BENCH_"):
                    session_meta.append(line)

    if not timing_rows:
        print("no TIMING rows parsed", file=sys.stderr)
        return 1

    # Raw timing CSV (verbatim numeric fields).
    raw_fields = ["session", "round", "rounds", "order", "group", "M", "N", "K",
                  "epilogue", "variant", "role", "path", "pack_timed",
                  "tcm_copy_timed", "warmup_iters", "warmup_scope", "iters",
                  "total_ns", "per_call_ns", "per_call_us", "gops"]
    with open(os.path.join(args.out_dir, "self_timing_raw.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=raw_fields, extrasaction="ignore")
        w.writeheader()
        for d in timing_rows:
            w.writerow(d)

    # Group timings by shape key.
    groups = OrderedDict()
    for d in timing_rows:
        key = (d["group"], int(d["M"]), int(d["N"]), int(d["K"]),
               d.get("epilogue", ""), d["variant"])
        groups.setdefault(key, []).append(d)

    summary = []
    for key, rows in groups.items():
        grp, M, N, K, epi, variant = key
        per_ns = [float(r["per_call_ns"]) for r in rows]
        per_us = [float(r["per_call_us"]) for r in rows]
        gops = [float(r["gops"]) for r in rows]
        tot_ns = [float(r["total_ns"]) for r in rows]
        row0 = rows[0]
        summary.append({
            "group": grp, "M": M, "N": N, "K": K, "epilogue": epi,
            "variant": variant, "role": row0.get("role", ""),
            "path": row0.get("path", ""),
            "pack_timed": row0.get("pack_timed", ""),
            "tcm_copy_timed": row0.get("tcm_copy_timed", "0"),
            "samples": len(rows),
            "sessions": len(set(r["session"] for r in rows)),
            "rounds_per_session": len(set((r["session"], r["round"]) for r in rows)) // max(1, len(set(r["session"] for r in rows))),
            "median_total_ns": median(tot_ns),
            "median_per_call_ns": median(per_ns),
            "median_per_call_us": median(per_us),
            "median_gops": median(gops),
            "min_gops": min(gops),
            "max_gops": max(gops),
            "all_total_ns": ";".join(r["total_ns"] for r in rows),
        })

    sm_fields = ["group", "M", "N", "K", "epilogue", "variant", "role", "path",
                 "pack_timed", "tcm_copy_timed", "samples", "sessions",
                 "rounds_per_session", "median_total_ns", "median_per_call_ns",
                 "median_per_call_us", "median_gops", "min_gops", "max_gops",
                 "all_total_ns"]
    with open(os.path.join(args.out_dir, "self_timing_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sm_fields, extrasaction="ignore")
        w.writeheader()
        for r in summary:
            w.writerow(r)

    # Verify CSV.
    vfields = ["group", "M", "N", "K", "epilogue", "variant", "path", "ref",
               "actual_ref_path", "bits_compare", "exact_bits", "bad",
               "max_abs", "tol", "status"]
    with open(os.path.join(args.out_dir, "self_verify.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=vfields, extrasaction="ignore")
        w.writeheader()
        for d in verify_rows:
            w.writerow(d)

    # Unique verify summary (one row per config+variant, pooled over sessions).
    vgroups = OrderedDict()
    for d in verify_rows:
        key = (d["group"], d["M"], d["N"], d["K"], d.get("epilogue", ""), d["variant"])
        vgroups.setdefault(key, []).append(d)
    vsummary = []
    for key, rows in vgroups.items():
        grp, M, N, K, epi, variant = key
        statuses = [r.get("status", "?") for r in rows]
        worst = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")
        r0 = rows[0]
        vsummary.append({
            "group": grp, "M": M, "N": N, "K": K, "epilogue": epi,
            "variant": variant, "path": r0.get("path", ""),
            "ref": r0.get("ref", ""),
            "actual_ref_path": r0.get("actual_ref_path", ""),
            "bits_compare": r0.get("bits_compare", ""),
            "exact_bits": r0.get("exact_bits", ""),
            "bad_max": max(int(r.get("bad", "0") or 0) for r in rows),
            "max_abs_max": max(float(r.get("max_abs", "0") or 0.0) for r in rows),
            "tol": r0.get("tol", ""),
            "sessions": len(set(r.get("_log", "") for r in rows)),
            "worst_status": worst,
            "all_statuses": ";".join(statuses),
        })
    vs_fields = ["group", "M", "N", "K", "epilogue", "variant", "path", "ref",
                 "actual_ref_path", "bits_compare", "exact_bits", "bad_max",
                 "max_abs_max", "tol", "sessions", "worst_status", "all_statuses"]
    with open(os.path.join(args.out_dir, "self_verify_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=vs_fields, extrasaction="ignore")
        w.writeheader()
        for r in vsummary:
            w.writerow(r)

    # Helpers to look up summary rows.
    def get_row(grp, M, N, K, epi, variant):
        for r in summary:
            if (r["group"], r["M"], r["N"], r["K"], r["epilogue"], r["variant"]) == (grp, M, N, K, epi, variant):
                return r
        return None

    shape_order_fp16 = [(8, 8, 128), (784, 512, 128), (208, 128, 1152), (1472, 64, 256)]
    fp16_epilogues = ["ADD_BIAS_MINMAXCLIP", "HP_ADD_BIAS_MINMAXCLIP"]
    # Archived logs (final_3s3r) use the historical name; updated self_bench.cc uses the
    # current E8 candidate name. Keep both reproducible from their own raw logs.
    shortk_variant = "self_m16n32_shortk_biaspre" if any(
        r["variant"] == "self_m16n32_shortk_biaspre" for r in summary
    ) else "self_m16n32_shortk_tcm"
    fp16_variants = ["official_scalar", "official_ime2", "self_m16n32_b_prefetch", "self_m16n32_b_pair", "self_m8n8_atom", shortk_variant]

    fp16_rows = []
    for M, N, K in shape_order_fp16:
        for epi in fp16_epilogues:
            base = get_row("fp16", M, N, K, epi, "official_ime2")
            rowout = {
                "group": "fp16", "M": M, "N": N, "K": K, "epilogue": epi,
                "baseline_variant": "official_ime2",
                "baseline_median_per_call_ns": fmt(base["median_per_call_ns"]) if base else "",
                "baseline_median_per_call_us": fmt(base["median_per_call_us"]) if base else "",
                "baseline_median_gops": fmt(base["median_gops"], 6) if base else "",
            }
            for v in fp16_variants:
                r = get_row("fp16", M, N, K, epi, v)
                if not r:
                    rowout[v + "_ns"] = ""
                    rowout[v + "_us"] = ""
                    rowout[v + "_gops"] = ""
                    rowout[v + "_speedup_vs_ime2"] = ""
                    continue
                rowout[v + "_ns"] = fmt(r["median_per_call_ns"])
                rowout[v + "_us"] = fmt(r["median_per_call_us"])
                rowout[v + "_gops"] = fmt(r["median_gops"], 6)
                if v.startswith("self_") and base and base["median_per_call_ns"] > 0:
                    rowout[v + "_speedup_vs_ime2"] = fmt(base["median_per_call_ns"] / r["median_per_call_ns"], 4)
                else:
                    rowout[v + "_speedup_vs_ime2"] = ""
            fp16_rows.append(rowout)

    fp16_fields = ["group", "M", "N", "K", "epilogue", "baseline_variant",
                   "baseline_median_per_call_ns", "baseline_median_per_call_us",
                   "baseline_median_gops"]
    for v in fp16_variants:
        fp16_fields += [v + "_ns", v + "_us", v + "_gops", v + "_speedup_vs_ime2"]
    with open(os.path.join(args.out_dir, "self_fp16_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fp16_fields)
        w.writeheader()
        for r in fp16_rows:
            w.writerow(r)

    # fp32 shapes in official order.
    fp32_shapes = [
        (8, 16, 128), (8, 16, 256), (8, 16, 384), (8, 16, 512),
        (8, 128, 128), (8, 256, 128), (8, 384, 128), (8, 512, 128),
        (8, 640, 128), (8, 768, 128), (8, 896, 128), (8, 1024, 128),
        (8, 64, 256), (8, 128, 256), (8, 256, 256), (8, 384, 256),
        (8, 512, 256),
        (1024, 1024, 128), (1024, 1024, 256), (1024, 1024, 512), (1024, 1024, 1024),
        (512, 2048, 128), (512, 2048, 256), (512, 2048, 512), (512, 2048, 1024),
        (256, 2048, 2048),
    ]
    fp32_rows = []
    for M, N, K in fp32_shapes:
        base = get_row("fp32", M, N, K, "ADD_BIAS_MINMAXCLIP", "official_rvv_interface_fallback")
        selfr = get_row("fp32", M, N, K, "ADD_BIAS_MINMAXCLIP", "self_fp32")
        rowout = {
            "group": "fp32", "M": M, "N": N, "K": K,
            "epilogue": "ADD_BIAS_MINMAXCLIP",
            "official_variant": "official_rvv_interface_fallback",
            "official_actual_path": "scalar_fallback",
            "official_median_per_call_ns": fmt(base["median_per_call_ns"]) if base else "",
            "official_median_per_call_us": fmt(base["median_per_call_us"]) if base else "",
            "official_median_gops": fmt(base["median_gops"], 6) if base else "",
            "self_variant": "self_fp32",
            "self_path": selfr["path"] if selfr else "",
            "self_median_per_call_ns": fmt(selfr["median_per_call_ns"]) if selfr else "",
            "self_median_per_call_us": fmt(selfr["median_per_call_us"]) if selfr else "",
            "self_median_gops": fmt(selfr["median_gops"], 6) if selfr else "",
            "speedup_self_vs_official_fallback": "",
        }
        if base and selfr and selfr["median_per_call_ns"] > 0:
            rowout["speedup_self_vs_official_fallback"] = fmt(
                base["median_per_call_ns"] / selfr["median_per_call_ns"], 3)
        fp32_rows.append(rowout)

    fp32_fields = ["group", "M", "N", "K", "epilogue", "official_variant",
                   "official_actual_path", "official_median_per_call_ns",
                   "official_median_per_call_us", "official_median_gops",
                   "self_variant", "self_path", "self_median_per_call_ns",
                   "self_median_per_call_us", "self_median_gops",
                   "speedup_self_vs_official_fallback"]
    with open(os.path.join(args.out_dir, "self_fp32_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fp32_fields)
        w.writeheader()
        for r in fp32_rows:
            w.writerow(r)

    # Counts / checks.
    verify_summary = {}
    for d in verify_rows:
        st = d.get("status", "?")
        verify_summary[st] = verify_summary.get(st, 0) + 1

    expected_fp16 = 4 * 2  # shapes x epilogues
    got_fp16 = len(set((r["M"], r["N"], r["K"], r["epilogue"]) for r in summary if r["group"] == "fp16"))
    got_fp32 = len(set((r["M"], r["N"], r["K"]) for r in summary if r["group"] == "fp32"))
    timing_counts = defaultdict(int)
    for d in timing_rows:
        timing_counts[d["group"]] += 1

    payload = {
        "log_files": [os.path.basename(x) for x in files],
        "timing_rows": len(timing_rows),
        "verify_rows": len(verify_rows),
        "verify_status_counts": verify_summary,
        "verify_unique": vsummary,
        "fp16_shape_epilogue_combos": got_fp16,
        "fp16_expected_shape_epilogue_combos": expected_fp16,
        "fp32_shapes": got_fp32,
        "fp32_expected_shapes": 26,
        "timing_rows_by_group": dict(timing_counts),
        "dispatch_lines": sorted(set(dispatch_lines)),
        "session_meta": session_meta,
        "tcm_alloc_rows": tcm_rows,
        "pack_rows": pack_rows,
        "summary": summary,
        "fp16_summary": fp16_rows,
        "fp32_summary": fp32_rows,
    }
    with open(os.path.join(args.out_dir, "self_summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Markdown tables.
    md = []
    md.append("# Self-written benchmark summary (auto-generated from raw logs)\n")
    md.append(f"- log files: {', '.join(os.path.basename(x) for x in files)}")
    md.append(f"- timing rows: {len(timing_rows)}, verify rows: {len(verify_rows)}")
    md.append(f"- verify status counts: {verify_summary}")
    md.append(f"- fp16 shape x epilogue combos covered: {got_fp16}/{expected_fp16}")
    md.append(f"- fp32 shape combos covered: {got_fp32}/26")
    md.append("- aggregate = median over all raw TIMING samples of the variant (3 sessions x 3 rounds = 9 samples; 8x8x128 fp16 variants with 2048 iters each sample).")
    md.append("- GOPS = 2*M*N*K / per_call_ns. Pack and TCM copy are outside the timer (pack_timed=0, tcm_copy_timed=0).\n")
    if dispatch_lines:
        md.append("## fp32 dispatch\n")
        for l in sorted(set(dispatch_lines)):
            md.append("`" + l + "`\n")

    md.append("## fp16 (official macro-tile 16x32x8)\n")
    md.append("| M | N | K | epilogue | official_scalar ns | official_scalar GOPS | official_ime2 ns | official_ime2 GOPS | self_m16n32_b_prefetch ns | self_m16n32_b_prefetch GOPS | self_m16n32_b_pair ns | self_m16n32_b_pair GOPS | self_m8n8_atom ns | self_m8n8_atom GOPS | " + shortk_variant + " ns | " + shortk_variant + " GOPS | best self speedup vs ime2 |")
    md.append("|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in fp16_rows:
        best = 0.0
        best_name = ""
        for v in ["self_m16n32_b_prefetch", "self_m16n32_b_pair", "self_m8n8_atom", shortk_variant]:
            sp = r.get(v + "_speedup_vs_ime2", "")
            if sp != "" and float(sp) > best:
                best = float(sp)
                best_name = v
        md.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} {} |".format(
            r["M"], r["N"], r["K"], r["epilogue"],
            r["official_scalar_ns"], fmt(float(r["official_scalar_gops"]) if r["official_scalar_gops"] else float("nan"), 2) if r["official_scalar_gops"] else "",
            r["official_ime2_ns"], fmt(float(r["official_ime2_gops"]), 2) if r["official_ime2_gops"] else "",
            r["self_m16n32_b_prefetch_ns"], fmt(float(r["self_m16n32_b_prefetch_gops"]), 2) if r["self_m16n32_b_prefetch_gops"] else "",
            r["self_m16n32_b_pair_ns"], fmt(float(r["self_m16n32_b_pair_gops"]), 2) if r["self_m16n32_b_pair_gops"] else "",
            r["self_m8n8_atom_ns"], fmt(float(r["self_m8n8_atom_gops"]), 2) if r["self_m8n8_atom_gops"] else "",
            r[shortk_variant + "_ns"], fmt(float(r[shortk_variant + "_gops"]), 2) if r[shortk_variant + "_gops"] else "",
            fmt(best, 3), best_name))
    md.append("")
    md.append("## fp32 (official macro-tile 8x16x8, official interface executes scalar/fallback path on K3)\n")
    md.append("| M | N | K | official interface (scalar/fallback) ns | official GOPS | self_fp32 path | self ns | self GOPS | self speedup vs official-fallback |")
    md.append("|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for r in fp32_rows:
        md.append("| {} | {} | {} | {} | {} | {} | {} | {} | {}x |".format(
            r["M"], r["N"], r["K"], r["official_median_per_call_ns"],
            r["official_median_gops"], r["self_path"],
            r["self_median_per_call_ns"], r["self_median_gops"],
            r["speedup_self_vs_official_fallback"]))
    md.append("")
    md.append("## Verification rows\n")
    md.append("| group | M | N | K | epilogue | variant | path | exact_bits | bad | max_abs | tol | status |")
    md.append("|---|---:|---:|---:|---|---|---|---|---:|---:|---:|---|")
    for d in verify_rows:
        md.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            d.get("group", ""), d.get("M", ""), d.get("N", ""), d.get("K", ""),
            d.get("epilogue", ""), d.get("variant", ""),
            d.get("path", d.get("actual_ref_path", "")),
            d.get("exact_bits", ""), d.get("bad", ""), d.get("max_abs", ""),
            d.get("tol", ""), d.get("status", "")))
    with open(os.path.join(args.out_dir, "self_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("parsed", len(files), "session logs:", len(timing_rows), "timing rows,", len(verify_rows), "verify rows")
    print("fp16 combos", got_fp16, "/", expected_fp16, "fp32 shapes", got_fp32, "/ 26")
    print("verify:", verify_summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
