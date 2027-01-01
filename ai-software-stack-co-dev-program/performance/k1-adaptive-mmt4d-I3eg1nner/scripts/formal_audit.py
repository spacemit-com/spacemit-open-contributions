#!/usr/bin/env python3
"""Independent, read-only audit of the formal paired benchmark.

Usage:
    python3 scripts/formal_audit.py v7

Reads the raw results/K1_R{1,2}-pair-<v>-formal-v0-*.txt logs and the
published results/<v>-formal.csv (plus the .md summary when present), then
recomputes every published number from the raw row values with an independent
parser and estimator.  This script deliberately does not import
formal_report.py or any other project module, does not write files, does not
run or wait for new measurements, and does not contact a board.

Exit status: 0 = all checks passed, 1 = discrepancy/incomplete data,
2 = command-line or setup error.
"""
import csv
import hashlib
import math
import re
import statistics as st
import sys
from pathlib import Path
import os
PREFIX = os.environ.get('SERIES','')
# Binary family for non-default drivers (e.g. FAMILY=formal-rq- BASE=v72 TAG=-rq).
# Defaults reproduce the original dequant behaviour exactly.
FAMILY = os.environ.get('FAMILY', 'formal-')
BASE = os.environ.get('BASE', 'v0')
TAG = os.environ.get('TAG', '')

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BUILD = ROOT / "build"

BOARDS = ("K1_R1", "K1_R2")
MS = (1, 2, 3, 4, 5, 7, 8, 9, 11, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129)
NKS = ((512, 64), (512, 512), (2048, 1024), (1024, 2048))
if os.environ.get('SHAPES') == 'rem':  # remainder-depth sweep (scripts/formal-rem.cc)
    MS = (1, 2, 3, 4, 5, 7, 8, 9)
    NKS = tuple((512, k) for k in (8, 24, 25, 33, 41, 56, 65))
if os.environ.get('SHAPES') == 'tiny':  # small-width sweep (scripts/formal-tiny.cc)
    MS = (1, 2, 3, 4, 5, 7, 8, 9)
    NKS = ((15, 32), (15, 41), (17, 32), (17, 41))
EXPECTED_KEYS = {(m, n, k) for m in MS for n, k in NKS}
CSV_HEADER = (
    "board m n k base_us opt_us speedup mad positive_batches "
    "lhs_us rhs_us verdict"
).split()
REL_TOL = 1e-9
US_TOL = 1e-6


def median(xs):
    return st.median(xs)


def geometric_mean(xs):
    return st.geometric_mean(xs)


def expected_reps(m, n, k):
    return max(1, min(100, 4000000 // (n * k * ((m + 7) // 8))))


def local_digest(path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def parse_log(path, a, b, local_hashes, problems):
    """Return parsed batch dict, or None for an incomplete (no 'done') log.

    Structural problems are appended to ``problems``.  A complete log must
    contain 24 arms in ABBA/BAAB x3 order, each with the 76 expected shapes,
    and must end with 'done'.
    """
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        problems.append(f"{path.name}: cannot read: {exc}")
        return None
    if not lines or lines[-1] != "done":
        return None

    if len(lines) < 2:
        problems.append(f"{path.name}: missing SHA256 header lines")
        return None
    for idx, name in enumerate((a, b)):
        parts = lines[idx].split()
        if len(parts) != 2 or parts[1] != name:
            problems.append(
                f"{path.name}:{idx + 1}: expected '<sha256>  {name}', got {lines[idx]!r}"
            )
            continue
        digest = parts[0]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            problems.append(f"{path.name}:{idx + 1}: malformed digest {digest!r}")
        elif local_hashes.get(name) is None:
            problems.append(
                f"{path.name}:{idx + 1}: local build/{name} is missing; cannot verify digest"
            )
        elif digest != local_hashes[name]:
            problems.append(
                f"{path.name}:{idx + 1}: SHA256 mismatch for {name}: "
                f"log {digest}, local {local_hashes[name]}"
            )

    order = [a, b, b, a, b, a, a, b] * 3
    runs = []          # list of (arm_name, {key: (ns, lhs, rhs)})
    active_name = None
    current = None
    envs = []
    idles = []
    pending_env = False
    seen_env = False
    completed = 0
    body = lines[2:-1]

    for offset, line in enumerate(body):
        lineno = offset + 3
        if line.startswith("idle "):
            if seen_env or runs:
                problems.append(f"{path.name}:{lineno}: idle sample after benchmark started")
            parts = line.split()
            try:
                val = float(parts[1]) if len(parts) == 2 else float("nan")
            except ValueError:
                val = float("nan")
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                problems.append(f"{path.name}:{lineno}: malformed idle line {line!r}")
            else:
                idles.append(val)
        elif line.startswith("isa") or line in (
            f"{a}: 成功", f"{b}: 成功", f"{a}: OK", f"{b}: OK"
        ):
            if seen_env or runs:
                problems.append(f"{path.name}:{lineno}: unexpected header line {line!r}")
        elif line.startswith("env "):
            if active_name is not None:
                problems.append(f"{path.name}:{lineno}: env line inside an arm")
            if pending_env:
                problems.append(f"{path.name}:{lineno}: duplicate env before arm")
            parts = line.split()
            if len(parts) != 4:
                problems.append(f"{path.name}:{lineno}: malformed env line {line!r}")
                envs.append(("?", "?", "?"))
            else:
                envs.append(tuple(parts[1:]))
            pending_env = True
            seen_env = True
        elif line.startswith("arm "):
            parts = line.split()
            if len(parts) != 2:
                problems.append(f"{path.name}:{lineno}: malformed arm line {line!r}")
                continue
            if active_name is not None:
                problems.append(f"{path.name}:{lineno}: new arm before 'complete'")
            if not pending_env:
                problems.append(f"{path.name}:{lineno}: arm without preceding env line")
            pending_env = False
            name = parts[1]
            if len(runs) < len(order) and name != order[len(runs)]:
                problems.append(
                    f"{path.name}:{lineno}: arm {len(runs) + 1} is {name}, "
                    f"expected {order[len(runs)]}"
                )
            if len(runs) >= len(order):
                problems.append(f"{path.name}:{lineno}: more than 24 arms")
            active_name = name
            current = {}
            runs.append((name, current))
        elif line.startswith("row "):
            if active_name is None or current is None:
                problems.append(f"{path.name}:{lineno}: row outside an arm")
                continue
            parts = line.split()
            if len(parts) != 8:
                problems.append(f"{path.name}:{lineno}: malformed row line {line!r}")
                continue
            try:
                m, n, k, reps = map(int, parts[1:5])
                ns, lhs, rhs = map(float, parts[5:8])
            except ValueError:
                problems.append(f"{path.name}:{lineno}: non-numeric row field {line!r}")
                continue
            key = (m, n, k)
            if key not in EXPECTED_KEYS:
                problems.append(f"{path.name}:{lineno}: unexpected shape {key}")
                continue
            if key in current:
                problems.append(f"{path.name}:{lineno}: duplicate row for shape {key}")
                continue
            want_reps = expected_reps(m, n, k)
            if reps != want_reps:
                problems.append(
                    f"{path.name}:{lineno}: reps={reps} for {key}, expected {want_reps}"
                )
            if not all(math.isfinite(x) and x > 0 for x in (ns, lhs, rhs)):
                problems.append(f"{path.name}:{lineno}: non-positive/non-finite timing")
            current[key] = (ns, lhs, rhs)
        elif line == "complete":
            if active_name is None or current is None:
                problems.append(f"{path.name}:{lineno}: 'complete' outside an arm")
            else:
                if len(current) != len(EXPECTED_KEYS) or set(current) != EXPECTED_KEYS:
                    missing = sorted(EXPECTED_KEYS - set(current))
                    extra = sorted(set(current) - EXPECTED_KEYS)
                    problems.append(
                        f"{path.name}:{lineno}: arm {len(runs)} has {len(current)} rows; "
                        f"missing={missing[:3]} extra={extra[:3]}"
                    )
                completed += 1
            active_name = None
            current = None
        else:
            problems.append(f"{path.name}:{lineno}: unrecognized line {line!r}")

    if active_name is not None:
        problems.append(f"{path.name}: truncated arm {active_name}")
    if pending_env:
        problems.append(f"{path.name}: env line without following arm")
    if len(runs) != 24:
        problems.append(f"{path.name}: found {len(runs)} arms, expected 24")
    if len(envs) != 24:
        problems.append(f"{path.name}: found {len(envs)} env lines, expected 24")
    if completed != 24:
        problems.append(f"{path.name}: found {completed} 'complete' markers, expected 24")
    if sum(l == "done" for l in lines) != 1:
        problems.append(f"{path.name}: 'done' must appear exactly once, as the final line")
    if len(idles) < 2:
        problems.append(f"{path.name}: fewer than two idle gate samples")
    elif min(idles[-2:]) < 0.95:
        problems.append(f"{path.name}: idle gate failed, final samples {idles[-2:]}")
    return {
        "path": path,
        "runs": runs,
        "envs": envs,
        "idles": idles,
    }


def recompute_board(batches, board, version):
    """Independently recompute all per-shape statistics from raw rows.

    Each round consists of four consecutive arms grouped into two temporally
    adjacent pairs (arms 0-1 and 2-3).  Within each pair the arm names decide
    which timing is the base (formal-v0) and which is the candidate.  The
    round ratio is the geometric mean of the two base/candidate pair ratios.
    """
    stats = {}

    for key in sorted(EXPECTED_KEYS):
        ratios = []
        batch_medians = []
        base_values = []
        opt_values = []
        lhs_values = []
        rhs_values = []
        positive_batches = 0

        for batch in batches:
            runs = batch["runs"]
            if len(runs) != 24:
                raise ValueError(f"{board}: batch has {len(runs)} arms")
            batch_ratios = []
            for start in range(0, 24, 4):
                round_arms = runs[start:start + 4]
                pair_ratios = []
                for first, second in ((round_arms[0], round_arms[1]),
                                      (round_arms[2], round_arms[3])):
                    names = (first[0], second[0])
                    if sorted(names) != sorted((FAMILY + BASE, FAMILY + version)):
                        raise ValueError(f"unexpected pair arm names {names}")
                    if first[0] == FAMILY + BASE:
                        base_arm, opt_arm = first, second
                    else:
                        base_arm, opt_arm = second, first
                    base_ns = base_arm[1][key][0]
                    opt_ns = opt_arm[1][key][0]
                    pair_ratios.append(base_ns / opt_ns)
                    base_values.append(base_ns)
                    opt_values.append(opt_ns)
                batch_ratios.append(math.sqrt(pair_ratios[0] * pair_ratios[1]))
                for _, rows in round_arms:
                    lhs_values.append(rows[key][1])
                    rhs_values.append(rows[key][2])
            ratios.extend(batch_ratios)
            batch_medians.append(median(batch_ratios))
            if median(batch_ratios) > 1.0:
                positive_batches += 1

        speedup = median(ratios)
        mad = median(abs(x - speedup) for x in ratios)
        if speedup < 0.95:
            verdict = "regression"
        elif speedup > 1.0 + max(0.03, 2.0 * mad):
            verdict = "gain"
        else:
            verdict = "uncertain"

        # Diagnostic only: the older five-batch estimator treats each batch
        # median as the unit and computes MAD across the five batch medians.
        batch_level_median = median(batch_medians)
        batch_level_mad = median(
            abs(x - batch_level_median) for x in batch_medians
        )
        if batch_level_median < 0.95:
            batch_verdict = "regression"
        elif batch_level_median > 1.0 + max(0.03, 2.0 * batch_level_mad):
            batch_verdict = "gain"
        else:
            batch_verdict = "uncertain"

        stats[key] = {
            "base_us": median(base_values) / 1000.0,
            "opt_us": median(opt_values) / 1000.0,
            "speedup": speedup,
            "mad": mad,
            "positive_batches": positive_batches,
            "lhs_us": median(lhs_values) / 1000.0,
            "rhs_us": median(rhs_values) / 1000.0,
            "verdict": verdict,
            "batch_medians": batch_medians,
            "batch_level_median": batch_level_median,
            "batch_level_mad": batch_level_mad,
            "batch_verdict": batch_verdict,
        }
    return stats


def read_published_csv(path, problems):
    if not path.exists():
        problems.append(f"published CSV missing: {path.relative_to(ROOT)}")
        return None
    try:
        with path.open(newline="") as fh:
            rows = list(csv.reader(fh))
    except OSError as exc:
        problems.append(f"cannot read {path.name}: {exc}")
        return None
    if not rows:
        problems.append(f"{path.name}: empty CSV")
        return None
    if rows[0] != CSV_HEADER:
        problems.append(f"{path.name}: header mismatch {rows[0]!r}")
    published = {}
    for lineno, row in enumerate(rows[1:], 2):
        if len(row) != 12:
            problems.append(f"{path.name}:{lineno}: expected 12 columns, got {len(row)}")
            continue
        board, m, n, k, *rest = row
        try:
            key = (board, int(m), int(n), int(k))
            vals = {
                "base_us": float(rest[0]),
                "opt_us": float(rest[1]),
                "speedup": float(rest[2]),
                "mad": float(rest[3]),
                "positive_batches": int(rest[4]),
                "lhs_us": float(rest[5]),
                "rhs_us": float(rest[6]),
                "verdict": rest[7],
            }
        except ValueError as exc:
            problems.append(f"{path.name}:{lineno}: parse error: {exc}")
            continue
        if key in published:
            problems.append(f"{path.name}:{lineno}: duplicate row {key}")
        published[key] = vals
    return published


def main(argv):
    if len(argv) != 2:
        print("usage: python3 scripts/formal_audit.py vN", file=sys.stderr)
        return 2
    version = argv[1]
    if not re.fullmatch(r"v[0-9]+[a-z]?", version):
        print(f"invalid version {version!r}; expected e.g. v7", file=sys.stderr)
        return 2

    a, b = FAMILY + BASE, FAMILY + version
    problems = []
    warnings = []
    local_hashes = {name: local_digest(BUILD / name) for name in (a, b)}
    for name, digest in local_hashes.items():
        if digest is None:
            problems.append(f"local binary missing: build/{name}")

    print(f"formal audit: version={version} ref={a} alt={b}")
    per_board_batches = {}
    log_digests = {a: set(), b: set()}

    for board in BOARDS:
        pattern = f"{PREFIX}{board}-pair-{version}-{a}-*.txt"
        files = sorted(RESULTS.glob(pattern))
        if not files:
            problems.append(f"{board}: no raw logs matching {pattern}")
        complete = []
        for path in files:
            if not re.fullmatch(
                rf"{re.escape(PREFIX)}{board}-pair-{re.escape(version)}-{re.escape(a)}-\d{{8}}T\d{{6}}Z\.txt",
                path.name,
            ):
                warnings.append(f"{board}: non-standard log name {path.name}")
            parsed = parse_log(path, a, b, local_hashes, problems)
            if parsed is None:
                size = path.stat().st_size if path.exists() else -1
                warnings.append(
                    f"{board}: skipping incomplete log {path.name} ({size} bytes, no 'done')"
                )
            else:
                complete.append(parsed)
                for idx, name in enumerate((a, b)):
                    try:
                        line = path.read_text().splitlines()[idx]
                        parts = line.split()
                        if len(parts) == 2 and parts[1] == name:
                            log_digests[name].add(parts[0])
                    except (OSError, IndexError):
                        pass
        print(f"{board}: logs={len(files)} complete={len(complete)}")
        if len(complete) != 5:
            problems.append(
                f"{board}: expected exactly 5 complete batches, found {len(complete)}"
            )
        per_board_batches[board] = complete

    for name, digests in log_digests.items():
        if len(digests) > 1:
            problems.append(
                f"{name}: logs contain multiple different SHA256 values: {sorted(digests)}"
            )

    csv_path = RESULTS / f"{PREFIX}{version}{TAG}-formal.csv"
    md_path = RESULTS / f"{PREFIX}{version}{TAG}-formal.md"

    recomputed = None
    if all(len(per_board_batches[b]) == 5 for b in BOARDS):
        try:
            recomputed = {
                board: recompute_board(per_board_batches[board], board, version)
                for board in BOARDS
            }
        except ValueError as exc:
            problems.append(f"cannot recompute: {exc}")
            recomputed = None

        if recomputed is not None:
            published = read_published_csv(csv_path, problems)
            if published is not None:
                expected_ids = {
                    (board, *key) for board in BOARDS for key in EXPECTED_KEYS
                }
                got_ids = set(published)
                if len(published) != len(expected_ids):
                    problems.append(
                        f"{csv_path.name}: {len(published)} unique rows, "
                        f"expected {len(expected_ids)}"
                    )
                for missing in sorted(expected_ids - got_ids)[:5]:
                    problems.append(f"{csv_path.name}: missing row {missing}")
                for extra in sorted(got_ids - expected_ids)[:5]:
                    problems.append(f"{csv_path.name}: unexpected row {extra}")

                max_diff = {field: 0.0 for field in
                            ("base_us", "opt_us", "speedup", "mad", "lhs_us", "rhs_us")}
                mismatches = 0
                for board in BOARDS:
                    for key, want in recomputed[board].items():
                        row_id = (board, *key)
                        if row_id not in published:
                            continue
                        got = published[row_id]
                        bad = []
                        for field in ("speedup", "mad"):
                            diff = abs(got[field] - want[field])
                            max_diff[field] = max(max_diff[field], diff)
                            if not math.isfinite(got[field]) or diff > REL_TOL:
                                bad.append(
                                    f"{field}: csv={got[field]!r} "
                                    f"recomputed={want[field]!r}"
                                )
                        for field in ("base_us", "opt_us", "lhs_us", "rhs_us"):
                            diff = abs(got[field] - want[field])
                            max_diff[field] = max(max_diff[field], diff)
                            if not math.isfinite(got[field]) or diff > US_TOL:
                                bad.append(
                                    f"{field}: csv={got[field]!r} "
                                    f"recomputed={want[field]!r}"
                                )
                        if got["positive_batches"] != want["positive_batches"]:
                            bad.append(
                                f"positive_batches: csv={got['positive_batches']!r} "
                                f"recomputed={want['positive_batches']!r}"
                            )
                        if got["verdict"] != want["verdict"]:
                            bad.append(
                                f"verdict: csv={got['verdict']!r} "
                                f"recomputed={want['verdict']!r}"
                            )
                        if bad:
                            mismatches += 1
                            if mismatches <= 20:
                                problems.append(
                                    f"{csv_path.name}: {row_id}: " + "; ".join(bad)
                                )
                if mismatches > 20:
                    problems.append(
                        f"{csv_path.name}: {mismatches} rows differ in total "
                        "(first 20 shown)"
                    )
                print(
                    "CSV max abs diff: "
                    + " ".join(f"{k}={v:.3g}" for k, v in max_diff.items())
                    + f"; mismatching rows={mismatches}"
                )

            # Per-board headline + diagnostic view of batch-level uncertainty.
            for board in BOARDS:
                stats = recomputed[board]
                geo_all = geometric_mean(s["speedup"] for s in stats.values())
                geo_m14 = geometric_mean(
                    s["speedup"] for key, s in stats.items() if key[0] <= 4
                )
                min_key = min(stats, key=lambda k: stats[k]["speedup"])
                regressions = [
                    k for k, s in sorted(stats.items()) if s["speedup"] < 0.95
                ]
                changes = [
                    k for k, s in sorted(stats.items())
                    if s["verdict"] != s["batch_verdict"]
                ]
                nonpersistent = [
                    k for k, s in sorted(stats.items())
                    if s["verdict"] == "regression"
                    and not all(x < 0.95 for x in s["batch_medians"])
                ]
                print(
                    f"{board}: geo_all={geo_all:.4f} geo_M1-4={geo_m14:.4f} "
                    f"min={stats[min_key]['speedup']:.4f}@{min_key} "
                    f"regressions={len(regressions)}"
                )
                print(
                    "  diagnostic (not a CSV check): 5-batch-median estimator "
                    f"changes verdict on {len(changes)} shapes"
                    + (f" {changes[:8]}" if changes else "")
                )
                print(
                    "  diagnostic: regression shapes not <0.95 in all 5 batch "
                    f"medians: {len(nonpersistent)}"
                    + (f" {nonpersistent[:8]}" if nonpersistent else "")
                )

            # Optional cross-check of the markdown summary emitted by formal_report.
            if md_path.exists():
                md = md_path.read_text()
                for board in BOARDS:
                    stats = recomputed[board]
                    geo_all = geometric_mean(s["speedup"] for s in stats.values())
                    geo_m14 = geometric_mean(
                        s["speedup"] for key, s in stats.items() if key[0] <= 4
                    )
                    below = [
                        (key, round(s["speedup"], 4))
                        for key, s in sorted(stats.items())
                        if s["speedup"] < 0.95
                    ]
                    envs = [
                        env for batch in per_board_batches[board]
                        for env in batch["envs"]
                    ]
                    freqs = sorted({e[1] for e in envs})
                    temps = sorted({e[2] for e in envs})
                    snippets = [
                        f"全 76 形状等权几何平均 {geo_all:.4f}×",
                        f"M1–4 的 16 形状 {geo_m14:.4f}×",
                        f"低于 0.95：{below!r}",
                        f"频率读数 kHz：{freqs}；thermal_zone0 原始值：{temps}。",
                    ]
                    for snippet in snippets:
                        if snippet not in md:
                            problems.append(
                                f"{md_path.name}: missing/mismatched summary "
                                f"for {board}: {snippet!r}"
                            )
                print(f"markdown summary checked: {md_path.name}")
            else:
                warnings.append(
                    f"markdown summary not present: {md_path.name} (CSV still audited)"
                )
    else:
        print("raw logs incomplete; published CSV cannot be independently recomputed yet")
        if csv_path.exists():
            warnings.append(
                f"{csv_path.name} exists but raw logs do not contain 5 complete "
                "batches per board"
            )

    for msg in warnings:
        print(f"WARN: {msg}")
    for msg in problems:
        print(f"PROBLEM: {msg}")
    if problems:
        print(f"AUDIT FAILED: {len(problems)} problem(s)")
        return 1
    print("AUDIT PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
