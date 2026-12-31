"""Recompute the recorded timings and audit the model links. Standard library only."""
import csv
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import mean, median


def audit_pipeline(root, key, board, data):
    """Join the two archived Qt paint logs by source frame, including late paints."""

    with (root / f'paint-{key}.csv').open(newline='') as f:
        paints = list(csv.DictReader(f))
    events = {r['seq']: float(r['paint_event']) for r in paints}
    if (len(events) != len(paints) or len(events) != len(data)
            or set(events) != {r['seq'] for r in data}):
        raise ValueError(f'{key}: duplicate or unmatched frame')
    start, end = board['start'], board['end']
    if not isclose(end - start, board['seconds']) or end <= start:
        raise ValueError(f'{key}: invalid timing window')
    stages, ages, late = [], [], []
    for row in data:
        captured = float(row['captured'])
        begin = float(row['forward_start'])
        forward = float(row['forward_seconds'])
        published = float(row['published'])
        paint = events[row['seq']]
        if not (isfinite(captured) and isfinite(paint) and forward > 0
                and captured <= begin <= begin + forward <= published <= end
                and start <= begin and published <= paint):
            raise ValueError(f"{key}: invalid timeline for frame {row['seq']}")
        # The camera can capture a frame before start. Only paint time selects the window.
        if paint > end:
            late.append((paint - end) * 1000)
            continue
        stages.append((begin - captured, forward, published - (begin + forward), paint - published))
        ages.append((paint - captured) * 1000)
    if (not ages or len(ages) != board['painted']
            or not isclose(len(ages) / (end - start), board['screen_fps'])):
        raise ValueError(f'{key}: in-window paint count mismatch')
    ages.sort()
    pos = .95 * (len(ages) - 1)  # Linear interpolation, matching numpy.percentile.
    p95 = ages[int(pos)] + (pos - int(pos)) * (ages[ceil(pos)] - ages[int(pos)])
    if (not isclose(median(ages), board['age_to_paint_ms_p50'])
            or not isclose(p95, board['age_to_paint_ms_p95'])):
        raise ValueError(f'{key}: capture-to-paint quantile mismatch')
    total = mean(ages)
    print(f"{key}: {len(ages)}/{len(data)} paints in window, late by (ms) "
          f"{[round(t, 3) for t in late]}, capture-to-Qt P50/P95 "
          f"{median(ages):.3f}/{p95:.3f} ms, mean {total:.3f} ms")
    labels = ('capture to forward', 'forward', 'forward end to publish', 'publish to Qt')
    for name, values in zip(labels, zip(*stages)):
        ms = mean(values) * 1000
        print(f"  {name}: {ms:.3f} ms ({100 * ms / total:.2f}%)")


root = Path(__file__).resolve().parent / 'records'
checks = json.loads((root / 'compare.json').read_text())['results']
frames = json.loads((root / "frames.json").read_text())["cases"]
sweep = json.loads((root / "resize.json").read_text())
if [r["size"] for r in checks] != ["256x192", "384x288"]:
    raise ValueError("missing sizes")
for row in checks:
    key = row['size']
    raw = json.loads((root / (key + '.json')).read_text())
    board = raw['k1']
    if board['sha256'] != row['model_sha256'] or board['sha256'] != raw['adaptation_cpu']['sha256_out']:
        raise ValueError('mismatched graphs')
    w, h = map(int, key.split('x'))
    points = row['archived']['samples']
    expect = [(k * w // 4, k * h // 4) for k in (1, 2, 3)]
    if [(p['x'], p['y']) for p in points] != expect:
        raise ValueError('unexpected sample locations')
    for p in points:
        diff = abs(p['reference'] - p['observed'])
        if not isclose(diff, p['abs_diff']) or diff > row['archived']['max_abs']:
            raise ValueError('inconsistent output sample')
    with (root / (key + '.csv')).open(newline='') as f:
        data = list(csv.DictReader(f))
    if len(data) != board['unique_frames'] or len(set(r['seq'] for r in data)) != len(data):
        raise ValueError('frame count mismatch')
    ms = median(float(r['forward_seconds']) * 1000 for r in data)
    fps = len(data) / board['seconds']
    if not isclose(ms, board['median_ms']) or not isclose(fps, board['fps']):
        raise ValueError('timing mismatch')
    print(f"{key}: {len(data)} frames, P50 {ms:.3f} ms, {fps:.4f} results/s, "
          f"archived relative L2 {row['archived']['relative_l2']:.6g}")
    audit_pipeline(root, key, board, data)
    case = frames[key]
    if not (board['sha256'] == case['model_sha256'] == sweep[key]['model_sha256']
            and case['backend'] == board['backend'] and case['threads'] == 4 and case['warmups'] == 1):
        raise ValueError("unexpected three-frame protocol")
    runs = case["timings_round_frame_ms"]
    if ([(r, f) for r, f, _ in runs] != [(r, f) for r in range(3) for f in range(3)]
            or not all(isfinite(t) and t > 0 for _, _, t in runs)
            or not isclose(median(t for _, _, t in runs), case["median_ms"])):
        raise ValueError("unexpected timings")
    if [case_row["frame"] for case_row in case['pairs']] != [0, 1, 2]:
        raise ValueError("unexpected frame order")
    for pair in case['pairs']:
        diff = pair['cpu_vs_k1']
        if not (0 <= diff['relative_l2'] <= 0.01 and 0 <= diff['mae'] <= diff['max_abs']
                and 0 < pair['cpu_vs_default_relative_l2'] < float('inf')):
            raise ValueError("bad frame metrics")
        if [(s['x'], s['y']) for s in diff['samples']] != expect:
            raise ValueError("wrong frame sample coordinates")
        for s in diff['samples']:
            if not isclose(abs(s['reference'] - s['observed']), s['abs_diff']) or s['abs_diff'] > diff['max_abs']:
                raise ValueError("inconsistent frame sample")
    peak = max(f['cpu_vs_k1']['relative_l2'] for f in case['pairs'])
    print(f"{key}: 3 fixed inputs, 9 runs, P50 {case['median_ms']:.3f} ms, worst relative L2 {peak:.6g}")
    nodes = sweep[key]['omit_one_relative_l2']
    if len(nodes) != sweep[key]['changed_nodes'] or len(nodes) != 5:
        raise ValueError("missing single-node test")
    for name in ('grid', 'random'):
        if row['tests'][name]['opset10_vs_11']['max_abs'] != 0:
            raise ValueError("reference conversion mismatch")
        if not all(isfinite(e[name]) and e[name] > 0 for e in nodes.values()):
            raise ValueError("bad node error")
        worst = max(nodes, key=lambda n: nodes[n][name])
        print(f"  {name}: largest single change {worst} {nodes[worst][name]:.3%}, "
              f"all five {sweep[key]['cpu_only'][name]['relative_l2']:.3%}")
