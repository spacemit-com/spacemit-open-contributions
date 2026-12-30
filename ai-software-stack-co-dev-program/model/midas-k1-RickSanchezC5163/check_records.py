"""Recompute the recorded timings and audit the model links. Standard library only."""
import csv
import json
from pathlib import Path
from statistics import median
from math import isclose

root = Path(__file__).resolve().parent / 'records'
checks = json.loads((root / 'compare.json').read_text())['results']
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
