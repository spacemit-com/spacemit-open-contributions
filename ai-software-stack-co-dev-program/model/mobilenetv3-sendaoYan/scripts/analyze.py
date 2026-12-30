#!/usr/bin/env python3
"""Compare two fp32 npy outputs in detail (pure stdlib)."""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npy_tool import read_npy


def main(a_path, b_path):
    da, sa, ba, _ = read_npy(a_path)
    db, sb, bb, _ = read_npy(b_path)
    assert sa == sb and da == db
    n = len(ba) // 4
    a = struct.unpack('<%df' % n, ba)
    b = struct.unpack('<%df' % n, bb)
    diffs = sorted(
        ((abs(x - y), i, x, y) for i, (x, y) in enumerate(zip(a, b))),
        reverse=True)
    print('=== top 15 largest |cpu-ep| ===')
    for d, i, x, y in diffs[:15]:
        print('idx=%4d cpu=%+.6f ep=%+.6f diff=%.3e' % (i, x, y, d))
    print('=== specific indices (27 and 325) ===')
    for i in (27, 325):
        print('idx=%4d cpu=%+.9f ep=%+.9f diff=%.3e' % (i, a[i], b[i], abs(a[i] - b[i])))
    thresh = [1e-6, 1e-4, 1e-3, 5e-3, 1e-2]
    print('=== count of elems with |diff| > threshold ===')
    for t in thresh:
        c = sum(1 for d, *_ in diffs if d > t)
        print('> %.0e : %d / %d' % (t, c, n))
    # mean abs diff
    mean = sum(d for d, *_ in diffs) / n
    print('mean_abs_diff = %.3e' % mean)
    # cosine similarity
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    print('cosine = %.6f' % (dot / (na * nb)))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
