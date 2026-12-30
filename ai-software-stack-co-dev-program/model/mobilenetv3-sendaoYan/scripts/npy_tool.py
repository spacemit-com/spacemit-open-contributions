#!/usr/bin/env python3
"""Pure-stdlib npy helpers for SpacemiT MobileNetV3 EP testing (no numpy needed)."""
import struct
import sys
import re

MAGIC = b'\x93NUMPY'


def write_npy(path, shape, data_bytes, descr='<f4'):
    fortran = False
    header = "{'descr': '%s', 'fortran_order': %s, 'shape': %s, }" % (
        descr, fortran, repr(tuple(shape)))
    # numpy pads so that magic(6)+version(2)+len(2)+header == multiple of 64
    total = 6 + 2 + 2 + len(header) + 1  # +1 for trailing newline
    pad = (64 - total % 64) % 64
    header = (header + ' ' * pad + '\n').encode('latin1')
    with open(path, 'wb') as f:
        f.write(MAGIC)
        f.write(b'\x01\x00')
        f.write(struct.pack('<H', len(header)))
        f.write(header)
        f.write(data_bytes)


def read_npy(path):
    with open(path, 'rb') as f:
        assert f.read(6) == MAGIC, 'bad magic'
        f.read(2)  # version
        (hlen,) = struct.unpack('<H', f.read(2))
        header = f.read(hlen).decode('latin1')
        data = f.read()
    descr = re.search(r"'descr':\s*'([^']*)'", header).group(1)
    shape_s = re.search(r"'shape':\s*\(([^)]*)\)", header).group(1)
    shape = tuple(int(x) for x in shape_s.split(',') if x.strip())
    fortran = "'fortran_order': True" in header
    return descr, shape, data, fortran


def gen_input(path, shape=(1, 3, 224, 224)):
    n = 1
    for s in shape:
        n *= s
    x = 123456789
    out = bytearray()
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7fffffff
        v = (x / 0x7fffffff) * 2.0 - 1.0  # [-1, 1], mimics normalized image input
        out += struct.pack('<f', v)
    write_npy(path, shape, bytes(out), '<f4')
    print('wrote', path, 'shape', shape, 'elems', n)


def compare(a_path, b_path):
    da, sa, ba, _fa = read_npy(a_path)
    db, sb, bb, _fb = read_npy(b_path)
    assert sa == sb and da == db, (da, sa, db, sb)
    n = len(ba) // 4
    max_abs = 0.0
    max_rel = 0.0
    idx_abs = -1
    idx_rel = -1
    av_at_abs = bv_at_abs = 0.0
    for i in range(n):
        av = struct.unpack_from('<f', ba, i * 4)[0]
        bv = struct.unpack_from('<f', bb, i * 4)[0]
        d = abs(av - bv)
        if d > max_abs:
            max_abs = d
            idx_abs = i
            av_at_abs, bv_at_abs = av, bv
        r = d / max(abs(av), abs(bv), 1e-12)
        if r > max_rel:
            max_rel = r
            idx_rel = i
    print('count=%d max_abs=%.6e (idx=%d, %r vs %r) max_rel=%.6e (idx=%d)'
          % (n, max_abs, idx_abs, av_at_abs, bv_at_abs, max_rel, idx_rel))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'gen':
        gen_input(sys.argv[2] if len(sys.argv) > 2 else 'input_0.npy')
    elif cmd == 'compare':
        compare(sys.argv[2], sys.argv[3])
    else:
        print('usage: npy_tool.py gen <out.npy> | compare <a.npy> <b.npy>')
        sys.exit(1)
