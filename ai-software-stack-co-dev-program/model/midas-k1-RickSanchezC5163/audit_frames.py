"""Audit a local three-frame FP32 capture. Export only scalar statistics and hashes."""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from verify import compare, digest, evaluate, session


def capture(root, images, w, h):
    """K1 only. Preserve raw arrays locally. Do not attach the folder to a PR."""
    import cv2

    tag = f"{w}x{h}"
    graph = Path(f"midas-{tag}-ep.onnx")
    run = session(graph, ep=True)
    batch = []
    for file in images:
        source = cv2.imread(str(file), cv2.IMREAD_COLOR)
        if source is None or source.shape[:2] != (480, 640):
            raise ValueError("expected each input to be a 640x480 color photo")
        bgr = cv2.resize(source, (w, h), interpolation=cv2.INTER_CUBIC)
        batch.append(bgr[:, :, ::-1].transpose(2, 0, 1))
    data = np.ascontiguousarray(batch, dtype="<f4") / 255
    if len({x.tobytes() for x in data}) != 3:
        raise ValueError("need three distinct inputs")
    key = run.get_inputs()[0].name
    run.run(None, {key: data[:1]})
    timings, outputs = [], []
    for r in range(3):
        for i in range(3):
            x = data[i:i + 1]
            start = time.perf_counter()
            y = run.run(None, {key: x})[0].reshape(h, w)
            timings.append([r, i, (time.perf_counter() - start) * 1000])
            if not np.isfinite(y).all() or np.ptp(y) < 1e-6:
                raise ValueError("invalid depth")
            if r == 0:
                outputs.append(y.copy())
    xfile, yfile = (root / f"{name}-{tag}.f32" for name in ("input", "ep"))
    data.tofile(xfile)
    np.stack(outputs).astype("<f4").tofile(yfile)
    meta = dict(backend=run.get_providers(), threads=4, warmups=1, shape=[h, w],
                ort=ort.__version__, opencv=cv2.__version__, numpy=np.__version__,
                model_sha256=digest(graph), input_sha256=digest(xfile), output_sha256=digest(yfile),
                timings_round_frame_ms=timings, median_ms=float(np.median([t[2] for t in timings])))
    yfile.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False))


def audit(root, w, h, tmp):
    from resize_guard import omit_coordinates

    label = f"{w}x{h}"
    graph = Path(f"midas-{label}-ep.onnx")
    xfile, yfile = (root / f"{tag}-{label}.f32" for tag in ("input", "ep"))
    meta = json.loads(yfile.with_suffix(".json").read_text())
    if (meta["shape"] != [h, w] or meta["model_sha256"] != digest(graph)
            or meta["input_sha256"] != digest(xfile)
            or ("output_sha256" in meta and meta["output_sha256"] != digest(yfile))
            or meta["backend"] != ["SpaceMITExecutionProvider", "CPUExecutionProvider"]):
        raise ValueError(f"model, input or backend mismatch at {label}")
    xs = np.fromfile(xfile, "<f4").reshape(3, 1, 3, h, w)
    ys = np.fromfile(yfile, "<f4").reshape(3, h, w)
    if not np.isfinite(xs).all() or xs.min() < 0 or xs.max() > 1 or len({x.tobytes() for x in xs}) != 3:
        raise ValueError("expected three distinct normalized inputs")
    cpu = session(graph)
    variant, _ = omit_coordinates(graph, tmp)
    rows = []
    for i, (image, board) in enumerate(zip(xs, ys)):
        ref = evaluate(cpu, image)
        bad = evaluate(variant, image)
        rows.append(dict(frame=i, cpu_vs_k1=compare(ref, board, sample=True),
                         cpu_vs_default_relative_l2=compare(ref, bad)["relative_l2"]))
    keys = ("model_sha256", "input_sha256", "backend", "threads", "warmups",
            "timings_round_frame_ms", "median_ms")
    return dict(**{k: meta[k] for k in keys}, output_sha256=digest(yfile), pairs=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, help="input-WxH.f32, ep-WxH.f32 and ep-WxH.json")
    p.add_argument("--capture", nargs=3, type=Path, metavar="IMAGE", help="K1 only, save a new private run")
    args = p.parse_args()
    if args.capture:
        args.directory.mkdir(mode=0o700, exist_ok=False)
        for w, h in ((256, 192), (384, 288)):
            capture(args.directory, args.capture, w, h)
        raise SystemExit(0)
    with tempfile.TemporaryDirectory() as folder:
        out = {f"{w}x{h}": audit(args.directory, w, h, folder)
               for w, h in ((256, 192), (384, 288))}
    print(json.dumps({"cpu_ort": ort.__version__, "numpy": np.__version__, "cases": out},
                     indent=2, allow_nan=False))
