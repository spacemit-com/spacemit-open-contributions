"""Run two public test patterns and/or compare an archived board output locally."""
import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def session(model, ep=False, *, paired=False, profile=None):
    conf = ort.SessionOptions()
    conf.intra_op_num_threads = 4
    conf.inter_op_num_threads = 1
    if paired:
        # Keep the other session's idle workers off this run's cores.
        conf.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if profile is not None:
        conf.enable_profiling = True
        conf.profile_file_prefix = str(profile)
    providers = ["CPUExecutionProvider"]
    options = [{}]
    if ep:
        import spacemit_ort  # noqa: F401
        providers.insert(0, "SpaceMITExecutionProvider")
        options.insert(0, {"SPACEMIT_EP_INTRA_THREAD_NUM": "4"})
    run = ort.InferenceSession(
        str(model), sess_options=conf, providers=providers, provider_options=options
    )
    if run.get_providers() != providers:
        raise RuntimeError(run.get_providers())
    run.disable_fallback()
    return run


def evaluate(run, image):
    return run.run(None, {run.get_inputs()[0].name: image})[0].squeeze()


def benchmark(ref, device, image, count):
    # Preserve forward_ms as the EP series for previous readers.
    runs = {"cpu": ref, "ep": device}
    times = {"cpu": [], "ep": []}
    for i in range(4 + count):
        for backend in (("cpu", "ep") if i % 2 == 0 else ("ep", "cpu")):
            run = runs[backend]
            if i < 4:
                evaluate(run, image)
                continue
            start = time.perf_counter_ns()
            evaluate(run, image)
            times[backend].append((time.perf_counter_ns() - start) / 1e6)
    cpu, ep = median(times["cpu"]), median(times["ep"])
    return dict(cpu_forward_ms=times["cpu"], forward_ms=times["ep"],
                cpu_median_ms=cpu, ep_median_ms=ep, cpu_over_ep=cpu / ep)


def profile_summary(model, inputs):
    # The trace may contain local paths. Keep only aggregate provider counts.
    with TemporaryDirectory() as folder:
        run = session(model, True, paired=True, profile=Path(folder) / "trace")
        for image in inputs:
            evaluate(run, image)
        events = json.loads(Path(run.end_profiling()).read_text())
    counts = Counter(e["args"]["provider"] for e in events
                     if e.get("cat") == "Node" and e.get("args", {}).get("provider"))
    ep = sum(n for key, n in counts.items() if key.lower() == "spacemitexecutionprovider")
    return dict(provider_events=dict(counts), spacemit_events=ep or "unknown")


def compare(ref, actual, *, sample=False):
    a, b = ref.astype(np.float64), actual.astype(np.float64)
    if a.shape != b.shape or not np.all(np.isfinite([a, b])) or min(a.std(), b.std()) == 0:
        raise ValueError("shape, finite value or flat output check failed")
    d = abs(a - b)
    result = dict(mae=float(d.mean()), max_abs=float(d.max()),
                  relative_l2=float(np.linalg.norm(d) / np.linalg.norm(a)),
                  corr=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
    if not sample:
        return result
    # A fixed diagonal at 1/4, 1/2 and 3/4 of each output dimension.
    h, w = a.shape
    points = []
    for k in (1, 2, 3):
        y, x = k * h // 4, k * w // 4
        points.append(dict(y=y, x=x, reference=float(a[y, x]),
                           observed=float(b[y, x]), abs_diff=float(d[y, x])))
    return dict(**result, samples=points)


def patterns(w, h):
    y, x = np.indices((h, w))
    grid = np.stack([(x % 64) * 4, (y % 64) * 4, ((x // 13 + y // 9) % 2) * 255])
    yield "grid", grid[None].astype(np.float32) / 255
    yield "random", np.random.default_rng(20261230).random((1, 3, h, w), dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ep", action="store_true", help="also test SpacemiT-EP on the board")
    p.add_argument("--profile", action="store_true", help="separate EP provider trace after timing")
    p.add_argument("--pairs", type=Path, help="private root with mi-WxH/source.png and prediction.npy")
    p.add_argument("--count", type=int, default=3)
    args = p.parse_args()
    if args.profile and not args.ep:
        p.error("--profile requires --ep")
    if args.count < 1:
        p.error("--count must be positive")
    out = dict(ort=ort.__version__, numpy=np.__version__, results=[])
    if args.ep:
        out["timing"] = dict(warmups_per_backend=4, rounds=args.count,
                             affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                             order="CPU then EP on odd rounds, EP then CPU on even rounds",
                             ort_intra=4, ort_inter=1, ep_intra=4, ort_intra_spinning=False)
    for w, h in [(256, 192), (384, 288)]:
        label = f"{w}x{h}"
        model = Path(f"midas-{label}-ep.onnx")
        ref = session(model, paired=args.ep)
        row = dict(size=label, model_sha256=digest(model), tests={})
        if args.pairs:
            import cv2
            folder = args.pairs / ("mi-" + label)
            source = folder / "source.png"
            target = folder / "prediction.npy"
            meta = json.loads((folder / "report.json").read_text())
            if meta["sha256"] != digest(model) or meta["backend"][0] != "SpaceMITExecutionProvider":
                raise ValueError("wrong model or recorded backend")
            img = cv2.resize(cv2.imread(str(source)), (w, h), interpolation=cv2.INTER_CUBIC)
            x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
            row["archived"] = dict(source_sha256=digest(source), prediction_sha256=digest(target),
                                   cv2=cv2.__version__,
                                   **compare(evaluate(ref, x), np.load(target, allow_pickle=False), sample=True))
        if args.ep:
            device = session(model, True, paired=True)
            row["providers"] = device.get_providers()
        inputs = dict(patterns(w, h))
        for name, image in inputs.items():
            a = evaluate(ref, image)
            item = dict(input_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                        cpu_min=float(a.min()), cpu_max=float(a.max()))
            original = Path(f"ref-{label}.onnx")
            if original.exists():
                item["opset10_vs_11"] = compare(evaluate(session(original), image), a)
            if args.ep:
                b = evaluate(device, image)
                item["cpu_vs_ep"] = compare(a, b, sample=True)
                if item["cpu_vs_ep"]["relative_l2"] > 0.01:
                    raise RuntimeError(f"review output mismatch before timing: {item}")
            row["tests"][name] = item
        if args.ep:
            # Validate both patterns for this model before timing either one.
            for name, image in inputs.items():
                row["tests"][name].update(benchmark(ref, device, image, args.count))
            del device
            if args.profile:
                row["profile"] = profile_summary(model, inputs.values())
        out["results"].append(row)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
