"""CPU-only regression checks for the linear Resize conversion, no EP claims."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper as oh, numpy_helper

from verify import session, patterns, compare, evaluate, digest

COORD = "coordinate_transformation_mode"


def micro(folder):
    # Every input, initializer and graph is generated locally. No MiDaS weights.
    x = np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)

    def run(opset, **attrs):
        init = [numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "scales")]
        if opset == 11:
            init.insert(0, numpy_helper.from_array(np.array([0] * 4 + [1] * 4, np.float32), "roi"))
        op = oh.make_node("Resize", ["x"] + [a.name for a in init], ["y"], mode="linear", **attrs)
        graph = oh.make_graph([op], "resize2x",
                              [oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, x.shape)],
                              [oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 1, 4, 4])], init)
        model = oh.make_model(graph, ir_version=7, opset_imports=[oh.make_opsetid("", opset)])
        onnx.checker.check_model(model, full_check=True)
        path = Path(folder) / "micro.onnx"
        onnx.save_model(model, path)
        return evaluate(session(path), x)

    ref = run(10)
    explicit = run(11, coordinate_transformation_mode="asymmetric")
    default = run(11)
    np.testing.assert_allclose(explicit, ref, rtol=0, atol=1e-6)
    np.testing.assert_allclose([ref[1, 1], default[1, 1], np.max(abs(ref - default))],
                               [1.5, 0.75, 0.75], rtol=0, atol=1e-6)
    return {"input": x.squeeze().tolist(), "v10": ref.tolist(),
            "v11_explicit": explicit.tolist(), "v11_default": default.tolist()}


def omit_coordinates(path, folder, only=None):
    m = onnx.load(path)
    nodes = [n for n in m.graph.node if n.op_type == "Resize"]
    names = [n.name for n in nodes]
    if len(set(names)) != 5 or len(nodes) != 5 or (only is not None and only not in names):
        raise ValueError("expected the five named MiDaS Resize nodes")
    for n in nodes:
        attrs = {a.name: a for a in n.attribute}
        if attrs[COORD].s != b"asymmetric" or attrs["mode"].s != b"linear":
            raise ValueError("wrong source graph")
        if only is None or only == n.name:
            n.attribute.remove(attrs[COORD])
    onnx.checker.check_model(m, full_check=True)
    variant = Path(folder) / "default.onnx"
    onnx.save_model(m, variant)
    return session(variant), names


def check(w, h, folder, sweep):
    path = Path(f"midas-{w}x{h}-ep.onnx")
    ref = session(path)
    inputs = dict(patterns(w, h))
    base = {name: evaluate(ref, data) for name, data in inputs.items()}

    def test(other):
        return {k: compare(base[k], evaluate(other, x)) for k, x in inputs.items()}

    default, names = omit_coordinates(path, folder)
    result = {"changed_nodes": len(names), "cpu_only": test(default)}
    if sweep:
        result["model_sha256"] = digest(path)
        result["omit_one_relative_l2"] = {}
        for node in names:
            metrics = test(omit_coordinates(path, folder, only=node)[0])
            result["omit_one_relative_l2"][node] = {k: v["relative_l2"] for k, v in metrics.items()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--micro", action="store_true", help="run just the weight-free 2x2 example")
    mode.add_argument("--sweep", action="store_true", help="also omit each attribute separately")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as root:
        out = micro(root) if args.micro else {f"{w}x{h}": check(w, h, root, args.sweep)
                                             for w, h in ((256, 192), (384, 288))}
        print(json.dumps(out, indent=2, allow_nan=False))
