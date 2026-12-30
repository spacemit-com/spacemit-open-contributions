"""Negative control. Compare a converted graph with and without explicit Resize coordinates."""
import json
from pathlib import Path
import tempfile

import onnx

from verify import session, patterns, compare, evaluate


def check(w, h, folder):
    path = Path(f"midas-{w}x{h}-ep.onnx")
    m = onnx.load(path)
    nodes = [n for n in m.graph.node if n.op_type == "Resize"]
    if not nodes:
        raise ValueError("No Resize nodes in graph")
    for n in nodes:
        attr = next(a for a in n.attribute if a.name == "coordinate_transformation_mode")
        if attr.s != b"asymmetric":
            raise ValueError("Wrong source graph")
        n.attribute.remove(attr)
    onnx.checker.check_model(m, full_check=True)
    variant = Path(folder) / "default.onnx"
    onnx.save_model(m, variant)
    ref, other = session(path), session(variant)
    return {"changed_nodes": len(nodes), "cpu_only": {
        name: compare(evaluate(ref, data), evaluate(other, data))
        for name, data in patterns(w, h)
    }}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps({f"{w}x{h}": check(w, h, root)
                          for w, h in ((256, 192), (384, 288))}, indent=2))
