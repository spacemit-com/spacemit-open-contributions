"""Expose two duration tensors on a copy of the pinned model. Never edit weights."""
import hashlib
from pathlib import Path
import sys
import onnx
from onnx import helper as h, TensorProto as T

source, dest = map(Path, sys.argv[1:])
if source.resolve() == dest.resolve() or dest.exists():
    raise FileExistsError(dest)
if hashlib.sha256(source.read_bytes()).hexdigest() != "d30b143fac66d821a1285aa013295adf5cd129d3cc11d70334e51c7b20662c37":
    raise ValueError("expected the pinned Huayan x_low model")
m = onnx.load(source)
nodes = list(m.graph.node)
ceil, = [n for n in nodes if n.name=="/Ceil" and n.op_type=="Ceil"]
up = [n for n in nodes if n.op_type=="ConvTranspose"]
strides = [next(a.ints[0] for a in n.attribute if a.name=="strides") for n in up]
if strides != [8, 8, 4]:
    raise ValueError(strides)
print("ConvTranspose strides", strides, "Erf in duration predictor",
      sum(n.op_type=="Erf" and n.name.startswith("/dp/") for n in nodes))
for name in (ceil.input[0], ceil.output[0]):
    print("expose", name)
    m.graph.output.append(h.make_tensor_value_info(name,T.FLOAT,[1,1,"phonemes"]))
onnx.checker.check_model(m)
with dest.open("xb") as out:
    onnx.save(m, out)
