"""Freeze input IDs. Generate inputs for C++ and the official onnx_test_runner."""
import sys
from pathlib import Path
import numpy as np

A = [1,0,26,0,120,0,21,0,3,0,127,0,120,0,51,0,33,0,10,0,2]
B = [1,0,119,0,120,0,37,0,3,0,22,0,120,0,21,0,26,0,10,0,2]
L = A[:-3] + [3,0,35,0,120,0,27,0,3,0,31,0,10,0,120,0,21,0,10,0,3,0,26,0,120,0,
              21,0,3,0,32,0,120,0,59,0,3,0,119,0,120,0,37,0,3,0,22,0,120,0,21,0,
              26,0,3,0,32,0,31,0,10,0,120,0,33,0,3,0,31,0,10,0,120,0,27,0,33,0,10,0,2]
CASES = {"A": (A,1.0), "B": (B,1.0), "S": (A,0.8), "L": (L,1.0)}
ORDER = "ABASALA"


def make(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root/"inputs.txt").open("w", encoding="utf-8", newline="\n") as f:
        for key,(ids,scale) in CASES.items():
            print(key,scale,len(ids),*ids,file=f)
    for i, k in enumerate(ORDER):
        ids, scale = CASES[k]
        folder = root / ("test_case_%02d" % i)
        folder.mkdir(exist_ok=True)
        data = (np.array([ids], dtype="<i8"), np.array([len(ids)], dtype="<i8"),
                np.array([0,scale,0], dtype="<f4"))
        for j,a in enumerate(data):
            np.save(folder/f"input_{j}.npy",a,allow_pickle=False)


if __name__ == "__main__":
    make(sys.argv[1])
