#!/usr/bin/env python3
"""
Extract exact FP32 weights from NeuPAN's pretrained model_5000.pth
(PyTorch zip checkpoint) into a portable .npz + flat binary file using only
Python standard library + NumPy (no PyTorch required).

Usage:
  python3 scripts/extract_neupan_weights.py <path/to/model_5000.pth> [out.npz] [out.bin]
"""
import collections
import io
import pickle
import struct
import sys
import zipfile
import numpy as np


def load_pytorch_zip_state_dict(pth_path: str) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(pth_path, "r") as zf:
        names = zf.namelist()
        pkl_name = [n for n in names if n.endswith("data.pkl")][0]
        prefix = pkl_name[: -len("data.pkl")]
        storages = {}

        class StorageStub:
            def __init__(self, key, dtype, size):
                self.key = key
                self.dtype = dtype
                self.size = size

        def rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks):
            raw = zf.read(f"{prefix}data/{storage.key}")
            arr = np.frombuffer(raw, dtype=storage.dtype)
            arr = arr[storage_offset : storage_offset + int(np.prod(size)) if len(size) > 0 else storage_offset + 1]
            return arr.reshape(size).copy()

        class TorchUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return rebuild_tensor_v2
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "torch" and name.endswith("Storage"):
                    dtype_map = {
                        "FloatStorage": np.float32,
                        "DoubleStorage": np.float64,
                        "HalfStorage": np.float16,
                        "LongStorage": np.int64,
                        "IntStorage": np.int32,
                    }
                    return dtype_map.get(name, np.float32)
                raise pickle.UnpicklingError(f"Unsupported global: {module}.{name}")

            def persistent_load(self, saved_id):
                assert saved_id[0] == "storage"
                _, dtype, key, _loc, size = saved_id
                if key not in storages:
                    storages[key] = StorageStub(key, dtype, size)
                return storages[key]

        data = zf.read(pkl_name)
        state = TorchUnpickler(io.BytesIO(data)).load()
        return dict(state)


def main():
    pth = sys.argv[1] if len(sys.argv) > 1 else "./NeuPAN/example/model/diff_robot_default/model_5000.pth"
    out_npz = sys.argv[2] if len(sys.argv) > 2 else "./neupan_dune_weights.npz"
    out_bin = sys.argv[3] if len(sys.argv) > 3 else "./neupan_dune_weights.bin"

    state = load_pytorch_zip_state_dict(pth)
    print(f"Loaded {len(state)} tensors from {pth}:")
    for k, v in state.items():
        print(f"  {k:20s} shape={str(v.shape):12s} dtype={v.dtype} min={v.min():.4f} max={v.max():.4f}")

    np.savez(out_npz, **state)

    order = [
        "MLP.0.weight", "MLP.0.bias",
        "MLP.1.weight", "MLP.1.bias",
        "MLP.3.weight", "MLP.3.bias",
        "MLP.5.weight", "MLP.5.bias",
        "MLP.6.weight", "MLP.6.bias",
        "MLP.8.weight", "MLP.8.bias",
        "MLP.10.weight", "MLP.10.bias",
        "MLP.11.weight", "MLP.11.bias",
        "MLP.13.weight", "MLP.13.bias",
    ]
    with open(out_bin, "wb") as f:
        for k in order:
            arr = np.ascontiguousarray(state[k], dtype=np.float32)
            f.write(struct.pack("<I", arr.size))
            f.write(arr.tobytes())
    print(f"Saved {out_npz} and {out_bin}")


if __name__ == "__main__":
    main()
