#!/usr/bin/env python3
"""Prepare deterministic ALIKED-T16 diagnostic inputs and 10 synthetic scene pairs.

Generates:
1. <out-dir>/cases/test_case_{0..3}/input_0.npy:
   - test_case_0: uniform random noise [0, 1), numpy.random.default_rng(2026)
   - test_case_1: 32x32 checkerboard in {0.0, 1.0} broadcast to 3 channels
   - test_case_2: OpenCV 4.12.0 graf1.png resized to 512x512 RGB float32 / 255.0
   - test_case_3: OpenCV 4.12.0 graf3.png resized to 512x512 RGB float32 / 255.0
2. <out-dir>/scene_inputs/:
   - H_syn.npy (fixed 7 deg / 0.94 scale / (+10.4, -7.2) / [5e-5, -7.5e-5] homography)
   - <stem>/{src_input,dst_input}.npy for 10 OpenCV 4.12.0 scenes
   - manifest.json with input image and tensor SHA-256 checksums
3. <out-dir>/H13_512.npy (H1to3p.xml scaled to 512x512) and <out-dir>/manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
from typing import Any

import cv2
import numpy as np

SIZE = 512

# Pinned OpenCV 4.12.0 sample inputs and official ALIKED-T16 FP16 model
PINNED_INPUTS: list[tuple[str, str, str]] = [
    (
        "scenes/aloeL.jpg",
        "cce5736808efe80d9f04b118dbb978c344d4345672b332718c3e039a3eeb8eee",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/aloeL.jpg",
    ),
    (
        "scenes/blox.jpg",
        "11115aa2cac174b7b01f907196e077ce19dd164145b82dd68129f92bdcae6884",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/blox.jpg",
    ),
    (
        "scenes/box_in_scene.png",
        "8b0225ff76244a42bd1400c0904f8b7afea7d97b7d8115495e42e98ad347bd51",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/box_in_scene.png",
    ),
    (
        "scenes/building.jpg",
        "742a1baad62ac82e91e718e77eedf7e85c2eddc4badfb8c87c6cbc86c45a8b07",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/building.jpg",
    ),
    (
        "scenes/butterfly.jpg",
        "34a99716b78ded10eae87b4880de739d3e68cc7dd1a96812bb28f469d5eeaea8",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/butterfly.jpg",
    ),
    (
        "scenes/fruits.jpg",
        "9c031d80a1c52da5eca790db896baffec6a7e52bf786cdb7bbfca5c7f880e6a1",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/fruits.jpg",
    ),
    (
        "scenes/graf1.png",
        "1504b769303c7bde00fa578eeaad3c68e02aceabeb1242e556f1f8d19e4bdea5",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/graf1.png",
    ),
    (
        "scenes/home.jpg",
        "23b8cf46a1965d0ec33459b875aed43187802834db49e0daa9fa2cc842e9d8d2",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/home.jpg",
    ),
    (
        "scenes/left01.jpg",
        "9621899098adffa1440c8264606bb7be535ccfd9ad126ae8e0bd9b0c5a5b8676",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/left01.jpg",
    ),
    (
        "scenes/sudoku.png",
        "3cd9ab173f7178c0a16bba9f867062b58b5d60918d5aeb8ced85cba0b24c353a",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/sudoku.png",
    ),
    (
        "graf3.png",
        "492e0e96f21748d093e1a29f4dbfd46528bd75966937e85ce7c8abc0f361fc15",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/graf3.png",
    ),
    (
        "H1to3p.xml",
        "9cd961fef3542462153a95acad164bc0da784622034a4eaf384c9beeaa19588f",
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/H1to3p.xml",
    ),
]

PINNED_MODEL: tuple[str, str, str] = (
    "aliked/aliked.onnx",
    "4f9a9508e61f43eec4ccdf33be9624c93284f48127b86b0b9de349f24804e939",
    "https://archive.spacemit.com/spacemit-ai/model_zoo/vision/aliked/aliked-t16_512x512_topk512.fp16.onnx",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def ensure_pinned_files(raw_dir: Path, *, download: bool, download_model: bool) -> dict[str, str]:
    items = list(PINNED_INPUTS)
    if download_model:
        items.append(PINNED_MODEL)

    verified: dict[str, str] = {}
    for rel, expected_sha, url in items:
        dst = raw_dir / rel
        if not dst.exists():
            if not download:
                raise FileNotFoundError(
                    f"Missing required input {dst}. Re-run with --download or place pinned files under {raw_dir}."
                )
            dst.parent.mkdir(parents=True, exist_ok=True)
            print(f"[DOWNLOAD] {rel} <- {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "aliked-repro/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dst.write_bytes(resp.read())
        actual_sha = sha256_file(dst)
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {dst}: got {actual_sha}, expected {expected_sha}")
        verified[rel] = actual_sha
    return verified


def preprocess_rgb(rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)


def preprocess_image_file(path: Path) -> np.ndarray:
    raw = cv2.imread(str(path))
    if raw is None:
        raise RuntimeError(f"Failed to read image: {path}")
    rgb = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), (SIZE, SIZE))
    return preprocess_rgb(rgb)


def synthetic_homography() -> np.ndarray:
    H = np.eye(3, dtype=np.float64)
    H[:2] = cv2.getRotationMatrix2D((255.5, 255.5), 7, 0.94)
    H[:2, 2] += [10.4, -7.2]
    H[2, :2] = [0.00005, -0.000075]
    return H


def load_graf1_to_graf3_truth(raw_dir: Path) -> np.ndarray:
    def _scale_mat(img_path: Path) -> np.ndarray:
        raw = cv2.imread(str(img_path))
        if raw is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        h, w = raw.shape[:2]
        sx, sy = SIZE / w, SIZE / h
        return np.array([[sx, 0.0, (sx - 1.0) / 2.0], [0.0, sy, (sy - 1.0) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    storage = cv2.FileStorage(str(raw_dir / "H1to3p.xml"), cv2.FILE_STORAGE_READ)
    truth = storage.getNode("H13").mat()
    storage.release()
    if truth is None:
        raise RuntimeError(f"Failed to load H13 matrix from {raw_dir / 'H1to3p.xml'}")
    first = _scale_mat(raw_dir / "scenes" / "graf1.png")
    second = _scale_mat(raw_dir / "graf3.png")
    return second @ truth @ np.linalg.inv(first)


def build_diagnostic_cases(raw_dir: Path, cases_out: Path) -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    noise = rng.random((1, 3, SIZE, SIZE), dtype=np.float32)

    yy, xx = np.indices((SIZE, SIZE))
    board = (((yy // 32) + (xx // 32)) & 1).astype(np.float32)
    checker = np.broadcast_to(board[None, None, :, :], (1, 3, SIZE, SIZE)).copy()

    graf1 = preprocess_image_file(raw_dir / "scenes" / "graf1.png")
    graf3 = preprocess_image_file(raw_dir / "graf3.png")

    specs = [
        ("test_case_0", "self_built_uniform_noise_seed2026", noise),
        ("test_case_1", "self_built_checkerboard_32x32", checker),
        ("test_case_2", "real_scene_graf1_512x512", graf1),
        ("test_case_3", "real_scene_graf3_512x512", graf3),
    ]

    cases_meta: dict[str, Any] = {}
    cases_out.mkdir(parents=True, exist_ok=True)
    for case_name, desc, arr in specs:
        cdir = cases_out / case_name
        cdir.mkdir(parents=True, exist_ok=True)
        npy_path = cdir / "input_0.npy"
        np.save(npy_path, arr, allow_pickle=False)
        cases_meta[case_name] = {
            "description": desc,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "npy_file_sha256": sha256_file(npy_path),
            "raw_array_sha256": sha256_array(arr),
        }
    return cases_meta


def build_scene_inputs(raw_dir: Path, scene_out: Path) -> dict[str, Any]:
    scene_out.mkdir(parents=True, exist_ok=True)
    H_syn = synthetic_homography()
    np.save(scene_out / "H_syn.npy", H_syn, allow_pickle=False)

    scene_rel_paths = sorted(rel for rel, _, _ in PINNED_INPUTS if rel.startswith("scenes/"))
    scenes_list: list[dict[str, Any]] = []
    for rel in scene_rel_paths:
        img_path = raw_dir / rel
        raw = cv2.imread(str(img_path))
        if raw is None:
            raise RuntimeError(f"Failed to read scene image: {img_path}")
        rgb = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), (SIZE, SIZE))
        warped = cv2.warpPerspective(rgb, H_syn, (SIZE, SIZE))
        src_t = preprocess_rgb(rgb)
        dst_t = preprocess_rgb(warped)
        sdir = scene_out / img_path.stem
        sdir.mkdir(parents=True, exist_ok=True)
        src_p = sdir / "src_input.npy"
        dst_p = sdir / "dst_input.npy"
        np.save(src_p, src_t, allow_pickle=False)
        np.save(dst_p, dst_t, allow_pickle=False)
        scenes_list.append(
            {
                "name": img_path.name,
                "stem": img_path.stem,
                "image_sha256": sha256_file(img_path),
                "src_input_sha256": sha256_file(src_p),
                "dst_input_sha256": sha256_file(dst_p),
            }
        )

    scene_manifest = {
        "opencv_version": cv2.__version__,
        "size": SIZE,
        "H_syn": H_syn.tolist(),
        "scenes": scenes_list,
    }
    (scene_out / "manifest.json").write_text(json.dumps(scene_manifest, indent=2), encoding="utf-8")
    return scene_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare deterministic ALIKED-T16 diagnostic and scene inputs.")
    ap.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Directory containing (or receiving with --download) scenes/, graf3.png, H1to3p.xml",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory where cases/, scene_inputs/, H13_512.npy, and manifest.json will be written",
    )
    ap.add_argument(
        "--download",
        action="store_true",
        help="Download missing pinned OpenCV 4.12.0 sample inputs and verify exact SHA-256",
    )
    ap.add_argument(
        "--download-model",
        action="store_true",
        help="Also download official aliked-t16_512x512_topk512.fp16.onnx into <raw-dir>/aliked/aliked.onnx",
    )
    args = ap.parse_args()

    cv2.setNumThreads(1)
    verified = ensure_pinned_files(args.raw_dir, download=args.download, download_model=args.download_model)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_meta = build_diagnostic_cases(args.raw_dir, args.out_dir / "cases")
    scene_manifest = build_scene_inputs(args.raw_dir, args.out_dir / "scene_inputs")

    H13 = load_graf1_to_graf3_truth(args.raw_dir)
    np.save(args.out_dir / "H13_512.npy", H13, allow_pickle=False)

    manifest = {
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "size": SIZE,
        "verified_raw_inputs": verified,
        "diagnostic_cases": cases_meta,
        "scene_count": len(scene_manifest["scenes"]),
        "H13_512_sha256": sha256_file(args.out_dir / "H13_512.npy"),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["diagnostic_cases"], indent=2))
    print(f"[OK] Prepared 4 diagnostic cases and {len(scene_manifest['scenes'])} scene pairs in {args.out_dir}")


if __name__ == "__main__":
    main()
