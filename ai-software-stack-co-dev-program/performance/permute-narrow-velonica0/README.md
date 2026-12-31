# Faster narrow Transpose for real models on K3: `spe_permute`

On K3, a kernel change cuts QuickSRNetSmall from 35.9 to 26.0 ms on SpacemiT-EP, with bitwise identical output.

**Authors and roles:** velonica0

- **Device:** SpacemiT K3 Pico-ITX. X100 cores (VLEN 256) and A100 cores (VLEN 1024).
- **System:** openKylin 3.0, Linux 6.18.3 riscv64, CPU governor `ondemand`.
- **Software:** SpineKernel `0ebdf44`, SpacemiT GCC toolchain 1.2.4, SpacemiT-EP 2.1.0-a4 with SpeRT 0.7.6.

## Contribution

`spe_permute` is SpineKernel's 2D transpose. SpacemiT-EP calls it for `Transpose` and for layout changes at model outputs.

The RVV kernel vectorizes along the columns, so its vector length is capped by the column count. Turning a 3-channel HWC image into CHW runs with `vl = 3`. For 1, 2 and 4-byte data with 4096 rows and 3 columns, that is slower than scalar code.

The patch adds three paths for inputs with at most 16 columns. Every other shape keeps the existing kernel.

- **8 rows or more, X100:** a segment load splits up to four columns into registers, and each is written with a unit-stride store.
- **8 rows or more, A100:** segment loads are slow there, so packed inputs with 1–4 columns mostly use plain loads and are separated inside registers. Some 5–8 column inputs with up to 256 rows use scalar code.
- **Fewer than 8 rows:** scalar code, up to a column limit that depends on the core and element size.

Patch: [`permute-narrow.patch`](permute-narrow.patch) · Upstream PR: [spine-kernel #16](https://github.com/spacemit-com/spine-kernel/pull/16)

## Results

### Whole models

Four public float super-resolution models (128×128 RGB in, 512×512 RGB out), unmodified, run entirely on SpacemiT-EP. Only the RVV `spe_permute` was swapped, through `LD_PRELOAD`. Median time in ms:

| Model | 4 threads, before → after | Time saved | 1 thread, before → after | Time saved |
|---|---|---|---|---|
| QuickSRNetSmall | 35.9 → 26.0 | 27.5% | 116.2 → 79.2 | 31.8% |
| QuickSRNetMedium | 51.8 → 44.4 | 14.3% | 169.5 → 132.3 | 21.9% |
| XLSR | 49.7 → 43.3 | 12.9% | 166.9 → 135.3 | 18.9% |
| SESR-M5 | 140.9 → 133.3 | 5.4% | 452.0 → 418.8 | 7.3% |

Each value covers two processes per kernel in before/after/after/before order, with 2 warm-up runs and 11 timed runs each (5 for SESR-M5). Outputs are bitwise identical before and after.

### Kernel

One pinned thread, data in cache, median of 7 rounds, in ns per call:

| Core | Element | Rows × columns | Scalar | RVV before | RVV after | vs before | vs scalar |
|---|---|---|---|---|---|---|---|
| X100 | 1 byte | 4096 × 3 | 21,728 | 140,492 | 843 | 167× | 25.8× |
| X100 | 2 bytes | 4096 × 3 | 20,583 | 65,663 | 1,679 | 39.1× | 12.3× |
| X100 | 4 bytes | 4096 × 3 | 18,346 | 31,831 | 3,417 | 9.3× | 5.4× |
| X100 | 8 bytes | 4096 × 3 | 24,061 | 15,479 | 7,286 | 2.1× | 3.3× |
| X100 | 4 bytes | 16 × 3 | 78 | 86 | 23 | 3.7× | 3.4× |
| A100 | 1 byte | 4096 × 3 | 82,496 | 762,875 | 13,284 | 57.4× | 6.2× |
| A100 | 2 bytes | 4096 × 3 | 39,540 | 405,728 | 10,250 | 39.6× | 3.9× |
| A100 | 4 bytes | 4096 × 3 | 41,664 | 225,404 | 19,541 | 11.5× | 2.1× |
| A100 | 8 bytes | 4096 × 3 | 92,953 | 129,284 | 37,957 | 3.4× | 2.4× |
| A100 | 4 bytes | 256 × 4 | 2,070 | 11,491 | 484 | 23.7× | 4.3× |
| A100 | 4 bytes | 16 × 3 | 120 | 865 | 78 | 11.1× | 1.5× |

The grid has 356 shapes: 1–24 columns, 2–16384 rows and four element sizes. Median speedup over the old kernel, for shapes that take a new path with data in cache: 7.1× on X100 (182 shapes) and 7.9× on A100 (226 shapes).

With IME2 enabled, packed 4-byte inputs with 16 rows used to take a separate IME2 kernel. The patch sends 1–7 columns to the new RVV code instead, as the upstream reviewer suggested. One A100 core, called through the IME2 factory, median of 11 rounds, in ns per call:

| Rows × columns | In cache, before → after | Speedup | Out of cache, before → after |
|---|---|---|---|
| 16 × 1 | 407 → 66 | 6.2× | 281 → 75 |
| 16 × 3 | 442 → 79 | 5.6× | 273 → 101 |
| 16 × 4 | 332 → 81 | 4.1× | 224 → 84 |
| 16 × 7 | 496 → 200 | 2.5× | 297 → 251 |

### Slowdowns and limits

- **X100, new paths:** on the grid above, 3 of 182 shapes are more than 5% slower than the old kernel with data in cache, and 3 of 144 with data out of cache. A second run covers all four element sizes with 1–10, 12 or 16 columns and 19 row counts from 2 to 31. There, 6 of 404 are slower in cache and 14 of 404 out of cache:

  | Element | Rows × columns | Data | Before → after, ns |
  |---|---|---|---|
  | 4 bytes | 5 × 3 | in cache | 37.5 → 44.2 |
  | 4 bytes | 4 × 2 | in cache | 28.9 → 34.6 |
  | 4 bytes | 4 × 3 | out of cache | 31.2 → 39.3 |
  | 8 bytes | 13 × 3 | out of cache | 101.9 → 166.8 |
  | 8 bytes | 12 × 3 | out of cache | 103.8 → 148.3 |
  | 8 bytes | 10 × 2 | out of cache | 55.1 → 83.6 |

  The upstream reviewer also measured 4 × 3 with 4-byte data (35.46 → 39.11 ns) and 9 × 3 with 8-byte data (38.64 → 41.37 ns) as slower.
- **A100, IME2 path:** 16 × 6 with 4-byte data is slower out of cache, 270 → 443 ns. In cache it is faster, 441 → 180 ns.
- **X100, unchanged paths:** with data in cache, 24 of 174 shapes measure more than 5% slower and 10 more than 10%. The likely cause is the added shape check. The worst is 4×24 with 1-byte data, 1.24× or 23.5 ns. In the second benchmark, single runs vary more: 71 of 508 shapes are more than 5% slower in the recorded run, but only 20 in both of two runs.
- **A100, RVV:** no shape on a new path is slower than the old kernel. On unchanged paths, 2 of 130 measure more than 10% slower.
- **Against scalar code:** scalar is still more than 5% faster for 26 of 182 new-path shapes on X100 and 51 of 226 on A100. The old kernel lost to scalar on 140 and 223 of them.
- **Compute-heavy models:** the transpose is a small share of the total, so the gain shrinks, as SESR-M5 shows.
- **Test setup:** the models ran on the released EP with a swapped kernel, not on an EP rebuilt from source. Inputs were random values rather than photos.

### Correctness on K3

- Every one of the 356 shapes matches the scalar kernel byte for byte on both cores, and the 64 bytes after each output stay untouched.
- Full RVV unit-test suite with the patch: no failures. X100 passed 1,101 and skipped 65; A100 passed 924 and skipped 242.
- The IME2 permute tests pass on A100 (35 of 35). The full IME2 suite has 18–23 failures per run in matrix-multiply and convolution tests, none in permute. Unpatched `0ebdf44` had 21 in the same two groups.
- New tests cover 1–18 columns, 1–1000 rows, packed and padded strides, and all four element sizes. They also check that padding is not overwritten.

## Reproduction

1. Apply `permute-narrow.patch` to SpineKernel `0ebdf44`, then build and run `spine_test_rvv` as in its README. `src/run_tests.sh` shows how we split it across cores.
2. **Renamed kernel copy**, so that old and new can run in one process. Compile the result with the flags of `src/rvv/spe_permute.cc`:

   ```bash
   sed -E 's/get_spe_permute_function/new_permute/g; s/\bspe_permute_long_vlen\b/new_spe_permute_long_vlen/g; s/\bspe_permute([<(])/new_spe_permute\1/g' src/rvv/spe_permute.cc > kernel.cc
   ```
3. **Kernel timing:** link `src/grid.cc` with that object and an unpatched `libspekernel.a`, then run `grid 7 60`. `src/small.cc` builds the same way and runs as `small 11 200`. For the IME2 path, link `src/ime2.cc` with an unpatched and a patched `libspekernel.a` and alternate the two programs.
4. **Model timing:** build `src/shim.cc` and the same object into a shared library with `-Wl,--version-script=shim.map`, and build `src/ep_bench.cc` against the SpacemiT-EP SDK. `PERM=orig` or `PERM=new` selects the kernel.
5. **Models:** download the float ONNX files from Qualcomm on Hugging Face ([QuickSRNetSmall](https://huggingface.co/qualcomm/QuickSRNetSmall), [QuickSRNetMedium](https://huggingface.co/qualcomm/QuickSRNetMedium), [XLSR](https://huggingface.co/qualcomm/XLSR), [SESR-M5](https://huggingface.co/qualcomm/SESR-M5)), release v0.70.0, BSD-3-Clause. Checksums are in `records/models.sha256`. Inputs are uniform random values in [0, 1).

`src/run_bench.sh` holds the exact commands; its paths match our board. To use an A100 core, write the shell PID to `/proc/set_ai_thread` first, as the script does.

`records/` has every raw timing: `kernel-x100.csv` and `kernel-a100.csv` in ns per call (`hot` is data in cache, `cold` walks through 16 MiB), and `models.csv` in ms per run. `small-*.csv` holds the median, minimum and maximum of 11 rounds, and `ime2-a100.csv` every round of the IME2 path (`main` is unpatched, `pr` is the first commit of the PR, `new` is the final patch).
