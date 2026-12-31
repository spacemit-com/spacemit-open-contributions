# Faster narrow Transpose for real models on K3: `spe_permute`

On K3, a kernel change cuts QuickSRNetSmall from 36.0 to 26.1 ms on SpacemiT-EP, with bitwise identical output.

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
- **Fewer than 8 rows:** an inlined scalar loop, up to a column limit that depends on the core and element size.

Patch: [`permute-narrow.patch`](permute-narrow.patch) · Upstream PR: [spine-kernel #16](https://github.com/spacemit-com/spine-kernel/pull/16)

## Results

### Whole models

Four public float super-resolution models (128×128 RGB in, 512×512 RGB out), unmodified, run entirely on SpacemiT-EP. Only the RVV `spe_permute` was swapped, through `LD_PRELOAD`. Median time in ms:

| Model | 4 threads, before → after | Time saved | 1 thread, before → after | Time saved |
|---|---|---|---|---|
| QuickSRNetSmall | 36.0 → 26.1 | 27.5% | 106.4 → 78.7 | 26.0% |
| QuickSRNetMedium | 48.9 → 44.5 | 9.1% | 159.5 → 133.2 | 16.5% |
| XLSR | 46.9 → 43.4 | 7.6% | 161.4 → 131.7 | 18.4% |
| SESR-M5 | 140.0 → 132.3 | 5.5% | 452.4 → 420.2 | 7.1% |

Each value covers two processes per kernel in before/after/after/before order, with 2 warm-up runs and 11 timed runs each (5 for SESR-M5). Outputs are bitwise identical before and after.

### Kernel

One pinned thread, data in cache, median of 7 rounds, in ns per call:

| Core | Element | Rows × columns | Scalar | RVV before | RVV after | vs before | vs scalar |
|---|---|---|---|---|---|---|---|
| X100 | 1 byte | 4096 × 3 | 20,374 | 140,408 | 839 | 167× | 24.3× |
| X100 | 2 bytes | 4096 × 3 | 22,040 | 65,746 | 1,676 | 39.2× | 13.1× |
| X100 | 4 bytes | 4096 × 3 | 21,748 | 31,665 | 3,340 | 9.5× | 6.5× |
| X100 | 8 bytes | 4096 × 3 | 21,916 | 15,645 | 7,270 | 2.2× | 3.0× |
| X100 | 4 bytes | 16 × 3 | 93 | 85 | 23 | 3.8× | 4.1× |
| A100 | 1 byte | 4096 × 3 | 82,495 | 763,245 | 13,430 | 56.8× | 6.1× |
| A100 | 2 bytes | 4096 × 3 | 36,747 | 406,933 | 10,374 | 39.2× | 3.5× |
| A100 | 4 bytes | 4096 × 3 | 43,914 | 226,029 | 19,624 | 11.5× | 2.2× |
| A100 | 8 bytes | 4096 × 3 | 93,036 | 129,575 | 38,039 | 3.4× | 2.4× |
| A100 | 4 bytes | 256 × 4 | 2,585 | 11,491 | 484 | 23.8× | 5.3× |
| A100 | 4 bytes | 16 × 3 | 150 | 866 | 74 | 11.7× | 2.0× |

The grid has 356 shapes: 1–24 columns, 2–16384 rows and four element sizes. Median speedup over the old kernel, for shapes that take a new path with data in cache: 6.9× on X100 (182 shapes) and 9.1× on A100 (226 shapes).

With IME2 enabled, packed 4-byte inputs with 16 rows used to take a separate IME2 kernel. The patch sends 1–7 columns to the new RVV code instead, as the upstream reviewer suggested. One A100 core, called through the IME2 factory, median of 11 rounds, in ns per call:

| Rows × columns | In cache, before → after | Out of cache, back to back | Out of cache, 64-byte gap |
|---|---|---|---|
| 16 × 1 | 293 → 73 | 292 → 74 | 263 → 58 |
| 16 × 2 | 403 → 60 | 254 → 73 | 254 → 50 |
| 16 × 3 | 442 → 77 | 274 → 97 | 274 → 97 |
| 16 × 4 | 332 → 78 | 225 → 81 | 225 → 67 |
| 16 × 5 | 461 → 112 | 283 → 139 | 282 → 150 |
| 16 × 6 | 432 → 124 | 271 → 408 | 271 → 172 |
| 16 × 7 | 495 → 141 | 298 → 198 | 298 → 182 |

"Back to back" walks through 16 MiB with no space between inputs. "64-byte gap" leaves 64 unused bytes between them.

### Slowdowns and limits

Small inputs are the critical case, so a second benchmark covers all four element sizes with 1–10, 12 or 16 columns and 19 row counts from 2 to 31. It ran twice. A shape counts as slower if it lost more than 5% to the old kernel in both runs.

- **X100, new paths, in cache:** 2 of 404 shapes are slower: 9 × 3 with 8-byte data (28.3 → 30.8 ns, also reported by the upstream reviewer) and 13 × 2 with 8-byte data (37.3 → 40.0 ns).
- **X100, new paths, out of cache:** 6 of 404 shapes are slower:

  | Element | Rows × columns | Before → after, ns |
  |---|---|---|
  | 8 bytes | 13 × 3 | 110 → 169 |
  | 8 bytes | 12 × 3 | 113 → 155 |
  | 8 bytes | 10 × 2 | 62 → 83 |
  | 8 bytes | 17 × 3 | 155 → 173 |
  | 8 bytes | 17 × 1 | 73 → 81 |
  | 4 bytes | 2 × 2 | 28 → 41 |

- **X100, unchanged paths:** 49 of 508 shapes are slower in cache and 19 out of cache. The worst in cache is 15 × 12 with 4-byte data, 150 → 207 ns. The transpose code for these shapes is the same, so the likely causes are the added shape check and code placement.
- **A100, RVV:** no shape is slower in both runs, on new or unchanged paths.
- **A100, IME2 path:** 16 × 6 with 4-byte data is slower when inputs are read back to back from outside the cache (271 → 408 ns). With a 64-byte gap or with data in cache it is faster.
- **Against scalar code:** on the first grid, in cache, scalar is still more than 5% faster for 3 of 182 new-path shapes on X100 and 35 of 226 on A100. The old kernel lost to scalar on 134 and 223 of them.
- **Compute-heavy models:** the transpose is a small share of the total, so the gain shrinks, as SESR-M5 shows.
- **Test setup:** the models ran on the released EP with a swapped kernel, not on an EP rebuilt from source. Inputs were random values rather than photos.

### Correctness on K3

- Every one of the 356 shapes matches the scalar kernel byte for byte on both cores, and the 64 bytes after each output stay untouched.
- Full RVV unit-test suite with the patch: no failures. X100 passed 1,101 and skipped 65; A100 passed 924 and skipped 242.
- The IME2 permute tests pass on A100 (35 of 35). The full IME2 suite has about 20 failures per run in matrix-multiply and convolution tests, none in permute. Unpatched `0ebdf44` had 21 in the same two groups.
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

`records/` has every raw timing: `kernel-x100.csv` and `kernel-a100.csv` in ns per call (`hot` is data in cache, `cold` walks through 16 MiB), and `models.csv` in ms per run. `small-*.csv` holds the median, minimum and maximum of 11 rounds for both runs, and `ime2-a100.csv` every round of the IME2 path (`main` is unpatched, `new` is patched, `gap` leaves 64 bytes between inputs).
