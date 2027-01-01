# IME1: specialize signed INT8 to FP32 dequantization for 1–4 valid rows

The 8×16×8 kernel computes two groups of four rows. For one to four valid rows, only the first 32 bytes of each packed 64-byte LHS tile are needed. Four IME1 dot products update the four column groups. The loop consumes four K tiles per iteration and handles the remaining zero to three tiles separately. The single-row path avoids extracting inactive rows; the two-to-four-row path keeps all four accumulator pairs live until the final valid store. Larger blocks retain the original M8 computation.

This change is limited to signed INT8 inputs, FP32 output and `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT`. No packing, ABI, HP, residual-add or quantized-output changes. The two short-row paths duplicate a K loop; an experimental shared-loop version did not pass the performance screen. Full rows still pay dispatch overhead.

The upstream pull request ([spacemit-com/spine-kernel#18](https://github.com/spacemit-com/spine-kernel/pull/18)) carries [v72f.patch](../patches/v72f.patch): the review patch with its two files passed through clang-format 19.1.6, which the repository's pre-commit hook enforces. Relative to v72.patch the difference is whitespace only; `python3 scripts/v72f.py` regenerates it and asserts that, and the patch applies unchanged to `main` at `f9db9eba`. The benchmark executable built from V72f is byte-identical to the one built from V72, and its `.text` matches V7 ([digests](../results/v72f-text.sha256)). The pull request's second commit is the source-level refactor requested in review, [v72g.patch](../patches/v72g.patch): the two identical K loops become one macro parameterised by its label tag, the per-row select and postprocess sequences are parameterised macros in `spe_mmt4d_quantize_x8x8_asm.h`, and two test shapes (M=1 and M=5, N=15, K=41) are added. The preprocessed instruction sequence is unchanged and `.text` still matches V7 ([digests](../results/v72g-text.sha256)). On `main` (`f9db9eba`) plus V72f the full IME1 target passes 2,888 tests on each K1 board.

Apply [the review patch](../patches/v72.patch) to `spacemit-com/spine-kernel` at `00a592aedc74943edfd7e22deaebedfcbeddd6f2` (or v72f.patch, same code). The patch includes cases for two, three and four valid rows, multiple K-loop iterations, column tails and a partial second M tile. The original V7 benchmark patch remains separate; do not stack them.

```bash
git apply --check ../patches/v72.patch
git apply ../patches/v72.patch
```

The commands above assume the working directory is a clean `spine-kernel/` clone alongside `patches/`. Use `python3 scripts/stage.py v72` from the archive root for an isolated source tree instead. Run `bash scripts/build.sh v72` and `bash scripts/check.sh K1_R1 full -cmake-v72` (also K1_R2) for the complete IME1 target. For differential tests use `SOURCE="$PWD/build/src-v72" bash scripts/scan-build.sh diff -v72` then `bash scripts/check.sh K1_R1 diff -v72` (also K1_R2).

The review revision adds comments, unique `%=` assembly labels and test coverage. `bash scripts/text-check.sh` compares the `.text` sections of the benchmark executables for V7, the review revision and the formatted revision below. See [code digests](../results/v72-text.sha256) and [paired results](../results/summary.md). Performance measurements are for V7. These are single-core operator timings with packed weights; no model-level performance claim is made.

### Validation on two K1 boards

The five extra shapes are in a shared test helper also used by IME2. On K1 only IME1 was built and tested. The shared IME2 helper later passed 216 nonempty calls in each of two runs on one K3 A100 core through SpineRuntime 0.7.6; on K3 X100 the IME2 Scalar test passed and Native skipped because it requires VLEN 1024. No full IME2 suite was run and no IME2 production code changed. Details are in `notes/a100.md` of the report tree.

| Check | K1_R1 | K1_R2 |
|---|---:|---:|
| V7 full IME1 target | 2623 passed | 2623 passed |
| Review patch full IME1 target (including extended shapes) | 2623 passed | 2623 passed |
| Review patch differential cases | 9664 passed | 9664 passed |
| Formatted review patch (V72f, clang-format 19.1.6) full IME1 target / differential cases | 2623 / 9664 passed | 2623 / 9664 passed |
| V72f on `main` `f9db9eba`, full IME1 target | 2888 passed | 2888 passed |
| V7 / baseline, geometric mean for 16 M=1–4 cases | 1.1547× | 1.1644× |
| V7 / baseline, geometric mean for all 76 cases | 1.0386× | 1.0445× |

For N=512, K=64 or 512, all eight M=1–4 cases cleared the 3% and twice-MAD thresholds on both boards. Longer K results are inconclusive. M=127, N=512, K=64 on R2 measured 0.9435× in the first run and 0.9841× in the repeat. Non-target group means ranged from 0.9943× to 1.0010× across both boards and runs. The experimental shared-loop variant reached 0.9890× versus V7 across M=1,2,4 on R1 and 1.0026× on R2, so the duplicate K loop is retained pending further investigation.

### Additional K3 X100 validation

One K3 X100 core (CPU7, VLEN 256, Bianbu 4.0.6) ran the original and review builds: each passed all 2,623 IME1 tests and 9,664 differential cases. A separate five-batch comparison of the review build with the original measured 1.3856× across M=1–4 and 1.0976× across all 76 shapes. M=1, N=512, K=64 reached 2.6986× and the minimum was 0.9698×. This board had concurrent CPU load; there was no second campaign and no K3 self-control run, so these numbers are reported separately from the two K1 boards. Recompute with `python3 scripts/k3-report.py` from `k3-x100-supplement.zip`; rerun with `K3_SSH=<alias> bash scripts/k3-verify.sh`.
