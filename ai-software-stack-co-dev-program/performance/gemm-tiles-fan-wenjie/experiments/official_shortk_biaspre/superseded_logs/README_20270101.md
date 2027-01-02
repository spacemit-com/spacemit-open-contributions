# K3 A100 自研 GEMM 微内核：官方 fp16 benchmark 主结果 + 独立 benchmark 补充

官方上游 `spacemit-com/spine-kernel` 基线 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`；方案一（主方案/关键结果）是官方 fp16 benchmark 接入（`bench_mmt4d_f16f16.cc`，4 形状 × 2 epilogue，官方 harness/TCM/官方打印 Time 与 GOPS），方案二（补充）是独立自写 `bench/self_bench.cc`（fp32 26/26 唯一来源与统一复现，细节见 `REPORT.md`；两套 benchmark 计时语义不同，数值不混用）。fp32 官方 benchmark 因 K3 上实际回退 scalar/fallback 无参考性，已从最终提交剔除。

## 性能结果

### fp16：官方 benchmark 接入（`bench_mmt4d_f16f16.cc`，官方打印值，4 形状 × 2 epilogue）

直接取官方 Google Benchmark 原始打印的 `Time`（保持打印单位 `ns` 与数值）和 `GOPS=.../s`；仅对 3 个独立 session 的官方打印值取**中位数**，不做 ns/us 换算、不按 `2MNK/time` 重算。原始逐条打印记录见 `results/official_fp16_raw.csv`，日志见 `logs/official_fp16/final_3s/`。

**epilogue `ADD`**

| 形状 M×N×K | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_tcm Time / GOPS (/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 1938 ns / 8.45492 | 878 ns / 18.6674 | 761 ns / 21.5307 | 382 ns / 42.8628 | 872 ns / 18.7866 |
| 784×512×128 | 774394 ns / 132.698 | 1177715 ns / 87.2541 | 1185965 ns / 86.6471 | — | 858513 ns / 119.696 |
| 208×128×1152 | 437993 ns / 140.052 | 323784 ns / 189.453 | 297794 ns / 205.987 | — | 341205 ns / 179.779 |
| 1472×64×256 | 487541 ns / 98.9342 | 459461 ns / 104.981 | 341755 ns / 141.138 | — | 474690 ns / 101.613 |

**epilogue `HP ADD`**

| 形状 M×N×K | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_tcm Time / GOPS (/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 1931 ns / 8.48406 | 872 ns / 18.7853 | 758 ns / 21.6123 | 383 ns / 42.8112 | 877 ns / 18.6762 |
| 784×512×128 | 884549 ns / 116.173 | 1176234 ns / 87.3639 | 1185170 ns / 86.7053 | — | 1188688 ns / 86.4486 |
| 208×128×1152 | 434103 ns / 141.307 | 335284 ns / 182.954 | 297987 ns / 205.853 | — | 339609 ns / 180.625 |
| 1472×64×256 | 490312 ns / 98.3752 | 461959 ns / 104.413 | 344730 ns / 139.92 | — | 472678 ns / 102.045 |

- **结论**：8×8×128 用 `self_m8n8_atom`（ADD 382 ns / 42.8628、HP 383 ns / 42.8112），208×128×1152 与 1472×64×256 用 `self_m16n32_b_pair`（208：297794 ns / 205.987、297987 ns / 205.853；1472：341755 ns / 141.138、344730 ns / 139.92），均优于官方 Ime2。784×512×128 官方 Ime2 仍最优（ADD 774394 ns / 132.698、HP 884549 ns / 116.173）；`self_m16n32_shortk_tcm` 在 ADD 改善到 858513 ns / 119.696，但 HP 为 1188688 ns / 86.4486 慢于官方 Ime2 与旧最优 `self_m16n32_b_prefetch`（1176234 ns / 87.3639），未稳定胜出，**作为负结果如实保留、不替换主表最优**。后续基于官方宏派生的 3 个 784 候选（`..._official_grid` / `..._kc16` / `..._kc16_ep`）在同一官方 harness 另 3 sessions 中 ADD 中位 942593 / 951974 / 952265 ns、HP 中位 1164381 / 1169662 / 1164468 ns，均慢于同批官方 Ime2（ADD 778901 ns / 131.93、HP 905706 ns / 113.459），同样为**负结果**，不进入主表；详见 `REPORT.md`。进一步按官方编译指令流原样调用官方微内核的实验候选（`..._tile_loop` 系列，含对齐与 N-outer 消融）同样负结果（ADD 慢约 16–22%、HP 慢约 25–32%），已回退，不进入主表；详见 `REPORT.md` §3.5。
- TCM 控制变量：官方 Ime2 与所有自研候选走同一官方 `run_with_bench_inputs` 申请路径；784 两边均 `path=tcm shared_bytes=331776`，208/1472 两边均 `dram_fallback alloc_shared_failed`、shared=0，8×8 两边均 `path=none`（逐形状审计见 `REPORT.md` 与 `results/official_fp16_tcm_audit.csv`）。
- 正确性：非零随机输入先于计时逐位对比官方 Ime2；官方 fp16 26/26 唯一自研配置（`self_m16n32_b_prefetch`/`self_m16n32_b_pair`/`self_m16n32_shortk_tcm` 覆盖 4 形状 × 2 epilogue，`self_m8n8_atom` 覆盖 8×8×128 × 2 epilogue）全部 PASS，`exact_bits=total, bad=0, max_abs=0`。

**候选内核命名说明**（完整策略见 `REPORT.md`）：

| 候选名 | tile / 宏块 | 关键策略 |
| --- | --- | --- |
| `self_m16n32_b_prefetch` | 16×32×8 | A 4-kc 宽载入 + B 双缓冲预取 |
| `self_m16n32_b_pair` | 16×32×8 | A 4-kc 宽载入 + B 两 kc 合并载入 |
| `self_m8n8_atom` | 8×8×8（单原子 IME2） | 4-kc 交替预取 |
| `self_m16n32_shortk_tcm` | 16×32×8（短 K/大输出 TCM 持久专用） | 固定 kc=16 软件流水、A 3-kc 提前 + B 1-kc 双缓冲、持久 M/N 循环、专用 ADD/HP epilogue；仅 784 走专用 kernel，其余形状回落 `self_m16n32_b_prefetch` |
| `self_m16n32_shortk_official_grid` | 16×32×8（官方宏原样复用 + 融合网格） | 直用官方 `MMT4D_FP16_M16N32K8_INIT/COMPUTE_LOOP/POSTPROCESS/STORE` 宏，融合 49×16 tile 网格循环；仅 784 走该 kernel（负结果实验候选） |
| `self_m16n32_shortk_official_grid_kc16` | 16×32×8（前者 + 固定 kc=16 展开） | 用官方 PRELOAD/M1..M4/E2..E4 宏手工展开 16 个 k，无 K-tail 分支（负结果实验候选） |
| `self_m16n32_shortk_official_grid_kc16_ep` | 16×32×8（前者 + 精简 epilogue） | 删去 epilogue 冗余 vsetvli、直接走官方 M=16 完整写回（负结果实验候选） |

### fp32：独立自写 benchmark（26/26 官方 `bench_mmt4d_transb` 形状，自写 benchmark median）

官方 `RvvBackend` 的 `vector_info=128` 与注册 `vector_bytes=32` 不匹配，在 K3 上实际回退 scalar/fallback（`DISPATCH ... vector_info=128 registered_vector_bytes=32 rvv_factory_empty=1 scalar_factory_nonempty=1 actual_path=scalar_fallback`）。下表“官方 fallback”即该实际执行的 scalar/fallback 路径，**不是官方优化 RVV 内核**；不能表述为相对官方优化 RVV 的提升。官方 fp32 benchmark 已剔除，不在最终提交中保留。

- 固定官方 8×16×8 宏块、A `Tile2D<8,8>` / B `Tile2D_T<16,8>` / 输出 blocked `Tile2D<8,16>` 语义；4 个小形状走 `f32s_small`，其余 22 个走 `lm2c_blocked`。
- 3 sessions × 3 rounds、正反轮序，同形状同输入同轮交替，每配置 9 样本取 median；先逐位/容差正确性校验再计时；非零随机输入；`CLOCK_MONOTONIC_RAW` 固定循环；fp32 自研 pack 在计时外（`pack_timed=0`）；`GOPS=2MNK/per_call_ns`。
- 正确性 26/26 PASS，`bad=0`，最大 `max_abs=2.098e-05 ≤ 1e-4`（22 个 `lm2c_blocked` 逐位一致，4 个 `f32s_small` 容差内 PASS）。

| # | M×N×K | 自研路径 | 官方 fallback us / GOPS | self_fp32 us / GOPS | self / 官方 fallback |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | 8×16×128 | f32s_small | 122.676 / 0.267111 | 1.800 / 18.203180 | 68.148× |
| 2 | 8×16×256 | f32s_small | 243.441 / 0.269206 | 3.669 / 17.860871 | 66.346× |
| 3 | 8×16×384 | f32s_small | 446.555 / 0.220139 | 5.331 / 18.440932 | 83.770× |
| 4 | 8×16×512 | f32s_small | 561.010 / 0.233636 | 7.325 / 17.892567 | 76.583× |
| 5 | 8×128×128 | lm2c_blocked | 981.891 / 0.266979 | 7.375 / 35.544949 | 133.138× |
| 6 | 8×256×128 | lm2c_blocked | 1965.792 / 0.266706 | 14.739 / 35.570270 | 133.369× |
| 7 | 8×384×128 | lm2c_blocked | 2943.646 / 0.267163 | 22.334 / 35.213110 | 131.804× |
| 8 | 8×512×128 | lm2c_blocked | 3934.979 / 0.266476 | 29.896 / 35.074124 | 131.622× |
| 9 | 8×640×128 | lm2c_blocked | 4914.209 / 0.266720 | 37.625 / 34.836412 | 130.610× |
| 10 | 8×768×128 | lm2c_blocked | 5899.833 / 0.266595 | 46.750 / 33.644150 | 126.200× |
| 11 | 8×896×128 | lm2c_blocked | 6888.417 / 0.266390 | 54.125 / 33.903150 | 127.269× |
| 12 | 8×1024×128 | lm2c_blocked | 7863.083 / 0.266709 | 62.167 / 33.734168 | 126.483× |
| 13 | 8×64×256 | lm2c_blocked | 980.167 / 0.267448 | 7.141 / 36.711632 | 137.266× |
| 14 | 8×128×256 | lm2c_blocked | 1958.302 / 0.267726 | 14.042 / 37.337796 | 139.463× |
| 15 | 8×256×256 | lm2c_blocked | 3918.291 / 0.267611 | 28.208 / 37.173001 | 138.907× |
| 16 | 8×384×256 | lm2c_blocked | 5882.458 / 0.267382 | 42.916 / 36.649828 | 137.069× |
| 17 | 8×512×256 | lm2c_blocked | 7852.209 / 0.267078 | 57.500 / 36.472209 | 136.560× |
| 18 | 1024×1024×128 | lm2c_blocked | 1006371 / 0.266736 | 8093.834 / 33.165426 | 124.338× |
| 19 | 1024×1024×256 | lm2c_blocked | 2008549 / 0.267293 | 15067.708 / 35.630563 | 133.302× |
| 20 | 1024×1024×512 | lm2c_blocked | 4704058 / 0.228259 | 28994.792 / 37.032231 | 162.238× |
| 21 | 1024×1024×1024 | lm2c_blocked | 8274014 / 0.259546 | 57865.625 / 37.111561 | 142.987× |
| 22 | 512×2048×128 | lm2c_blocked | 1006782 / 0.266627 | 7761.166 / 34.587001 | 129.720× |
| 23 | 512×2048×256 | lm2c_blocked | 2008628 / 0.267282 | 14762.875 / 36.366284 | 136.059× |
| 24 | 512×2048×512 | lm2c_blocked | 4703249 / 0.228298 | 28851.458 / 37.216207 | 163.016× |
| 25 | 512×2048×1024 | lm2c_blocked | 8617620 / 0.249197 | 57634.500 / 37.260385 | 149.522× |
| 26 | 256×2048×2048 | lm2c_blocked | 8281846 / 0.259300 | 58198.917 / 36.899031 | 142.302× |

## 文件与复现

- 官方 fp16 主方案：官方 fork `fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie`（fp16-only 单提交 `5398fea`，基于上游 `ca3f8b0`），patch `patches/official_fp16_self_mmt4d.patch`；主表日志 `logs/official_fp16/final_3s/`，官方宏派生 784 实验日志 `logs/official_fp16/experiment_official_macro_grid/final_3s/`；解析脚本 `scripts/run_official_fp16.sh`、`scripts/summarize_official_fp16.py`；结果 `results/official_fp16_*`、`results/official_fp16_grid_experiment/*`。
- 独立自写 benchmark（fp32 唯一来源与统一复现；完整说明见 `REPORT.md`）：`bench/self_bench.cc`、`bench/asm/self_mmt4d_f32_lm2c_blocked.s`、`bench/asm/self_mmt4d_f32_small.s`、`scripts/build_self_bench.sh`、`scripts/run_self_bench.sh`、`scripts/summarize_self_bench.py`；结果 `results/self_fp32_summary.csv` 等；日志 `logs/self_bench/final_3s3r/`。
- 完整构建/运行命令、板端规范（`flock board.lock`、`taskset -c 8`、`/proc/set_ai_thread` mask 8-15、`OMP_NUM_THREADS=1`、CPU8 1.8GHz）、TCM 审计、正确性明细、计时语义与负结果分析见 `REPORT.md` 与 `BUILD_RUN.md`。
- LLM 辅助披露：接入代码/补丁、独立 benchmark 源码/脚本、解析与文档整理使用了 LLM 辅助；所有数值与判定均来自 K3 板端原始日志并由随附脚本提取；提交不含任何令牌或凭证。
