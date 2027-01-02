# fp16 官方 benchmark 结果（官方 `bench_mmt4d_f16f16.cc`，4 官方形状 × 2 epilogue）

来源：`logs/official_fp16/final_3s/session_*.log`（3 个独立 session；同目录 `session_*.json` 保留官方 JSON 输出）。
取值口径：表中 Time 直接取官方 Google Benchmark 在会话日志中打印的 Time 字符串（保留官方打印单位与数值，本批全部为 `ns`）；GOPS 直接取官方打印的 `GOPS=<...>/s` counter（表头单位 `/s`）。3-session 汇总仅取“官方打印 Time / GOPS 各自的中位数”（3 个打印值排序后的中间原始打印值），**不做 ns/us 换算、不按 2MNK/time 重算**；3 个 session 的逐条原始打印记录保留在 `results/official_fp16_raw.csv` 与 `logs/official_fp16/final_3s/session_*.log`。

官方 `bench_mmt4d`（Ime2/Scalar）与自研 `bench_mmt4d_self_*` 共用官方 `run_with_bench_inputs`、同一官方输入生成/TCM 申请与 Google Benchmark 计时循环。官方 harness 的打印 Time 包含每次 benchmark invocation 的 spert launch/sync 固定开销并按 Google Benchmark 自动迭代次数摊薄，与独立自写 benchmark 的计时口径不同，二者不可混用。

## epilogue: ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_tcm Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | — | 2159 ns / 7.58964 | 876 ns / 18.7005 | 776 ns / 21.1192 | 414 ns / 39.6033 | 884 ns / 18.5336 |
| 784×512×128 | 1/1 | — | 778901 ns / 131.93 | 1146551 ns / 89.6257 | 1158923 ns / 88.6689 | — | 946818 ns / 108.532 |
| 208×128×1152 | 1/1 | — | 763388 ns / 80.3545 | 341369 ns / 179.693 | 291553 ns / 210.396 | — | 340718 ns / 180.037 |
| 1472×64×256 | 1/1 | — | 676065 ns / 71.3459 | 506643 ns / 95.2042 | 450720 ns / 107.016 | — | 488534 ns / 98.7331 |

## epilogue: HP_ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_tcm Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | — | 2089 ns / 7.84408 | 876 ns / 18.705 | 773 ns / 21.1941 | 415 ns / 39.4759 | 880 ns / 18.6166 |
| 784×512×128 | 1/1 | — | 905706 ns / 113.459 | 1150959 ns / 89.2824 | 1156881 ns / 88.8254 | — | 1164353 ns / 88.2554 |
| 208×128×1152 | 1/1 | — | 758481 ns / 80.8744 | 340869 ns / 179.957 | 294993 ns / 207.943 | — | 341325 ns / 179.717 |
| 1472×64×256 | 1/1 | — | 669798 ns / 72.0135 | 498150 ns / 96.8272 | 451414 ns / 106.852 | — | 496893 ns / 97.0722 |

## TCM/shared-buffer 路径审计（官方 Ime2 与自研候选逐形状对照）

原始 `TCM_AUDIT` 每条均带 `case_tag=M:...N:...K:...epilogue:...variant:...`；所有 session/重复调用审计元组一致。

| epilogue | 形状 M×N×K | A/B in TCM | requested B | shared B | actual path | fallback | 官方 Ime2 与自研是否一致 |
| --- | --- | :---: | ---: | ---: | --- | --- | :---: |
| ADD_BIAS_MINMAXCLIP | 8×8×128 | 0/0 | 0 | 0 | none | none | 一致 |
| ADD_BIAS_MINMAXCLIP | 784×512×128 | 1/1 | 331776 | 331776 | tcm | none | 一致 |
| ADD_BIAS_MINMAXCLIP | 208×128×1152 | 1/1 | 774144 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| ADD_BIAS_MINMAXCLIP | 1472×64×256 | 1/1 | 786432 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 8×8×128 | 0/0 | 0 | 0 | none | none | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 784×512×128 | 1/1 | 331776 | 331776 | tcm | none | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 208×128×1152 | 1/1 | 774144 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 1472×64×256 | 1/1 | 786432 | 0 | dram_fallback | alloc_shared_failed | 一致 |

## 正确性校验（SELF_VERIFY，先于计时）

- 唯一自研配置：50；3 sessions 全部出现：是；PASS=50，FAIL=0。
- 原始 `SELF_VERIFY` 行：789（Google Benchmark 校准/重复调用会重复打印；去重后 50 个唯一配置均逐位对比官方 Ime2：`bad=0, max_abs=0, exact_bits=total`）。
- 覆盖：self_m16n32_b_prefetch/self_m16n32_b_pair/self_m16n32_shortk_tcm 覆盖 4 形状 × 2 epilogue；self_m8n8_atom 覆盖 8×8×128 × 2 epilogue。

