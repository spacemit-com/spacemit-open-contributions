# fp16 官方 benchmark 结果（官方 `bench_mmt4d_f16f16.cc`，4 官方形状 × 2 epilogue）

来源：`logs/official_fp16/final_3s/session_*.log`（3 个独立 session；同目录 `session_*.json` 保留官方 JSON 输出）。
取值口径：表中 Time 直接取官方 Google Benchmark 在会话日志中打印的 Time 字符串（保留官方打印单位与数值，本批全部为 `ns`）；GOPS 直接取官方打印的 `GOPS=<...>/s` counter（表头单位 `/s`）。3-session 汇总仅取“官方打印 Time / GOPS 各自的中位数”（3 个打印值排序后的中间原始打印值），**不做 ns/us 换算、不按 2MNK/time 重算**；3 个 session 的逐条原始打印记录保留在 `results/official_fp16_raw.csv` 与 `logs/official_fp16/final_3s/session_*.log`。

官方 `bench_mmt4d`（Ime2/Scalar）与自研 `bench_mmt4d_self_*` 共用官方 `run_with_bench_inputs`、同一官方输入生成/TCM 申请与 Google Benchmark 计时循环。官方 harness 的打印 Time 包含每次 benchmark invocation 的 spert launch/sync 固定开销并按 Google Benchmark 自动迭代次数摊薄，与独立自写 benchmark 的计时口径不同，二者不可混用。

## epilogue: ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_tcm Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | — | 2162 ns / 7.57812 | 871 ns / 18.8056 | 769 ns / 21.3093 | 421 ns / 38.9325 | 866 ns / 18.9245 |
| 784×512×128 | 1/1 | — | 1016337 ns / 101.109 | 1216945 ns / 84.4413 | 1224195 ns / 83.9412 | — | 1235334 ns / 83.1843 |
| 208×128×1152 | 1/1 | — | 388069 ns / 158.069 | 337214 ns / 181.907 | 292054 ns / 210.035 | — | 336546 ns / 182.268 |
| 1472×64×256 | 1/1 | — | 382061 ns / 126.248 | 427556 ns / 112.815 | 373674 ns / 129.082 | — | 416528 ns / 115.801 |

## epilogue: HP_ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_scalar Time / GOPS (/s) | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_tcm Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | — | 2107 ns / 7.77471 | 871 ns / 18.8134 | 787 ns / 20.8308 | 421 ns / 38.9021 | 870 ns / 18.8274 |
| 784×512×128 | 1/1 | — | 924644 ns / 111.135 | 1223445 ns / 83.9927 | 1228664 ns / 83.6359 | — | 1218683 ns / 84.3209 |
| 208×128×1152 | 1/1 | — | 387311 ns / 158.378 | 329391 ns / 186.228 | 290935 ns / 210.843 | — | 338803 ns / 181.054 |
| 1472×64×256 | 1/1 | — | 384090 ns / 125.581 | 423598 ns / 113.869 | 369892 ns / 130.401 | — | 418236 ns / 115.329 |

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

- 唯一自研配置：74；3 sessions 全部出现：是；PASS=74，FAIL=0。
- 原始 `SELF_VERIFY` 行：1182（Google Benchmark 校准/重复调用会重复打印；去重后 74 个唯一配置均逐位对比官方 Ime2：`bad=0, max_abs=0, exact_bits=total`）。
- 覆盖：self_m16n32_b_prefetch/self_m16n32_b_pair/self_m16n32_shortk_tcm 覆盖 4 形状 × 2 epilogue；self_m8n8_atom 覆盖 8×8×128 × 2 epilogue。

