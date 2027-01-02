# fp16 官方 benchmark 结果（官方 `bench_mmt4d_f16f16.cc`，4 官方形状 × 2 epilogue）

来源：`logs/official_fp16/final_3s/session_*.log`（3 个独立 session；同目录 `session_*.json` 保留官方 JSON 输出）。
取值口径：表中 Time 直接取官方 Google Benchmark 在会话日志中打印的 Time 字符串（保留官方打印单位与数值，本批全部为 `ns`）；GOPS 直接取官方打印的 `GOPS=<...>/s` counter（表头单位 `/s`）。3-session 汇总仅取“官方打印 Time / GOPS 各自的中位数”（3 个打印值排序后的中间原始打印值），**不做 ns/us 换算、不按 2MNK/time 重算**；3 个 session 的逐条原始打印记录保留在 `results/official_fp16_raw.csv` 与 `logs/official_fp16/final_3s/session_*.log`。

官方 `bench_mmt4d`（Ime2）与自研 `bench_mmt4d_self_*` 共用官方 `run_with_bench_inputs`、同一官方输入生成/TCM 申请与 Google Benchmark 计时循环。官方 harness 的打印 Time 包含每次 benchmark invocation 的 spert launch/sync 固定开销并按 Google Benchmark 自动迭代次数摊薄，与独立自写 benchmark 的计时口径不同，二者不可混用。

## epilogue: ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_biaspre Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 945 ns / 17.3385 | 439 ns / 37.3375 | 395 ns / 41.4337 | 204 ns / 80.1382 | 440 ns / 37.2479 |
| 784×512×128 | 1/1 | 268078 ns / 383.322 | 266886 ns / 385.035 | 272349 ns / 377.311 | — | 252756 ns / 406.56 |
| 208×128×1152 | 1/1 | 186923 ns / 328.166 | 117950 ns / 520.066 | 119735 ns / 512.313 | — | 115908 ns / 529.226 |
| 1472×64×256 | 1/1 | 209427 ns / 230.317 | 140206 ns / 344.026 | 142904 ns / 337.53 | — | 137546 ns / 350.68 |

## epilogue: HP_ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | A/B in TCM | official_ime2 Time / GOPS (/s) | self_m16n32_b_prefetch Time / GOPS (/s) | self_m16n32_b_pair Time / GOPS (/s) | self_m8n8_atom Time / GOPS (/s) | self_m16n32_shortk_biaspre Time / GOPS (/s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 936 ns / 17.4966 | 438 ns / 37.4314 | 396 ns / 41.3821 | 205 ns / 79.8473 | 440 ns / 37.2442 |
| 784×512×128 | 1/1 | 247148 ns / 415.786 | 267244 ns / 384.52 | 271992 ns / 377.806 | — | 234754 ns / 437.737 |
| 208×128×1152 | 1/1 | 186024 ns / 329.752 | 115282 ns / 532.101 | 120615 ns / 508.575 | — | 114994 ns / 533.436 |
| 1472×64×256 | 1/1 | 204342 ns / 236.048 | 132613 ns / 363.724 | 146241 ns / 329.829 | — | 137246 ns / 351.445 |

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

- 唯一自研配置：26；3 sessions 全部出现：是；PASS=26，FAIL=0。
- 原始 `SELF_VERIFY` 行：462（Google Benchmark 校准/重复调用会重复打印；去重后 26 个唯一配置均逐位对比官方 Ime2：`bad=0, max_abs=0, exact_bits=total`）。
- 覆盖：self_m16n32_b_prefetch/self_m16n32_b_pair/self_m16n32_shortk_biaspre 覆盖 4 形状 × 2 epilogue；self_m8n8_atom 覆盖 8×8×128 × 2 epilogue；784×512×128 的 self_m16n32_shortk_biaspre 以非零 bias 对拍，其余沿用官方零 bias 基准口径。

