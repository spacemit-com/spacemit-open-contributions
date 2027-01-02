# 报告：官方 SpineKernel fp16 benchmark 主结果与独立 benchmark 补充（K3 A100）

## 1. 方案定位、口径与候选命名

- 官方上游：`/home/user/Doubao/chats/38462875178598402/official-spine-kernel`（`spacemit-com/spine-kernel`，基线 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`）。
- **方案一（主方案/关键结果）**：官方 fp16 benchmark 接入。在官方 `benchmarks/kernels/bench_mmt4d_f16f16.cc` 接入自研候选，完整覆盖官方 4 个形状 × `ADD_BIAS_MINMAXCLIP`/`HP_ADD_BIAS_MINMAXCLIP` 两种 epilogue、官方 16×32×8 宏块、`AInTCM/BInTCM`、官方输入生成、官方 `run_with_bench_inputs` TCM 路径与官方 Google Benchmark 计时语义；直接使用官方原始打印的 `Time` 与 `GOPS=.../s`，不做换算/重算。
- **方案二（补充）**：独立自写 benchmark `bench/self_bench.cc`，不修改官方 benchmark 文件即可独立构建运行，覆盖 30 个官方形状（fp16 补充 + fp32 26/26）；**fp32 26/26 只使用该自写 benchmark**。官方 fp32 benchmark 因官方 `RvvBackend` 的 `vector_info=128` 与注册 `vector_bytes=32` 不匹配，在 K3 上实际回退 scalar/fallback，无参考性，已从最终提交剔除。
- **两套 benchmark 计时语义不同，数值不混用**：官方 Google Benchmark 的 `real_time` Time 是每次 benchmark invocation 的 wall time（包含 spert launch/sync 等固定开销，并按自动迭代次数摊薄），主表直接取官方打印值；自写 benchmark 使用 `CLOCK_MONOTONIC_RAW` 固定进度循环，仅内核计算循环，`GOPS=2*M*N*K/per_call_ns`。短 K/TCM 候选内核是接入这两种 benchmark 的候选内核变体，不另算第三套 benchmark 方案。
- **官方 fp16 与自写 fp16 的数值不同，不能混用**：主结论只以官方 fp16 打印值为准；自写 benchmark 的 fp16 数据仅作为统一复现和对照补充列在本报告，不进入主表。
- 覆盖核对：官方 fp16 4 形状 × 2 epilogue = 8 组合，无 skip；自写 benchmark fp16 4 形状 × 2 epilogue = 8 组合，fp32 26/26 形状，无 skip。

**候选内核命名说明**（最终代码、脚本、日志、结果与文档统一使用下列语义化名称）：

| 候选名 | tile / 宏块 | 关键策略 |
| --- | --- | --- |
| `self_m16n32_b_prefetch` | 16×32×8 | A 4-kc 宽载入 + B 双缓冲预取 |
| `self_m16n32_b_pair` | 16×32×8 | A 4-kc 宽载入 + B 两 kc 合并载入 |
| `self_m8n8_atom` | 8×8×8（单原子 IME2） | 4-kc 交替预取；仅 8×8×128 形状注册/使用 |
| `self_m16n32_shortk_tcm` | 16×32×8（短 K/大输出 TCM 持久专用） | 固定 kc=16 软件流水、A 3-kc 提前 + B 1-kc 双缓冲、持久 M/N 循环、专用 ADD/HP epilogue，bias 步进 ADD 128B / HP 64B；仅 784×512×128 走专用 kernel，其余形状回落 `self_m16n32_b_prefetch` |
| `self_m16n32_shortk_official_grid` | 16×32×8（官方宏原样复用 + 融合网格） | 直接复用官方 `MMT4D_FP16_M16N32K8_INIT/COMPUTE_LOOP/POSTPROCESS/STORE` 宏，外层融合 49×16 tile 网格循环；仅 784×512×128 走该 kernel，其余形状回落 `self_m16n32_b_prefetch`（负结果实验候选） |
| `self_m16n32_shortk_official_grid_kc16` | 16×32×8（官方宏原样复用 + 固定 kc=16 展开） | 在前者基础上用官方 `PRELOAD_M16N32` 与 `COMP_M16N32_M1..M4/E2..E4` 宏手工展开 16 个 k，去掉 K-tail 分支；仅 784 专用（负结果实验候选） |
| `self_m16n32_shortk_official_grid_kc16_ep` | 16×32×8（官方宏原样复用 + 固定 kc=16 + 精简 epilogue） | 在 `..._kc16` 基础上删去 epilogue 冗余 `vsetvli`、直接使用官方 `SAVING_M16` 全 M=16 写回路径；仅 784 专用（负结果实验候选） |
| `self_m16n32_shortk_official_tile_loop` | 16×32×8（官方内联微内核原样调用 + 固定 49×16 外层循环） | 直接调用官方 `_spe_hpgemm_impl_m16n32k8_bias_minmax` / `_hp_bias_minmax` 内联体（m=16,n=32,kc=16 常量），仅简化外层 tile 循环（M-outer/N-inner，预计算 4096/8192/16384/128/64 B 步进）；仅 784 专用（负结果实验候选，已从最终 fork 回退，见 §3.5） |
| `self_m16n32_shortk_official_tile_loop_aligned64` | 16×32×8（前者 + 函数 64 B 对齐） | 同 `..._tile_loop`，导出函数 `aligned(64)`，用于单因素代码对齐消融（负结果实验候选，已回退） |
| `self_m16n32_shortk_official_tile_loop_nouter` | 16×32×8（前者 + N-outer/M-inner tile 顺序） | 同 `..._tile_loop`，仅把 tile 顺序改为 N 外层、M 内层以消融输出行跨步写与 B 复用（负结果实验候选，已回退） |

- 旧内部代号不再出现在最终代码/脚本/结果/主表中；本轮最终原始日志按新名重新生成。

## 2. 官方 fp16 benchmark 接入设计

### 2.1 改动与官方语义保留

官方 fork：`https://github.com/fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie`，基于上游 `ca3f8b0` 的 fp16-only 单提交 `5398fea41156dfd9ea5f40f2b3493881cea0fa88`，patch 见贡献目录 `patches/official_fp16_self_mmt4d.patch`。改动文件（9 个）：

- `benchmarks/kernels/bench_mmt4d_f16f16.cc`：新增 `SelfM16N32BPrefetchBackend`、`SelfM16N32BPairBackend`、`SelfM8N8AtomBackend`、`SelfM16N32ShortkTcmBackend` 与 `bench_mmt4d_self_*` 注册；`self_m16n32_b_prefetch`/`self_m16n32_b_pair`/`self_m16n32_shortk_tcm` 覆盖 4 官方形状 × 2 epilogue，`self_m8n8_atom` 覆盖 8×8×128 × 2 epilogue；784 时 shortk 走 `p2b_m16n32_shortk_tcm_add/hp`，其他形状 shortk 回落 `p2b_m16n32_b_prefetch_add/hp`；`invoke_self` 传入官方同款 `bias`、clip lo/hi。
- `benchmarks/kernels/self_mmt4d_f16_m16n32_b_prefetch.s`、`self_mmt4d_f16_m16n32_b_pair.s`、`self_mmt4d_f16_m8n8_atom.s`、`self_mmt4d_f16_m16n32_shortk_tcm.s`：导出符号统一为 `p2b_m16n32_b_prefetch_add/hp`、`p2b_m16n32_b_pair_add/hp`、`p2b_m8n8_atom_add/hp`、`p2b_m16n32_shortk_tcm_add/hp`。
- `benchmarks/kernels/self_mmt4d_f16_m16n32_shortk_official_grid.cc`：新增官方宏派生 784 候选 3 个（6 个导出函数 `p2b_m16n32_shortk_official_grid_{add,hp}`、`..._kc16_{add,hp}`、`..._kc16_ep_{add,hp}`），直接包含官方 `ime2/micro-kernel/spe_mmt4d_asm.h` 并复用官方宏；`bench_mmt4d_f16f16.cc` 新增对应 3 个 `SelfF16Variant`/Backend 与 6 个 `BENCHMARK` 注册（覆盖 4 形状 × 2 epilogue，仅 784 调新函数）。
- `benchmarks/CMakeLists.txt`：加入自研 `.s` 编译（glob 纳入 4 个 asm）与 `-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause -mabi=lp64d`。
- `benchmarks/include/bench_util.h`、`benchmarks/bench_util.cc`：保留官方 `run_with_bench_inputs` 输入/TCM/计时语义，补充 TCM 路径实测审计：记录 `requested_bytes`、`lhs_requested_bytes`、`rhs_requested_bytes`、`actual_shared_bytes`、`path=none|tcm|dram_fallback`、`fallback=none|alloc_shared_failed|...`；增加 counters；`BenchInput.case_tag` 携带 `M,N,K,MB,NB,KB,AInTCM,BInTCM,epilogue,variant` 并从 `TCM_AUDIT` 行打印，用于逐 shape/epilogue/variant 核对实际 TCM/DRAM 路径。
- 未改官方默认内核、官方根 README、官方 4 形状/16×32×8 配置/官方计时框架；官方 fp32 benchmark 未纳入最终提交。

### 2.2 TCM 路径一致性审计

- 代码路径：官方 `bench_mmt4d` 与自研 `bench_mmt4d_self` 均调用同一官方 `run_with_bench_inputs(state, {lhs, AInTCM, case_tag}, {rhs, BInTCM, case_tag}, run)`，在其中完成 backend/stream/future 与 shared buffer 申请/拷贝；`bytes==0` 均 `path=none`；`alloc_shared` 失败均 `path=dram_fallback fallback=alloc_shared_failed` 并回退原 DRAM 输入；成功均在同一 spert tile 内申请同尺寸 shared buffer 并拷贝相同布局输入后执行。
- 3 sessions 审计结果（`results/official_fp16_tcm_audit.csv`、`official_fp16_tcm_audit_cases.csv`）：`tcm_audit_all_match=true`、`tcm_audit_variants_occurrence_consistent=true`；每个 case 的所有 session/重复调用审计元组一致。

| epilogue | 形状 | A/B | requested B | lhs / rhs requested B | shared B | path | fallback | 一致性 |
| --- | --- | :---: | ---: | ---: | ---: | --- | --- | :---: |
| ADD_BIAS_MINMAXCLIP | 8×8×128 | 0/0 | 0 | 0 / 0 | 0 | none | none | 一致 |
| ADD_BIAS_MINMAXCLIP | 784×512×128 | 1/1 | 331776 | 200704 / 131072 | 331776 | tcm | none | 一致 |
| ADD_BIAS_MINMAXCLIP | 208×128×1152 | 1/1 | 774144 | 479232 / 294912 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| ADD_BIAS_MINMAXCLIP | 1472×64×256 | 1/1 | 786432 | 753664 / 32768 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 8×8×128 | 0/0 | 0 | 0 / 0 | 0 | none | none | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 784×512×128 | 1/1 | 331776 | 200704 / 131072 | 331776 | tcm | none | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 208×128×1152 | 1/1 | 774144 | 479232 / 294912 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP_ADD_BIAS_MINMAXCLIP | 1472×64×256 | 1/1 | 786432 | 753664 / 32768 | 0 | dram_fallback | alloc_shared_failed | 一致 |

> 说明：Google Benchmark 在同一进程内独立执行官方 Ime2 case 与各自研 case；每个 case 各自调用 `run_with_bench_inputs` 并在 spert tile 生命周期内申请 shared buffer。两边同代码路径、同 requested bytes、同布局、同实际 `path/fallback/shared` 结果。TCM buffer 生命周期绑定运行中的 spert tile，不能跨 benchmark case 持久复用同一物理地址。

### 2.3 计时与正确性语义

- **直接取官方打印值**：官方 fp16 主表 Time 取 `logs/official_fp16/final_3s/session_*.log` 中的官方打印 Time 字符串（保留官方单位 `ns` 与数值）；GOPS 取官方打印的 `GOPS=<...>/s` counter；3-session 汇总仅取 3 个打印值的中位数（排序中间原始打印值），**不做 ns/us 换算、不按 `2MNK/time` 重算**。原始逐条记录保留在 `results/official_fp16_raw.csv`（126 条原始打印行、42 条汇总行，每 session 42 条打印行）。
- 官方 `bench_mmt4d` 与自研 `bench_mmt4d_self` 使用同一官方 Google Benchmark 预热与计时循环（一次 warm-up + `for (auto _ : state)`）；Time 是每次 benchmark invocation 的 wall time，包含 spert launch/sync 固定开销并按自动迭代次数摊薄。
- 正确性先于计时：自研在计时前使用非零确定性随机输入生成与官方一致的 packed 布局，调用官方 Ime2 参考与自研候选逐元素比较 bit，打印 `SELF_VERIFY ... exact_bits=... bad=... max_abs=... status=PASS|FAIL`。3 sessions 共 426 条原始 `SELF_VERIFY` 行（Google Benchmark 校准/重复调用会重复进入），26 个唯一自研配置全部出现且 PASS：`exact_bits=total, bad=0, max_abs=0`，无 FAIL、无 skip（8×8×128 4 候选×2 + 其余 3 形状 3 候选×2 = 26）。

## 3. 官方 fp16 benchmark 结果与分析（主结果，官方打印值）

3 个独立 session（`logs/official_fp16/final_3s/session_1/2/3.log/.json`），每 session 42 个打印用例全部完成；下表为 3-session 官方打印值中位数（`results/official_fp16_summary.csv` / `.md`），Time 保持官方 `ns` 单位，GOPS 单位 `/s`，不做换算/重算。

### 3.1 ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | official_scalar | official_ime2 | self_m16n32_b_prefetch | self_m16n32_b_pair | self_m8n8_atom | self_m16n32_shortk_tcm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 48343 ns / 0.338914 | 1938 ns / 8.45492 | 878 ns / 18.6674 | 761 ns / 21.5307 | 382 ns / 42.8628 | 872 ns / 18.7866 |
| 784×512×128 | 585231797 ns / 0.175589 | 774394 ns / 132.698 | 1177715 ns / 87.2541 | 1185965 ns / 86.6471 | — | 858513 ns / 119.696 |
| 208×128×1152 | 193525205 ns / 0.31697 | 437993 ns / 140.052 | 323784 ns / 189.453 | 297794 ns / 205.987 | — | 341205 ns / 179.779 |
| 1472×64×256 | 139394779 ns / 0.346028 | 487541 ns / 98.9342 | 459461 ns / 104.981 | 341755 ns / 141.138 | — | 474690 ns / 101.613 |

### 3.2 HP_ADD_BIAS_MINMAXCLIP

| 形状 M×N×K | official_scalar | official_ime2 | self_m16n32_b_prefetch | self_m16n32_b_pair | self_m8n8_atom | self_m16n32_shortk_tcm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 48446 ns / 0.338189 | 1931 ns / 8.48406 | 872 ns / 18.7853 | 758 ns / 21.6123 | 383 ns / 42.8112 | 877 ns / 18.6762 |
| 784×512×128 | 585974220 ns / 0.175367 | 884549 ns / 116.173 | 1176234 ns / 87.3639 | 1185170 ns / 86.7053 | — | 1188688 ns / 86.4486 |
| 208×128×1152 | 193512404 ns / 0.316991 | 434103 ns / 141.307 | 335284 ns / 182.954 | 297987 ns / 205.853 | — | 339609 ns / 180.625 |
| 1472×64×256 | 140305452 ns / 0.343782 | 490312 ns / 98.3752 | 461959 ns / 104.413 | 344730 ns / 139.92 | — | 472678 ns / 102.045 |

分析（按官方打印值陈述，不夸大）：

- 8×8×128：`path=none`（官方语义 A/B 不在 TCM）；`self_m8n8_atom` 最优，ADD 382 ns / 42.8628、HP 383 ns / 42.8112，高于官方 Ime2 1938 ns / 8.45492、1931 ns / 8.48406。
- 208×128×1152：A/B 配置 1/1 但 K3 `alloc_shared(774144)` 失败，官方与自研均实际 `dram_fallback alloc_shared_failed`；`self_m16n32_b_pair` 最优，ADD 297794 ns / 205.987、HP 297987 ns / 205.853，高于官方 Ime2 437993 ns / 140.052、434103 ns / 141.307。
- 1472×64×256：同样 `alloc_shared(786432)` 失败，两边均 `dram_fallback`；`self_m16n32_b_pair` 最优，ADD 341755 ns / 141.138、HP 344730 ns / 139.92，高于官方 Ime2 487541 ns / 98.9342、490312 ns / 98.3752。
- **784×512×128（TCM，`path=tcm shared_bytes=331776 fallback=none`）**：官方 Ime2 仍最优（ADD 774394 ns / 132.698、HP 884549 ns / 116.173）。现有主候选 `self_m16n32_b_prefetch` ADD 1177715 ns / 87.2541、HP 1176234 ns / 87.3639，`self_m16n32_b_pair` ADD 1185965 ns / 86.6471、HP 1185170 ns / 86.7053；**如实保留官方 harness 下旧候选慢于官方 Ime2 的结果**。原因分析：该形状 K=128 短 K、大输出，官方 Ime2 harness 本身较强；官方 Google Benchmark 不同 case 的自动迭代次数不同，spert 调用固定开销摊薄不同，放大了打印 Time 差异；两套 harness 数值不可混用。

### 3.3 短 K/TCM 新候选 `self_m16n32_shortk_tcm`（负结果）

针对 784×512×128 全 GEMM 持久 asm kernel（49×16 tile，固定 kc=16 软件流水，A 3-kc 提前 + B 1-kc 双缓冲，持久 M/N 循环，ADD/HP epilogue，bias 步进 ADD 128B/HP 64B），接入官方 fp16 与自写 benchmark，官方 harness 3-session 打印中位数结果：

- ADD：858513 ns / 119.696 GOPS；相比旧最优自研 `self_m16n32_b_prefetch`（1177715 ns / 87.2541）明显改善，但仍慢于官方 Ime2（774394 ns / 132.698）。
- HP：1188688 ns / 86.4486 GOPS；慢于官方 Ime2（884549 ns / 116.173），也略慢于旧最优 `self_m16n32_b_prefetch`（1176234 ns / 87.3639）。
- 正确性：784×512×128 ADD/HP 均对官方 Ime2 `exact_bits=401408/401408, bad=0, max_abs=0, status=PASS`。
- 自写 benchmark 纯循环口径下短 K 候选表现与官方 harness 不一致：该候选 HP 为 283.167 us / 362.896976 GOPS（明显快于官方 Ime2 550.125 us / 186.794725），但 ADD 553.834 us / 185.543769 仅与官方 Ime2 554.458 us / 185.334954 接近；自写单次耗时噪声大，且官方 harness 的 spert launch/sync 固定开销与自动迭代次数摊薄、epilogue 路径交互与纯循环不同，不能据此替换官方主证据结论。
- **结论：`self_m16n32_shortk_tcm` 未在 784×512×128 的 ADD/HP 两种 epilogue 下稳定优于官方 Ime2 与旧候选；按规则如实报告负结果，不将其包装为胜出，不替换主表最优，784 保留官方 Ime2 最优并保留原自研最优 `self_m16n32_b_prefetch` 作为对照。** 仍保留其代码与 benchmark 接入（覆盖 4 形状 × 2 epilogue，其他形状回落 prefetch）以便复现该负结果。

### 3.4 官方源码派生 784×512×128 候选实验（负结果）

#### 3.4.1 官方源码对照的瓶颈拆解（静态量化）

- 官方 `spe_mmt4d_v2` 模板固定 `mb=16, nb=32, kb=8`；对 784×512×128：`kc=(128+7)/8=16`、`mc=49`、`nc=16`，共 784 个全满 16×32 tile，无 tail/边界。A tile stride=4096 B、B tile stride=8192 B；输出 401408 个 fp16（802816 B），每 tile 写 1024 B，输出行跨步 `cs=1024 B`、M-tile 输出跨度 16384 B；ADD bias 步进 128 B/行跨度 2048 B，HP bias 步进 64 B/行跨度 1024 B；TCM shared requested=331776 B（lhs 200704 B + rhs 131072 B）。
- 官方每 tile inline asm 宏顺序：`MMT4D_FP16_M16N32K8_INIT`（2 次 `vsetvli` + 2 次 `vxor` + A/B 指针初始化，`kc/4` 计算）→ `COMPUTE_LOOP`（官方 4-k 展开：`PRELOAD` + `M1..M4` 循环体 + `E2..E4` 收尾，kc=16 时每 tile 128 条 `smt.vfwmadot`、96 条 `vle16`，共 100352 条 `smt.vfwmadot`、75264 条 `vle16`）→ `POSTPROCESS`（`vsetvli e32,m1`、`UNPACK`、bias 空指针分支、bias load/add、`vsetvli N,e32/e16`、`convert`、`minmax`）→ `STORE`（`bnez` 分支选择 `M16` 或 `LT16`）。`spe_mmt4d_v2` 外层 C++ 每 tile 还要计算 `mr/nr=min(...)`、重算 A/B/C/bias 指针，并检查 epilogue 参数；`f_min_value/f_max_value` 在每 tile 传入并执行 `fcvt.h.s`。
- 以最终实验二进制（`89497b...`）3-session 官方打印中位数 ADD 778901 ns、HP 905706 ns 计：每 tile 官方 ADD 约 993 ns（1.8 GHz 下约 1788 cycles），HP 约 1155 ns；平均每条 `smt.vfwmadot`（含全部 `vle16`、地址递增、epilogue 与写回）约 10–13 cycles。官方 Ime2 仍快的合理解释：官方宏的寄存器分配（v0–v31 全占用）与 A/B 预取顺序、`smt.vfwmadot` 与 `vle16` 的交错已高度紧凑，计算主干与 epilogue/写回路径匹配 K3 IME2 流水；每 tile C++ 层固定开销（指针/min/参数检查/fcvt）占比相对小，不是主瓶颈，把它融合进网格并不能稳定缩短总时间。

#### 3.4.2 官方宏派生的 3 个候选与逐项消融

- **`self_m16n32_shortk_official_grid`**：在单个 inline asm 中把官方 `MMT4D_FP16_M16N32K8_INIT` + `COMPUTE_LOOP` + `POSTPROCESS`/`POSTPROCESS_HP` + `STORE` 宏原样嵌入 49×16 tile 融合网格循环（M-outer/N-inner）；去掉每 tile C++ 函数调用、`mr/nr` min、bias/min/max 指针重算与串行重复 `vsetvli` 初始化；每 tile 用 `s5` 保存 A M-tile 基址、`s6` 当前 B N-tile 指针、`s7` bias 指针、`s8` 输出 tile 基址，N 循环按 +64 B 输出、+8192 B B、bias 步进 ADD 128 B/HP 64 B 递增，N 循环结束复位 B、回退 bias 行并推进 A/输出。bias 指针基准回归曾导致 ADD/HP 越界 FAIL，改为 N 循环末按常量 `sub` 复位后 784 ADD/HP 逐位 PASS。
- **`self_m16n32_shortk_official_grid_kc16`**：在前者基础上固定 `kc=16`，用官方 `PRELOAD_M16N32` 与 `M1..M4/E2..E4` 宏展开 16 个 k，消除 `kc/4` 循环、`kc%4` tail 分支与 `blez/bnez` 控制流。
- **`self_m16n32_shortk_official_grid_kc16_ep`**：在 `..._kc16` 基础上精简 epilogue：删去 ADD 路径第二个 `vsetvli N,e32,m1`（`e32,m1` 与 `VLMAX` 相同，直接复用前面的 VL）与 HP 路径第二个 `vsetvli N,e16,mf2`，并直接用官方 `MMT4D_FP16_SAVING_M16_IMPL` 全 M=16 写回（去掉 STORE 的 M16/LT16 分支）。
- 未做项（如实说明）：tile 顺序（N-outer/M-inner、蛇形）、预计算地址增量替代每 tile `addi`、跨 tile 预取/收尾重叠未继续实现/实测；本题在 3 个候选已给出稳定负结果后停止继续扩展。

#### 3.4.3 板端 3-session 结果（官方打印值，最终实验二进制 `89497b...`）

- 实验目录 `/home/bianbu/gemm-bench/exp/official_fp16_grid_20270102`，3 独立 session（filter 覆盖官方 Ime2 与自研全部变体；每 session 58 个打印用例：官方 Ime2 8 + 自研 50）；`set_ai.log`：`mask=8-15 ok=1`、`CPU8_FREQ_KHZ=1800000`、`BIN_SHA256=89497b89481ebdb955f03698829adc2f326dc634495eac01c184d5ba3d35669d`、`LIB_SHA256=6bcfe4b5...`；`progress.log` 3 sessions 全 `rc=0`。
- 日志：`logs/official_fp16/experiment_official_macro_grid/final_3s/`；解析：`python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/experiment_official_macro_grid/final_3s --out-dir results/official_fp16_grid_experiment`；汇总口径同主表：直接取官方打印 Time（`ns`）/GOPS，3-session 仅取打印值中位数，不换算不重算；原始逐条打印值见 `results/official_fp16_grid_experiment/official_fp16_raw.csv`（174 行，每 session 58 行）。
- 784×512×128（全部走 `path=tcm shared_bytes=331776 fallback=none`，官方 Ime2 与 6 个自研变体逐形状审计一致）：

| epilogue | official_ime2 | self_m16n32_b_prefetch | self_m16n32_b_pair | self_m16n32_shortk_tcm | self_m16n32_shortk_official_grid | self_m16n32_shortk_official_grid_kc16 | self_m16n32_shortk_official_grid_kc16_ep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADD_BIAS_MINMAXCLIP | 778901 ns / 131.93 | 1146551 ns / 89.6257 | 1158923 ns / 88.6689 | 946818 ns / 108.532 | 942593 ns / 109.019 | 951974 ns / 107.945 | 952265 ns / 107.912 |
| HP_ADD_BIAS_MINMAXCLIP | 905706 ns / 113.459 | 1150959 ns / 89.2824 | 1156881 ns / 88.8254 | 1164353 ns / 88.2554 | 1164381 ns / 88.2533 | 1169662 ns / 87.8548 | 1164468 ns / 88.2467 |

- 正确性：新 3 个候选 784 ADD/HP 全部对官方 Ime2 逐位 PASS（`SELF_VERIFY ... exact_bits=401408/401408 bad=0 max_abs=0 status=PASS`）；本实验日志去重后 50 个唯一自研配置全部 PASS（`results/official_fp16_grid_experiment/official_fp16_verify_summary.csv`）。
- 消融观察：3 个候选在 ADD 上彼此相差 ≤1.0%（942593–952265 ns），HP 上相差 ≤0.5%（1164381–1169662 ns）；固定 kc=16 展开与 epilogue 精简均未带来稳定收益。3 个候选相对官方 Ime2 在 ADD 慢约 21%、HP 慢约 29%，且 HP 上仍稳定慢于 `self_m16n32_shortk_tcm`（1164353 ns）；ADD 上略快于 `self_m16n32_shortk_tcm`（946818 ns）但差距在 session 波动内，不构成稳定胜出。
- 布局敏感性诊断（只作定位依据，不作为最终证据）：为排查问题曾在 `bench_util.cc`/`bench_mmt4d_f16f16.cc` 加入临时打印（`tcm_base`/`BUF_PTR`）重编诊断二进制；同一份 784 函数机器码和地址下，`..._kc16_ep` ADD 从约 1028 us 变为约 720 us，官方 ADD 在另一诊断二进制下出现 586 us / 175 GOPS（而 ptr 构建仍约 929–1042 us）；784 各 case 的 `tcm_base` 均为 `0x3fa1dd1000`，排除 TCM 地址差异。最终干净二进制（无调试打印）3 sessions 下官方 ADD 中位 778901 ns 与主表旧二进制 774394 ns 接近，说明该形状对函数/代码布局与运行环境高度敏感，单二进制单次结果不能作为稳定胜出依据。上述调试打印已从最终源码移除，最终源码与 patch 只保留 3 个候选与基准接入。
- **结论：官方源码派生 3 个 784 候选未在 784×512×128 的 ADD/HP 两种 epilogue 下稳定优于官方 Ime2（HP 明显更慢）；按规则如实报告负结果，不替换主表最优，784 仍保留官方 Ime2 最优。** 新候选代码与 benchmark 注册保留在最终 fp16 分支与 patch 中以复现该实验（仅 784 调新 kernel，其余形状回落 `self_m16n32_b_prefetch`）；主表仍来自主结果日志 `logs/official_fp16/final_3s/`（旧二进制 `eff8eee2...`，不改写历史原始日志）。

### 3.5 按官方实际指令流 fork 的最小派生与二进制差异审计（负结果，已回退）

#### 3.5.1 可行路径与可审查基线

- 官方 `src/ime2/micro-kernel/spe_mmt4d_asm.h`、`src/ime2/inner-kernel/spe_mmt4d_inner_kernel.h` 就是 MIT 许可的 inline asm 源码，不是黑盒二进制；可直接 fork/包含官方头文件并保留 SPDX 与来源说明，无需逆向。
- 同时用 K3 交叉工具链对官方 `spine_bench`（实验前最终二进制 `89497b...`）做 `objdump -d -C` 提取官方编译产物作为可审查基线：`ime2::spe_mmt4d_v2<...,136>`（ADD，0x3ffbf4，1718 B）与 `ime2::spe_mmt4d_v2<...,192>`（HP，0x4011bc，1718 B）；两者外层是 C++ 49×16 tile 循环（含 `mr/nr` min、bias 偏移、每 tile `fcvt.h.s` 与空指针检查），内层为官方宏展开的 4-k 循环（静态 72 条 `smt.vfwmadot`，动态每 tile 128 条；96 条 `vle16`），后接官方 unpack/bias/convert/minmax/store 与 M16/LT16 两套写回分支。
- 对上一轮 `self_m16n32_shortk_official_grid*` 的反汇编对照：宏体同源，`self_m16n32_shortk_official_grid` 使用官方 4-k 循环（静态 72 smt，1564 B），`..._kc16`/`..._kc16_ep` 展开为静态 128 smt（1890 B，去掉 K-tail 与多余 vsetvli，直接 SAVING_M16）；三者与官方动态指令语义相同，差别只在 tile 外层结构、INIT/epilogue 分支与代码尺寸/布局。结合本轮官方 ADD 基线随二进制布局在 774394 / 778901 / 1016337 ns 间变化，此前 21% 差距不能只归因于宏调用方式，代码布局/对齐与 I-cache 效应占很大权重；上一轮“融合网格”假设不成立。

#### 3.5.2 官方微内核原样抽出的最小派生

新增实验源文件（不重写算术微内核）：直接包含官方 `ime2/inner-kernel/spe_mmt4d_inner_kernel.h`，每个 tile 原样调用官方 `_spe_hpgemm_impl_m16n32k8_bias_minmax` / `_hp_bias_minmax`（固定 m=16,n=32,kc=16），仅特化外层 49×16 tile 循环（A 步进 4096 B、B 8192 B、C M-tile 16384 B、C N-tile 64 B、bias N-tile ADD 128 B / HP 64 B）。派生 3 个单因素候选并接入官方 fp16 harness（仅 784 走新函数，其余形状回落 prefetch）：

| 候选 | 相对官方基线的唯一改动 | 编译产物 |
| --- | --- | --- |
| `self_m16n32_shortk_official_tile_loop` | 官方微内核原样调用 + 固定 49×16 M-outer/N-inner 外层循环（去 C++ min/fcvt/bias 重算） | 1552 B，静态 72 条 smt，4-k 循环与官方同构 |
| `self_m16n32_shortk_official_tile_loop_aligned64` | 前者 + 导出函数 `aligned(64)` | 1552 B，入口 64 B 对齐（0xf4540/0xf4b80） |
| `self_m16n32_shortk_official_tile_loop_nouter` | 前者 + tile 顺序改为 N-outer/M-inner | 1548/1552 B，只改循环顺序 |

#### 3.5.3 板端 3-session 官方打印值（二进制 `f28fffd6...`）

- 实验目录 `/home/bianbu/gemm-bench/exp/official_fp16_tile_20270102`，3 sessions 全 `rc=0`；`set_ai.log`：`mask=8-15 ok=1`、`CPU8_FREQ_KHZ=1800000`、`BIN_SHA256=f28fffd66ce2304a31d0254df9c3c8ebb38883faf3668dff61da0a40b8eb9931`、`LIB_SHA256=6bcfe4b5...`；每 session 82 个打印用例（官方 Ime2 8 + 自研 74）。日志 `logs/official_fp16/experiment_official_tile_loop/final_3s/`；解析 `python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/experiment_official_tile_loop/final_3s --out-dir results/official_fp16_tile_loop_experiment`（246 条原始打印行、82 条汇总行、74 个唯一自研配置全部 PASS、TCM 审计全部一致，784 官方与自研均 `path=tcm shared_bytes=331776 fallback=none`）。

| epilogue | official_ime2 | self_m16n32_shortk_official_tile_loop | self_m16n32_shortk_official_tile_loop_aligned64 | self_m16n32_shortk_official_tile_loop_nouter |
| --- | ---: | ---: | ---: | ---: |
| ADD_BIAS_MINMAXCLIP | 1016337 ns / 101.109 | 1234607 ns / 83.2333 | 1237911 ns / 83.0112 | 1179095 ns / 87.152 |
| HP_ADD_BIAS_MINMAXCLIP | 924644 ns / 111.135 | 1216680 ns / 84.4597 | 1223480 ns / 83.9903 | 1156811 ns / 88.8308 |

- 正确性：3 个新候选 784 ADD/HP 均对官方 Ime2 逐位 PASS（`exact_bits=401408/401408, bad=0, max_abs=0`）；本实验日志 74/74 唯一自研配置 PASS。
- 消融结论：与官方编译产物同构的 `..._tile_loop` ADD 仍慢约 21.5%、HP 慢约 31.6%；`aligned64` 无收益；N-outer tile 顺序在 ADD/HP 上均比 M-outer 快约 4.5–5.0%，但仍分别慢于官方 Ime2 约 16.0% / 25.1%，不足以改变结论。三项改动均无稳定收益，按“无收益即回退”原则已从官方 fork 回退，官方 fork HEAD 保持 `5398fea41156dfd9ea5f40f2b3493881cea0fa88`（patch 不变）；实验源码与注册 diff 归档在 `experiments/official_tile_loop/`（`self_mmt4d_f16_m16n32_shortk_official_tile.cc`、`patches/experiment_official_tile_loop.patch`），供审查复现。
- **结论：官方实际指令流 fork 路径可行且已获得可审查基线，但在 K3 官方 fp16 harness 下，精确复用官方微内核、简化外层循环、函数对齐与 tile 顺序改动均未稳定优于官方 Ime2；784 的 ADD/HP 均未胜出，按规则如实报告负结果，不更新主表。官方 Ime2 仍是 784 最优，主表继续来自 `logs/official_fp16/final_3s/`。**

## 4. 独立自写 benchmark 补充（fp16 补充；fp32 唯一来源）

### 4.1 设计摘要

- 源码 `bench/self_bench.cc` 不修改官方 benchmark 文件，只链接未修改官方 `libspekernel.a`/公开头文件；覆盖 fp16 4 形状 × 2 epilogue 与 fp32 26 形状。
- 同进程同轮交替、同 shape/config/输入/精度/线程：每 session 顺序跑 fp16/fp32，每个形状官方与自研同轮交替，`order=forward/reverse` 随 round/session 交替；3 sessions × 3 rounds = 每配置 9 个原始样本，median 汇总。
- 输入与正确性：确定性非零随机 packed 输入（[-1,1]，剔除接近 0 值）；先正确性校验再计时；fp16 对官方 Ime2 逐位对比；fp32 对官方接口实际 fallback 参考对比，报告 `bad`（`|self-ref| > 1e-4`）与 `max_abs`，容差 `1e-4`。
- 计时：`CLOCK_MONOTONIC_RAW` 固定迭代循环；`warmup_iters=1`；`GOPS=2MNK/per_call_ns`；原始 `total_ns/per_call_ns/per_call_us` 全保留在 `logs/self_bench/final_3s3r/` 与 `results/self_timing_raw.csv`。
- pack/TCM 口径：fp16 无 pack；fp32 自研 pack 在计时外完成（`pack_timed=0`）；fp16 TCM shared 拷贝在计时外（`tcm_copy_timed=0`）。
- 自写 TCM_ALLOC 审计与官方语义一致：8×8 0/0 `none`；784 requested 331776、shared 331776、fallback `none`；208 requested 774144、shared 0、fallback `dram`；1472 requested 786432、shared 0、fallback `dram`。

### 4.2 fp16 补充结果（自写 benchmark；与官方主表严格分离）

| 形状 | official_scalar | official_ime2 | self_m16n32_b_prefetch | self_m16n32_b_pair | self_m8n8_atom | self_m16n32_shortk_tcm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 24.146 / 0.678529 | 0.784 / 20.906188 | 0.460 / 35.621967 | 0.480 / 34.101488 | 0.198 / 82.876028 | 0.460 / 35.604655 |
| 784×512×128 | 585342.251 / 0.175556 | 554.458 / 185.334954 | 539.125 / 190.605978 | 541.333 / 189.828531 | — | 553.834 / 185.543769 |
| 208×128×1152 | 192611.750 / 0.318473 | 399.083 / 153.706612 | 179.000 / 342.691039 | 153.500 / 399.620169 | — | 172.917 / 354.746474 |
| 1472×64×256 | 138073.125 / 0.349340 | 453.375 / 106.389845 | 213.375 / 226.055049 | 185.000 / 260.727005 | — | 202.833 / 237.803987 |

| 形状 | official_scalar | official_ime2 | self_m16n32_b_prefetch | self_m16n32_b_pair | self_m8n8_atom | self_m16n32_shortk_tcm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 24.199 / 0.677053 | 1.202 / 13.628473 | 0.568 / 28.828887 | 0.498 / 32.873684 | 0.223 / 73.309691 | 0.575 / 28.475173 |
| 784×512×128 | 585711.250 / 0.175446 | 550.125 / 186.794725 | 546.875 / 187.904819 | 297.917 / 344.929789 | — | 283.167 / 362.896976 |
| 208×128×1152 | 191213.125 / 0.320803 | 402.292 / 152.480527 | 184.708 / 332.100916 | 146.125 / 419.789194 | — | 169.917 / 361.009764 |
| 1472×64×256 | 141910.500 / 0.339894 | 468.334 / 102.991660 | 194.584 / 247.885212 | 199.750 / 241.474323 | — | 216.125 / 223.178698 |

- 每 session 282 条 TIMING（fp16 126 + fp32 156），3 sessions 共 846 条；每 session 60 条 VERIFY，3 sessions 共 180 条（162 PASS + 18 WARN）。
- 自研 fp16 26/26 唯一配置对官方 Ime2 逐位 PASS（`bad=0, max_abs=0`）；`official_scalar` 额外对照 8 个配置中 8×8 2 个 PASS、其余 6 个 WARN（`max_abs` 0.0078125–0.015625，非零随机输入下与 Ime2 有轻微数值差），不作为门控，原文保留在 `results/self_verify.csv`。
- 注意：自写 fp16 纯循环数字与官方 harness 打印值不同，不可替代或混入主表；784 的 shortk ADD/HP 表现差异见 3.3。

### 4.3 fp32 结果（唯一来源：自写 benchmark，26/26 形状）

- 口径：官方接口在 K3 上实际回退 scalar：`backend=official_rvv_interface vector_info=128 registered_vector_bytes=32 rvv_factory_empty=1 scalar_factory_nonempty=1 chosen_nonempty=1 actual_path=scalar_fallback`。所有“相对官方”倍数均相对该实际执行的 scalar/fallback 路径，**不能写成相对官方优化 RVV 内核的百倍提升**。
- 26/26 形状覆盖无 skip；官方 fallback median 0.220139–0.269206 GOPS；自研 median 17.860871–37.337796 GOPS；相对 fallback 66.346×–163.016×。
- 正确性：26/26 PASS，`bad=0`，最大 `max_abs=2.098e-05 ≤ 1e-4`；22 个 `lm2c_blocked` 形状逐位一致（`max_abs=0`），4 个 `f32s_small` 形状在容差内 PASS（`max_abs` 3.81469727e-06–2.0980835e-05）。
- 固定官方 8×16×8 宏块、A `Tile2D<8,8>` / B `Tile2D_T<16,8>` / 输出 blocked `Tile2D<8,16>` 语义；4 个小形状（8×16×128/256/384/512）走 `f32s_small`，其余 22 个走 `lm2c_blocked`。

| # | M×N×K | 自研路径 | 官方 fallback us | 官方 GOPS | self us | self GOPS | self / 官方 fallback |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8×16×128 | f32s_small | 122.676 | 0.267111 | 1.800 | 18.203180 | 68.148× |
| 2 | 8×16×256 | f32s_small | 243.441 | 0.269206 | 3.669 | 17.860871 | 66.346× |
| 3 | 8×16×384 | f32s_small | 446.555 | 0.220139 | 5.331 | 18.440932 | 83.770× |
| 4 | 8×16×512 | f32s_small | 561.010 | 0.233636 | 7.325 | 17.892567 | 76.583× |
| 5 | 8×128×128 | lm2c_blocked | 981.891 | 0.266979 | 7.375 | 35.544949 | 133.138× |
| 6 | 8×256×128 | lm2c_blocked | 1965.792 | 0.266706 | 14.739 | 35.570270 | 133.369× |
| 7 | 8×384×128 | lm2c_blocked | 2943.646 | 0.267163 | 22.334 | 35.213110 | 131.804× |
| 8 | 8×512×128 | lm2c_blocked | 3934.979 | 0.266476 | 29.896 | 35.074124 | 131.622× |
| 9 | 8×640×128 | lm2c_blocked | 4914.209 | 0.266720 | 37.625 | 34.836412 | 130.610× |
| 10 | 8×768×128 | lm2c_blocked | 5899.833 | 0.266595 | 46.750 | 33.644150 | 126.200× |
| 11 | 8×896×128 | lm2c_blocked | 6888.417 | 0.266390 | 54.125 | 33.903150 | 127.269× |
| 12 | 8×1024×128 | lm2c_blocked | 7863.083 | 0.266709 | 62.167 | 33.734168 | 126.483× |
| 13 | 8×64×256 | lm2c_blocked | 980.167 | 0.267448 | 7.141 | 36.711632 | 137.266× |
| 14 | 8×128×256 | lm2c_blocked | 1958.302 | 0.267726 | 14.042 | 37.337796 | 139.463× |
| 15 | 8×256×256 | lm2c_blocked | 3918.291 | 0.267611 | 28.208 | 37.173001 | 138.907× |
| 16 | 8×384×256 | lm2c_blocked | 5882.458 | 0.267382 | 42.916 | 36.649828 | 137.069× |
| 17 | 8×512×256 | lm2c_blocked | 7852.209 | 0.267078 | 57.500 | 36.472209 | 136.560× |
| 18 | 1024×1024×128 | lm2c_blocked | 1006371 | 0.266736 | 8093.834 | 33.165426 | 124.338× |
| 19 | 1024×1024×256 | lm2c_blocked | 2008549 | 0.267293 | 15067.708 | 35.630563 | 133.302× |
| 20 | 1024×1024×512 | lm2c_blocked | 4704058 | 0.228259 | 28994.792 | 37.032231 | 162.238× |
| 21 | 1024×1024×1024 | lm2c_blocked | 8274014 | 0.259546 | 57865.625 | 37.111561 | 142.987× |
| 22 | 512×2048×128 | lm2c_blocked | 1006782 | 0.266627 | 7761.166 | 34.587001 | 129.720× |
| 23 | 512×2048×256 | lm2c_blocked | 2008628 | 0.267282 | 14762.875 | 36.366284 | 136.059× |
| 24 | 512×2048×512 | lm2c_blocked | 4703249 | 0.228298 | 28851.458 | 37.216207 | 163.016× |
| 25 | 512×2048×1024 | lm2c_blocked | 8617620 | 0.249197 | 57634.500 | 37.260385 | 149.522× |
| 26 | 256×2048×2048 | lm2c_blocked | 8281846 | 0.259300 | 58198.917 | 36.899031 | 142.302× |

## 5. 正确性汇总

| 来源 | 精度 / 变体 | 唯一配置 | 原始行数 | 判定 | 结果 |
| --- | --- | ---: | ---: | --- | --- |
| 官方 fp16 benchmark 接入 | self_m16n32_b_prefetch/self_m16n32_b_pair/self_m8n8_atom/self_m16n32_shortk_tcm | 26 | 426（3 sessions 重复调用） | 对官方 Ime2 逐位对拍 | 26/26 PASS；`exact_bits=total, bad=0, max_abs=0` |
| 官方 fp16 benchmark 接入（官方宏网格实验） | self_m16n32_shortk_official_grid / _kc16 / _kc16_ep（含同批已有候选） | 50 | 789（3 sessions 重复调用） | 对官方 Ime2 逐位对拍 | 50/50 PASS；`exact_bits=total, bad=0, max_abs=0` |
| 独立自写 benchmark | fp16 自研 4 候选（含 shortk） | 26 | 78 | 对官方 Ime2 逐位对拍 | 26/26 PASS；`bad=0, max_abs=0` |
| 独立自写 benchmark | fp16 official_scalar（额外对照） | 8 | 24 | 额外官方基线，不参与门控 | 2 PASS + 6 WARN（非零输入数值轻微差异，详见 `self_verify.csv`） |
| 独立自写 benchmark | fp32 self_fp32 | 26 | 78 | 对官方 fallback 参考，`bad=0, tol=1e-4` | 26/26 PASS；最大 `max_abs=2.098e-05` |
| 独立自写 benchmark | fp32 官方接口 fallback | 26 | 78 | 官方额外对照 | 26/26 正常输出，`scalar_fallback` |

## 6. 证据、日志与复现入口

- 官方 fp16：
  - 官方仓库 `/home/user/Doubao/chats/38462875178598402/official-spine-kernel`，分支 `gemm-tiles-fan-wenjie`，HEAD `bd61a3ec6a7165f7006e1e9e03c33cb31802e292`，基线 `ca3f8b0`；fork `https://github.com/fan-wenjie/spine-kernel`；patch `patches/official_fp16_self_mmt4d.patch`。
  - 构建日志 `logs/official_fp16/build_spine_bench.log`；二进制 `spine_bench` SHA256 `eff8eee2c984708db8dba4fc171357d0519467ea5407826dcaea1e99a5248cb8`；`libspert.so.1` SHA256 `6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738`。
  - K3 运行目录 `/home/bianbu/gemm-bench/exp/official_fp16_20270101`，`LOGDIR=$PWD/logs/final_3s_shortk ./run_official_fp16.sh 3`；`progress.log`：`OFFICIAL_FP16_ALL_DONE rc=0 end=2027-01-01T23:21:49`；`set_ai.log`：`mask=8-15 ok=1`、`CPU8_FREQ_KHZ=1800000`、binary/lib SHA 匹配。
  - 原始日志/JSON：`logs/official_fp16/final_3s/`；解析：`python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/final_3s --out-dir results`；结果 `results/official_fp16_*`（`official_fp16_raw.csv` 为 126 条官方打印原始行，汇总仅取官方打印 Time/GOPS 中位数）。
  - 官方实际指令流 fork 实验（负结果）：实验二进制 `spine_bench_official_tile` SHA256 `f28fffd66ce2304a31d0254df9c3c8ebb38883faf3668dff61da0a40b8eb9931`；K3 目录 `/home/bianbu/gemm-bench/exp/official_fp16_tile_20270102`（runner `run_tile_final.sh`，3 sessions 全 `rc=0`）；日志 `logs/official_fp16/experiment_official_tile_loop/final_3s/`；结果 `results/official_fp16_tile_loop_experiment/`（246 条原始打印行、82 条汇总行、74/74 正确性 PASS、TCM 审计一致）；实验源码 `experiments/official_tile_loop/`、`patches/experiment_official_tile_loop.patch`（已从官方 fork 回退）。
  - 官方宏派生 784 实验（负结果）：官方 fork 同一提交 `5398fea41156dfd9ea5f40f2b3493881cea0fa88`（patch 已重导出，9 个改动文件）；实验二进制 `spine_bench_grid_final` SHA256 `89497b89481ebdb955f03698829adc2f326dc634495eac01c184d5ba3d35669d`，`libspert.so.1` SHA256 同主结果；K3 目录 `/home/bianbu/gemm-bench/exp/official_fp16_grid_20270102`（runner `run_grid_final.sh`，`progress.log` 3 sessions 全 `rc=0`，`set_ai.log` mask=8-15 ok=1、CPU8 1.8GHz）；日志 `logs/official_fp16/experiment_official_macro_grid/final_3s/`；结果 `results/official_fp16_grid_experiment/`（174 条官方打印原始行、58 条汇总行、50 个唯一正确性配置全 PASS、TCM 审计全部一致）。
- 独立自写 benchmark：
  - 构建 `scripts/build_self_bench.sh`，运行 `scripts/run_self_bench.sh 3 3 all`，解析 `scripts/summarize_self_bench.py --log-dir logs/self_bench/final_3s3r --out-dir results`；二进制 SHA256 `a8464b4737a626a0d6a4e48100d5ef600f7b4aad35e0f5e5304e097e19e42e18`；`libspert.so.1` 同上。
  - K3 运行目录 `/home/bianbu/gemm-bench/exp/self_bench_20270101`，`LOGDIR=$PWD/logs/final_3s3r_shortk ./run_self_bench.sh 3 3 all`（`set_ai.log` start=2027-01-01T23:22:03；`progress.log`：`SELF_BENCH_ALL_DONE rc=0 end=2027-01-01T23:32:59`，`mask=8-15 ok=1`、`CPU8_FREQ_KHZ=1800000`）。
  - 原始日志：`logs/self_bench/final_3s3r/`（`progress.log`、`set_ai.log`、`session_1..3.log`），哈希见 `logs/*/SHA256SUMS`；结果 `results/self_*`。
- 完整构建/运行命令见 `BUILD_RUN.md`。

## 7. 限制与说明

- 官方 fp16 主表严格使用官方 Google Benchmark 原始打印 Time/GOPS（保留打印单位与字符串，3-session 仅取打印值中位数），不做换算/重算；官方 harness 打印 Time 包含 Google Benchmark/spert invocation 固定开销并受自动迭代次数影响，不把官方 harness 数值与自写 benchmark 纯循环数值混合比较。
- 784×512×128 的官方 harness 下旧自研候选与 shortk 的负结果/未稳定胜出如实保留；自写纯循环的短 K HP 差异仅作补充，不改变主结论。
- 官方源码派生的 3 个 784 候选（`self_m16n32_shortk_official_grid`/`_kc16`/`_kc16_ep`）为负结果：在其干净的 3-session 实验中 ADD/HP 均未稳定优于官方 Ime2（HP 稳定慢约 29%），不替换主表；诊断构建显示该形状对二进制代码布局高度敏感，因此不采信单次/单布局的偶然快值。主表仍沿用原最终日志，实验日志与解析结果单独归档，两批原始日志均未手工修改。
- 按官方实际编译指令流 fork 的 `self_m16n32_shortk_official_tile_loop` / `_aligned64` / `_nouter` 同样为负结果（ADD 慢 16–22%，HP 慢 25–32%），已从官方 fork 回退，仅保留实验日志、结果与实验源码/patch 归档；官方 ADD 基线跨三个干净二进制在 774–1016 us 间波动，进一步说明该形状对代码布局敏感，不采信单次偶然快值。
- 官方 fp16 TCM 审计证明官方 Ime2 与自研在每个 shape/epilogue 上经过完全相同代码路径与相同 requested/shared/path/fallback；因 Google Benchmark 将各 case 独立执行且 shared buffer 生命周期绑定 spert tile，不能跨 case 复用同一物理地址。
- 208×128×1152 与 1472×64×256 在 K3 上 shared 申请失败，官方与自研均按官方语义回退 DRAM；784×512×128 实际走 TCM；8×8×128 无 TCM。
- fp32 官方基线是官方接口在 K3 上实际执行的 scalar/fallback 路径（`vector_info=128` vs 官方 32B 注册不匹配），不是官方优化 RVV 内核；不将 66×–163× 表述为相对官方优化 RVV 内核的性能。
- 性能结论仅限 K3 A100 单核 1.8 GHz、`OMP_NUM_THREADS=1`、本轮官方 fp16 harness 与独立 benchmark 口径；提交不含任何令牌或凭证。
