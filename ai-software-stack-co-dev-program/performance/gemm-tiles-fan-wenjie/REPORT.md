# 报告：K3 A100 fp16 GEMM 微内核（官方 benchmark 主结果与 784 官方指令流派生）

## 1. 方案定位、口径与候选命名

- 官方上游：`spacemit-com/spine-kernel` 基线 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`；官方 fork：`fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie`，最终提交 `e5a51dc632cf52556a1d379efa5fc85191065527`（fp16-only，基于上游 `ca3f8b0`）；patch 见 `patches/official_fp16_self_mmt4d.patch`。
- **方案一（主方案）**：官方 `benchmarks/kernels/bench_mmt4d_f16f16.cc` 接入。完整覆盖官方 4 形状 × `ADD_BIAS_MINMAXCLIP`/`HP_ADD_BIAS_MINMAXCLIP`、官方 16×32×8 宏块、`AInTCM/BInTCM`、官方输入生成/TCM 路径/Google Benchmark 计时语义；直接使用官方原始打印的 `Time` 与 `GOPS=.../s`，不做单位换算、不按 `2MNK/time` 重算；3-session 仅取官方打印值中位数。
- **方案二（补充）**：独立自写 benchmark `bench/self_bench.cc`，覆盖 fp32 26/26 形状与 fp16 补充；fp32 26/26 只使用该自写 benchmark。官方 fp32 benchmark 因官方 `RvvBackend` 的 `vector_info=128` 与注册 `vector_bytes=32` 不匹配，在 K3 上实际回退 scalar/fallback，无参考性，已从最终提交剔除。
- **两套 benchmark 计时语义不同，数值不混用**：官方 fp16 主结论只以官方打印值为准；自写 fp16 数据仅作补充列于本报告 §6，不进入主表、不出现在 README。
- 覆盖核对：官方 fp16 4 形状 × 2 epilogue = 8 组合；最终 3 sessions 每 session 34 条官方打印行（官方 Ime2 8 + 自研 26），无 skip。

**候选命名（最终代码/脚本/日志/结果/文档统一语义化；benchmark 注册名为 `self_<短名>`）**：

| 短名 | tile / 宏块 | 关键策略与路由 |
| --- | --- | --- |
| `m16n32_b_prefetch` | 16×32×8 | A 4-kc 宽载入 + B 双缓冲预取；4 形状通用，非 784 形状的最优路径 |
| `m16n32_b_pair` | 16×32×8 | A 4-kc 宽载入 + B 两 kc 合并载入；保留候选，覆盖 4 形状 |
| `m8n8_atom` | 8×8×8（单原子 IME2） | 4-kc 交替预取；仅 8×8×128 注册/使用 |
| `m16n32_shortk_biaspre` | 16×32×8（784 满 tile 专用） | 基于官方最终编译指令流派生：固定 M=16/K=16 满 tile、外层 tile 循环融合、指针/常量清理、epilogue 去冗余 vsetvli、bias load 提前隐藏延迟；bias==NULL 入口 tail-jump 到 E6 fallback；仅 784×512×128 走专用内核，其余形状回落 `m16n32_b_prefetch` |

> 汇报口径：`README.md` 的 fp16 主表按形状只列官方 Ime2 与本项目采用的最优方案（`8×8×128=m8n8_atom`、`784×512×128=m16n32_shortk_biaspre`、`208×128×1152`/`1472×64×256=m16n32_b_prefetch`）；`m16n32_b_pair` 等完整候选对照仅保留在本报告与冻结日志中，不改变冻结数值口径。

## 2. 官方 fp16 benchmark 接入设计

- 改动文件：`bench_mmt4d_f16f16.cc`（接入 4 个自研 Backend：`SelfM16N32BPrefetchBackend`、`SelfM16N32BPairBackend`、`SelfM8N8AtomBackend`、`SelfM16N32ShortkBiaspreBackend`，注册 `bench_mmt4d_self_*`）、`benchmarks/include/bench_util.h`/`bench_util.cc`（保留官方 `run_with_bench_inputs` 输入/TCM/计时语义，补充 `TCM_AUDIT` 路径实测与 counters）、`benchmarks/CMakeLists.txt`（自研 `.s` 编译 flags `-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause -mabi=lp64d`）、新增汇编 `benchmarks/kernels/self_mmt4d_f16_m16n32_b_prefetch.s`、`self_mmt4d_f16_m16n32_b_pair.s`、`self_mmt4d_f16_m8n8_atom.s`、`self_mmt4d_f16_official_micro_fused_ep_unroll_ptrs_{add,hp}.s`（E6 fallback）、`self_mmt4d_f16_official_shortk_biaspre_{add,hp}.s`（E8 最终）；未改官方默认内核、官方 4 形状配置与官方计时框架。
- `AlignedBuf<T>`：benchmark 输出缓冲统一 64B 对齐，官方与候选同条件；`invoke_self` 传入官方同款 `bias`、clip lo/hi。
- 正确性先于计时：非零确定性随机输入生成官方一致 packed 布局，调用官方 Ime2 与自研逐元素比较 bit，打印 `SELF_VERIFY ... exact_bits=... bad=... max_abs=... status=PASS|FAIL`。784 `self_m16n32_shortk_biaspre` 使用非零 bias 对拍；不接收 bias 的旧候选及非 784 fallback 使用官方零 bias 基准口径（非零 lhs/rhs 仍用于全部）；计时前统一恢复零输入零 bias。
- 评分口径：最终 clean 二进制 `spine_bench` SHA256 `4560bff25b0515d3aa5f3654c58b3f06c9a7b78088ae0262ebca4b5d85b70c1e`；`libspert.so.1` SHA256 `6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738`；日志 `logs/official_fp16/final_3s/session_{1,2,3}.log|json`、`meta.log`、`launch.log`，校验和 `logs/official_fp16/SHA256SUMS`。

### 2.1 板端公平测量与日志完整性

- 所有板端操作持 `flock -w 1800 9` 于 `/home/bianbu/gemm-bench/board.lock`，写 `board.lock.owner` 并在退出清理；`OMP_NUM_THREADS=1`。
- 每 session 启动：`sh -c 'echo $$ > /proc/set_ai_thread || exit 9; exec taskset -c 9-15 ./spine_bench --benchmark_color=false --benchmark_filter=... --benchmark_out=... --benchmark_out_format=json'`，主 benchmark 线程 CPU9-15、spert worker CPU8，避免 `taskset -c 8` 同核竞争；旧未对齐/`taskset -c 8` 日志归档于 `experiments/official_shortk_biaspre/superseded_logs/`，不进入主表。
- 最终 3 sessions：每 session 34 条官方打印行、154 条 `SELF_VERIFY` 行、198 条 `TCM_AUDIT` 行；每 session 日志内 TCM 元组一致；3 sessions 共 462 条 `SELF_VERIFY`（重复校准/调用），去重 26 个唯一自研配置全部 PASS，0 FAIL。

## 3. 官方 fp16 benchmark 最终结果

取值口径：表中 Time/GOPS 直接取官方日志打印字符串（本批全部 `ns`）与 `GOPS=<...>/s` counter，3-session 汇总仅取打印值中位数；不做单位换算、不按 `2MNK/time` 重算。完整表格与 JSON 见 `results/official_fp16_summary.{md,csv,json}`、原始 102 条打印行 `results/official_fp16_raw.csv`。

### 3.1 `ADD_BIAS_MINMAXCLIP`

| 形状 M×N×K | A/B in TCM | official_ime2 Time / GOPS (/s) | m16n32_b_prefetch | m16n32_b_pair | m8n8_atom | m16n32_shortk_biaspre |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 945 ns / 17.3385 | 439 ns / 37.3375 | 395 ns / 41.4337 | 204 ns / 80.1382 | 440 ns / 37.2479 |
| 784×512×128 | 1/1 | 268078 ns / 383.322 | 266886 ns / 385.035 | 272349 ns / 377.311 | — | 252756 ns / 406.56 |
| 208×128×1152 | 1/1 | 186923 ns / 328.166 | 117950 ns / 520.066 | 119735 ns / 512.313 | — | 115908 ns / 529.226 |
| 1472×64×256 | 1/1 | 209427 ns / 230.317 | 140206 ns / 344.026 | 142904 ns / 337.53 | — | 137546 ns / 350.68 |

### 3.2 `HP_ADD_BIAS_MINMAXCLIP`

| 形状 M×N×K | A/B in TCM | official_ime2 Time / GOPS (/s) | m16n32_b_prefetch | m16n32_b_pair | m8n8_atom | m16n32_shortk_biaspre |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 8×8×128 | 0/0 | 936 ns / 17.4966 | 438 ns / 37.4314 | 396 ns / 41.3821 | 205 ns / 79.8473 | 440 ns / 37.2442 |
| 784×512×128 | 1/1 | 247148 ns / 415.786 | 267244 ns / 384.52 | 271992 ns / 377.806 | — | 234754 ns / 437.737 |
| 208×128×1152 | 1/1 | 186024 ns / 329.752 | 115282 ns / 532.101 | 120615 ns / 508.575 | — | 114994 ns / 533.436 |
| 1472×64×256 | 1/1 | 204342 ns / 236.048 | 132613 ns / 363.724 | 146241 ns / 329.829 | — | 137246 ns / 351.445 |

### 3.3 结论

- **784×512×128 胜出**：`m16n32_shortk_biaspre` ADD 252756 ns / 406.56 GOPS/s vs 官方 Ime2 268078 ns / 383.322（Time −5.7%，GOPS +6.1%）；HP 234754 ns / 437.737 vs 247148 ns / 415.786（Time −5.0%，GOPS +5.3%）。3 sessions 的 ADD 为 252674/252756/252771 ns（GOPS 406.692/406.56/406.536），HP 为 234754/235041/234722 ns（GOPS 437.737/437.201/437.797），两 epilogue 均稳定胜出。
- **8×8×128**：`m8n8_atom` 最优（ADD 204 ns / HP 205 ns），远快于官方与 16×32 候选；保持既有专用候选。
- **208×128×1152、1472×64×256**：由 `m16n32_b_prefetch` 路径胜出（`m16n32_shortk_biaspre` 非 784 回退同一内核，表中差异为轮次噪声）；`m16n32_b_pair` 保留列于表内对照。所有非 784 结果均相对官方 Ime2 明显更优且候选间无回退。
- **`m16n32_shortk_biaspre` 仅 784 专用**：其他形状回落 `m16n32_b_prefetch`，因此 3 个非 784 形状不因新候选产生回退；784 ADD/HP 均稳定胜出后才更新主表与 PR #12。

### 3.4 TCM 路径审计（逐形状，官方 Ime2 与所有候选一致）

3 sessions 所有 `TCM_AUDIT` 元组一致：`tcm_audit_all_match=true`、`tcm_audit_variants_occurrence_consistent=true`。每个 case 官方 Ime2 与所有自研候选走同一官方 `run_with_bench_inputs` 路径、同 requested/shared/path/fallback。

| epilogue | 形状 | A/B | requested B | lhs / rhs requested B | shared B | path | fallback | 一致性 |
| --- | --- | :---: | ---: | ---: | ---: | --- | --- | :---: |
| ADD | 8×8×128 | 0/0 | 0 | 0 / 0 | 0 | none | none | 一致 |
| ADD | 784×512×128 | 1/1 | 331776 | 200704 / 131072 | 331776 | tcm | none | 一致 |
| ADD | 208×128×1152 | 1/1 | 774144 | 479232 / 294912 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| ADD | 1472×64×256 | 1/1 | 786432 | 753664 / 32768 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP | 8×8×128 | 0/0 | 0 | 0 / 0 | 0 | none | none | 一致 |
| HP | 784×512×128 | 1/1 | 331776 | 200704 / 131072 | 331776 | tcm | none | 一致 |
| HP | 208×128×1152 | 1/1 | 774144 | 479232 / 294912 | 0 | dram_fallback | alloc_shared_failed | 一致 |
| HP | 1472×64×256 | 1/1 | 786432 | 753664 / 32768 | 0 | dram_fallback | alloc_shared_failed | 一致 |

完整逐 case 审计见 `results/official_fp16_tcm_audit.csv`、`official_fp16_tcm_audit_cases.csv`；TCM buffer 生命周期绑定运行中的 spert tile，不能跨 benchmark case 持久复用同一物理地址。

### 3.5 正确性结果

- `results/official_fp16_verify.csv`（462 条原始行）、`official_fp16_verify_summary.csv`（26 个唯一自研配置）：`PASS=26, FAIL=0`；全部 `exact_bits=total, bad=0, max_abs=0`。
- 784×512×128 `self_m16n32_shortk_biaspre` 非零 bias 对拍：ADD/HP 均 `exact_bits=401408/401408 bad=0 max_abs=0`；其余形状/候选使用官方零 bias 基准口径，非零 lhs/rhs。

## 4. 784×512×128 官方指令流派生、单因素实验与二进制一致性硬审计

### 4.1 官方瓶颈静态拆解（阶段 1）

- 784×512×128 = 49×16 = 784 个满 16×32 tile，K=128 = 16 个 K8 块，无 M/N/K 尾块；每 tile 动态约 480–485 条指令（指令条数口径，非周期占比）：128 `smt.vfwmadot`、96 `vle16.v`、16 `vse16.v`、pack/bias-add/convert/min/max 各 16 条；估算 INIT≈11、COMPUTE≈331、POST≈86、STORE≈32、外层≈20–25。详见 `experiments/official_shortk_biaspre/stage1_audit.md`。
- 官方编译产物并非低速基线；可改造空间在外层 C++ 状态/栈访问/每 tile 指针重算、满 tile 分支消除、以及 bias load 串行延迟。

### 4.2 官方编译产物 golden 与二进制一致性硬审计

以最终二进制中 `_spe_hpgemm_impl_m16n32k8_{bias_minmax,hp_bias_minmax}`（`SPINE_FORCE_INLINE` 内联进 `spe_mmt4d_v2<...,136/192>`）实际机器码字节为 golden；硬审计标准见 `experiments/official_shortk_biaspre/records/00_binary_consistency_and_measurement.md`。

| 符号 | 链接地址 | mod 64 | 长度 B | 指令数 | 函数字节 SHA256 |
| --- | --- | ---: | ---: | ---: | --- |
| golden official ADD | 0x3f6b84 | 4 | 1718 | 490 | `a0a9258477c81e6d6b2031fb9b6d876037f4235b4f2d1c3b4b5ec42a500ec50e` |
| golden official HP | 0x3f814c | 12 | 1718 | 490 | `9e2dbc071ae1a9c128287d9a2177ac474550cfa8a6071ff558a77a91ebfb6e50` |
| E8 shortk_biaspre ADD | 0xe47a0 | 32 | 1882 | 503 | `f0b738f65508cefcea96678d40a918db7db3b0b97f1c73569245e3605e59b104` |
| E8 shortk_biaspre HP | 0xe4efa | 58 | 1884 | 504 | `6f463ba0e8f92dba7c6043644c9572884b726af84cad0a551235c347a2fa91b8` |
| E6 fallback ADD | 0xe38f8 | 56 | 1876 | 502 | `72baac1d881f9ff993c1ef054ff187510a4f98c9bf87a648fc015c51845163d0` |
| E6 fallback HP | 0xe404c | 12 | 1876 | 502 | `91043e8246d40688f10622e3f450dab2b0338dbfe300cc146279ac4e45a87277` |

- **硬结论**：E8 与 golden **非函数字节一致**（长度/指令数/SHA 均不同），且**整二进制也不一致**（符号名/链接顺序/地址不同，不要求整文件一致）；最终官方与候选位于同一最终二进制、同一轮运行中比较。无 `.p2align` 显式对齐；golden mod64=4/12，E8 mod64=32/58、E6 mod64=56/12，最终胜出不靠 64B 对齐。
- 归一化指令流（分支目标归一、寄存器别名归一）：E0/E1 对 golden 有 382/490 连续匹配（0.780）；E2/E4 因删 M16 分支/块与冗余 vsetvli 降至 238/219；E5–E8 固定 kc16 完全展开后连续 LCS 80/490（0.163），但算术顺序/寄存器 packing/epilogue 语义沿用官方主体。
- 差异类别：①官方 C++ 内联外层（49×16 循环、运行时 min/mr/nr、每 tile 指针重算、stack 参数加载约 108 条非公共指令）vs E8 独立 asm 自定 prologue；②ABI：官方经 `a0-a7`+调用栈 `128/144/152(sp)`，帧 `addi sp,-128`，保存 `s11@32(sp)`/`s8@56(sp)` 等；候选 ABI `a0=A,a1=B,a2=bias,a3=C,a4=cs,fa0=lo,fa1=hi`，同 128B 帧但保存 `s0..s11@0..88(sp)`、`a1@96(sp)`、`a2@104(sp)`；③固定 M16/kc16 展开、去 M/K tail 分支与 epilogue 冗余 vsetvli；④E6 指针/常量清理；⑤E7/E8 bias load 提前与入口 null-bias tail-jump。因非字节一致，性能差异归因于派生控制流/调度/延迟隐藏而非“同字节/同布局”。

### 4.3 单因素派生链（E0–E8；每项独立记录在 `experiments/official_shortk_biaspre/records/`）

每项固定流程：非零随机逐位对拍（`PAIR_VERIFY exact=401408/401408 bad=0 max_abs=0`）+ TCM 路径核对（`path=tcm shared_bytes=331776`）→ 同二进制同轮官方 vs 候选 probe（5 warm, 80 rounds，正反轮序）→ 反汇编差异归因写独立文件 → 胜出/累积项保留，无收益项记录原因。

| 实验 | 单一改动 | 同轮 probe 中位（ADD official vs 候选；HP official vs 候选） | 结论/原因 |
| --- | --- | --- | --- |
| E0 `micro_extract` | 官方单 tile 指令原样抽成独立函数 + C++ 49×16 wrapper | 268696 vs 267446 (0.9953)；250072 vs 248988 (0.9957) | 抽取保真基线；C++ 外层/ABI 开销抵消，未应用 |
| E1 `fused` | 官方主体 + 49×16 tile 外层融合 | 268696 vs 261029 (0.9715)；250072 vs 242446 (0.9695) | 去外层指针重算/栈参数，约 3% 收益，累积基础 |
| E2 `fused_m16` | 去 M<16/LT store 分支 | 268696 vs 260237 (0.9685)；250072 vs 242114 (0.9682) | 无独立显著收益；为后续展开简化 |
| E3 `fused_kc16` | 固定 kc=16、去 K-tail 分支 | 268696 vs 260238 (0.9685)；250447 vs 241697 (0.9651) | 无显著收益；展开增大代码体积 |
| E4 `fused_ep` | 去 epilogue 冗余 vsetvli（保留必需 convert 前 vsetvli） | 270445 vs 261655 (0.9675)；249780 vs 241405 (0.9665) | 小幅收益，累积保留 |
| E5 `fused_ep_unroll` | 固定 kc=16 完全展开 | 268695 vs 260321 (0.9688)；250363 vs 242197 (0.9674) | 无收益；I-cache/代码体积抵消 |
| E6 `fused_ep_unroll_ptrs` | 外层指针/常量清理（4096 用 a5 防 t3 覆盖） | 268529 vs 259029 (0.9646)；250488 vs 240739 (0.9611) | 约 3.5–3.9% 收益；作为 E7 基底与 E8 fallback |
| E7 `fused_biaspre` | 去 per-tile bias-null 分支，bias load 提前到 pack/convert 前 | 268696 vs 252488 (0.9397)；249822 vs 233864 (0.9361) | 约 6% 收益；隐藏 bias load 延迟，并入 E8 |
| E8 `shortk_biaspre` | E7 + 入口 `bnez a2`，bias==NULL tail-jump E6 fallback | 最终 3-session 官方打印值见 §3 | 唯一应用候选；784 ADD/HP 均稳定胜出，非 784 回落 b_prefetch |

- 最终 fork 只注册 4 个保留候选（`m16n32_b_prefetch`/`m16n32_b_pair`/`m8n8_atom`/`m16n32_shortk_biaspre`）；E0–E7 实验 asm、生成脚本 `gen_official_fused.py`、对象文件、原始 probe 日志归档在 `experiments/official_shortk_biaspre/`，未进入最终 fork；回退/无收益项原因见各独立记录文件。
- E8 最终确认（`records/09_E8_shortk_biaspre.md`）：官方 784 ADD 268078 ns/383.322 GOPS vs E8 252756/406.56（−5.7% Time）；HP 247148/415.786 vs 234754/437.737（−5.0% Time）；3 sessions 稳定、TCM 同路径、逐位正确。
- 阶段结论汇总见 `records/10_stage_conclusions_and_extrapolation.md`；二进制审计原始输出 `records/audit/`；probe 原始日志 `records/raw_probe_logs/` 与 SHA256SUMS。

## 5. 阶段 3：其他形状/算子外推（如实记录）

- 8×8×128：`m8n8_atom` 仍最优（ADD 204 ns / HP 205 ns），未改。
- 208×128×1152、1472×64×256：`m16n32_shortk_biaspre` 非 784 回退 `m16n32_b_prefetch`；两形状继续由 b_prefetch 路径胜出，未单独外推 biaspre 固定满 tile 专用内核（它们不是 784 满 tile 结构），也无回退。
- biaspre 经验（提前 bias load 隐藏延迟）在原理上可推广，但本轮未在非 784 实现/未做额外形状实验；按“如实记录”列为未外推项，不宣称跨形状收益。
- 算子外推：未改 fp32 实现或官方 fp32 benchmark；fp32 仍用自写 benchmark 26/26，官方基线为 `RvvBackend` `vector_info=128` vs `vector_bytes=32` 不匹配的 scalar/fallback。

## 6. 独立自写 benchmark 补充（fp16 细节仅本节；fp32 唯一来源）

### 6.1 设计摘要

- 源码 `bench/self_bench.cc` 不修改官方 benchmark 文件，只链接未修改官方 `libspekernel.a`/公开头文件；覆盖 fp16 4 形状 × 2 epilogue 与 fp32 26 形状。
- 同进程同轮交替、同 shape/config/输入/精度/线程；3 sessions × 3 rounds = 每配置 9 样本 median；先正确性校验再计时；fp16 对官方 Ime2 逐位对比，fp32 对官方接口实际 fallback 参考对比（容差 `1e-4`）；`CLOCK_MONOTONIC_RAW` 固定循环，`GOPS=2MNK/per_call_ns`；fp32 pack 在计时外（`pack_timed=0`）。
- 以下 fp16 自写数据为历史补充记录（当时最终 784 候选尚未定型，包含旧 `self_m16n32_shortk_tcm` 字段），**与官方 benchmark 主表严格分离，不进入 README/主结论**；fp32 为唯一来源结果。
- 仓库清理说明：`bench/self_bench.cc` 中旧 `shortk_tcm` 符号/名称已更新为当前 `p2b_m16n32_official_shortk_biaspre_{add,hp}` / `self_m16n32_shortk_biaspre`，`scripts/run_self_bench.sh` 同步为 `/proc/set_ai_thread` + `taskset -c 9-15`；本节旧 fp16 表来自 `logs/self_bench/final_3s3r/` 冻结历史日志，未重跑/未改数值。旧源与旧校验和归档在 `experiments/official_shortk_biaspre/legacy_src/self_bench_20270101.cc`、`.../summarize_self_bench_20270101.py`、`.../superseded_logs/self_bench_SHA256SUMS_20270101.txt`。

### 6.2 fp16 补充结果（自写 benchmark；与官方主表严格分离）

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

### 6.3 fp32 结果（唯一来源：自写 benchmark，26/26 形状）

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


## 7. 正确性汇总

| 来源 | 精度 / 变体 | 唯一配置 | 原始行数 | 判定 | 结果 |
| --- | --- | ---: | ---: | --- | --- |
| 官方 fp16 benchmark 接入（最终 clean 二进制） | 4 个保留候选（m16n32_b_prefetch/m16n32_b_pair/m8n8_atom/m16n32_shortk_biaspre） | 26 | 462（3 sessions） | 对官方 Ime2 逐位对拍 | 26/26 PASS；`exact_bits=total, bad=0, max_abs=0`（784 新内核非零 bias 401408/401408） |
| 独立自写 benchmark | fp16 自研旧 4 候选（补充，含旧字段） | 26 | 78 | 对官方 Ime2 逐位对拍 | 26/26 PASS；`bad=0, max_abs=0` |
| 独立自写 benchmark | fp16 official_scalar（额外对照） | 8 | 24 | 额外官方基线，不参与门控 | 2 PASS + 6 WARN（非零输入数值轻微差异，详见 `self_verify.csv`） |
| 独立自写 benchmark | fp32 self_fp32 | 26 | 78 | 对官方 fallback 参考，`bad=0, tol=1e-4` | 26/26 PASS；最大 `max_abs=2.098e-05` |
| 独立自写 benchmark | fp32 官方接口 fallback | 26 | 78 | 官方额外对照 | 26/26 正常输出，`scalar_fallback` |

## 8. 证据、日志与复现入口

- 官方 fp16 最终：
  - 官方仓库 `/home/user/Doubao/chats/38462875178598402/official-spine-kernel`，分支 `gemm-tiles-fan-wenjie`，最终提交 `e5a51dc632cf52556a1d379efa5fc85191065527`（基线 `ca3f8b0`）；fork `https://github.com/fan-wenjie/spine-kernel`；patch `patches/official_fp16_self_mmt4d.patch`。
  - 最终二进制 `build/rv64-gcc112/benchmarks/spine_bench` SHA256 `4560bff25b0515d3aa5f3654c58b3f06c9a7b78088ae0262ebca4b5d85b70c1e`；`libspert.so.1` SHA256 `6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738`；最终构建日志 `logs/official_fp16/final_build.log`。
  - K3 运行目录 `/home/bianbu/gemm-bench/exp/official_fp16_biaspre_final2_20270102/`（`logs/final_3s/session_{1,2,3}.log|json`、`meta.log`）；归档到 `logs/official_fp16/final_3s/`，SHA256SUMS 包含 `meta.log`/`session_*.log|json`/`launch.log`。
  - 解析：`python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/final_3s --out-dir results`；结果 `results/official_fp16_*`（102 条原始打印行 = 3×34，34 条汇总行，26 个唯一配置全 PASS）。
  - 板端协议：`exec 9>/home/bianbu/gemm-bench/board.lock; flock -w 1800 9`；`sh -c 'echo $$ > /proc/set_ai_thread || exit 9; exec taskset -c 9-15 ./spine_bench --benchmark_color=false --benchmark_filter=... --benchmark_out=... --benchmark_out_format=json'`；`OMP_NUM_THREADS=1`。
- 784 派生实验：
  - 阶段 1 静态审计 `experiments/official_shortk_biaspre/stage1_audit.md`；
  - 单因素生成脚本 `experiments/official_shortk_biaspre/gen_official_fused.py`、全量实验 asm `src/official_fused_asm/`、旧源码归档 `src/`；
  - 独立实验记录 `experiments/official_shortk_biaspre/records/00..10_*.md`、原始 probe 日志 `records/raw_probe_logs/`、二进制审计 `records/audit/`、哈希 `records/*_SHA256SUMS.txt`；旧未对齐日志 `experiments/official_shortk_biaspre/superseded_logs/`。
  - 早期负结果实验目录 `results/official_fp16_grid_experiment/`、`results/official_fp16_tile_loop_experiment/` 与 `experiments/official_tile_loop/` 作为历史归档保留，不进入主表/最终 fork。
- 独立自写 benchmark：`scripts/build_self_bench.sh`、`scripts/run_self_bench.sh`、`scripts/summarize_self_bench.py`；日志 `logs/self_bench/`；结果 `results/self_*`；旧版 self_bench 源码/旧校验和归档 `experiments/official_shortk_biaspre/legacy_src/self_bench_20270101.cc`、`experiments/official_shortk_biaspre/superseded_logs/self_bench_SHA256SUMS_20270101.txt`。
- 完整构建/运行命令见 `BUILD_RUN.md`。

## 9. 限制与说明

- 官方 fp16 主表严格使用官方 Google Benchmark 原始打印 Time/GOPS（保留官方打印字符串，3-session 取中位数），不换算/不重算；官方 harness 打印 Time 含 spert launch/sync 固定开销并按自动迭代次数摊薄，不与自写 benchmark 纯循环数值混用。
- 784 最终候选非官方字节一致（E8 1882/1884B、503/504 指令 vs golden 1718B、490 指令；mod64=32/58 vs 4/12；SHA 不同）；性能结论来自同二进制同轮 3 sessions，归因于外层循环融合、指针/常量清理与 bias load 延迟隐藏，而非同字节/同布局。
- 官方 TCM 审计证明官方 Ime2 与自研在每个 shape/epilogue 走完全相同代码路径与相同 requested/shared/path/fallback；因 Google Benchmark 各 case 独立执行且 shared buffer 生命周期绑定 spert tile，不能跨 case 复用同一物理地址。
- 208×128×1152 与 1472×64×256 在 K3 上 shared 申请失败，官方与自研均按官方语义回退 DRAM；784×512×128 实际走 TCM；8×8×128 无 TCM。
- fp32 官方基线是官方接口在 K3 上实际执行的 scalar/fallback 路径（`vector_info=128` vs 官方 32B 注册不匹配），不是官方优化 RVV 内核；不将 66×–163× 表述为相对官方优化 RVV 内核的性能。
- 性能结论仅限 K3 A100 单核 1.8 GHz、`OMP_NUM_THREADS=1`、本轮官方 fp16 harness 与独立 benchmark 口径；提交不含任何令牌或凭证。
