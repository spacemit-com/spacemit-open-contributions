# 00 二进制一致性硬审计与测量学基线

## 1. 用户要求与执行标准

每个派生候选均以官方最终编译产物 `_spe_hpgemm_impl_m16n32k8_bias_minmax` / `_hp_bias_minmax`
（实际被 `SPINE_FORCE_INLINE` 内联进 `ime2::spe_mmt4d_v2<...,136>` / `<...,192>`）的最终机器码字节为 golden，执行：

1. 抽取派生函数与官方函数的机器码字节序列，记录长度、指令数、函数字节 SHA256；
2. 记录函数链接地址、`addr mod 64`、所在 section（`.text`）、是否存在显式 `.p2align`；
3. 记录 ABI 参数寄存器、栈帧大小、spill/callee-saved 布局；
4. 区分“微内核指令字节一致”与“整二进制一致”：整可执行文件因符号名、链接顺序、地址不同不要求一致；
5. 若字节/对齐一致但性能不同，优先归因于链接地址/代码布局/I-cache/数据分配地址；若不字节一致，逐条列差异类别。

## 2. 最终二进制与 golden 符号

- 最终 clean 二进制：`build/rv64-gcc112/benchmarks/spine_bench`
  SHA256 `4560bff25b0515d3aa5f3654c58b3f06c9a7b78088ae0262ebca4b5d85b70c1e`。
- 运行库 `libspert.so.1` SHA256 `6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738`。
- 官方函数是 `SPINE_FORCE_INLINE` 内联体，无独立导出符号；下面 golden 地址/长度取其在最终二进制中的实际函数体区间（从 `spe_mmt4d_v2` 入口到 `ret`/尾部 jump）。

| 符号 | 链接地址 | mod 64 | 长度 B | 指令数 | 函数字节 SHA256 |
| --- | --- | ---: | ---: | ---: | --- |
| golden official ADD (`spe_mmt4d_v2<...,136>`) | 0x3f6b84 | 4 | 1718 | 490 | `a0a9258477c81e6d6b2031fb9b6d876037f4235b4f2d1c3b4b5ec42a500ec50e` |
| golden official HP (`spe_mmt4d_v2<...,192>`) | 0x3f814c | 12 | 1718 | 490 | `9e2dbc071ae1a9c128287d9a2177ac474550cfa8a6071ff558a77a91ebfb6e50` |
| 最终 E8 ADD `p2b_m16n32_official_shortk_biaspre_add` | 0xe47a0 | 32 | 1882 | 503 | `f0b738f65508cefcea96678d40a918db7db3b0b97f1c73569245e3605e59b104` |
| 最终 E8 HP `p2b_m16n32_official_shortk_biaspre_hp` | 0xe4efa | 58 | 1884 | 504 | `6f463ba0e8f92dba7c6043644c9572884b726af84cad0a551235c347a2fa91b8` |
| E6 fallback ADD `p2b_m16n32_official_micro_fused_ep_unroll_ptrs_add` | 0xe38f8 | 56 | 1876 | 502 | `72baac1d881f9ff993c1ef054ff187510a4f98c9bf87a648fc015c51845163d0` |
| E6 fallback HP `p2b_m16n32_official_micro_fused_ep_unroll_ptrs_hp` | 0xe404c | 12 | 1876 | 502 | `91043e8246d40688f10622e3f450dab2b0338dbfe300cc146279ac4e45a87277` |

原始审计输出：`records/audit/binary_audit.txt`、`binary_audit_all.txt`、`binary_audit_norm.txt`；
校验和 `records/binary_audit_SHA256SUMS.txt`。

## 3. 一致性结论（硬结论）

- **E8 与官方 golden 不是微内核指令字节一致**：ADD/HP 均比 golden 长 164/166 B，指令数多 13/14 条，函数字节 SHA256 均不同。
- E8 的对象文件 SHA：ADD `3feb0faf4a99e439...`、HP `7d4c20081d2d28f9...`；链接后与对象不同，是因为 E8 入口
  `bnez a2, <body>` 后的 `j <E6 fallback>` 指向另一个符号，属于链接重定位；E6 fallback 自身无外部重定位，
  对象与链接后字节一致（长度 1876、502 指令、SHA 相同）。
- **整二进制也不一致**：符号名、链接顺序、地址、section 内偏移均不同；不要求整可执行文件字节一致。
  官方与候选在最终验证中位于**同一个二进制、同一轮**（`spine_bench` SHA `4560bff...`）中交错测量，避免跨构建/跨链接布局比较。
- 无 `.p2align` 显式对齐指令：golden 函数 mod64=4/12，E8 mod64=32/58，E6 mod64=56/12；没有任何候选靠“对齐到 64B”取得优势。
  E8 最终胜出发生在不同 mod64 地址下，且同二进制同轮 3 sessions 稳定复现，因此不归因于偶然布局。

## 4. 与 golden 的逐条差异类别（非字节一致原因）

1. **C++ 内联外层差异**：官方 `spe_mmt4d_v2` 含 49×16 tile 双重循环、运行时 `M/N/K` 处理、
   `m/n/min` 计算、每 tile 指针重算、stack 参数加载与原位 fcvt/空指针检查（约 108 条指令非公共主体）；
   E8 是独立汇编函数，入口即有自定 ABI prologue（`addi sp,-128; sd s0..s11...`），tile 外层被融合/固定。
2. **ABI 与栈布局不同**：官方参数经 `a0-a7` + 调用栈 `128/144/152(sp)`，栈帧 `addi sp,-128`，保存 `s11@32(sp)`、`s8@56(sp)` 等；
   候选汇编 ABI 为 `a0=A, a1=B, a2=bias, a3=C, a4=cs, fa0=lo, fa1=hi`，同样的 128B 帧但保存
   `s0..s11@0..88(sp)`、`a1@96(sp)`、`a2@104(sp)`。
3. **tile/K 控制流固定化**：E2 删 M<16/LT store 分支；E3/E5 固定 `kc=16` 并完全展开（无 K-tail 分支/循环）；
   E4 删 epilogue 冗余 `vsetvli`；静态指令数反而增加（展开），动态分支/循环指令减少。
4. **指针/常量清理**：E6 把 4096/8192/16384/128/64 等常量与外层地址推进改为寄存器保存/递增，减少每 tile 重复 `lui/add`。
5. **bias load 提前（E7/E8 核心）**：E7 删除每 tile 的 bias-null 分支，并把 bias load 提前到 pack 释放寄存器之后：
   ADD 在 `smt.vpack.vv v16,v0,v2,3` 后立即 `vle32.v v0,(a3)`；HP 在最后 `smt.vpack.vv v30,v13,v15,3` 后、
   16 条 `vfnvct` 前 `vle16.v v0,(a3)`；E8 只在入口加 `bnez a2`，`bias==NULL` 时 tail-jump 到 E6 保留官方 null-bias 语义。
6. **归一化指令流匹配度**：把分支目标/地址归一化后，E0 独立抽取函数 403 条/1474B 与 E1 441 条/1562B 对 golden 490 条
   均有 382 条连续公共指令（ratio 0.780）；E2/E4 因删除 M16 分支/块/冗余 vsetvli 降到 238/219；E5/E6/E7/E8 固定 kc16 完全展开后
   连续 LCS 仅 80/490（0.163），但仍保持官方主体算术顺序/寄存器 packing 与 epilogue 语义。
7. **结论**：E8 的性能差异不能归因于“同字节/同布局”；它来自外层循环消除、固定满 tile 控制流、指针常量清理与 bias load 延迟隐藏。
   E1/E0 公共主体连续匹配证明派生 fidelity；E8 与 golden 的差异已被逐项列明并可审查。

## 5. 测量学与公平测量方法

- **输出 buffer 对齐**：早期输出 buffer 仅 16B 对齐且 `mod64==16` 时，VLEN=1024 的 512-bit store 逐行跨 cache line，
  可导致约 2× 慢；最终 benchmark harness 对官方与候选统一使用 `AlignedBuf<T>`（64B 对齐），双方同条件。
- **线程绑核**：`taskset -c 8` 会让 Google Benchmark 主线程与 spert worker（固定 CPU8）同核竞争；最终启动协议为
  `echo $$ > /proc/set_ai_thread`（允许 8-15）后 `taskset -c 9-15` 跑主线程，`OMP_NUM_THREADS=1`，让 spert worker 独占 CPU8。
- **同二进制同轮**：官方 golden、E8、E6 fallback 与既有候选都在同一个最终 `spine_bench` 二进制、同一 3-session 运行中交替/顺序执行；
  单因素探针（probe2..probe12）也是同二进制同轮、5 warm-up + 80 rounds，记录 `PAIR_VERIFY`、`PAIR_STAT` 与正反轮次；
  不比较不同构建/不同链接布局的孤立快值。
- **官方打印值口径**：最终验收直接取官方 Google Benchmark 控制台打印的 `Time` 字符串与 `GOPS=.../s`，3-session 取中位数，
  不换算单位、不按 `2MNK/time` 重算；原始日志 `logs/official_fp16/final_3s/session_*.log|json`，哈希见 `logs/official_fp16/SHA256SUMS`。
- **最终日志完整性**：最终 3 sessions 每个 session 34 条官方打印行（官方 Ime2 8 + 4 候选 26）；每 session 154 条 `SELF_VERIFY` 行，
  3 sessions 共 462 条，去重 26 个唯一自研配置全部 PASS；TCM 审计全一致。
- **旧日志处理**：旧未对齐/`taskset -c 8` 运行日志已归档到 `experiments/official_shortk_biaspre/superseded_logs/official_fp16_final_3s_unaligned_20270101/`，
  不进入最终 README/REPORT 主表。
