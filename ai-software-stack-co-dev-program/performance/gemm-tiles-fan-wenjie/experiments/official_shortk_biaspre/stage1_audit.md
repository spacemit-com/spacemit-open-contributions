# 784×512×128 官方 K3 fp16 GEMM 内核阶段 1 只读静态瓶颈拆解

> 范围：仅基于官方源码、已提供的旧实验反汇编、benchmark 日志/CSV 与归档报告做静态分析。未执行板端 SSH、编译、计时、性能实验或仓库写入。
>
> 执行时间：2027-01-02。分析对象是 K3 A100、CPU8、`1800000 kHz`、单核 `OMP_NUM_THREADS=1` 口径下的 `spe_mmt4d_v2` fp16 路径。

## 0. 核心结论

1. **784×512×128 是全满 tile 形状**：`M=784=49×16`、`N=512=16×32`、`K=128=16×8`，共 **784 个 16×32×8 宏块**；没有 M/N/K 边界尾块。每 tile 的确定性主指令流为：
   - `128` 条 `smt.vfwmadot`；
   - `96` 条 `vle16.v`；
   - `16` 条 `vse16.v`；
   - `16` 条 pack、`16` 条 bias add、`16` 条 fp32→fp16 convert、`16` 条 min、`16` 条 max；
   - ADD 路径另加 `1` 条 `vle32.v`，HP 路径为 `1` 条 `vle16.v`；
   - 动态 `vsetvli` 约 `5` 条/tile（INIT 2 条、POST/bias/clip 3 条）。

2. **官方旧实验二进制中的单 tile 动态指令数约 480–485 条**：其中 INIT 约 11 条、COMPUTE 约 331 条、POST 约 86 条、STORE 约 32 条，外层 N/M 指针与循环约 20–25 条。指令条数占比约为：COMPUTE 68%、POST 18%、STORE 7%、INIT 2%、tile 外层 5%。**这是指令发射/执行条数占比，不是周期占比**；向量指令吞吐、load latency、分支预测和 I-cache 均无法仅由静态计数确定。

3. **官方 benchmark 报告的每 tile 墙钟时间约为 0.99–1.30 µs**，对应 1.8 GHz 下约 **1778–2333 cycles/tile**，但不同二进制/日志批之间差异很大：
   - 最终 `eff8eee2…` 批：ADD 中位数 `774394 ns`、HP `884549 ns`；
   - `89497b…` grid 实验批：ADD `778901 ns`、HP `905706 ns`；
   - `f28fffd6…` tile-loop 实验批：官方 ADD `1016337 ns`、HP `924644 ns`。
   因此，不能把 `774–1016 µs` 的差异简单解释为“宏调用方式不同”或“外层循环更少”。

4. **官方内核已经把主要工作放在 IME2 点积和向量访存上**：`v0–v15` 用于 A/B 预取与流水，`v16–v31` 作为 16 个 fp32 累加器；K=16 时每个累加器形成 16 次串行更新链，但 16 个累加器之间可交错。全满形状无尾块、A/B 共 `331776 B` 位于 TCM、输出连续写回，这些条件共同使官方实现很难靠“融合外层循环”获得稳定收益。

5. **已归档的 grid/tile 候选与官方主指令流同源，不是另一种算术内核**。静态差异主要在：
   - 官方函数保留完整 C++ 参数/stride/epilogue 状态和大量栈访问；
   - grid 把 M/N 外层循环放进单个 inline asm，保存 `s1–s11`；
   - tile-loop 源码通过 `SPINE_FORCE_INLINE` 调用官方微内核，反汇编中没有逐 tile `jal`，而是把 C++ 外层循环内联进同一函数；
   - `kc16_ep` 展开 K 循环、删除 K 尾分支和部分 `vsetvli`，但静态指令数反而增大；
   - 代码尺寸、入口对齐、函数排布、benchmark case 数量和二进制布局均发生变化。旧实验中这些改动的收益均落在 session 波动或代码布局敏感性范围内。

6. **下一阶段最值得先做的不是继续改算术，而是受控测量**：
   - 同一二进制内随机交替的官方整 GEMM、noinline 官方微内核、inline 简化外层三个 A/B；
   - 只改变入口/section 对齐与链接布局的采样；
   - 用 `rdcycle/rdinstret` 或 NDK perf 做阶段级计数；
   - 对 bias、clip、store、K 分支、tile 顺序、外层地址生成分别做单因素 ablation。
   这些实验均需先取得执行批准；本阶段不修改源码、不编译、不跑板端。

---

## 1. 证据边界与当前工作区状态

### 1.1 主要证据

- 官方仓库：`/home/user/Doubao/chats/38462875178598402/official-spine-kernel`
  - `git rev-parse HEAD`：`5398fea41156dfd9ea5f40f2b3493881cea0fa88`
  - 已提交源码：
    - `src/ime2/spe_mmt4d_v2.cc`
    - `src/ime2/inner-kernel/spe_mmt4d_inner_kernel.h`
    - `src/ime2/micro-kernel/spe_mmt4d_asm.h`
    - `benchmarks/kernels/bench_mmt4d_f16f16.cc`
    - `benchmarks/kernels/self_mmt4d_f16_m16n32_shortk_official_grid.cc`
- 旧二进制反汇编：
  - `/tmp/off_add.s`：`89497b…` 实验二进制中的官方 ADD，符号地址 `0x3ffbf4`，报告记录大小 `1718 B`。
  - `/tmp/off_hp.s`：同批官方 HP，地址 `0x4011bc`，大小 `1718 B`。
  - `/tmp/grid_add_v1.s`：`p2b_m16n32_shortk_official_grid_add`，入口 `0xe9fe8`，报告大小 `1564 B`。
  - `/tmp/grid_add_v3.s`：实际符号为 `p2b_m16n32_shortk_official_grid_kc16_ep_add`，入口 `0xebc70`，报告大小 `1890 B`。
  - `/tmp/official_tile_add.s`：实际是 `p2b_m16n32_shortk_official_tile_loop_add`，入口 `0xf3900`，报告大小 `1552 B`；**不是官方函数反汇编**。
- 历史报告：
  - `ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie/REPORT.md` §3.4、§3.5、§6、§7。
- 日志/结果：
  - `logs/official_fp16/final_3s/`、`results/official_fp16_summary.csv`
  - `logs/official_fp16/experiment_official_macro_grid/final_3s/`、`results/official_fp16_grid_experiment/`
  - `logs/official_fp16/experiment_official_tile_loop/final_3s/`、`results/official_fp16_tile_loop_experiment/`
- tile-loop 归档源码与补丁：
  - `experiments/official_tile_loop/self_mmt4d_f16_m16n32_shortk_official_tile.cc`
  - `patches/experiment_official_tile_loop.patch`

### 1.2 工作区状态说明

只读检查时，官方仓库 HEAD 虽为 `5398fea`，但当前工作区并非完全干净：

- 已修改：`benchmarks/kernels/bench_mmt4d_f16f16.cc`
- 未跟踪：
  - `benchmarks/kernels/self_mmt4d_f16_m16n32_shortk_official_micro_extract.cc`
  - `benchmarks/kernels/self_mmt4d_f16_official_micro_extract_add.s`
  - `benchmarks/kernels/self_mmt4d_f16_official_micro_extract_hp.s`

这些未跟踪文件看起来是“官方汇编原样抽出为独立函数”的后续尝试。本审计只把它们作为当前源码现状和实验设计输入；**没有把它们视为已板端验证、已提交或与 `/tmp` 旧二进制完全相同的产物**。

### 1.3 静态分析的限制

- `/tmp/off_add.s`、`/tmp/off_hp.s` 来自旧实验二进制 `89497b…`，不是最终主结果二进制 `eff8eee2…`。
- 最终 `eff8eee2…` 的函数级反汇编未提供，因此最终日志对应的精确寄存器分配、栈帧和代码布局不能由本阶段证明。
- 静态指令数、循环次数和地址步长可由源码/反汇编确定；实际周期、IPC、load latency、I-cache miss、TCM 带宽和 spert 同步开销不能由静态分析确定。

---

## 2. 784×512×128 的尺寸、布局和 TCM 路径

### 2.1 分块与循环次数

| 维度 | 数值 | 推导 |
| --- | ---: | --- |
| M | 784 | `49×16` |
| N | 512 | `16×32` |
| K | 128 | `16×8` |
| 宏块/tile 数 | 784 | `49×16` |
| 每 tile 输出 | 16×32 fp16 | `1024 B` |
| 每 tile A 逻辑字节 | `16×128×2=4096 B` | K 方向全量 |
| 每 tile B 逻辑字节 | `32×128×2=8192 B` | K 方向全量 |
| A packed 总量 | `784×128×2=200704 B` | 与 TCM 审计一致 |
| B packed 总量 | `512×128×2=131072 B` | 与 TCM 审计一致 |
| C fp16 总量 | `784×512×2=802816 B` | 输出不复制进 TCM |
| A/B TCM 申请量 | `331776 B` | `200704+131072`，`path=tcm` |

官方 benchmark 的步长：

- A M-tile 步长：`4096 B`。
- B N-tile 步长：`8192 B`。
- C N-tile 步长：`64 B`。
- C M-tile 步长：`16384 B`。
- C 行 stride `cs`：`1024 B`。
- ADD bias 每 N tile 步进 `128 B`（32 个 fp32），一个 M 行的 N 方向 bias 跨度 `2048 B`。
- HP bias 每 N tile 步进 `64 B`（32 个 fp16），一个 M 行的 N 方向 bias 跨度 `1024 B`。

### 2.2 TCM 与计时边界

`run_with_bench_inputs()` 的行为是：

1. 创建 spert stream/backend；
2. 在一次 `stream.launch` 的 tile 内申请 `331776 B` shared memory；
3. 把 A/B 从 host 输入 `memcpy` 到 TCM；
4. 调用一次 `run(a,b)`；
5. `run()` 内部先做一次 warmup，再进入 Google Benchmark 计时循环；
6. 计时结束后释放 shared buffer，`future.sync()` 在 `run` 返回之后。

因此：

- **TCM 拷贝和 shared allocation 不在 Google Benchmark 的逐次 kernel 计时循环内**，但仍属于每次 benchmark case 的整体执行。
- 每个 Google Benchmark case 独立申请/释放 TCM，不能跨 case 复用物理地址。
- 784 形状在主结果、grid 实验、tile-loop 实验中均为：
  `requested_bytes=331776`、`shared_bytes=331776`、`path=tcm`、`fallback=none`。
- 反汇编中没有单独的“TCM 指令”；TCM 是运行时内存分配和地址属性。静态分析只能确认 A/B 指针进入 shared buffer，不能确认实际 TCM 带宽、bank conflict、cache 行为或地址翻译开销。
- C 输出仍写入原始输出张量，未进入 A/B shared buffer。

---

## 3. 官方 `spe_mmt4d_v2` 的静态指令拆解

以下静态计数来自 `/tmp/off_add.s`，并与 `spe_mmt4d_asm.h`、`spe_mmt4d_inner_kernel.h` 对照。HP 同构，差异在 bias 宽度、convert 与 bias 的先后顺序及少量 `vsetvli` 立即数。

### 3.1 函数级静态指令总数

| 指标 | ADD | HP |
| --- | ---: | ---: |
| 反汇编指令总数 | 490 | 490 |
| 报告函数大小 | 1718 B | 1718 B |
| `vsetvli` | 6 | 6 |
| `smt.vfwmadot` 静态条数 | 72 | 72 |
| `vle16.v` 静态条数 | 54 | 55 |
| `vle32.v` | 1 | 0 |
| `vse16.v` | 32 | 32 |
| `smt.vpack.vv` | 16 | 16 |
| `vfadd.vv` | 16 | 16 |
| `vfncvt.f.f.w` | 16 | 16 |
| `vfmin.vf` | 16 | 16 |
| `vfmax.vf` | 16 | 16 |
| 向量类指令合计 | 245 | 245 |
| 标量类指令合计 | 245 | 245 |

分支静态计数（ADD）：

- `blez`：20
- `bnez`：4
- `beqz`：1
- `bge`：3
- `blt`：1
- `j`：5

这些静态分支包含 K 尾循环、M 尾 store、N/M 外层循环和异常退出路径。**对 784×512×128 全满形状，K 尾 `KC1` 循环、M<16 的 LT store 路径以及 M/N 边界分支不会按冷路径执行**，但编译器仍会保留它们，因此静态总条数不能直接作为每 tile 动态条数。

### 3.2 按 INIT / COMPUTE / POST / STORE / 外层拆分

以下地址范围基于 ADD 反汇编标签和指令地址；字节数为地址区间跨度，包含标签和压缩指令造成的地址间隔。

| 阶段 | 地址范围 | 静态字节 | 静态指令 | 向量 | 标量 | 全满 tile 动态执行估计 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 函数 prologue/参数保存 | `0x3ffbf4–0x3ffca0` | 172 | 64 | 0 | 64 | 整个 GEMM 一次，不按 tile 重复 |
| INIT | `0x3ffca0–0x3ffcc8` | 40 | 11 | 4 | 7 | 11 |
| COMPUTE 主干、预取、K 循环和 K 尾检查 | `0x3ffcc8–0x3fffba` | 754 | 190 | 127 | 63 | 约 331 |
| POST：unpack、bias、convert、min/max | `0x3fffba–0x400110` | 342 | 86 | 84 | 2 | 86 |
| STORE 分支 + LT16 冷路径 | `0x400110–0x4001d4` | 196 | 64 | 16 | 48 | 仅初始 `bnez`；LT16 不执行 |
| STORE M16 紧凑路径 | `0x4001d4–0x400232` | 94 | 31 | 16 | 15 | 31；另加 store 前分支约 1 |
| N/M 外层、指针恢复、epilogue | `0x400232–0x4002a8` | 118 | 43 | 0 | 43 | 每 tile 约 20–25 条，M 行末额外有一次行切换 |

注意：

- 上表的 COMPUTE 静态 190 条包含 K 循环体一次、`E2/E3/E4` 收尾、`KC1` 尾循环和分支；全满 K=16 时主 4-K 循环执行 3 次，随后执行 `E2/E3/E4` 收尾。
- 全满 M=16 时，store 走 `STORE_M16` 紧凑路径：16 条 `vse16.v` 与 15 条行地址递增；M<16 的逐行 `addi/blez` 冷路径不执行。
- POST 的 86 条中，向量指令 84 条、标量指令 2 条（`beqz` 和 `srli`）。这是指令条数口径，不代表这些向量指令的延迟或吞吐相同。

### 3.3 每 tile 动态指令计数

对 K=16、M=16、N=32、bias 非空、min/max 存在的主路径，可由宏展开和循环次数得到：

#### INIT：11 条

- `vsetvli e32,m8`：1
- `vxor.vv`：2
- `vsetvli e16,m1`：1
- A/B 指针初始化：6 条 `addi`/`mv`
- `srli t2,a7,2`：1

合计：向量 4、标量 7。

#### COMPUTE：约 331 条

K=16 时：

- `smt.vfwmadot`：`16×8=128` 条；
- `vle16.v`：96 条；
- 与 load 配套的指针 `addi`：96 条；
- K 循环控制和尾检查：约 11 条；
- 其中 `vsetvli` 在 INIT 已配置，K 尾 `KC1` 内的 `vsetvli` 对 `kc%4=0` 不执行。

因此 COMPUTE 约为：

- 向量：`128+96=224`；
- 标量：`96` 条指针递增 + 约 `11` 条循环/分支控制 = `107`；
- 合计约 **331 条**。

#### POST：86 条

ADD 路径：

- 1 条 `vsetvli e32,m1`；
- 16 条 `smt.vpack.vv`；
- 1 条 bias 空指针 `beqz`；
- bias 非空时：1 条 `vsetvli e32,m1`、1 条 `vle32.v`、16 条 `vfadd.vv`；
- clip：1 条 `vsetvli e16,mf2`、1 条 `srli`、16 条 `vfncvt.f.f.w`、16 条 `vfmin.vf`、16 条 `vfmax.vf`。

合计 **86 条**，其中向量 84、标量 2。

HP 路径的动态指令数同样约 86 条，但：

- bias 为 `vle16.v`；
- `vfncvt` 发生在 bias add 之前；
- `vsetvli e16,mf2` 的位置和立即数顺序不同。

因此“HP 比 ADD 慢”不能由指令总数解释，见 §5.3。

#### STORE：约 32–33 条

- 1 条 store 选择分支；
- 16 条 `vse16.v`；
- 15 条 `add` 行指针递增；
- 末尾跳转/外层衔接约 1 条。

#### tile 外层：约 20–25 条标量

官方 C++ 外层在每 N tile 后执行：

- N 计数、输出指针 `+64 B`；
- N 边界判断；
- 计算 N 块号、剩余列数、B/bias/输出偏移；
- B stride 乘法、bias 指针加载和非空判断；
- 对 min/max 做 `flw` + `fcvt.h.s`；
- 跳回下一个 tile 的 INIT。

N 行末还会进入 M 切换：保存/恢复当前 M 偏移、A 指针、输出行指针、M 计数和外层分支。M 切换每 16 个 N tile 才发生一次，因此摊到每 tile 约 1 条多一点。

按 N 内普通 tile 与行末 tile 的控制流估算，**每 tile 外层约 20–25 条标量指令**；该范围依赖分支是否命中、bias 是否为空以及编译器是否复用寄存器，不能作为精确 perf 计数。

#### 每 tile 合计

- INIT 11；
- COMPUTE 约 331；
- POST 86；
- STORE 约 32；
- 外层约 20–25。

合计约 **480–485 条动态指令/tile**。

其中：

- 向量约 `328` 条（INIT 4 + COMPUTE 224 + POST 84 + STORE 16）；
- 标量约 `152–157` 条。

指令条数占比的近似值：

| 阶段 | 动态指令占比 |
| --- | ---: |
| COMPUTE | 约 68% |
| POST | 约 18% |
| STORE | 约 7% |
| tile 外层 | 约 5% |
| INIT | 约 2% |

这只是“指令条数”的静态份额，不代表周期份额。

### 3.4 全 GEMM 指令规模

784 个 tile 相乘，确定性的主指令规模约为：

| 指令 | 每 tile | 全 GEMM |
| --- | ---: | ---: |
| `smt.vfwmadot` | 128 | 100352 |
| `vle16.v` | 96 | 75264 |
| `vse16.v` | 16 | 12544 |
| `smt.vpack.vv` | 16 | 12544 |
| `vfadd.vv` | 16 | 12544 |
| `vfncvt.f.f.w` | 16 | 12544 |
| `vfmin.vf` | 16 | 12544 |
| `vfmax.vf` | 16 | 12544 |
| `vle32.v`（仅 ADD bias） | 1 | 784 |
| `vle16.v` bias（仅 HP） | 1 | 784 |
| 动态 `vsetvli` | 约 5 | 约 3920 |

含地址递增、循环和外层标量后，全 GEMM 动态指令总量约 **37.7 万条量级**（`480–485×784`），不含函数 prologue/epilogue 和首次 M/N 初始化。

---

## 4. 寄存器分配、依赖链与冲突

### 4.1 源码级逻辑分配

官方内联汇编的输入约束和宏约定为：

- `_A0 = a1`：A 第一行/第一组指针；
- `_A1 = a2`：A 第二行/第二组指针；
- `_B0 = s1`、`_B1 = s2`、`_B2 = s3`、`_B3 = s4`：B 的四个列组指针；
- `_TMP_VL = t0`：向量长度配置；
- `_TMP_KC = t2`：K 循环计数；
- C/输出指针、`cs`、`m`、`n`、`kc`、bias、min/max 由编译器按 C ABI 和内联约束分配。

`spe_mmt4d_v2` 函数级反汇编中可观察到：

- A 基础指针和 stride 位于 `a0/a1/a4/t6` 等；
- B 基础/当前指针涉及 `a4/s9/s10`；
- C 当前指针为 `t1`，保存的 C 行基址为 `t5`；
- bias 指针为 `a3/s7`；
- M/N 外层状态主要在 `s0,s5,s6,s7,s8,s9,s10,s11`；
- min/max 从 epilogue 参数结构读取到 `fa4/fa5`，并在每个 tile 的外层路径执行 `flw` 和 `fcvt.h.s`；
- `t2` 先作为 `kc/4` 计数，POST 中又被 `srli t2,m,4` 覆盖为 M 块计数；K 循环结束后无需保留旧值。

### 4.2 向量寄存器

- `v0–v5`：A 的当前/预取数据；
- `v8–v14`：B 的当前/预取数据；
- `v15`：B 的额外预取槽；
- `v16–v31`：16 个 fp32 累加器；
- POST 中 `v0–v15` 被 unpack 结果复用，bias 加载到 `v0`，最终 clip/store 仍使用 `v16–v31`。

这是完整的 32 个向量寄存器占用，没有观察到累加器向栈溢出。

### 4.3 关键依赖链

1. **累加器 RAW/WAR 链**

   每条 `smt.vfwmadot vD, vA, vB` 都读旧 `vD` 并写新 `vD`。K=16 时，每个累加器对同一寄存器形成 16 次顺序更新。理论上单个累加器的延迟链长度为 16，但编译器把 16 个不同累加器、A/B load 和其他点积交错安排，因此实际关键路径取决于 IME2 指令延迟、发射宽度和寄存器重命名/调度能力。静态无法给出每个 dot 的 latency。

2. **A/B 预取寄存器的生命期**

   `M1` 计算 `v0/v1` 与 `v8–v11`，同时加载下一组 A 到 `v6/v7`、B 到 `v15/v8–v10`；`M2` 再消费 `v2/v3/v12–v15`，并把下一组 A 写回 `v0/v1`。

   这是软件流水：load 目标寄存器必须等旧操作数消费后才能覆盖。若 load latency 大于 dot 可隐藏的窗口，或者向量 load 发射端口竞争，就会出现等待；但静态不能确认是否实际 stall。

3. **`t2` 复用与分支条件**

   `t2` 在 K 循环中同时承担递减和 `blez/bnez` 判断，在 POST 后被改写为 M 块数。K 尾分支、store 分支和外层循环都依赖该寄存器；编译器已将不同阶段的控制流分开，但分支预测失败代价仍需 perf 或板端计数确认。

4. **标量外层状态与栈访问**

   官方函数保存 `s0–s11` 等 callee-saved 寄存器，并把部分 A/B/C/stride/epilogue 参数暂存到栈。反汇编中有 17 条 `sd` 和 28 条 `ld` 类指令，其中包含函数入口/出口的寄存器保存恢复，也包含外层循环对参数结构的重复读取。

   这是“每 tile 外层开销”的静态来源之一，但多数栈访问位于函数入口、M 行切换或 epilogue 参数读取；是否成为真实瓶颈取决于 cache 命中、地址生成和乱序执行，不能仅凭 ld 条数判定。

---

## 5. 时间、周期与可验证假设

### 5.1 各批日志的基线数值和布局差异

所有时间均为 Google Benchmark 原始打印的每次 invocation `real_time`，单位 ns；GOPS 为日志原始 counter。周期按 `1.8 GHz` 换算：`cycles = ns × 1.8 / 1000`。

| 日志批/二进制 | epilogue | 3-session 中位数 | 单 tile 时间 | 单 tile 周期 | 原始 GOPS | 三个 session 原始值 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `final_3s` / `eff8eee2…` | ADD | **774394 ns** | 987.8 ns | **1778.0** | 132.698 | 769486 / 774722 / 774394 |
| `final_3s` / `eff8eee2…` | HP | **884549 ns** | 1128.3 ns | **2030.9** | 116.173 | 884549 / 917021 / 873924 |
| grid 实验 / `89497b…` | ADD | **778901 ns** | 993.5 ns | **1788.3** | 131.930 | 1003134 / 778901 / 776424 |
| grid 实验 / `89497b…` | HP | **905706 ns** | 1155.2 ns | **2079.4** | 113.459 | 864099 / 905706 / 931964 |
| tile-loop 实验 / `f28fffd6…` | ADD | **1016337 ns** | 1296.4 ns | **2333.4** | 101.109 | 1040192 / 1016337 / 986356 |
| tile-loop 实验 / `f28fffd6…` | HP | **924644 ns** | 1179.4 ns | **2122.9** | 111.135 | 941134 / 922661 / 924644 |

同批 `f28fffd6…` 中，tile-loop 候选的报告中位数为：

| 候选 | ADD | HP |
| --- | ---: | ---: |
| `official_tile_loop` 基础版 | 1234607 ns / 83.2333 GOPS | 1216680 ns / 84.4597 GOPS |
| `official_tile_loop_aligned64` | 1237911 ns / 83.0112 GOPS | 1223480 ns / 83.9903 GOPS |
| `official_tile_loop_nouter` | 1179095 ns / 87.152 GOPS | 1156811 ns / 88.8308 GOPS |

布局和实验范围差异：

- **final 批**：每 session 42 个打印用例，二进制 `eff8eee2…`，包含官方 IME2、多个自研候选；主表使用该批。
- **grid 批**：每 session 58 个打印用例，二进制 `89497b…`，包含官方 IME2、grid/kc16/kc16_ep 等；`/tmp/off_add.s`、`/tmp/off_hp.s` 来自该二进制。
- **tile-loop 批**：每 session 82 个打印用例，二进制 `f28fffd6…`，包含官方 IME2、tile-loop/aligned/nouter；官方函数在该二进制中的布局与 `89497b…` 不同。
- 三批的 Google Benchmark 自动迭代次数不同。例如 final 批 784 ADD 的迭代数约为 894/878/887，grid 批约为 745/916/874，tile 批约为 766/804/771。迭代次数本身不能用于扣除固定开销，只能说明 benchmark 收敛到的时间样本不同。
- grid session 1 的官方 ADD 为 `1003134 ns`，而另外两个 session 为 `778901/776424 ns`；tile 批三个 session 也整体高于 final/grid。单次进程、单次代码布局或后台状态可能产生明显离群值，不能把一个二进制内的单次快值当作稳定优化。

### 5.2 可验证的周期假设

以下是静态可给出的边界，不是实测阶段周期：

1. **指令发射数下界**

   若保守假设每条动态指令至少占用 1 个发射周期且无任何停顿，则每 tile 约 `480–485 cycles` 的指令发射下界。相对 final ADD 实测约 `1778 cycles/tile`，约为 27%；相对 HP 约 `2031 cycles/tile`，约为 24%。

   这个下界没有考虑：

   - `smt.vfwmadot` 的实际吞吐/延迟；
   - 向量 load/store 端口和 TCM 带宽；
   - 标量与向量是否可双发射；
   - 分支、I-cache、D-cache、TLB 和地址生成停顿。

   因此它只能说明“指令条数不可能解释全部墙钟时间”，不能反推出真实 CPI。

2. **整 GEMM 墙钟口径**

   报告的 `774394 ns` 是 Google Benchmark 每次 invocation 的 wall time。`run_with_bench_inputs` 中 TCM 拷贝和 spert launch 在计时循环外，但 backend 内部是否逐次同步、计时是否覆盖设备排队/完成，需要结合 `perf`、spert 日志和纯循环 `rdcycle` 确认。

   不能严格声称“纯 kernel 一定小于 774394 ns”，除非证明 benchmark 计时与设备执行的同步关系；但在当前代码结构下，TCM 拷贝本身不计入循环内耗时。

3. **逻辑访存规模**

   若每个 tile 的 A/B 元素在该 tile 内被完整读取一次，则全 GEMM 逻辑读量约为：

   - A：`784×4096=3.211 MB`；
   - B：`784×8192=6.423 MB`；
   - C 写：`0.803 MB`；
   - 合计约 `10.44 MB`。

   但 B 实际在 49 个 M 行中重复使用，A 在 16 个 N tile 中重复使用；唯一 A/B 数据量是 `331776 B`。TCM 带宽、重复访问命中、向量 load 的实际字节宽度和 cache line 行为均未知，不能用该逻辑字节数直接算带宽上限。

4. **dot 时间分摊（非延迟测量）**

   若把整个 final ADD 墙钟均摊到 128 条 dot，约为：

   \[
   1778/128 \approx 13.9 \text{ cycles/dot}
   \]

   这只是“总时间/点积条数”的会计分摊，**不是单条 `smt.vfwmadot` 的延迟或吞吐**，因为同一时间还包含 load、地址递增、pack、bias、convert、clip、store 和外层循环。

### 5.3 哪些固定开销可能可观，哪些更像噪声

可能可观、值得用计数器验证的固定项：

- **每 tile 外层地址生成和 epilogue 参数读取**：约 20–25 条标量指令，占动态指令约 5%；官方路径还包含 `flw`/`fcvt.h.s` 和重复 stride/bias 计算。
- **POST/bias/clip**：86 条指令，约 18%；虽然多为向量指令，但存在 fp32→fp16 转换、bias 加载、min/max 和向量配置切换。
- **STORE**：32 条左右，约 7%，且输出写回是唯一的大体积 C 数据流量。
- **K 循环控制和指针递增**：COMPUTE 中标量约 107 条，其中 96 条是 load 后地址递增；这些指令可能与向量 load 竞争发射/地址端口。
- **代码布局和 I-cache/frontend**：旧诊断中同一机器码、不同构建/布局曾出现约 `586 µs` 与 `1028 µs` 的差异；这是强信号，但当时的临时打印/构建差异没有被严格隔离，只能作为待复现假设。

更像噪声或不能归因的项：

- **函数 prologue/epilogue 和首次参数初始化**：整个 GEMM 只执行一次，摊到 784 tile 可忽略；除非其栈访问造成长期 cache 污染，否则不是主因。
- **单个 session 的首跑离群**：如 grid session 1 的 `1003134 ns`，与另外两个 session 相差约 28–29%；没有同轮交替和硬件计数器时，不应据此判断算法回退。
- **aligned64 的单次中位数差异**：ADD `1237911` 对 `1234607` 约 +0.26%，HP `1223480` 对 `1216680` 约 +0.55%，不足以证明对齐无效或有效；而且 `aligned(64)` 改变了函数顺序和后续代码布局，不是纯粹的入口对齐单因素。
- **“grid 比官方慢 21%/29%”的跨二进制结论**：grid 批与 final 批的二进制、case 数量、代码排布和自动迭代数不同；即使在同一 `89497b…` 批内，官方与候选也分别是不同 benchmark case 和独立 TCM 生命周期。旧报告已如实将其作为负结果，但不能把差距唯一归因于外层循环。

### 5.4 HP 为什么稳定慢于 ADD：静态无法闭环

`89497b…` 批中 HP 比 ADD 高约：

- 官方：`905706/778901-1≈16.3%`；
- final 批：`884549/774394-1≈14.2%`。

但静态对比显示：

- 两者都有 72 条静态 dot、16 条 pack/add/convert/min/max；
- ADD bias 是 `vle32.v`，HP 是 `vle16.v`；
- ADD 顺序是 fp32 bias add 后再 convert；HP 是先 convert 再 fp16 bias add；
- 动态指令总数和分支结构基本相同。

可能原因包括 fp16 向量 add/convert 的吞吐或延迟差异、向量长度配置切换、bias 数据布局/地址、编译器调度差异或运行时噪声；**没有 perf/rdcycle/分阶段 ablation 前，不能指定唯一根因**。

---

## 6. 与 grid、tile-loop 候选的指令级差异

### 6.1 静态总览

| 函数/来源 | 入口 | 报告大小 | 静态指令 | `vsetvli` | dot | vle16 | vle32 | vse16 | 保存的标量寄存器 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 官方 ADD `spe_mmt4d_v2` | `0x3ffbf4` | 1718 B | 490 | 6 | 72 | 54 | 1 | 32 | 12 个 callee-saved + 参数/临时栈槽；17 sd/28 ld |
| grid v1 `official_grid_add` | `0xe9fe8` | 1564 B | 441 | 6 | 72 | 54 | 1 | 32 | `s1–s11`，11 sd/11 ld |
| grid v3 `official_grid_kc16_ep_add` | `0xebc70` | 1890 B | 506 | 4 | 128 | 96 | 1 | 16 | `s1–s11`，11 sd/11 ld |
| tile-loop `official_tile_loop_add` | `0xf3900` | 1552 B | 435 | 6 | 72 | 54 | 1 | 32 | `s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,s10`，11 sd/11 ld |
| 当前未跟踪 extracted ADD 汇编 | 无地址 | 源文件 23443 B | 403 条源码指令 | 6 | 72 | 54 | 1 | 32 | `s1–s4`，4 sd/4 ld |

说明：

- `/tmp/grid_add_v3.s` 是 `kc16_ep`，不是普通 `kc16`；普通 `kc16` 的单独反汇编未在 `/tmp` 中提供，只能依据 `self_mmt4d_f16_m16n32_shortk_official_grid.cc` 的宏展开和旧报告描述。
- extracted 汇编由源码文本计数，不包含 objdump 地址；其 403 条是手工抽出的微内核体，不含 C++ 外层循环。
- grid v1 与 tile-loop 的向量静态指令数与官方基本同源；差异主要在标量外层、栈访问、分支和代码布局。

### 6.2 循环结构差异

#### 官方 `spe_mmt4d_v2`

- 外层是 C++ M/N 循环，`M=784,N=512`，运行时计算 `mr/nr=min(...)`、stride、bias、输出偏移和 epilogue 参数。
- K 方向使用官方 4-K 宏：
  - `INIT` 计算 `kc/4`；
  - `PRELOAD` 预取；
  - 主循环执行 `M1..M4`；
  - 退出后执行 `E2/E3/E4`；
  - 若 `kc%4!=0`，还有 `KC1` 尾循环。
- STORE 保留 M16 紧凑路径和 M<16 的逐行 tail 路径。
- N 循环结束后有 M 行切换、A/C 指针推进、B/bias 复位和外层分支。

#### grid v1

`self_mmt4d_f16_m16n32_shortk_official_grid.cc` 把官方宏放进一个 `asm volatile`，外层是固定常量的 49×16 循环：

- `s5`：A M-tile 基址；
- `s6`：当前 B N-tile 指针；
- `s9`：B 行起始指针；
- `s7`：bias 指针；
- `s8`：C 当前 tile 指针；
- `s10`：N 计数，初值 16；
- `s11`：M 计数，初值 49。

每个 N tile 后：

- C `+64 B`；
- B `+8192 B`；
- ADD bias `+128 B`，HP `+64 B`；
- N 计数减 1。

N 行结束后：

- C 再补 `15360 B`，与前面 16 次 `+64 B` 合计推进 `16384 B`；
- A `+4096 B`；
- B 恢复为 `s9`；
- ADD bias 回退 `2048 B`、HP 回退 `1024 B`；
- N 计数恢复 16，M 计数减 1。

因此 grid 去掉了每 tile 的 C++ `min`、动态 stride 乘法和部分参数重载，但把这些运算改成了汇编内固定常量步进。它不是“只改了宏调用”：外层状态机、指针复位、寄存器分配和函数边界都变了。

#### grid kc16 / kc16_ep

- `kc16`：用 `PRELOAD + M1..M4` 连续展开 16 个 K，去掉 K 循环递减、`blez/bnez` 和 K 尾分支；但静态代码从约 441 条增长到 `kc16_ep` 的 506 条。
- `kc16_ep`：
  - 删除 ADD 路径中重复的 `vsetvli e32,m1`；
  - 删除 HP 路径中重复的 `vsetvli e16,mf2`；
  - 直接使用全 M=16 的 `SAVING_M16`，去掉 STORE 的 M16/LT16 分支；
  - 外层仍是融合网格。

旧板端结果显示：

- ADD 三个 grid 变体中位数约 `942593–952265 ns`，彼此差 ≤1%；
- HP 约 `1164381–1169662 ns`，彼此差 ≤0.5%。

因此 K 分支和冗余 vset 的静态删除没有转化为稳定收益；但这是在旧二进制布局下的结果，不能排除在受控布局或不同工具链下有小幅收益。

#### tile-loop

归档源码的核心是：

```cpp
for (int mi = 0; mi < 49; ++mi) {
    const int8_t *a_tile = a_bytes + mi * 4096;
    int8_t *c_row = c_bytes + mi * 16384;
    for (int ni = 0; ni < 16; ++ni) {
        MICRO(16, 32, 16,
              a_tile,
              b_bytes + ni * 8192,
              bias_bytes + ni * BIAS_STEP,
              c_row + ni * 64,
              cs, lo, hi);
    }
}
```

其中 `MICRO` 是：

- `_spe_hpgemm_impl_m16n32k8_bias_minmax`；
- 或 `_spe_hpgemm_impl_m16n32k8_hp_bias_minmax`。

该函数被 `SPINE_FORCE_INLINE` 标记。反汇编中没有逐 tile `jal`，说明编译器把官方微内核和 C++ 外层循环内联到了同一个 `p2b_..._tile_loop_add/hp` 函数。

与官方整 GEMM 函数相比：

- 去掉了运行时 `mr/nr`、动态 stride、M/N 边界判断和每 tile epilogue 参数结构读取；
- `lo/hi` 已以 `_spe_fp16_` 形式传入，tile 反汇编中未观察到官方路径的每 tile `flw + fcvt.h.s`；
- 外层只保存 `s0,s1–s10`，没有官方函数的大量参数栈槽；
- 但 C++ 循环仍产生 M/N 计数、指针递增、分支和行末复位，并非“零外层开销”。

`aligned64` 版本只增加 `__attribute__((aligned(64)))`；由于函数大小约 1.5 KB，强制对齐还会移动后续函数和 section 布局，因此旧实验不能单独证明“入口对齐无效”。

`nouter` 版本把顺序改成 N 外层、M 内层：

- B 和 bias 在一个 N 列块内保持不变；
- C 按 M 行跨步 `16384 B` 写；
- 旧报告中 ADD/HP 分别比 M-outer 基础版快约 4.5–5.0%，但仍慢于同批官方 IME2。

该结果需要在同一二进制、固定布局和随机交替顺序下复现；tile 顺序同时改变 B 复用、C 写回地址序列和 cache 行为，不能只归因于循环分支。

### 6.3 寄存器保存/恢复和函数边界

- 官方：函数入口保存 `s0–s11` 及若干参数/临时值，出口恢复；`sd/ld` 数量明显更多，因为它还承担 C++ 函数参数、stride、epilogue 结构和外层状态的栈存储。
- grid：内联 asm 显式 clobber `t0,t1,t2,a1,a2,s1–s11`，编译器在入口保存 `s1–s11`，出口恢复；共 11 对。
- tile-loop：C++ 外层使用 `s0,s1–s10`，入口/出口各 11 条 `sd/ld`；`s11` 未被保存，因为 49 是常量。
- 当前 extracted 独立汇编：只保存 `s1–s4`，并把 C ABI 参数移动到官方内部寄存器：
  - `a0=A`、`a1=B`、`a2=bias`、`a3=C`、`a4=cs`；
  - `fa0=hi`、`fa1=lo`；
  - 内部仍使用 `t6=A`、`a4=B`、`a3=bias`、`t1=C`、`t5=cs`、`t4=M`、`a7=K`、`a0=N`。

这意味着“独立函数”版本会额外产生每 tile 的调用/返回、参数映射和 `s1–s4` 保存恢复；而 tile-loop 的 inline 版本没有这些调用开销，但编译器可能因外层 C++ 循环而改变调度和寄存器分配。二者必须分开测量。

### 6.4 代码大小和对齐

报告记录：

- 官方 ADD/HP：`1718 B`；
- grid v1：`1564 B`；
- grid kc16：未在本阶段取得单独反汇编大小；
- grid kc16_ep：`1890 B`；
- tile-loop：`1552 B`；
- aligned64：同样约 `1552 B`，入口地址变为 `0xf4540/0xf4b80`（报告值）。

`/tmp` 解析的地址跨度比报告函数大小多 2–4 B，可能来自最后一条压缩指令、符号尺寸或下一符号边界；性能比较应统一使用 `size`/`nm -S` 或 `objdump -h` 的符号尺寸，而不是手写地址差。

---

## 7. 阶段 0：测量、公平 A/B 与布局采样

> 以下均为待批准的实验设计。本阶段不执行编译、板端运行、SSH 或仓库修改。

### 7.1 先固定可复现实验条件

每个板端 session 至少记录：

- 二进制 SHA256、`libspsert`/运行库 SHA256、编译命令、优化等级、target flags；
- `git rev-parse HEAD`、工作区 diff、实验补丁 SHA；
- CPU 型号、核心 mask、`CPU8_FREQ_KHZ`、governor、温控/频率状态；
- 运行目录、日志路径、session 序号、执行顺序和时间；
- 每个 case 的 `M/N/K/mb/nb/kb/AInTCM/BInTCM/epilogue/variant`；
- `TCM_AUDIT`：requested/shared bytes、`path`、`fallback`、TCM base；
- Google Benchmark：real_time、cpu_time、iterations、GOPS、warmup、是否 skip/error；
- 正确性：`exact_bits`、`bad`、`max_abs`、checksum；
- 函数级证据：入口 VA、符号大小、`.text` 偏移、对齐、相邻函数地址、反汇编 SHA256。

同一轮内必须随机或正反序交替官方与候选；不能让所有官方 case 先跑完、所有候选后跑完。旧日志中跨二进制的差值只作为历史线索，不作为最终单因素结论。

### 7.2 官方微内核抽出后的三态公平 A/B

建议至少准备以下三个版本，且算术指令序列一致：

1. **A：官方整 GEMM**
   - 原始 `spe_mmt4d_v2`，一次调用完成 49×16 tile；
   - 保留官方 C++ 外层、stride、epilogue 参数和 TCM 语义。

2. **B：noinline 独立微内核 + 最小外层**
   - 使用当前未跟踪的 `p2b_official_micro_extract_add/hp`；
   - 外层只做 49×16 指针推进和调用；
   - 每 tile 一次 `jal`/`ret`，并保留函数 prologue/epilogue；
   - 与 A 使用相同输入、输出、bias、clip、TCM 和计时循环。

3. **C：inline 官方微内核 + 最小外层**
   - 即 tile-loop 思路，但必须在同一二进制、同一链接布局和同一轮交替中重新测量；
   - 用于分离“逐 tile 调用开销”和“外层 C++/stride/epilogue 开销”。

若要进一步分离外层因素，应一次只改一个：

- C1：固定 M/N/K 和步长，去掉运行时 `min`；
- C2：把 min/max 转换移到 GEMM 外或改为 fp16 入参；
- C3：把 N/M 指针更新改成常量增量；
- C4：只改 tile 顺序；
- C5：只改函数对齐/链接位置。

判定方法：

- 每个变体至少 3 个独立 session，并在同 session 内交替；
- 报告中位数、IQR、min/max、配对差值和同向 session 数；
- 预先定义稳定收益阈值，例如“中位数改善 ≥5% 且 3 个 session 同向、配对差异大于日常波动”；若用于提交，仍需满足比赛要求的相对官方提升 10% 等门限；
- 若收益只在单个布局或单个 session 出现，记为布局敏感/未证实，不写成稳定优化。

### 7.3 代码布局与对齐采样

现有 `aligned64` 不是干净的对齐实验，因为强制对齐会改变后续代码和函数相对位置。建议采用两层采样。

#### 方案 A：独立构建的入口对齐扫描

保持源码、编译选项和函数体完全一致，仅通过链接脚本、section 对齐或函数属性让目标入口落在：

- 16 B；
- 32 B；
- 64 B；
- 128 B；
- 256 B；

若工具链支持，再增加相对 4 KiB/8 KiB 的 section base offset 扫描，以覆盖 I-cache set/VA 别名和页布局影响。

每个布局产出独立二进制，但在同一板端、同一时间窗内交替运行，并记录：

- 目标函数入口和大小；
- `.text` section 地址/偏移；
- 前后相邻函数地址；
- 目标函数到关键循环标签的距离；
- `perf` 的 I-cache miss、branch-miss、frontend stall（若可用）。

#### 方案 B：同一二进制内多副本采样

把同一份微内核复制为多个仅入口地址/对齐不同的函数，在同一进程中随机顺序调用。这样可以消除跨二进制构建差异，但要注意：

- 多副本会增大 I-cache 压力；
- 必须记录副本间代码距离和调用顺序；
- 每个副本使用独立输出 buffer，避免写冲突；
- 结果只能用于布局敏感性诊断，不能直接作为最终提交代码结构。

采样结果应画成“入口偏移/section offset—中位数时间”的分布，而不是只比较一个 `aligned64`。若不同偏移的差异达到旧诊断中的几十百分比，应优先把布局/链接控制作为阶段 2 的独立优化项。

### 7.4 阶段 0 可选的分阶段 ablation

以下探针只用于定位，不应作为正确性候选或提交版本；删除/跳过指令会改变输出，必须明确标记 `TIMING_ONLY`，并与正确版本分开构建。

| 探针 | 只改变的因素 | 预期观察阶段 | 主要指标 |
| --- | --- | --- | --- |
| bias=null | 去掉 bias load/add/vset 分支 | POST | POST cycles、向量 load、分支预测 |
| 去掉 clip/min/max | 去掉 convert/min/max | POST | POST 向量指令与 FP 延迟 |
| 输出写到固定 scratch/跳过 store | store 地址生成/写回 | STORE | store 周期、D-cache/写分配 |
| 固定 K=16、删除 K 分支 | K 控制流 | COMPUTE | branch-miss、循环周期 |
| 只改 M/N tile 顺序 | 外层地址与 B/C 访问序列 | 外层/访存 | cache miss、输出写回、B 复用 |
| 只改外层指针生成方式 | 标量地址计算 | 外层 | `rdinstret`、scalar issue、I-cache |
| noinline vs inline | 调用/返回和寄存器分配 | 函数边界/外层 | 每 tile cycles、指令数、栈访问 |

若板端 NDK perf 可用，优先采集：

- `cycles`、`instructions`、`cycles-per-instruction`；
- `cache-references`、`cache-misses`；
- `L1I-cache-misses`、`L1D-cache-load-misses`；
- `branch-misses`；
- 若内核支持：frontend/backend stall、vector/IME2 相关事件。

若 perf 事件不可用，再用独立 instrumented build 读取 `rdcycle`/`rdinstret`。**逐 tile 读 cycle 本身会引入开销**，应使用采样或每 N tile/每 M 行聚合，而不是在每个宏内插入大量序列化指令；插桩版本与未插桩版本必须分开报告。

---

## 8. 阶段 2：每次只改一个因素的候选清单

以下候选均需在阶段 0 证明存在对应瓶颈后再实施；每项必须保留正确性对拍、同轮 A/B、完整日志和可复现脚本。

| ID | 单因素改动 | 预期影响 | 如何判定收益/回退 | 必须记录 |
| --- | --- | --- | --- | --- |
| P1 | 仅调整 M-outer/N-inner 为 N-outer/M-inner，或蛇形顺序 | B 复用、C 写回序列、外层地址 | 同二进制、同布局、随机交替；配对中位数和 cache 事件 | tile 顺序、C/B 地址序列、cycles、cache-miss、输出 checksum |
| P2 | 仅把外层常量步长/指针推进提前到循环外或改为更少的地址生成 | tile 外层标量指令 | `rdinstret`/外层 cycle 下降且总时间稳定改善 | 每 tile 标量指令、分支、栈访问、总 ns |
| P3 | 仅减少 POST 冗余 `vsetvli` 或调整配置顺序 | POST 向量配置/延迟 | 指令数、POST 阶段 cycle、输出逐位一致 | vset 次数、POST cycle、bit-exact |
| P4 | 仅固定 K=16 并展开 K 循环、删除尾分支 | K 控制流和分支预测 | branch-miss/周期变化；代码尺寸增大的 I-cache 代价 | 静态大小、branch-miss、I-cache miss、总时间 |
| P5 | 仅比较 noinline 独立微内核与 inline 版本 | 调用/返回、寄存器分配、代码布局 | 同函数体下调用开销与编译器调度差异 | 每 tile cycle、jal/ret、栈帧、函数大小 |
| P6 | 仅做链接布局/入口对齐/section 放置 | I-cache、frontend、分支距离 | 多偏移采样中稳定优于对照，而非单次布局 | VA、对齐、section offset、I-cache miss、session 分布 |
| P7 | 仅优化 store 地址生成或输出写回布局 | STORE/D-cache/写分配 | store 阶段和 C 写带宽改善；不得改变输出顺序 | vse 次数、D-cache miss、写回字节、checksum |
| P8 | 仅做 K 方向预取/双缓冲或 load 调度调整 | COMPUTE load latency/IME2 流水 | 正确性不变、compute cycle 或 IPC 改善；需排除代码布局 | load-to-dot 间隔、cache/TCM 事件、总 ns |

不建议把“bias 从 fp32 改 fp16”当作普通性能优化，因为它改变数值语义；若要做，必须作为独立精度方案重新对拍并获得明确批准。

每个实验的提交文档只保留最终设计、最终数据、复现命令和简洁披露；失败路线、时间线、排障过程和 AI 生成说明按既有规则移出主文档。

---

## 9. 静态分析无法确定、必须板端验证的事项

1. `smt.vfwmadot` 的真实延迟、吞吐、发射宽度和 IME2 流水深度。
2. `vle16.v`/`vse16.v` 的实际向量长度、每指令字节数、TCM 带宽、bank conflict 和 load-use 延迟。
3. 标量与向量是否能双发射；官方 490 条静态指令中哪些真正进入发射队列。
4. 分支预测命中率，尤其是 K 循环、M/N 外层和 store 选择分支。
5. I-cache 命中率、函数对齐、section 距离、循环体内指令分布对性能的影响。
6. D-cache、C 输出写分配、TCM 与 DRAM 后备内存的实际行为。
7. spert launch、device sync、benchmark 迭代校准和 host 调度是否包含在报告时间内。
8. 最终 `eff8eee2…` 二进制与 `89497b…` 反汇编之间的指令/布局差异；当前未提供最终二进制反汇编。
9. HP 比 ADD 慢的真实原因：bias 宽度、convert 顺序、向量配置、调度或硬件事件均需 perf/ablation 区分。
10. tile 顺序、aligned64、K 展开和 epilogue 精简的收益是否能在同一二进制、同轮交替和多 session 下复现。
11. 每 tile 外层约 20–25 条标量指令的实际周期占比；指令数不等于周期数。
12. 板端频率、温控、核心迁移、中断和后台负载对中位数的影响；日志只能证明记录到的 `1800000 kHz` 和 mask，不能证明整个测试窗口始终无降频。

---

## 10. 建议的最小执行顺序

1. **阶段 0-A**：冻结最终源码、二进制、SHA、频率、mask、TCM 路径和 benchmark 命令；补最终 `eff8eee2…` 的 `objdump` 与符号大小。
2. **阶段 0-B**：在同一二进制内准备官方整 GEMM、noinline 抽出微内核、inline 最小外层三态；先做正确性和同轮交替计时。
3. **阶段 0-C**：只扫描入口/section 对齐与链接布局，记录 VA、大小、I-cache/frontend 事件。
4. **阶段 0-D**：用 `rdcycle/rdinstret` 或 perf 做 INIT/COMPUTE/POST/STORE/OUTER 粗粒度周期拆分；若插桩扰动大，改为分阶段 ablation。
5. **阶段 2**：只在计数器支持的瓶颈上执行 P1–P8 中的一个因素；每个候选独立提交、独立日志、独立结论，不把多个改动打包。
6. 若阶段 0 证明差异主要来自代码布局或 spert/benchmark 计时口径，则优先修测量方法和链接布局，而不是继续改官方已高度紧凑的算术宏。

---

## 附：关键证据路径

- 官方源码：
  - `/home/user/Doubao/chats/38462875178598402/official-spine-kernel/src/ime2/spe_mmt4d_v2.cc`
  - `/home/user/Doubao/chats/38462875178598402/official-spine-kernel/src/ime2/inner-kernel/spe_mmt4d_inner_kernel.h`
  - `/home/user/Doubao/chats/38462875178598402/official-spine-kernel/src/ime2/micro-kernel/spe_mmt4d_asm.h`
- 官方 benchmark/TCM：
  - `/home/user/Doubao/chats/38462875178598402/official-spine-kernel/benchmarks/kernels/bench_mmt4d_f16f16.cc`
  - `/home/user/Doubao/chats/38462875178598402/official-spine-kernel/benchmarks/bench_util.cc`
- grid 派生源码：
  - `/home/user/Doubao/chats/38462875178598402/official-spine-kernel/benchmarks/kernels/self_mmt4d_f16_m16n32_shortk_official_grid.cc`
- tile-loop 归档：
  - `/home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie/experiments/official_tile_loop/self_mmt4d_f16_m16n32_shortk_official_tile.cc`
  - `/home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie/patches/experiment_official_tile_loop.patch`
- 旧反汇编：
  - `/tmp/off_add.s`
  - `/tmp/off_hp.s`
  - `/tmp/grid_add_v1.s`
  - `/tmp/grid_add_v3.s`
  - `/tmp/official_tile_add.s`
- 日志与汇总：
  - `/home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie/results/official_fp16_summary.csv`
  - `/home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie/results/official_fp16_grid_experiment/official_fp16_summary.csv`
  - `/home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie/results/official_fp16_tile_loop_experiment/official_fp16_summary.csv`
  - `/home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie/REPORT.md` §3.4–3.5、§6–7
