# SpineKernel IME1 MMT4D（INT8→FP32 反量化）尾块 mr=1..4 专用路径：V7 对基线的同板对照 / SpineKernel IME1 MMT4D dequant tail-block paths for mr=1..4: V7 vs baseline on the same board

> **一屏摘要**
>
> - **问题**：原内核在所有尾块场景下都会算满 8 行，因此在 M=1–4 时至少浪费了一半算力。
> - **改动**：本次只修改一个内核函数：mr=1 采用单行流水，mr=2–4 计算 4 行并逐行写回；mr≥5 路径、打包逻辑、ABI 与其他 epilogue 均保持不变。
> - **效果**：在同板 5 批 × 6 轮对照下，双 K1 在 M≤4（16 形状）上的几何平均为 **1.155× / 1.164×**，全 76 形状为 **1.039× / 1.045×**，最大达到 **1.54×**；K3 X100（单板单时段）在 M≤4 上为 **1.386×**、全集为 **1.098×**；mr≥5 组为 0.994–1.001×（单形状 0.944–1.046×），唯一 <0.95 格复测为 0.984×。以上结果均为单核预打包对照，未测多线程与端到端模型。
> - **正确性**：双 K1 与 K3 X100 均通过了单测（基线 2,623 项、main 2,888 项）与 9,664 组逐位差分验证，且合入版与实测版的机器码逐字节一致。
> - **工作量**：全过程共迭代 V1–V8、V70–V72 共 11 版（`../notes/RSI.md`），完成了 76 形状首测/复测/同二进制对照、余数/小宽度扫描、跨日 54 形状与 K3 X100/A100 补验；PR [#18](https://github.com/spacemit-com/spine-kernel/pull/18) 经 1 轮人工与 4 轮自动评审重构后，机器码仍保持不变。
> - **文件**：本页为报告；补充细节见 [DETAILS.md](DETAILS.md)，复现步骤见 [REPRODUCE.md](REPRODUCE.md)，复测与自对照见 [VALIDATION.md](VALIDATION.md)，上游补丁说明见 [UPSTREAM.md](UPSTREAM.md)；研究台账 `../notes/RSI.md`，原始日志与 CSV 在 `../results/`，复现脚本在 `../scripts/`，图表在 `../figures/`。

作者与分工 / Authors and roles

I3eg1nner 负责选题、实验环境与提交；内核实现、双板测量、复算和独立审查由 AI 智能体辅助完成。

设备、系统和关键版本 / K1 or K3, OS and software versions

| 项 | 值 |
|---|---|
| 设备 | K1（16 GB）双板（`K1_R1`、`K1_R2`），同板串行，单核 CPU0（`taskset -c 0`） |
| 补充设备 | K3（Bianbu 4.0.6，Linux 6.18.3）：X100 CPU7（VLEN 256，IME1）验 V72/V0；A100 经 SpineRuntime 0.7.6 跑 IME2 测试与 ViT-B/16 线程对照。单板单时段、有并行负载、无自对照，单列 |
| 系统 | Bianbu 2.3，内核 `6.6.63-cloud`，`/proc/cpuinfo` `isa` 含 `_ime`（IME1），校验 `__riscv_vlenb()==32` |
| 频率 / 温度（日志记录） | 1.6 GHz；`thermal_zone0`：`K1_R1` 23000–26000、`K1_R2` 28000–31000 |
| SpineKernel | `spacemit-com/spine-kernel` @ `00a592aedc74943edfd7e22deaebedfcbeddd6f2`（`VERSION_NUMBER` = `0.5.0`） |
| 依赖 | spine-runtime riscv64 `0.7.6`、spine-tensor-types `9984de21…`、googletest `v1.15.0`（校验 `spine-kernel/cmake/deps.txt` sha256） |
| 工具链 | `spacemit-toolchain-linux-glibc-x86_64-v1.2.4`；计时 `-std=c++17 -march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii -O3 -fno-tree-vectorize`；单测 CMake 3.31.6 + Ninja（`spine_test_ime1`）；容器 `ubuntu:22.04`（linux/amd64，`--network=none`） |
| 被测二进制 SHA256（前 12 位） | `formal-v0` `4f809d49b20d`、`formal-v7` `be5851242ee0`、`dequant-test-cmake-v7` `bf13c3d00b51`；完整值见 `../results/verified-binaries.txt` |

## 本次贡献 / Contribution

模型或算子、解决的问题或新发现 / Model or operator and what you changed or found

本节说明所改算子与基线瓶颈、V7 的具体实现、实测收益边界以及拟上游合入版本。

**算子**：目标算子为 IME1 的 `spe_mmt4d_quantize_v2<int8_t,int8_t,float>`，对应 `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT`，输入输出布局为 `L=ConstPackedPtr<int8_t,Tile2D<8,8>>`、`R=ConstPackedPtr<int8_t,Tile2D<16,8>>`、`O=PackedPtr<float,Tile2D<1,1>>`（见 `../scripts/formal.cc`）。

**基线行为**：对任意尾块行数 `mr = ((M-1) mod 8)+1`，基线内核都会先算满 8 行再按 `mr` 写回；当 `mr ≤ 4` 时会浪费 4–7 行的计算。

**V7 改动**（`../patches/v7.patch`，+248/-7 行）：本次只修改 `src/ime1/inner-kernel/spe_mmt4d_quantize_x8x8_dequant_inner_kernel.h` 中的 `_spe_mmt4d_quantize_s8s8f32_m8n16k8_exact_dq_colrow_bias_clip` 函数（**仅 INT8→FP32 实例**，f16 未改），按 `mr` 分为三条路径：

- `mr == 1`（经 `li t0,1; bne %[mr],t0,6f` 分派）：采用 4 深 K 循环和双槽加载（`vle8.v` 读 A、`vl4re8.v` 读 B），在 `v16/v18/v20/v22` 上执行 `smt.vmadot`，K 余数走独立循环；随后完成单次 colsum / row_sum / scale / bias / min-max 后写回 1 行。
- `mr ∈ {2,3,4}`（在 `li t0,4; bgt %[mr],t0,L_v6_m8%=` 之后进入）：只读取 64 字节 LHS 的前 32 字节并计算 4 行（使用 4 组累加器），再按偏移 0/4/8/12 逐行后处理；其中 `mr=2`、`mr=3` 写完第 2、3 行后直接返回。
- `mr ≥ 5`：经过 4 条分派指令后进入原 M8 序列，同时将 clobber 扩展至 `v0–v31`。

**实测结论**（同板 5 批 × 6 轮 = 30 轮）：全 76 形状几何平均在 `K1_R1` 上为 **1.0386×**、在 `K1_R2` 上为 **1.0445×**；`M≤4`（16 形状）为 **1.1547× / 1.1644×**；最大加速出现在 `(M=1, N=512, K=64)`，两板分别为 **1.5407× / 1.5403×**。

**适用条件与新发现**：

1. 收益集中在 `mr ∈ {1,2,3,4}` 且 K ≤ 512 的区间：M∈{1,2,3,4} 在 (512,64) 和 (512,512) 两组上全部达到 gain（1.11–1.54×），M∈{9,11,17,33} 在 (512,64) 上也全部达到 gain（1.06–1.22×）。
2. 大 K 场景下收益衰减：M∈{1,2,3,4} 在 (2048,1024) 和 (1024,2048) 上的加速比为 1.04–1.13×（4–5 批为正），16 格中有 15 格落入 uncertain，仅 R1 的 `(4,2048,1024)` 达到 gain。
3. 首轮（`../results/v7-formal.csv`）唯一 <0.95 的格子是 `K1_R2` 的 `(127,512,64)`，倍率为 **0.9435**（MAD 0.1284，方向 1/5）；同时 M=127/128/129 在两板上的表现相互矛盾（MAD 0.07–0.19）。
4. 该格复测结果为 0.9841×；跨日 54 形状（N=384/768、K=96/320/768）五批合并后，非目标组中位为 1.0012 / 1.0026。总体结论仍受分派开销与测量噪声影响。

**拟合入版本**：提交至 PR **[spacemit-com/spine-kernel#18](https://github.com/spacemit-com/spine-kernel/pull/18)** 的版本为 [V72g](../patches/v72g.patch)。它在 V7 上补充了注释、`%=` 局部标签与扩展单测，按 clang-format 19.1.6 规整格式（见 [V72f](../patches/v72f.patch)），并合并了 K 循环宏、参数化了后处理、增测 `(1, 15, 41)` 与 `(5, 15, 41)`。V72/V72f/V72g 的 `.text` 与 V7 逐字节一致（`../results/v72g-text.sha256`），在双板上通过了 2,623 项（main `f9db9eba` 为 2,888 项）单测与 9,664 组差分，详情见 [UPSTREAM.md](UPSTREAM.md) 和 [VALIDATION.md](VALIDATION.md)。

**K3 X100 补验（单独列示）**：在 CPU7 单核五批 76 形状测试中，M≤4（16 形状）为 **1.3856×**，全集为 **1.0976×**（0.9698×–**2.6986×**）。因属于单板单时段、有并行负载、无自对照，该组结果不入主表；对应脚本为 `python3 ../scripts/k3-report.py` 与 `K3_SSH=<别名> bash ../scripts/k3-verify.sh`。

## 复现方法 / Reproduction

输入、关键设置和命令或脚本链接 / Input, settings and commands or a script link

本节列出对照实验的输入构造、测试协议与复现命令，完整说明见 [`REPRODUCE.md`](REPRODUCE.md)：

- **输入**：输入矩阵按 `x[i*k+j]=(i*13+j*5+2)%19-9`、`y[i*k+j]=(i*11+j*7+1)%17-8` 生成（周期 19 行 / 17 列）；量化参数设为 `scale=0.125f`、`cols_sum=0`，无 bias / row_sum，clip 范围为 ±1e8。
- **形状**：覆盖 M ∈ {1,2,3,4,5,7,8,9,11,15,16,17,31,32,33,64,127,128,129} × (N,K) ∈ {(512,64),(512,512),(2048,1024),(1024,2048)} = **76 形状**。
- **精度与线程**：精度链路为 INT8×INT8→INT32×0.125→FP32，绑定单核 CPU0 运行，两臂参数相同。
- **预热与计时（两臂相同）**：先预热 10 × reps 次，再用 `std::chrono::steady_clock` 计时 reps 次（单位 ns/call），其中 `reps = clamp(4000000/(N·K·⌈M/8⌉), 1, 100)`。
- **配对与汇总**：每批执行 24 臂 `[A B B A B A A B] × 3`（A=`formal-v0`，B=`formal-v7`），每 4 臂为一轮取几何均值；每板测 5 批 × 6 轮 = 30 轮，汇报中位与 MAD。
- **命令**：主要命令包括 `bash ../scripts/build.sh v7`、`bash ../scripts/check.sh K1_R1 test -cmake-v7`、`bash ../scripts/formal.sh K1_R1 v7`、`python3 ../scripts/formal_report.py v7`、`python3 ../scripts/formal_audit.py v7`、`python3 ../scripts/figures.py`、`python3 ../scripts/audit_source.py`。

## 实测结果 / Results

本节汇报正确性检查、主表与逐形状耗时对比、回退边界、补充扫描、打包成本以及覆盖范围。**耗时对比（含回退）**由 `python3 scripts/audit_source.py` 离线复算首测、复测与同二进制对照得到。

### 1. 正确性

| 检查 | 结果 | 证据 |
|---|---|---|
| `spine_test_ime1`：V0/V7/V72 跑双 K1（`00a592a`）；V72g 跑双 K1（2,623 项；main `f9db9eba` 2,888 项）与 K3 X100 | 全通过，0 跳过 | `../results/K1_R*-full-cmake-*.txt`、`../results/K3_X100-head-*.txt` |
| 差分：候选、scalar 与参考逐位比较及哨兵核对 | 每版每板 302 形状 × 32 配置 = 9,664 组通过（双 K1、K3 X100） | `../results/K1_R*-diff-*.txt`、`../results/K3_X100-diff-multihead-*.txt` |
| 单测 `--gtest_filter=Ime1Mmt4dDequantV2.*` | Scalar/Native `[ OK ]`，两板 `[ PASSED ] 2 tests` | `../results/K1_R{1,2}-test-cmake-v7-20261231T010620Z.txt` |
| 预热前逐元素与哨兵校验（不符返回 3） | 10 日志 × 24 臂 × 76 形状通过 | `../scripts/formal.cc`；10 个 `pair-v7-formal-v0` 日志 |
| 只读复核 `python3 ../scripts/formal_audit.py v7` | `AUDIT PASSED`；最大绝对差 ≤ 4.44e-16，不一致行 0 | 只读运行（未上板、未写文件） |

### 2. 汇总（每板 5 批 × 6 轮，30 轮中位）

完整逐形状表格见：[首轮全表（76×2）](../results/v7-formal.csv) · [原样复测全表](../results/repeat-v7-formal.csv) · [同二进制对照](../results/v90-formal.csv) · [分组对比](../results/summary.md)。

在原样复测中，全集几何平均为 1.0373× / 1.0422×，M1–4 为 1.1388× / 1.1539×，没有形状 <0.95。另外，合并 K 循环的 V8 相对 V7 在 M1/2/4 九项上的几何平均为 0.9890× / 1.0026×（R1 最低为 0.9126×），因此保留了 V7 的单行路径。

| 板 | 全 76 形状等权几何平均 | M≤4 的 16 形状 | 最低格 | <0.95 | gain / uncertain / regression |
|---|---|---|---|---|---|
| K1_R1 | **1.0386×** | **1.1547×** | 0.9706 @ (128,512,64) | 0 | 13 / 63 / 0 |
| K1_R2 | **1.0445×** | **1.1644×** | 0.9435 @ (127,512,64) | 1 | 12 / 63 / 1 |

判定规则如下（见 `../scripts/formal_report.py`）：<0.95 判为 regression；> 1+max(3%, 2·MAD) 判为 gain；其余判为 uncertain。

![图 9 分组几何平均](../figures/fig9_group_summary.png)

*图 9：各分组几何平均（K3 X100 为单板单时段，单独列示）。M1–4 组为 K64 1.38–1.39×、K512 1.11–1.13×、K1024 1.05–1.10×、K2048 1.04–1.08×；mr≥5（40 形状）为 0.994–1.001×；整块加 1–4 行尾（20 形状）为 1.041–1.043×。*

![图 1 加速比随 M 的变化](../figures/fig1_speedup_by_m.png)

*图 1：四组 (N,K) 下的加速比随 M 变化情况。黄区表示 M≤4；实线为首测、虚线为复测、× 标记首轮 <0.95 的点。M=9/11/17/33/129 因尾块占比小，加速比在 1.00–1.22× 之间且两板表现不一致。*

### 3. M≤4 的 16 形状（30 轮中位倍率；基线→V7 为各版本 60 次进程内批均耗时的中位数，单位 µs/次）

| M | N | K | K1_R1 倍率 | 基线→V7 (µs) | K1_R2 倍率 | 基线→V7 (µs) |
|---|---|---|---|---|---|---|
| 1 | 512 | 64 | 1.5407 | 12.060→7.896 | 1.5403 | 12.025→7.779 |
| 1 | 512 | 512 | 1.1331 | 53.614→46.916 | 1.1360 | 53.684→46.968 |
| 1 | 2048 | 1024 | 1.0599 | 440.382→415.382 | 1.0914 | 443.422→408.798 |
| 1 | 1024 | 2048 | 1.0607 | 482.567→452.068 | 1.0803 | 490.212→455.401 |
| 2 | 512 | 64 | 1.3945 | 12.389→8.825 | 1.3876 | 12.420→8.925 |
| 2 | 512 | 512 | 1.1304 | 53.907→48.066 | 1.1341 | 53.763→47.553 |
| 2 | 2048 | 1024 | 1.0790 | 457.693→425.340 | 1.1079 | 468.172→431.068 |
| 2 | 1024 | 2048 | 1.0468 | 484.713→453.923 | 1.0858 | 498.566→457.610 |
| 3 | 512 | 64 | 1.3540 | 12.912→9.600 | 1.3441 | 12.894→9.630 |
| 3 | 512 | 512 | 1.1156 | 54.751→49.062 | 1.1224 | 54.811→49.058 |
| 3 | 2048 | 1024 | 1.0922 | 490.213→435.945 | 1.0762 | 479.880→443.860 |
| 3 | 1024 | 2048 | 1.0395 | 483.964→460.568 | 1.0508 | 491.837→461.462 |
| 4 | 512 | 64 | 1.2802 | 13.334→10.420 | 1.2771 | 13.368→10.422 |
| 4 | 512 | 512 | 1.1106 | 55.157→49.955 | 1.1072 | 55.294→50.071 |
| 4 | 2048 | 1024 | 1.1090 | 532.420→494.358 | 1.1257 | 541.106→486.546 |
| 4 | 1024 | 2048 | 1.0575 | 485.610→460.235 | 1.0771 | 494.983→463.526 |

表中 15 格的批间方向为 5/5，`(3,1024,2048)` 为 4/5。全 152 行结果见 `../results/v7-formal.csv`，原始 ns 数据见 10 个日志中的 `row` 行。

### 4. 回退与边界

本小节列出潜在回退点、大 K 与非目标形状边界、跨日验证以及估计量敏感性：

- **唯一 <0.95**（`../results/v7-formal.csv`）：首轮中唯一落在该区间的是 `K1_R2` 的 `(127,512,64)`，倍率为 0.9435（MAD 0.1284，方向 1/5，判为 regression，但 5 批中位并未全 <0.95）。同时 M=127/128/129 在两板上结论矛盾：`K1_R1` 为 0.9833 / 0.9706 / 1.0020，`K1_R2` 为 0.9435 / 1.0314 / 1.0322（MAD 0.07–0.19）。
- **大 K**：仅 R1 的 `(4,2048,1024)` 以 1.1090× 过线，R2 未过，因此不能推断长 K 有稳定收益。
- **非目标形状（`mr ≥ 5`）**：除上述格点外其余均 ≥0.95，汇总见 [`../results/summary.md`](../results/summary.md)。
- **跨日验证**（54 形状五批合并）：M∈{1,2,3,4} 的中位倍率为 1.1760 / 1.1878，M∈{10,11,12} 为 1.0448 / 1.0330，M∈{5,8} 为 1.0012（0.992–1.029）/ 1.0026（0.996–1.018）；单批中 R2 的 `(8,768,768)` 曾出现 0.948×，合并后 54 格均 ≥0.95。
- **估计量敏感性**（非 CSV 项）：改用 5 批中位判定时，`K1_R1` 有 10 格、`K1_R2` 有 15 格改判，主要集中于长 K 与大 M。

其余 7 张图见 [DETAILS.md](DETAILS.md)。

### 5. 评审后补充扫描（基线 V0 对合入版 V72g，协议同上）

| 扫描 | 形状 | M=1–4 | M=5、7、8（原路径） | M=9 |
|---|---|---|---|---|
| 余数深度（K=8..65，1–3 tile） | N=512 × K 7 档 × M 8 档 | 28/28 gain，几何平均 1.566× / 1.569×，最小 1.239× / 1.223× | 0.981–1.019× | 1.180–1.400× |
| 小宽度（15、17 列） | N 2 档 × K 2 档 × M 8 档 | 全 gain，最小 1.224× | 0.992–0.996× | 1.268–1.308× |
| K3 X100 同上两组 | 同上 | 余数几何平均 2.271×；小宽度最小 1.324× | 0.981–1.015× | 1.362–1.581× |

两板结果一致，详情见 [DETAILS.md](DETAILS.md)。

### 6. 打包成本（单列，不计入耗时列）

打包耗时按 8 字节 `memcpy` 实测，预热 1 次后记录第 2 次耗时（不含分配与补零）。在 `K1_R1` 上，RHS 打包于 (512,64) / (512,512) / (2048,1024) / (1024,2048) 的耗时分别为 24.08 / 215.49 / 2130.81 / 2368.78 µs，完整记录见 CSV 的 `lhs_us` / `rhs_us` 列。

### 7. 覆盖范围

本次测试覆盖 76 形状（19 M × 4 (N,K)），仅限 INT8×INT8→FP32，参数固定为 `scale=0.125`、`cols_sum=0`、无 bias / row_sum、clip ±1e8，在单核 CPU0 上运行并将打包成本单列。本次未测多线程与端到端模型；K3 A100 上 ViT-B/16 INT8 的 8 线程对 4 线程 P50 中位 1.4884× 仅为配置对照，不归因于本补丁。

### 8. 文件索引

| 内容 | 位置 |
|---|---|
| 报告与说明 | 本页；[DETAILS.md](DETAILS.md)；[REPRODUCE.md](REPRODUCE.md)；[VALIDATION.md](VALIDATION.md)；[UPSTREAM.md](UPSTREAM.md) |
| 逐形状结果 | `../results/v7-formal.csv`（152 行）、`../results/repeat-v7-formal.csv`、`../results/v90-formal.csv`、`../results/summary.md` |
| 原始日志 | `../results/K1_R*-pair-*.txt`（24 臂）、`../results/K1_R*-full-cmake-*.txt`、`../results/K1_R*-diff-*.txt`、`../results/K3_*.txt`、`../results/rem-*`、`../results/tiny-*` |
| 图表 | `../figures/fig1…fig9*.png`（`../scripts/figures.py` 生成） |
| 脚本 | `../scripts/`（见 [REPRODUCE.md](REPRODUCE.md)） |
| 补丁 | `../patches/v7.patch`、`../patches/v72g.patch`、`../patches/v72f.patch`、`../patches/v72.patch` |
| 补充材料 | `../notes/`；`../a100/`（含负结果） |
