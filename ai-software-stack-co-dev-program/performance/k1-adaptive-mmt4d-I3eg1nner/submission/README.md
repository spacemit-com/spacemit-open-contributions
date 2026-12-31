# SpineKernel IME1 MMT4D（INT8→FP32 反量化）尾块 mr=1..4 专用路径：V7 对基线的同板对照 / SpineKernel IME1 MMT4D dequant tail-block paths for mr=1..4: V7 vs baseline on the same board

作者与分工 / Authors and roles

I3eg1nner：选题、实验环境与提交。使用 AI 智能体辅助内核实现、双板测量、复算和独立审查。

设备、系统和关键版本 / K1 or K3, OS and software versions

| 项 | 值 |
|---|---|
| 设备 | K1（16 GB）；本次在两块板上各做一组完整测量（标签 `K1_R1`、`K1_R2`），每组对照的两臂都在同一块板上串行执行；单核 CPU0（`taskset -c 0`） |
| 补充设备 | K3（Bianbu 4.0.6，Linux 6.18.3）：X100 单核 CPU7（VLEN 256，IME1）复验 V72/V0；A100 计算核经 SpineRuntime 0.7.6 用于 IME2 共享测试与 ViT-B/16 线程配置对照。单板单时段、有并行负载、无自对照，数值与双 K1 分开列示 |
| 系统 | Bianbu 2.3，内核 `6.6.63-cloud`；`/proc/cpuinfo` 的 `isa` 行末尾为 `_ime`（IME1）；驱动启动即校验 `__riscv_vlenb()==32` |
| 频率 / 温度（日志记录） | 两板均为 1.6 GHz；`thermal_zone0` 原始值 `K1_R1` 23000–26000、`K1_R2` 28000–31000 |
| SpineKernel | `spacemit-com/spine-kernel` @ `00a592aedc74943edfd7e22deaebedfcbeddd6f2`（`VERSION_NUMBER` = `0.5.0`） |
| 依赖 | spine-runtime riscv64 `0.7.6`、spine-tensor-types `9984de21…`、googletest `v1.15.0`（按 `spine-kernel/cmake/deps.txt` 的 sha256 校验） |
| 工具链 | `spacemit-toolchain-linux-glibc-x86_64-v1.2.4`；计时驱动 `-std=c++17 -march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii -O3 -fno-tree-vectorize`；官方单测用 CMake 3.31.6 + Ninja（目标 `spine_test_ime1`）；容器 `ubuntu:22.04`（linux/amd64，`--network=none`） |
| 被测二进制 SHA256 | `formal-v0` `4f809d49b20da09787ee0026e6bdfbc3b9fbe452a6e6852f5c4ab679263fd01a`（基线）、`formal-v7` `be5851242ee0f866ff528449f4cb84829114acf64add92d5f0afe45c3efff6cd`（V7）、`dequant-test-cmake-v7` `bf13c3d00b51de126260eec9d5d257c2aeea03add86cf3af1b0ae0c25b95bef9`（官方单测） |

## 本次贡献 / Contribution

模型或算子、解决的问题或新发现 / Model or operator and what you changed or found

**算子**：SpineKernel IME1 `spe_mmt4d_quantize_v2<int8_t,int8_t,float>`，flags `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT`，`L=ConstPackedPtr<int8_t,Tile2D<8,8>>`、`R=ConstPackedPtr<int8_t,Tile2D<16,8>>`、`O=PackedPtr<float,Tile2D<1,1>>`（`../scripts/formal.cc`）。

**基线行为**：不论 `mr`（有效行数，`mr = ((M-1) mod 8)+1`）是多少，都先按 M8 宏序列算满 8 行，再按 `mr` 限制写回；`mr ≤ 4` 时有 4–7 行的计算与写回是无效工作。

**V7 改动**（`../patches/v7.patch`，增加 248 行、删除 7 行）：只改 `src/ime1/inner-kernel/spe_mmt4d_quantize_x8x8_dequant_inner_kernel.h` 的 `_spe_mmt4d_quantize_s8s8f32_m8n16k8_exact_dq_colrow_bias_clip`（**仅 INT8→FP32 实例**；同文件的 f16 实例未改）。

- `mr == 1`：单行流水（门控 `li t0,1; bne %[mr],t0,6f`）。4 深 K 循环、两个交替加载槽（`vle8.v` 读 A、`vl4re8.v` 读 B）、四个累加器 `v16/v18/v20/v22` 上的 `smt.vmadot`，K 余数单独循环；随后一次 colsum / row_sum / scale / bias / min-max 后处理，写回 1 行。
- `mr ∈ {2,3,4}`（`li t0,4; bgt %[mr],t0,L_v6_m8%=` 之后的分支）：仍按 8 行块累加，但改为逐行提取并只写回有效行，`mr=2`、`mr=3` 提前结束；每行各自做 colsum / row_sum（偏移 0/4/8/12）/ scale / bias / min-max。
- `mr ≥ 5`：经过四条前置分派指令后执行原 M8 宏序列，clobber 列表扩展到 `v0–v31`。

**实测结论**（同板配对，每板 5 批 × 6 轮 = 30 轮）：全 76 形状等权几何平均 `K1_R1` **1.0386×**、`K1_R2` **1.0445×**；`M≤4` 的 16 形状 **1.1547× / 1.1644×**；最大格 `(M=1, N=512, K=64)` **1.5407× / 1.5403×**。

**适用条件与新发现**：

1. 收益集中在 `mr ∈ {1,2,3,4}` 且 K ≤ 512：M∈{1,2,3,4} 在 (512,64) 与 (512,512) 全部判为 gain（1.11–1.54×）；M∈{9,11,17,33} 在 (512,64) 也判为 gain（1.06–1.22×）。
2. 大 K 衰减：M∈{1,2,3,4} 在 (2048,1024) 与 (1024,2048) 为 1.04–1.13×，两板共 16 格中 15 格 uncertain，只有 R1 的 (4,2048,1024) 为 gain。各格有 4–5 批方向为正。
3. 唯一 <0.95 的格是 `K1_R2` `(127,512,64)` **0.9435**（MAD 0.1284，批间方向 1/5；首轮 `../results/v7-formal.csv` 口径）；同组 M=127/128/129 在两板上互相矛盾，MAD 0.07–0.19。
4. 首轮回退项在完整复测中为 0.9841×。另一个跨日形状集（54 形状，N=384/768、K=96/320/768）五批合并后两板非目标组中位为 1.0012 / 1.0026。仍需考虑分派开销和测量噪声。

**拟合入版本**：[V72](../patches/v72.patch) 在 V7 基础上增加注释、统一使用 `%=` 局部标签、规整空格，并将上游单测形状从 4 组扩到 9 组。正式实测版本是 V7，两个版本的正式驱动 `.text` 逐字节一致（`../results/v72-text.sha256`）。见[上游说明](UPSTREAM.md)与[复测及自对照](VALIDATION.md)。

**K3 X100 补验（单独列示）**：同一 V72 对原版，X100 单核 CPU7、五批 76 形状：M≤4 的 16 形状 **1.3856×**，全 76 形状 **1.0976×**，最大格 `(M=1, N=512, K=64)` **2.6986×**，最低 0.9698×；两版各通过完整 IME1 测试 2,623 项与差分 9,664 项。单板、单时段、有并行负载、无自对照，不并入上表。复算 `python3 ../scripts/k3-report.py`（`k3-x100-supplement.zip`），重跑 `K3_SSH=<别名> bash ../scripts/k3-verify.sh`。

## 复现方法 / Reproduction

输入、关键设置和命令或脚本链接 / Input, settings and commands or a script link

完整步骤见 [`REPRODUCE.md`](REPRODUCE.md)。关键设置：

- **输入**：确定性 INT8（`x[i*k+j]=(i*13+j*5+2)%19-9`、`y[i*k+j]=(i*11+j*7+1)%17-8`），操作数每 19 行 / 17 列重复；`scale` 常数 `0.125f`；`cols_sum` 全零；无 bias、无 row_sum；min/max clip 为 ±1e8。
- **形状**：M ∈ {1,2,3,4,5,7,8,9,11,15,16,17,31,32,33,64,127,128,129} × (N,K) ∈ {(512,64),(512,512),(2048,1024),(1024,2048)} = **76 形状**。
- **精度与线程**：INT8×INT8→INT32 累加后 ×0.125 转 FP32；单核 CPU0；两臂共用同一输入与 epilogue 参数。
- **预热与计时（两臂相同）**：10 × reps 次预热 + 1 个计时块 reps 次调用，`std::chrono::steady_clock`，输出 ns/call；`reps = clamp(4000000/(N·K·⌈M/8⌉), 1, 100)`。
- **配对与汇总**：每批 24 臂 = `[A B B A B A A B] × 3`（A=`formal-v0` 基线，B=`formal-v7`）；每 4 臂为一轮（ABBA 或 BAAB），轮内两对倍率取几何均值；每板 5 批 × 6 轮 = 30 轮；逐形状报 30 轮中位与 MAD。
- **命令**：`bash ../scripts/build.sh v7`（官方单测）、`bash ../scripts/check.sh K1_R1 test -cmake-v7`、`bash ../scripts/formal.sh K1_R1 v7`、`python3 ../scripts/formal_report.py v7`、`python3 ../scripts/formal_audit.py v7`。

## 实测结果 / Results

**耗时对比（含回退）**：以下列出正确性、同机两组耗时及适用范围。作品根目录运行 `python3 scripts/audit_source.py` 可离线复算首测、复测和同二进制对照。

### 1. 正确性

| 检查 | 结果 | 证据 |
|---|---|---|
| 完整 `spine_test_ime1`，V0、V7、V72 各跑两板 | 每次 124 个套件，2,623 项通过，无跳过；V72 已执行新增形状 | `../results/K1_R*-full-cmake-v{0,7,72}-*.txt`，摘要见 `../results/verified-binaries.txt` |
| 扩展差分：V0、V7、V72 分别对照参考值，核对边界和哨兵 | 每版每板 302 形状 × 32 配置，9,664 项通过 | `../results/K1_R*-diff-{multi0,v7,v72}-*.txt` |
| 官方单测 `--gtest_filter=Ime1Mmt4dDequantV2.*`（CMake 构建 `spine_test_ime1`） | Scalar、Native 均 `[ OK ]`，两板 `[ PASSED ] 2 tests` | `../results/K1_R{1,2}-test-cmake-v7-20261231T010620Z.txt`（二进制 `bf13c3d0…`） |
| 每进程每形状在预热前先执行一次，逐元素比较 `out[i]` 与参考 `ref[i/n%19][i%n%17]·0.125f`，未覆盖区必须保持 `-999999.f`，不符返回 3；计时循环内不比较 | 10 个日志 × 24 臂 × 76 形状全部通过 | `../scripts/formal.cc`；10 个 `pair-v7-formal-v0` 日志 |
| 独立只读复核 `python3 ../scripts/formal_audit.py v7` | rc 0，`AUDIT PASSED`；CSV 复算最大绝对差 `base_us=0`、`opt_us=0`、`speedup=4.44e-16`、`mad=4.44e-16`、`lhs_us=0`、`rhs_us=0`，不一致行 0，并核对了 md 摘要 | 本次只读运行（未上板、未写文件） |

### 2. 汇总（每板 5 批 × 6 轮，30 轮中位）

[首轮全表（76×2）](../results/v7-formal.csv) · [原样复测全表](../results/repeat-v7-formal.csv) · [同二进制对照](../results/v90-formal.csv) · [分组对比](../results/summary.md)

第二轮 76 形状几何平均为 1.0373× / 1.0422×，M1–4 子集为 1.1388× / 1.1539×。两板各形状中位数均未再次跌破 0.95。另测合并重复 K 循环的 V8，与 V7 直接对照，M1/2/4 九项几何平均 0.9890× / 1.0026×，R1 最低单格 0.9126×。故保留 V7 的独立单行路径。

| 板 | 全 76 形状等权几何平均 | M≤4 的 16 形状 | 最低格 | <0.95 | gain / uncertain / regression |
|---|---|---|---|---|---|
| K1_R1 | **1.0386×** | **1.1547×** | 0.9706 @ (128,512,64) | 0 | 13 / 63 / 0 |
| K1_R2 | **1.0445×** | **1.1644×** | 0.9435 @ (127,512,64) | 1 | 12 / 63 / 1 |

判定规则（`../scripts/formal_report.py`）：30 轮中位 <0.95 → regression；> 1+max(3%, 2·MAD) → gain；其余 uncertain。

### 3. M≤4 的 16 形状（30 轮中位倍率；基线→V7 为各版本 60 次进程内批均耗时的中位数，单位 µs/次）

| M | N | K | K1_R1 倍率 | 基线→V7 (µs) | MAD | 判定 | K1_R2 倍率 | 基线→V7 (µs) | MAD | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 512 | 64 | 1.5407 | 12.060→7.896 | 0.0537 | gain | 1.5403 | 12.025→7.779 | 0.0465 | gain |
| 1 | 512 | 512 | 1.1331 | 53.614→46.916 | 0.0262 | gain | 1.1360 | 53.684→46.968 | 0.0322 | gain |
| 1 | 2048 | 1024 | 1.0599 | 440.382→415.382 | 0.0524 | uncertain | 1.0914 | 443.422→408.798 | 0.0484 | uncertain |
| 1 | 1024 | 2048 | 1.0607 | 482.567→452.068 | 0.0524 | uncertain | 1.0803 | 490.212→455.401 | 0.0447 | uncertain |
| 2 | 512 | 64 | 1.3945 | 12.389→8.825 | 0.0383 | gain | 1.3876 | 12.420→8.925 | 0.0361 | gain |
| 2 | 512 | 512 | 1.1304 | 53.907→48.066 | 0.0407 | gain | 1.1341 | 53.763→47.553 | 0.0370 | gain |
| 2 | 2048 | 1024 | 1.0790 | 457.693→425.340 | 0.0464 | uncertain | 1.1079 | 468.172→431.068 | 0.0575 | uncertain |
| 2 | 1024 | 2048 | 1.0468 | 484.713→453.923 | 0.0311 | uncertain | 1.0858 | 498.566→457.610 | 0.0699 | uncertain |
| 3 | 512 | 64 | 1.3540 | 12.912→9.600 | 0.0266 | gain | 1.3441 | 12.894→9.630 | 0.0299 | gain |
| 3 | 512 | 512 | 1.1156 | 54.751→49.062 | 0.0333 | gain | 1.1224 | 54.811→49.058 | 0.0303 | gain |
| 3 | 2048 | 1024 | 1.0922 | 490.213→435.945 | 0.0644 | uncertain | 1.0762 | 479.880→443.860 | 0.0753 | uncertain |
| 3 | 1024 | 2048 | 1.0395 | 483.964→460.568 | 0.0508 | uncertain | 1.0508 | 491.837→461.462 | 0.0801 | uncertain |
| 4 | 512 | 64 | 1.2802 | 13.334→10.420 | 0.0284 | gain | 1.2771 | 13.368→10.422 | 0.0198 | gain |
| 4 | 512 | 512 | 1.1106 | 55.157→49.955 | 0.0342 | gain | 1.1072 | 55.294→50.071 | 0.0438 | gain |
| 4 | 2048 | 1024 | 1.1090 | 532.420→494.358 | 0.0533 | gain | 1.1257 | 541.106→486.546 | 0.0758 | uncertain |
| 4 | 1024 | 2048 | 1.0575 | 485.610→460.235 | 0.0481 | uncertain | 1.0771 | 494.983→463.526 | 0.0489 | uncertain |

这 16 形状里 15 个的批间方向为 5/5（6 轮中位 >1 的批次数），`(3,1024,2048)` 为 4/5。全部 152 行（2 板 × 76 形状）见 `../results/v7-formal.csv`；每臂每次调用的原始 ns 值在 10 个日志的 `row` 行内。

### 4. 其他 gain 形状

| 形状 | K1_R1 | K1_R2 |
|---|---|---|
| (9, 512, 64) | 1.2168 | 1.2155 |
| (11, 512, 64) | 1.1468 | 1.1499 |
| (17, 512, 64) | 1.1256 | 1.1330 |
| (33, 512, 64) | 1.0597 | 1.0652 |

### 5. 回退与边界

- **唯一 <0.95**（首轮 `../results/v7-formal.csv` 口径）：`K1_R2` `(127,512,64)` 0.9435（MAD 0.1284，批间方向 1/5，verdict = regression）。同组 M=127/128/129 两板互相矛盾：`K1_R1` 0.9833 / 0.9706 / 1.0020，`K1_R2` 0.9435 / 1.0314 / 1.0322，MAD 0.07–0.19。审计诊断：该 regression 形状的 5 批中位并非全部 <0.95。
- **大 K**：仅 R1 的 (4,2048,1024) 以 1.1090× 超过门槛，另一板同形状未过线，不能推断长 K 有稳定收益。
- **非目标形状（`mr ≥ 5`）**：除上述一格外无 <0.95。首轮和复测的分组几何平均见[分组表](../results/summary.md)。
- **跨日验证**（另一形状集 54 形状）：五批合并下尾块 M∈{1,2,3,4} 组中位 1.1760 / 1.1878，混合 M∈{10,11,12} 1.0448 / 1.0330，非目标 M∈{5,8} 1.0012（0.992–1.029）/ 1.0026（0.996–1.018）。跨日单批 R2 的 (8,768,768) 为 0.948×；五批合并后两板各 54 格均未低于 0.95。
- **估计量敏感性**（审计诊断，非 CSV 检查项）：若改用「5 批中位」估计量，`K1_R1` 有 10 个、`K1_R2` 有 15 个形状的 verdict 会变化，集中在长 K 与大 M 形状。

### 6. 打包成本（单列，不计入耗时列）

打包使用独立的朴素拷贝（8 字节 `memcpy`），每次先预热一次，再记录第二次拷贝；不计分配和补零。RHS 每组 (N,K) 共享一个记录值，LHS 逐形状记录。以 `K1_R1` 为例：RHS 为 24.08 / 215.49 / 2130.81 / 2368.78 µs，分别对应 (512,64) / (512,512) / (2048,1024) / (1024,2048)。完整数据见 CSV 的 `lhs_us` / `rhs_us` 列。

### 7. 证据文件

| 内容 | 文件 |
|---|---|
| 逐形状结果（152 行） | `../results/v7-formal.csv` |
| 汇总与日志清单 | `../results/v7-formal.md` |
| 10 份配对日志（每板 5 批 × 24 臂） | `../results/K1_R1-pair-v7-formal-v0-20261231T01{0130,0223,0315,0407,0459}Z.txt`、`../results/K1_R2-pair-v7-formal-v0-20261231T01{0130,0223,0319,0410,0503}Z.txt` |
| 官方单测日志 | `../results/K1_R{1,2}-test-cmake-v7-20261231T010620Z.txt` |
| 跨日批复算 | `../scripts/armstate.py`、`../results/*-pair-v7-fresh-v0-*.txt` |
| 补丁 | `../patches/v7.patch`（正式实测）、`../patches/v72.patch`（拟合入） |
| 脚本 | `../scripts/{formal.cc,formal.sh,formal_report.py,formal_audit.py,build.sh,pair.sh,check.sh,scan-build.sh,upstream.py}` |

### 8. 覆盖范围

76 形状（19 个 M × 4 组 (N,K)）；INT8×INT8→FP32，`scale` 常数 0.125、`cols_sum` 全零、无 bias / row_sum、clip ±1e8；单核 CPU0。打包成本单列（见第 6 节）。本补丁未测多线程与端到端模型：K3 A100 上现成 EP 的 ViT-B/16 INT8 8 线程对 4 线程 P50 配对倍率中位 1.4884× 属于运行配置对照，不归因于本补丁。
