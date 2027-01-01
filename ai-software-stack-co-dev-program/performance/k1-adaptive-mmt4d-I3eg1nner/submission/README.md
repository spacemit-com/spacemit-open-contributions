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
- `mr ∈ {2,3,4}`（`li t0,4; bgt %[mr],t0,L_v6_m8%=` 之后的分支）：只读每个 64 字节 LHS 块的前 32 字节，仅计算前 4 行（4 组累加器保活到最后一行写回）；逐行提取后各自做 colsum / row_sum（偏移 0/4/8/12）/ scale / bias / min-max，`mr=2`、`mr=3` 在第 2、3 行写回后提前结束。
- `mr ≥ 5`：经过四条前置分派指令后执行原 M8 宏序列，clobber 列表扩展到 `v0–v31`。

**实测结论**（同板配对，每板 5 批 × 6 轮 = 30 轮）：全 76 形状等权几何平均 `K1_R1` **1.0386×**、`K1_R2` **1.0445×**；`M≤4` 的 16 形状 **1.1547× / 1.1644×**；最大格 `(M=1, N=512, K=64)` **1.5407× / 1.5403×**。

**适用条件与新发现**：

1. 收益集中在 `mr ∈ {1,2,3,4}` 且 K ≤ 512：M∈{1,2,3,4} 在 (512,64) 与 (512,512) 全部判为 gain（1.11–1.54×）；M∈{9,11,17,33} 在 (512,64) 也判为 gain（1.06–1.22×）。
2. 大 K 衰减：M∈{1,2,3,4} 在 (2048,1024) 与 (1024,2048) 为 1.04–1.13×，两板共 16 格中 15 格 uncertain，只有 R1 的 (4,2048,1024) 为 gain。各格有 4–5 批方向为正。
3. 唯一 <0.95 的格是 `K1_R2` `(127,512,64)` **0.9435**（MAD 0.1284，批间方向 1/5；首轮 `../results/v7-formal.csv` 口径）；同组 M=127/128/129 在两板上互相矛盾，MAD 0.07–0.19。
4. 首轮回退项在完整复测中为 0.9841×。另一个跨日形状集（54 形状，N=384/768、K=96/320/768）五批合并后两板非目标组中位为 1.0012 / 1.0026。仍需考虑分派开销和测量噪声。

**拟合入版本**：上游 PR **[spacemit-com/spine-kernel#18](https://github.com/spacemit-com/spine-kernel/pull/18)** 提交的是 [V72f](../patches/v72f.patch)：在 V7 基础上增加注释、统一使用 `%=` 局部标签、将上游单测形状从 4 组扩到 9 组，并按上游 pre-commit 钩子（clang-format 19.1.6）规整格式；相对 [V72](../patches/v72.patch) 只有空白差异。正式实测版本是 V7：V72、V72f 的正式驱动 `.text` 与 V7 逐字节一致（155,780 字节，`../results/v72f-text.sha256`），V72f 的正式驱动 ELF 更与 V72 整文件相同；V72f 在两板各通过完整 IME1 单测 2,623 项与差分 9,664 组，基于 main `f9db9eba` 重建的套件两板各 2,888 项通过（`../results/K1_R*-full-cmake-main72f-*.txt`）。按上游评审意见，PR 的第二、三个提交是源码级重构 [V72g](../patches/v72g.patch)：两段相同的 K 循环合并为带标签参数的宏，逐行后处理参数化，汇编串按 IME1 列布局对齐，并增加 `{1,15,41}`、`{5,15,41}` 两组测试形状，宏旁注明 VLEN=256 的前提、宏内 `\n\t` 对齐；展开后的指令序列与 V72f 完全一致，正式驱动 `.text` 仍与 V7 相同（`../results/v72g-text.sha256`），两板单测 2,623 项、差分与 main 上的 2,888 项均通过。见[上游说明](UPSTREAM.md)与[复测及自对照](VALIDATION.md)。

**K3 X100 补验（单独列示）**：同一 V72 对原版，X100 单核 CPU7、五批 76 形状：M≤4 的 16 形状 **1.3856×**，全 76 形状 **1.0976×**，最大格 `(M=1, N=512, K=64)` **2.6986×**，最低 0.9698×；两版各通过完整 IME1 测试 2,623 项与差分 9,664 项。单板、单时段、有并行负载、无自对照，不并入上表。复算 `python3 ../scripts/k3-report.py`（`k3-x100-supplement.zip`），重跑 `K3_SSH=<别名> bash ../scripts/k3-verify.sh`。

![图 8 K3 X100 与 K1 的加速比对照](../figures/fig8_k3_vs_k1.png)

*图 8：K3 X100 与 K1（两板首测几何平均）的逐形状倍率对照，对角线为两者相等。同一改动在 X100 上的倍率更高（M1 N512 K64 为 2.70× 对 1.54×），非目标形状两个平台都在 1.0 附近。*

## 复现方法 / Reproduction

输入、关键设置和命令或脚本链接 / Input, settings and commands or a script link

完整步骤见 [`REPRODUCE.md`](REPRODUCE.md)。关键设置：

- **输入**：确定性 INT8（`x[i*k+j]=(i*13+j*5+2)%19-9`、`y[i*k+j]=(i*11+j*7+1)%17-8`），操作数每 19 行 / 17 列重复；`scale` 常数 `0.125f`；`cols_sum` 全零；无 bias、无 row_sum；min/max clip 为 ±1e8。
- **形状**：M ∈ {1,2,3,4,5,7,8,9,11,15,16,17,31,32,33,64,127,128,129} × (N,K) ∈ {(512,64),(512,512),(2048,1024),(1024,2048)} = **76 形状**。
- **精度与线程**：INT8×INT8→INT32 累加后 ×0.125 转 FP32；单核 CPU0；两臂共用同一输入与 epilogue 参数。
- **预热与计时（两臂相同）**：10 × reps 次预热 + 1 个计时块 reps 次调用，`std::chrono::steady_clock`，输出 ns/call；`reps = clamp(4000000/(N·K·⌈M/8⌉), 1, 100)`。
- **配对与汇总**：每批 24 臂 = `[A B B A B A A B] × 3`（A=`formal-v0` 基线，B=`formal-v7`）；每 4 臂为一轮（ABBA 或 BAAB），轮内两对倍率取几何均值；每板 5 批 × 6 轮 = 30 轮；逐形状报 30 轮中位与 MAD。
- **命令**：`bash ../scripts/build.sh v7`（官方单测）、`bash ../scripts/check.sh K1_R1 test -cmake-v7`、`bash ../scripts/formal.sh K1_R1 v7`、`python3 ../scripts/formal_report.py v7`、`python3 ../scripts/formal_audit.py v7`；图表 `python3 ../scripts/figures.py`；离线复算 `python3 ../scripts/audit_source.py`。
- **拟合入补丁的机器码核对**：`python3 ../scripts/v72f.py`（从基线 `00a592a` 生成 V72f 树与补丁，断言相对 V72 仅空白差异）→ `SOURCE=build/src-v72f bash ../scripts/scan-build.sh formal -v72f` → 对比 `build/formal-v72f` 与 `build/formal-v7` 的 `.text`（`../results/v72f-text.sha256`）。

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

**图表**：全部由 `../scripts/figures.py` 从 `../results/*.csv` 与 10 份原始配对日志生成（`python3 scripts/figures.py`），图内数字与上表和 CSV 一致。

![图 9 分组几何平均](../figures/fig9_group_summary.png)

*图 9：分组几何平均。各组、各板单独计算，不合并；K3 X100 为单板单时段，单独列示。M1–4 的 K64 组 1.38–1.39×、K512 组 1.11–1.13×、K1024 组 1.05–1.10×、K2048 组 1.04–1.08×；mr≥5 的 40 个形状（余行或整块，走原路径）0.994–1.001×；整块加 1–4 行尾的 20 个形状 1.041–1.043×。*

![图 1 加速比随 M 的变化](../figures/fig1_speedup_by_m.png)

*图 1：76 个形状的加速比随 M 的变化（四组 (N,K) 各一面板）。黄色区为 M≤4（mr≤4 专用路径）；实线为首测、虚线为原样复测；× 为首轮 <0.95 的格。M=9/11/17/33/129 的尾块同样走专用路径，但只占一个整块之外的一小部分，倍率在 1.00–1.22× 之间且两板不一致。*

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

![图 2 16 个目标形状的加速比](../figures/fig2_target16.png)

*图 2：M=1–4 的 16 个目标形状。左：两块 K1 的首测与原样复测；右：K3 X100 补验（单独列示）。柱上数字为 30 轮中位倍率。*

![图 3 两组原始耗时](../figures/fig3_raw_time_target.png)

*图 3：同板、同输入下两臂的每次调用耗时（对数轴；60 次进程内批均耗时的中位数，µs/次），柱上为 CSV 的 30 轮中位倍率。原始数值见 CSV 的 `base_us` / `opt_us` 列与日志的 `row` 行。*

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

![图 4 轮间离散度](../figures/fig4_round_ratios.png)

*图 4：轮间离散度。同一形状的 30 轮倍率（点为单轮，箱体为四分位），底部数字为 30 轮中位；虚线为 0.95 与 1.03。`(127,512,64)` 在 R2 的中位 0.944、箱须 0.66–1.31（另有一轮 1.79 的离群值），是唯一 <0.95 的格；同一形状在 R1 为 0.983（箱须 0.67–1.46）。该形状每次调用约 210 µs，单轮波动却明显大于相邻的 M=64（约 106 µs，箱须 0.86–1.13），原因未定位；因此判定用 30 轮中位而不是单轮。*

![图 5 首测 vs 复测](../figures/fig5_first_vs_repeat.png)

*图 5：首测 vs 原样复测（逐形状 30 轮中位，对角线为完全一致）。两轮各自重新起进程；唯一首轮 <0.95 的格 `(127,512,64)` 复测为 0.984。*

![图 6 判定图](../figures/fig6_verdict_map.png)

*图 6：判定图。横轴为 30 轮中位倍率，纵轴为 MAD；斜线下方的绿色区域为 gain（倍率 > 1 + max(3%, 2·MAD)，即 MAD < (倍率−1)/2），红色为 <0.95 的 regression，其余为 uncertain。*

**余数深度补充扫描**（上游评审后补测；基线 V0 对上游 PR 当前内容 V72g，驱动 `../scripts/formal-rem.cc`，协议与正式对照相同：双板各 5 批 × 6 轮，N=512，K ∈ {8,24,25,33,41,56,65} 即 K8 tile 数 1,3,4,5,6,7,9，使 mr≤4 路径的尾循环以 1–3 个余数 tile 执行；M ∈ {1,2,3,4,5,7,8,9}）：

| | K1_R1 | K1_R2 |
|---|---:|---:|
| M=1–4，全部 28 形状：gain 数 / 几何平均 / 最小 | 28/28，1.566×，1.239× | 28/28，1.569×，1.223× |
| M=1–4，仅非空余数（24 形状，K=25 无余数）：gain 数 / 几何平均 | 24/24，1.556× | 24/24，1.561× |
| M=1，K=41（4 tile + 2） | 1.893× | 1.901× |
| M=4，K=41 | 1.321× | 1.314× |
| M=5、7、8（原 M8 路径，21 形状）：范围 | 0.985–1.019× | 0.981–1.010× |
| M=9（整块 + 1 行尾，7 形状）：范围 | 1.184–1.395× | 1.180–1.400× |

逐形状数据 `../results/rem-v72g-rem-formal.csv`，原始日志 `../results/rem-K1_R*-pair-v72g-formal-rem-v0-*.txt`。

**小宽度补充扫描**（上游自动评审点名"15 列、深度 32 与 41"；驱动 `../scripts/formal-tiny.cc`，协议同上，N ∈ {15,17}，K ∈ {32,41}，M ∈ {1,2,3,4,5,7,8,9}；单元格为两板 30 轮中位的范围）：

| M | N = 15, K = 32 | N = 15, K = 41 | N = 17, K = 32 | N = 17, K = 41 |
|---|---:|---:|---:|---:|
| 1 | 1.630x | 1.600-1.604x | 1.793-1.794x | 1.744x |
| 2 | 1.441-1.442x | 1.433x | 1.536-1.538x | 1.516-1.518x |
| 3 | 1.340x | 1.347-1.348x | 1.411-1.413x | 1.383-1.385x |
| 4 | 1.227x | 1.224-1.226x | 1.261x | 1.249-1.250x |
| 5 | 0.993-0.994x | 0.994x | 0.992-0.996x | 0.994-0.995x |
| 7 | 0.993-0.994x | 0.995-0.996x | 0.994-0.995x | 0.995x |
| 8 | 0.995x | 0.995x | 0.995x | 0.994-0.995x |
| 9 | 1.279-1.281x | 1.268-1.269x | 1.308x | 1.288-1.291x |

基线调用 0.33–1.17 µs、改动版 0.20–0.90 µs；M=5/7/8 为 0.992–0.996×（未达 0.95× 回退线），M=1–4 最小 1.224×，M=9 1.27–1.31×。逐形状数据 `../results/tiny-v72g-tiny-formal.csv`，原始日志 `../results/tiny-K1_R*-pair-v72g-formal-tiny-v0-*.txt`。

**K3 X100 上的同两组扫描**（同一组二进制直接 scp 到 K3，CPU7、nice 15、空闲门，5 批 × 6 轮，2 GHz，51–53 °C；`../results/K3_X100-{rem,tiny}-pair-v72g-formal-*-v0-*.txt`，复算 `python3 ../scripts/k3-sweep-report.py`）：

| | 余数深度（N=512） | 小宽度（N=15/17，K=32/41） |
|---|---:|---:|
| M=1–4：gain 数 / 几何平均 / 最小 | 28/28，2.271×，1.637× | 16/16，—，1.324× |
| M=1，K=41 / M=4，K=41 | 2.888× / 1.671× | — |
| M=5、7、8：范围 | 0.981–1.000× | 0.989–1.015× |
| M=9：范围 | 1.421–1.581× | 1.362–1.463× |
| regression 数 | 0 | 0 |

**变异测试（夹具对多余存储的敏感度）**：在生成的 V72g 树上删去 2–4 行路径的两处退出检查（`../patches/mutant-exitchecks.patch`，4 行），使 mr=2/3 时也写满 4 行。K1_R1 上该突变体使 25 个测试在 `mmt4d_dequant_v2_test.h:178` 的整缓冲区比较处失败（`Ime1Mmt4dDequantV2.Native` + 24 个 M=2/M=3 参数化用例，`../results/K1_R1-full-cmake-mut-*.txt`），基准驱动在第一个 M=2 形状以退出码 3 终止；未改动的头全部通过。

**重构前后生成代码比较**（上游提交 `88f98ab` 对 `f94ae9f`）：用两个 riscv64 CI job 的工具链、构建类型与选项（依赖取自同哈希本地副本）分别构建 `libspekernel.a`，GCC 与 Clang 各 154 个成员中 153 个逐字节相同；唯一不同的是含改动内核的 IME1 `spe_mmt4d_quantize_v2.cc.o`，仅符号表/字符串表不同（单行路径两个汇编标签改名，`%=` 标签无 `.L` 前缀故进入符号表），所有代码段原始字节相同。记录 `../results/v72g-objcmp.txt`、`../results/v72g-objcmp-member115.txt`。

![图 7 V7 与 A/A 的分布](../figures/fig7_aa_ecdf.png)

*图 7：V7 与同二进制 A/A（原版复制为两个角色）各 152 个倍率的累计分布（范围见标题）。A/A 集中在 1.0 附近；V7 的右尾是 M≤4 的目标形状。*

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
| 补丁 | `../patches/v7.patch`（正式实测）、`../patches/v72.patch`、`../patches/v72f.patch`（clang-format 19.1.6 规整）、`../patches/v72g.patch`（上游 PR 当前内容 = V72f + 评审后源码级重构） |
| K3 X100 补验（PR 头） | 套件与差分 `../results/K3_X100-head-prhead142b528-*.txt`、`../results/K3_X100-diff-multihead-*.txt`；A100 共享测试头 `../results/K3_A100-head-*.txt`（264 次 × 2 轮）；扫描 `../results/K3_X100-{rem,tiny}-pair-*.txt`、`../results/K3_X100-{rem,tiny}-v72g-formal.csv`；脚本 `../scripts/k3-verify-head.sh`、`../scripts/k3-sweep.sh`、`../scripts/a100-build-head.py` |
| 小宽度扫描 | `../scripts/formal-tiny.cc`；`../results/tiny-v72g-tiny-formal.{{csv,md}}`；`../results/tiny-K1_R*-pair-v72g-formal-tiny-v0-*.txt` |
| 生成代码比较 | `../results/v72g-objcmp.txt`、`../results/v72g-objcmp-member115.txt` |
| 变异测试 | `../patches/mutant-exitchecks.patch`；`../results/K1_R1-full-cmake-mut-*.txt` |
| 余数深度扫描 | `../scripts/formal-rem.cc`；`../results/rem-v72g-rem-formal.{csv,md}`；`../results/rem-K1_R*-pair-v72g-formal-rem-v0-*.txt` |
| RVV-only 构建 | `../results/K1_R1-full-cmake-rvvonly-main72g-*.txt`（IME1/IME2 关闭：1,115 通过、65 跳过、0 失败） |
| V72f / V72g 核对 | `.text` 摘要 `../results/v72f-text.sha256`、`../results/v72g-text.sha256`；单测 `../results/K1_R*-full-cmake-v72{f,g}-*.txt`、`../results/K1_R*-full-cmake-main72{f,g}-*.txt`（main `f9db9eba`，2,888 项）；差分 `../results/K1_R*-diff-v72{f,g}-*.txt` |
| 图表 | `../figures/fig1…fig9*.png`，生成脚本 `../scripts/figures.py` |
| 脚本 | `../scripts/{formal.cc,formal.sh,formal_report.py,formal_audit.py,build.sh,pair.sh,check.sh,scan-build.sh,upstream.py}` |

### 8. 覆盖范围

76 形状（19 个 M × 4 组 (N,K)）；INT8×INT8→FP32，`scale` 常数 0.125、`cols_sum` 全零、无 bias / row_sum、clip ±1e8；单核 CPU0。打包成本单列（见第 6 节）。本补丁未测多线程与端到端模型：K3 A100 上现成 EP 的 ViT-B/16 INT8 8 线程对 4 线程 P50 配对倍率中位 1.4884× 属于运行配置对照，不归因于本补丁。
