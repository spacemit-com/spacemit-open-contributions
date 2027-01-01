# 补充图表与证据细节

本页是 [README.md](README.md) 的附录，内容全部来自正式记录；数字与 README、`../results/` 的 CSV 一致。

## A. 其他 gain 形状与补充图表

![图 8 K3 X100 与 K1 的加速比对照](../figures/fig8_k3_vs_k1.png)

*图 8：K3 X100 与 K1（两板首测几何平均）的逐形状倍率对照，对角线为两者相等。同一改动在 X100 上的倍率更高（M1 N512 K64 为 2.70× 对 1.54×），非目标形状两个平台都在 1.0 附近。*

**其他 gain 形状**（M≥5，尾块 mr≤4）

| 形状 | K1_R1 | K1_R2 |
|---|---|---|
| (9, 512, 64) | 1.2168 | 1.2155 |
| (11, 512, 64) | 1.1468 | 1.1499 |
| (17, 512, 64) | 1.1256 | 1.1330 |
| (33, 512, 64) | 1.0597 | 1.0652 |


![图 2 16 个目标形状的加速比](../figures/fig2_target16.png)

*图 2：M=1–4 的 16 个目标形状。左：两块 K1 的首测与原样复测；右：K3 X100 补验（单独列示）。柱上数字为 30 轮中位倍率。*

![图 3 两组原始耗时](../figures/fig3_raw_time_target.png)

*图 3：同板、同输入下两臂的每次调用耗时（对数轴；60 次进程内批均耗时的中位数，µs/次），柱上为 CSV 的 30 轮中位倍率。原始数值见 CSV 的 `base_us` / `opt_us` 列与日志的 `row` 行。*

![图 4 轮间离散度](../figures/fig4_round_ratios.png)

*图 4：轮间离散度。同一形状的 30 轮倍率（点为单轮，箱体为四分位），底部数字为 30 轮中位；虚线为 0.95 与 1.03。`(127,512,64)` 在 R2 的中位 0.944、箱须 0.66–1.31（另有一轮 1.79 的离群值），是唯一 <0.95 的格；同一形状在 R1 为 0.983（箱须 0.67–1.46）。该形状每次调用约 210 µs，单轮波动却明显大于相邻的 M=64（约 106 µs，箱须 0.86–1.13），原因未定位；因此判定用 30 轮中位而不是单轮。*

![图 5 首测 vs 复测](../figures/fig5_first_vs_repeat.png)

*图 5：首测 vs 原样复测（逐形状 30 轮中位，对角线为完全一致）。两轮各自重新起进程；唯一首轮 <0.95 的格 `(127,512,64)` 复测为 0.984。*

![图 6 判定图](../figures/fig6_verdict_map.png)

*图 6：判定图。横轴为 30 轮中位倍率，纵轴为 MAD；斜线下方的绿色区域为 gain（倍率 > 1 + max(3%, 2·MAD)，即 MAD < (倍率−1)/2），红色为 <0.95 的 regression，其余为 uncertain。*

![图 7 V7 与 A/A 的分布](../figures/fig7_aa_ecdf.png)

*图 7：V7 与同二进制 A/A（原版复制为两个角色）各 152 个倍率的累计分布（范围见标题）。A/A 集中在 1.0 附近；V7 的右尾是 M≤4 的目标形状。*

## B. 评审后补充扫描（完整表）

基线 V0 对合入版 V72g。

**余数深度**（驱动 `../scripts/formal-rem.cc`）：N=512，K ∈ {8,24,25,33,41,56,65} 即 K8 tile 数 1,3,4,5,6,7,9，使 mr≤4 路径的尾循环以 1–3 个余数 tile 执行；M ∈ {1,2,3,4,5,7,8,9}。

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

**小宽度**（驱动 `../scripts/formal-tiny.cc`）：N ∈ {15,17}，K ∈ {32,41}，M ∈ {1,2,3,4,5,7,8,9}；单元格为两板 30 轮中位的范围。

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

**K3 X100 上的同两组扫描**（同一组二进制直接 scp 到 K3，CPU7、nice 15、空闲门，5 批 × 6 轮，2 GHz，51–53 °C；`../results/K3_X100-{rem,tiny}-pair-v72g-formal-*-v0-*.txt`，复算 `python3 ../scripts/k3-sweep-report.py`）：

| | 余数深度（N=512） | 小宽度（N=15/17，K=32/41） |
|---|---:|---:|
| M=1–4：gain 数 / 几何平均 / 最小 | 28/28，2.271×，1.637× | 16/16，—，1.324× |
| M=1，K=41 / M=4，K=41 | 2.888× / 1.671× | — |
| M=5、7、8：范围 | 0.981–1.000× | 0.989–1.015× |
| M=9：范围 | 1.421–1.581× | 1.362–1.463× |
| regression 数 | 0 | 0 |

## C. 正确性与合入版的逐项核对

| 检查 | 结果 | 证据 |
|---|---|---|
| 完整 `spine_test_ime1`，V0、V7、V72 各跑两板 | 每次 124 个套件，2,623 项通过，无跳过；V72 已执行新增形状 | `../results/K1_R*-full-cmake-v{0,7,72}-*.txt`，摘要见 `../results/verified-binaries.txt` |
| 扩展差分：V0、V7、V72 分别对照参考值，核对边界和哨兵 | 每版每板 302 形状 × 32 配置，9,664 项通过 | `../results/K1_R*-diff-{multi0,v7,v72}-*.txt` |
| 官方单测 `--gtest_filter=Ime1Mmt4dDequantV2.*`（CMake 构建 `spine_test_ime1`） | Scalar、Native 均 `[ OK ]`，两板 `[ PASSED ] 2 tests` | `../results/K1_R{1,2}-test-cmake-v7-20261231T010620Z.txt`（二进制 `bf13c3d0…`） |
| 每进程每形状在预热前先执行一次，逐元素比较 `out[i]` 与参考 `ref[i/n%19][i%n%17]·0.125f`，未覆盖区必须保持 `-999999.f`，不符返回 3；计时循环内不比较 | 10 个日志 × 24 臂 × 76 形状全部通过 | `../scripts/formal.cc`；10 个 `pair-v7-formal-v0` 日志 |
| 独立只读复核 `python3 ../scripts/formal_audit.py v7` | rc 0，`AUDIT PASSED`；CSV 复算最大绝对差 `base_us=0`、`opt_us=0`、`speedup=4.44e-16`、`mad=4.44e-16`、`lhs_us=0`、`rhs_us=0`，不一致行 0，并核对了 md 摘要 | 本次只读运行（未上板、未写文件） |

**合入版 V72f / V72g 的细节**：上游 PR **[spacemit-com/spine-kernel#18](https://github.com/spacemit-com/spine-kernel/pull/18)** 提交的是 [V72f](../patches/v72f.patch)：在 V7 基础上增加注释、统一使用 `%=` 局部标签、将上游单测形状从 4 组扩到 9 组，并按上游 pre-commit 钩子（clang-format 19.1.6）规整格式；相对 [V72](../patches/v72.patch) 只有空白差异。正式实测版本是 V7：V72、V72f 的正式驱动 `.text` 与 V7 逐字节一致（155,780 字节，`../results/v72f-text.sha256`），V72f 的正式驱动 ELF 更与 V72 整文件相同；V72f 在两板各通过完整 IME1 单测 2,623 项与差分 9,664 组，基于 main `f9db9eba` 重建的套件两板各 2,888 项通过（`../results/K1_R*-full-cmake-main72f-*.txt`）。按上游评审意见，PR 的第二、三个提交是源码级重构 [V72g](../patches/v72g.patch)：两段相同的 K 循环合并为带标签参数的宏，逐行后处理参数化，汇编串按 IME1 列布局对齐，并增加 `{1,15,41}`、`{5,15,41}` 两组测试形状，宏旁注明 VLEN=256 的前提、宏内 `\n\t` 对齐；展开后的指令序列与 V72f 完全一致，正式驱动 `.text` 仍与 V7 相同（`../results/v72g-text.sha256`），两板单测 2,623 项、差分与 main 上的 2,888 项均通过。见[上游说明](UPSTREAM.md)与[复测及自对照](VALIDATION.md)。

**变异测试（夹具对多余存储的敏感度）**：在生成的 V72g 树上删去 2–4 行路径的两处退出检查（`../patches/mutant-exitchecks.patch`，4 行），使 mr=2/3 时也写满 4 行。K1_R1 上该突变体使 25 个测试在 `mmt4d_dequant_v2_test.h:178` 的整缓冲区比较处失败（`Ime1Mmt4dDequantV2.Native` + 24 个 M=2/M=3 参数化用例，`../results/K1_R1-full-cmake-mut-*.txt`），基准驱动在第一个 M=2 形状以退出码 3 终止；未改动的头全部通过。

**重构前后生成代码比较**：用两个 riscv64 CI job 的工具链、构建类型与选项（依赖取自同哈希本地副本）分别构建 `libspekernel.a`，GCC 与 Clang 各 154 个成员中 153 个逐字节相同；唯一不同的是含改动内核的 IME1 `spe_mmt4d_quantize_v2.cc.o`，仅符号表/字符串表不同（单行路径两个汇编标签改名，`%=` 标签无 `.L` 前缀故进入符号表），所有代码段原始字节相同。记录 `../results/v72g-objcmp.txt`、`../results/v72g-objcmp-member115.txt`。

**拟合入补丁的机器码核对**：`python3 ../scripts/v72f.py`（从基线 `00a592a` 生成 V72f 树与补丁，断言相对 V72 仅空白差异）→ `SOURCE=build/src-v72f bash ../scripts/scan-build.sh formal -v72f` → 对比 `build/formal-v72f` 与 `build/formal-v7` 的 `.text`（`../results/v72f-text.sha256`）。V72f 的正式驱动 ELF 与 V72 整文件相同；V72g 展开后的指令序列与 V72f 完全一致。

**RVV-only 构建**：main + V72g 以 `-DSPINE_KERNEL_ENABLE_IME1=OFF -DSPINE_KERNEL_ENABLE_IME2=OFF` 构建，`spine_test` 在 K1 上 1,115 项通过、65 项跳过（要求 `vlenb = 128` 的 RVV MMT4D 测试）、0 失败（`../results/K1_R1-full-cmake-rvvonly-main72g-*.txt`）。

**K3 两类核补验（PR 头）**：X100（IME1）完整套件 2,888/2,888，差分 9,664 + 2,784 组通过；A100（IME2，VLEN 1024，经 SpineRuntime 0.7.6）共享测试头 11 形状 264 次非空调用 × 2 轮通过。

## D. 证据文件索引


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

## E. 补充说明

- [模型级归因](../notes/model-attribution.md)：现成 INT8 模型上补丁路径覆盖的 FLOPs 估算收益上界约 0.002%，故未做模型级 A/B。
- [K3 X100 记录](../notes/k3.md)、[A100 共享测试记录](../notes/a100.md)。
- `../a100/`：K3 A100 上的探索性实验（多核扩展、DMA 搬运、ViT-B/16 线程配置对照），含负结果与同二进制重测；与本补丁无直接关系，单独归档。
