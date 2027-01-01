# SpacemiT K3 SpineKernel RVV 1.0 算子优化（LayerNorm / Tanh）与 NeuPAN 实时机器人端到端闭环验证

> **活动赛道**：进迭时空 AI 软件栈共建计划 · 性能优化赛道（`Refs #2`）
> **核心交付**：两项独立的 `spacemit-com/spine-kernel` RVV 1.0 算子优化（`spe_layernorm_nc`、`spe_unary<Tanh>`）+ 算子融合边界实测（含回退归因）+ 窄矩阵 `Linear` 分块与原版 `hanruihua/NeuPAN` 实时机器人避障闭环验证。

**作者与分工 / Authors and roles**

- **[@Natsiie](https://github.com/Natsiie)**：选题与瓶颈定位、优化方案设计与决策、K3 X100/A100 双核实测与精度/闭环验收、上游 PR 与最终报告审阅提交。
- **AI 辅助说明**：开发过程中借助 AI 编程助手辅助起草 RVV Intrinsics / 基准测试脚本、整理数据与撰写文档；所有实测数据、汇编零溢出审计与闭环结果均在真实 SpacemiT K3 硬件上独立编译运行复验。

**设备、系统和关键版本 / K1 or K3, OS and software versions**

| 项目 | 实测环境信息 |
| :--- | :--- |
| **设备型号** | `SpacemiT K3 BS01DCMA`（16 核异宽融合：8× X100 + 8× A100，16 GiB RAM） |
| **核心与向量拓扑** | **CPU 0–7**：`spacemit,x100`（`VLEN = 256 bit`，`vlenb = 32 B`，`VLMAX(e32m1) = 8`）<br>**CPU 8–15**：`spacemit,a100`（`VLEN = 1024 bit`，`vlenb = 128 B`，`VLMAX(e32m1) = 32`，每核 384 KiB TCM，主频 1.8 GHz） |
| **操作系统** | `Bianbu 4.0.5`（`GNU/Linux 6.18.3-generic riscv64`） |
| **编译器与选项** | `g++ (Bianbu 15.2.0-16ubuntu1bb5) 15.2.0`，`-O3 -march=rv64gcv_zba_zbb`（官方单测开启 `_zfh_zvfh`） |
| **运行时与绑核** | **A100 核**：板载 `SpeRT`（`/usr/lib/libspert.so.0.6.3`）`spine_require_stream_with_config(1, &core=8)` 固定单核 `CPU 8`<br>**X100 核**：`taskset -c 0` 固定单核 `CPU 0` |
| **上游代码基线** | `spacemit-com/spine-kernel` 最新主干 commit `ca3f8b0`<br>`hanruihua/NeuPAN` commit `62d5928`（预训练权重 `example/model/diff_robot_default/model_5000.pth`） |
| **关联上游 PR** | - **PR 1（`spe_layernorm_nc`）**：[spacemit-com/spine-kernel#21](https://github.com/spacemit-com/spine-kernel/pull/21)（commit `7f342c2`，`clang-format 19.1.6` 零违规）<br>- **PR 2（`_spe_unary_f32f32_tanh`）**：[spacemit-com/spine-kernel#22](https://github.com/spacemit-com/spine-kernel/pull/22)（commit `844355c`，`clang-format 19.1.6` 零违规） |

---

## 本次贡献 / Contribution

从真实机器人实时局部规划模型 `hanruihua/NeuPAN`（6 层 `ObsPointNet`，特征维 `C = 32`，单帧点云 `N = 1100`）在 SpacemiT K3 异宽拓扑（`X100 VLEN=256` + `A100 VLEN=1024`）上的部署痛点出发，分 **4 个相互独立、互不混淆的模块** 完成优化与边界实测：

### 贡献一（独立上游 [PR #21](https://github.com/spacemit-com/spine-kernel/pull/21)）：`SpineKernel` `spe_layernorm_nc<float>` VLA 四级寄存器驻留优化
- **改动文件**：`src/rvv/spe_norm_nc.cc`、`tests/unit-tests/common/test_layernorm_nc.cc`（基于最新主干 `ca3f8b0`，commit `7f342c2`）
- **发现的跨宽度退化问题**：在 `1100 × 32` 下，最新主干 `ca3f8b0` 的 `LayerRows` 固定使用 `e32m4` 并在 `ReduceSum` 中对 `vfredosum_vs_f32m4` 拉满 `VLMAX`，导致向量宽度大 4 倍的 **A100（`467.91 µs`）反而比 X100（`113.43 µs`）慢 4.13×**（`VLMAX(e32m4)=128` 造成 75% 拍数对 `0.0` 做串行归约，叠加两趟输入读取、`gamma/beta` 每 2 行重载及未融合 `vfmadd`）。
- **优化方案**：在连续通道 FP32 路径引入严格 VLA 四级自适应分派（`LayerNormF32Resident4Row<1/2>` 4 行单趟驻留 11/21 寄存器 → `e32m4` 2 行 25/32 → 宽行 2 行分块），抽取公共内联 RVV 归约与仿射辅助函数，`gamma/beta` 提至行循环外、精准有效 `vl = c` 硬件树形归约 `vfredusum`；完整保留上游双精度矩方差相减语义（通过 `F32UsesUpstreamMomentVariance` / `MomentSubtractionUsesDoublePrecision`），并在加 `epsilon` 前校验裸方差 `raw_var` 与 Higham 二阶矩相对抵消上界（`cancel_scale = (reduce_vl + 16) * 2^-16`，留足相对 $O(vl \cdot 2^{-24})$ 求和误差界的 `256×` 安全裕度且避免常规均值偏移激活误触发双遍归约），异常低方差/高抵消行在冷路径直接复用寄存器内向量/累加器回退至 `vfredosum` 有序归约，搭配单指令硬件 `fsqrt.d`（`objdump -dr` 核验四级路径 0 向量溢出、0 `sqrt@plt`），支持任意 `row_stride`、`beta == nullptr`、`in == out` 原地别名与 `C == 1` 标量回退。

### 贡献二（独立上游 [PR #22](https://github.com/spacemit-com/spine-kernel/pull/22)）：`SpineKernel` `_spe_unary_f32f32_tanh` VLA 三档分流与 `vfrec7 + 2NR` 优化
- **改动文件**：`src/rvv/inner-kernel/spe_unary_inner_kernel.h`、`tests/unit-tests/rvv/test_unary.cc`（基于最新主干 `ca3f8b0`，commit `844355c`）
- **微架构根因与消融发现**：原版使用 `e32m8` 内联汇编（仅剩 4 组寄存器），每轮循环反复执行 11 次 `vfmv.v.f`（搬运 88 个物理寄存器）+ 未流水化长延迟 `vfdiv.vv`。K3 消融实验证实 **`vfdiv.vv` 独占 ~70% 耗时**：单去 `vfmv.v.f` 仅提速 `1.01×`，换 `vfrec7.v + 2 轮残差牛顿迭代` 后瞬间跃升至 **`3.03×`**，叠加 8 常数循环外常驻与 4 路 ILP 后在纯 `m1x4` 消融中冲至 **`3.50×`**。
- **优化方案**：改用干净的 RVV 1.0 C Intrinsics，保留原 `SpeTanhConstants_RVV` 13/6 阶有理逼近系数，将第一步拆为标量乘加省出 4 个向量槽位，循环外常驻 8 常数（0 溢出），抽取公共单向量评估器 `_spe_tanh_f32_eval_vec` 消除重复代码，并用 **`vfrec7.v` + 2 轮残差 NR**（第二轮借 `vfnmsub` 原地覆写已死亡的 `q` 省掉 `vmv`）替代 `vfdiv.vv`；按运行时 `VLMAX(e32m1)` 做严格 VLA 三档分流（宽核长行走 4 路 `e32m1`，宽核中短行 `VLMAX(m1) < size < 4*VLMAX(m1)` 走 `e32m2` 显著提升 A100 `size=33/63/64/127` 提速至 **4.34× / 4.74× / 4.77× / 3.49×**，窄核走 `e32m2`）。

### 贡献三（适用边界与回退复盘）：`LayerNorm + Tanh` 寄存器内融合实测
- 实测将 `LayerNorm(32)` 与 `Tanh` 在寄存器内融合（单层消除 `281.6 KB` 中间张量读写，3 层省 `844.8 KB`），**诚实复现并定位了正收益与性能回退两条边界**：
  - **正收益区**：A100 `N=1100` / `2200`（`e32m1` 27/32 寄存器 **0 溢出**，工作集留在 384 KiB TCM 内），`3×(LN+Tanh)` 再提速 **`1.19×–1.20×`**；
  - **回退区 1（X100 `N=1100`）**：`C=32` 落入 `e32m4`（仅 8 组寄存器），`objdump` 抓到 `vs4r/vl4r` 栈溢出且被迫退回 1 行无常驻常数，导致融合反而退化至 **`0.79×`**；
  - **回退区 2（A100 `N=4400`）**：双 buffer 达 `1.13 MB` 超出 384 KiB TCM/L2 后，大循环体 4 行跨距读写预取不如紧致分步流式扫描，退化至 **`0.82×`**。
- **工程决策**：因此 `SpineKernel` 上游 PR 保持纯独立算子（零回退），融合仅作为部署级特定尺寸参考。

### 贡献四（端到端扩展与真实机器人闭环验证）：窄矩阵 `Linear` 多行分块 + NeuPAN 3 场景实机闭环
- 在 `LayerNorm`（PR 1）与 `Tanh`（PR 2）优化后，6 层 `Linear` 占比升至 87.1%；进一步设计严格 VLA 多行寄存器分块 `Linear`（`M_r = 8 × e32m1 / e32m2`，8× 权重复用、0 溢出）及面向 A100 `L13 (32→4)` 的 4 行常驻权重满通道点积，将 **6 层 `Linear` 再提速 4.66×（A100）/ 3.36×（X100）**；
- **纯独立算子（零融合，直接链接正式版 PR #21 `7f342c2` + PR #22 `844355c` + P1 Linear）**将整套 6 层 `NeuPAN` DUNE（`N=1100`）相对 C++ 初始部署基线（`SpineKernel ca3f8b0 LN + 标量 std::tanh + 1 行 Linear`）在 K3 A100 从 **`9.07 ms → 0.82 ms`（11.10×）**、X100 从 **`4.96 ms → 0.69 ms`（7.20×）**（若基线 `Tanh` 已替换为 `SpineKernel` 原版 RVV `base_m8`，三步独立算子仍带来 **4.9×（A100）/ 2.7×（X100）** 净加速），并在原版 `NeuPAN` + `ir-sim` 3 个闭环避障场景中通过 K3 A100 真机实时执行 **1002 次整网前向推理**，实现 **100% 到达目标、0 碰撞、0 NaN**。

---

## 复现方法 / Reproduction

所有压测程序源码与 **12 份原始逐轮 CSV** 均已随本目录提交（见 `scripts/` 与 `data/`）。

### 1. 统一压测与汇总协议
- **固定单核**：A100 经板载 `SpeRT` 固定 `CPU 8`，X100 经 `taskset -c 0` 固定 `CPU 0`；
- **预热与 AB/BA 镜像计时**：所有算子与整网测试均先执行 3 轮预热，随后执行 **20 轮镜像交替计时**（偶数轮正序 `A→B→C`，奇数轮反序 `C→B→A`）以消除温控/频偏漂移，每次采样动态调整内循环次数使单次窗口 ≥ 1.5–2 ms；
- **统一汇总口径**：所有表格报告均由 [scripts/summarize_csv.py](scripts/summarize_csv.py) 基于 20 轮原始耗时（单位：`µs`）采用统一 **nearest-rank 分位数**（`sorted[ceil(p × N) - 1]`）统计 **Mean / P50 / P99**，确保报告数值与原始 CSV 逐位一致。

### 2. 编译与运行命令（K3 板端）

```bash
# 1) 零依赖一键复算全部 12 份原始 CSV 汇总表（仅使用 Python 3 标准库，任意主机可运行）
python3 scripts/summarize_csv.py

# 2) 官方 GoogleTest 单元测试 + 新增回归单测（在 K3 板端基于 spine-kernel 仓库构建运行）
#    - PR #21 (7f342c2): SpeLayerNormNcTest / SpeNormNcTest -> X100 13/13 PASS, A100 13/13 PASS
#    - PR #22 (844355c): RvvUnaryPrecisionTest              -> X100 8/8 PASS,   A100 8/8 PASS
cmake -S <spine_kernel_dir> -B build -DCMAKE_BUILD_TYPE=Release \
  -DSPINE_KERNEL_BUILD_TEST=ON -DSPINE_KERNEL_ENABLE_RVV=ON -DSPINE_KERNEL_ENABLE_IME2=OFF
cmake --build build --target spine_test_rvv -j
taskset -c 0 ./build/tests/spine_test_rvv \
  --gtest_filter="SpeLayerNormNcTest.*:SpeNormNcTest.*:RvvUnaryPrecisionTest.*" --gtest_brief=1

# 3) 模块一：LayerNorm AB/BA 压测（直接对比 ca3f8b0 main vs PR #21）
#    见 scripts/bench_layernorm_ca3f8b0.cc（分别将 ca3f8b0 与 PR #21 的 spe_norm_nc.cc 包装为
#    extern "C" spe_ln_base_f32 / spe_ln_opt_f32 链接），输出 data/layernorm_abba_{a100,x100}.csv

# 4) 模块二：Tanh 6 变体消融 & PR #22 三档分流 21 尺寸全量压测
#    依赖 scripts/tanh_rvv_opt.h，见 scripts/bench_tanh_rvv.cc 与 scripts/verify_pr22_tanh.cc
g++ -O3 -march=rv64gcv_zba_zbb -Iscripts -DUSE_SPERT scripts/bench_tanh_rvv.cc -lspert -o bench_tanh_a100
./bench_tanh_a100 data/tanh_abba_a100.csv 20
g++ -O3 -march=rv64gcv_zba_zbb -Iscripts scripts/bench_tanh_rvv.cc -o bench_tanh_x100
taskset -c 0 ./bench_tanh_x100 data/tanh_abba_x100.csv 20

g++ -O3 -march=rv64gcv_zba_zbb -DUSE_SPERT scripts/verify_pr22_tanh.cc -lspert -o verify_pr22_a100
./verify_pr22_a100 data/tanh_pr22_abba_a100.csv
g++ -O3 -march=rv64gcv_zba_zbb scripts/verify_pr22_tanh.cc -o verify_pr22_x100
taskset -c 0 ./verify_pr22_x100 data/tanh_pr22_abba_x100.csv

# 5) 提取 NeuPAN 预训练权重（零 PyTorch 依赖，仅需 stdlib + NumPy）
python3 scripts/extract_neupan_weights.py <NeuPAN>/example/model/diff_robot_default/model_5000.pth \
  neupan_dune_weights.npz neupan_dune_weights.bin

# 6) 模块三 & 模块四：融合边界实测、P1 Linear 分块消融与 4 阶段 NeuPAN DUNE 阶梯压测
#    依赖标准 spine-kernel 头文件路径（-I<sk>/inc -I<sk>/src -I<sk>/src/rvv -I<tensor_types>/include -I<spert>/include）
g++ -O3 -march=rv64gcv_zba_zbb -Iscripts -I<sk>/inc -I<sk>/src -I<sk>/src/rvv -I<tensor_types>/include -I<spert>/include \
  -DUSE_SPERT scripts/bench_dune_tanh_fusion.cc <pr21_rvv_norm.o> <scalar_norm.o> -lspert -o bench_fusion_a100
./bench_fusion_a100 neupan_dune_weights.bin data/dune_tanh_fusion_a100.csv 20

g++ -O3 -march=rv64gcv_zba_zbb -DUSE_SPERT scripts/bench_linear_rvv.cc -lspert -o bench_linear_a100
./bench_linear_a100 data/linear_abba_a100.csv 20

g++ -O3 -march=rv64gcv_zba_zbb -I<sk>/inc -I<sk>/src -I<sk>/src/rvv -I<tensor_types>/include -I<spert>/include \
  -DUSE_SPERT scripts/bench_dune_full_p1.cc <base_ln.o> <opt_ln.o> <scalar_norm.o> -lspert -o bench_dune_p1_a100
./bench_dune_p1_a100 neupan_dune_weights.bin data/dune_full_ladder_a100.csv 20

# 7) 原版 NeuPAN 3 场景真机闭环验证
#    编译 K3 A100 常驻 RPC worker（scripts/k3_dune_full_worker.cc）并运行 scripts/verify_neupan_full_p1.py
#    （支持本地直跑或通过环境变量 K3_SSH_TARGET / K3_SSH_PORT / K3_SSH_KEY / K3_WORKER_BIN / NEUPAN_EXAMPLE_DIR 远程调用）
```

---

## 实测结果 / Results

> **耗时对比（含回退）· 正确性和同机两组原始耗时**：以下四组结果均在同一块 SpacemiT K3（`A100 CPU 8` & `X100 CPU 0`）上固定单核、FP32 精度、相同 3 轮预热与 20 轮镜像 AB/BA 计时完成，逐项独立呈现，全量逐轮原始耗时（单位：`µs`）均存档于 `data/` 目录，可直接运行 `python3 scripts/summarize_csv.py` 逐位复算核对。

### 结果一（独立算子 PR 1）：`spe_layernorm_nc<float>`（`ca3f8b0` vs PR 1 `7f342c2`）

- **正确性**：官方 `test_layernorm_nc.cc` + `test_norm_nc.cc`（含新增低方差常量行、负裸方差交替行、高抵消正裸方差 3 组回归单测）在 **X100 (`13/13`)** 与 **A100 (`13/13`)** 全部通过；36 组压测矩阵对 FP64 黄金参考最大绝对误差 `4.8e-07 ~ 9.5e-07`（优于原版 `9.5e-07 ~ 1.4e-06`）。
- **K3 A100（`CPU 8`, `VLEN=1024`，20 轮 AB/BA，原始数据：[data/layernorm_abba_a100.csv](data/layernorm_abba_a100.csv)）**：

| 形状 (`N × C`) | 命中路径 | `ca3f8b0` 基线 Mean / P50 / P99 (µs) | **PR 1 优化 Mean / P50 / P99 (µs)** | **P50 提速** | 最大误差 (基线 / 优化) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `1100 × 16` | `m1` 4 行 | `466.32 / 466.67 / 467.78` | **`67.14 / 67.14 / 67.20`** | **6.95×** | `9.5e-07 / 7.2e-07` |
| `1100 × 31` | `m1` 4 行 | `505.00 / 504.99 / 508.60` | **`84.31 / 84.18 / 86.12`** | **6.00×** | `7.2e-07 / 4.8e-07` |
| **`1100 × 32` (NeuPAN)** | **`m1` 4 行** | **`467.74 / 467.91 / 470.99`** | **`68.03 / 67.93 / 69.67`** | **6.89×** | **`9.5e-07 / 4.8e-07`** |
| `1100 × 33` | `m2` 4 行 | `504.13 / 503.62 / 505.65` | **`106.19 / 106.02 / 107.97`** | **4.75×** | `9.5e-07 / 4.8e-07` |
| `1100 × 64` | `m2` 4 行 | `496.84 / 497.33 / 498.79` | **`94.99 / 95.08 / 95.21`** | **5.23×** | `1.2e-06 / 4.8e-07` |
| `1100 × 128` | `m4` 2 行 | `562.52 / 561.97 / 571.57` | **`150.07 / 149.65 / 153.46`** | **3.76×** | `9.5e-07 / 4.8e-07` |
| `1100 × 256` | `wide` 优化 | `711.57 / 709.45 / 743.67` | **`398.72 / 391.76 / 432.51`** | **1.81×** | `1.4e-06 / 4.8e-07` |
| `1100 × 768` | `wide` 优化 | `1171.72 / 1170.48 / 1195.29` | **`849.45 / 849.26 / 870.07`** | **1.38×** | `1.2e-06 / 4.8e-07` |
| `8800 × 32` | `m1` 4 行 | `4928.94 / 4971.25 / 5033.37` | **`967.83 / 602.94 / 1747.02`** | **8.25×** | `1.2e-06 / 9.5e-07` |

- **K3 X100（`CPU 0`, `VLEN=256`，原始数据：[data/layernorm_abba_x100.csv](data/layernorm_abba_x100.csv)）**：全 18 组形状零回退，`1100 × 16` **2.97×**（`113.39 → 38.22 µs`）、**`1100 × 32` `2.07×`（`113.43 → 54.74 µs`）**、`1100 × 64` **1.61×**、`1100 × 128` **1.50×**、`1100 × 256` **1.32×**、`1100 × 768` **1.16×**。

---

### 结果二（独立算子 PR 2）：`_spe_unary_f32f32_tanh`（`ca3f8b0` vs PR 2 `844355c`）

- **正确性**：官方 `test_unary.cc`（含新增 3 组精度/特殊值、双行 padding 原地/非原地边界宽度、含 9 个特殊值进入 4 路展开主循环且按运行时 `VLMAX` 动态派生的路径一致性单测）在 **X100 (`8/8`)** 与 **A100 (`8/8`)** 全部通过；240,264 点密集扫描（RNE，`|x| >= 1e-6`）对 FP64 `std::tanh` 最大绝对误差 **`2.88e-07`（≤ 5 ULP）**、对原版 `vfdiv` 最大差 `2.38e-07`（≤ 4 ULP），亚 `1e-6` 极小正规数相对原版 `<= 1 ULP`（`±FLT_MIN` 逐比特一致），`m1-tail` vs `m2` 逐位一致（`0` mismatch）。
- **K3 A100 6 变体消融（`CPU 8`, `VLEN=1024`，20 轮 AB/BA P50，原始数据：[data/tanh_abba_a100.csv](data/tanh_abba_a100.csv)）**：

| 张量长度 `Size` | `base_m8` (原版) | `v1_m2_div` (仅提常数) | `v2_m2_nr2` (换 NR2) | **`v3_m1x4_nr2` (A100 长行)** | `v5_m4_vf_nr2` (不提常数) | **`v3` 提速** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `32` | `0.56 µs` | `0.22 µs` | `0.12 µs` | **`0.08 µs`** | `0.19 µs` | **6.63×** |
| `512` | `1.86 µs` | `1.88 µs` | `0.68 µs` | **`0.58 µs`** | `0.68 µs` | **3.19×** |
| `4096` | `14.91 µs` | `15.70 µs` | `6.16 µs` | **`5.17 µs`** | `5.85 µs` | **2.89×** |
| **`35200` (NeuPAN)** | **`125.36 µs`** | **`123.68 µs`** | **`40.88 µs`** | **`35.86 µs`** | **`43.62 µs`** | **3.50×** |
| `131072` (512 KB) | `466.63 µs` | `456.99 µs` | `160.19 µs` | **`157.93 µs`** | `190.53 µs` | **2.95×** |
| `1048576` (4 MB) | `3740.66 µs` | `3649.42 µs` | `1342.20 µs` | **`1307.25 µs`** | `1531.99 µs` | **2.86×** |

- **PR #22 最终三档分流 21 尺寸实测（新增宽核中短行 `e32m2` 挡位，20 轮 AB/BA P50，全尺寸 `1..1048576` 零回退）**：
  - **A100（[data/tanh_pr22_abba_a100.csv](data/tanh_pr22_abba_a100.csv)）**：`1..32` **6.05×–6.56×**；宽核中短行 `33` 从 2 档 `3.81×` 提至 **`4.34×`**、`63` 从 `4.15×` 提至 **`4.74×`**、`64` 从 `4.17×` 提至 **`4.77×`**、`127` 从 `2.90×` 提至 **`3.49×`**；长行 `256` **3.06×**、`512` **2.42×**、`1024` **2.24×**、`35200` **2.91×**、`131072` **3.02×**、`1048576` **2.88×**。
  - **X100（[data/tanh_pr22_abba_x100.csv](data/tanh_pr22_abba_x100.csv) / 消融 [data/tanh_abba_x100.csv](data/tanh_abba_x100.csv)）**：VLA 自动命中 `e32m2`，全尺寸零回退：`1..16` **4.00×–4.30×**、`32` **3.02×**、`63..64` **2.09×**、`1024` **2.34×**（`3.500 → 1.497 µs`）、**`35200` `2.36×`（`120.320 → 51.050 µs`）**、`1048576` **2.36×**（`3598.540 → 1522.910 µs`）。

---

### 结果三（算子融合适用条件与回退边界）：`LayerNorm + Tanh` 融合实测

原始数据：[data/dune_tanh_fusion_a100.csv](data/dune_tanh_fusion_a100.csv) / [data/dune_tanh_fusion_x100.csv](data/dune_tanh_fusion_x100.csv)（20 轮 AB/BA P50）：

| 核心 / 批量 `N` | 非融合 `3×(LN+Tanh)` | 寄存器融合 `3×(LN+Tanh)` | 融合倍率 | 归因分析 |
| :--- | ---: | ---: | ---: | :--- |
| **A100 / `N=1100`** | `318.9 µs` | **`265.2 µs`** | **1.20× ✅** | `e32m1` 27/32 寄存器 0 溢出 + 140.8 KB 完整命中 384 KiB TCM |
| **A100 / `N=2200`** | `649.5 µs` | **`546.9 µs`** | **1.19× ✅** | 281.6 KB 仍在 TCM 内，兑现中间访存减半红利 |
| **A100 / `N=4400`** | **`1245.9 µs`** | `1524.6 µs` | **0.82× ⚠️ 回退** | 双向缓冲 1.13 MB 溢出 TCM/L2，大循环体 4 行跨距读写预取不如紧致分步流式扫描 |
| **X100 / `N=1100`** | **`328.4 µs`** | `414.8 µs` | **0.79× ⚠️ 回退** | `C=32` 落入 `e32m4`（仅 8 组寄存器），`objdump` 抓到 `vs4r/vl4r` 栈溢出且降为 1 行无常驻常数 |

---

### 结果四（端到端扩展与机器人闭环稳定性）：NeuPAN DUNE 分步阶梯 + 3 场景真机闭环

#### 4.1 独立阶段端到端阶梯（纯独立算子、零融合，`N=1100`，20 轮 AB/BA）

> **基线口径透明说明**：`S0` 为原版 NeuPAN C++ 初始部署基线，其中 **`3×LN` 使用 `SpineKernel ca3f8b0` 原版 RVV**，而 **`3×Tanh` 使用 C++ 标量 `std::tanh`**、**`Linear` 使用朴素 1 行 RVV 向量点积**；因此 `S2` 中 `3×Tanh` 相对 `S0` 标量下降 `46× / 22×`（若相对 `SpineKernel` 原版 RVV `base_m8` 的 `~376 µs / ~361 µs`，PR #22 单独贡献为 **`3.2×（A100）/ 2.36×（X100）`**，与结果二完全一致；三步独立算子相对“全 `SpineKernel` 原版 RVV 基线”的整网净加速仍达 **4.9×（A100）/ 2.7×（X100）**）。
> 原始数据：[data/dune_full_ladder_a100.csv](data/dune_full_ladder_a100.csv) / [data/dune_full_ladder_x100.csv](data/dune_full_ladder_x100.csv)，独立窄矩阵 `Linear` 分块消融原始数据：[data/linear_abba_a100.csv](data/linear_abba_a100.csv) / [data/linear_abba_x100.csv](data/linear_abba_x100.csv)。

**K3 A100（`CPU 8`, `VLEN=1024`）**

| 独立阶段 | 整网 P50 / P99 (µs) | `Linear` (6层) | `3×LN` | `3×Tanh` | `ReLU` | 本步单独提速 | **累计提速** | FP64 最大误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S0：`ca3f8b0` LN + 标量 `tanh` + 1 行 Lin** | `9071.2 / 9082.9` | `2239.6` | `1387.8` | `5413.2` | `16.8` | `1.00×` | `1.00×` | `2.98e-07` |
| **S1：+ PR1 `LayerNorm`** | `7882.0 / 7887.2` | `2248.1` | **`198.9`** | `5414.0` | `16.9` | **1.15×** (`LN 6.98×`) | `1.15×` | `5.51e-07` |
| **S2：+ PR2 `VLA Tanh`** | `2582.6 / 2588.7` | `2249.3` | `198.8` | **`116.5`** | `16.4` | **3.05×** (`vs 标量 46× / vs RVV 3.2×`) | `3.51×` | `6.71e-07` |
| **S3：+ P1 `Linear` 分块** | **`817.2 / 829.1`** | **`482.6`** | `198.8` | `117.0` | `17.2` | **3.16×** (`Lin 4.66×`) | **11.10×** | **`6.56e-07`** |

**K3 X100（`CPU 0`, `VLEN=256`）**

| 独立阶段 | 整网 P50 / P99 (µs) | `Linear` (6层) | `3×LN` | `3×Tanh` | `ReLU` | 本步单独提速 | **累计提速** | FP64 最大误差 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S0：`ca3f8b0` LN + 标量 `tanh` + 1 行 Lin** | `4958.2 / 4992.8` | `1182.1` | `340.1` | `3412.7` | `18.0` | `1.00×` | `1.00×` | `2.98e-07` |
| **S1：+ PR1 `LayerNorm`** | `4786.2 / 4831.2` | `1186.4` | **`164.5`** | `3412.9` | `18.0` | **1.04×** (`LN 2.07×`) | `1.04×` | `5.51e-07` |
| **S2：+ PR2 `VLA Tanh`** | `1519.4 / 1529.7` | `1182.1` | `164.5` | **`153.6`** | `18.0` | **3.15×** (`vs 标量 22× / vs RVV 2.36×`) | `3.26×` | `6.71e-07` |
| **S3：+ P1 `Linear` 分块** | **`688.9 / 709.9`** | **`351.6`** | `164.4` | `153.6` | `18.0` | **2.21×** (`Lin 3.36×`) | **7.20×** | **`6.71e-07`** |

#### 4.2 原版 `NeuPAN` 3 场景闭环避障真机稳定性验证（整网 6 层使用正式版 PR #21 `7f342c2` + PR #22 `844355c` + P1 Linear 实时跑在 K3 A100）

| 闭环场景 | PyTorch 原生步数 | **K3 A100 三步 RVV 步数** | 到达 (`arrive`) | 碰撞 / NaN | K3 真机整网调用 / 单次中位耗时 | 开环全网最大误差 / 轨迹一致性 |
| :--- | ---: | ---: | :---: | :---: | ---: | :--- |
| **`corridor/diff`**（窄廊 6 墙） | `211` | **`214`** | **True ✅** | **0 / 0** | `392 次` / **`760.4 µs`** | 开环误差 **`3.13e-07`**；前 75 步位置差 `0.14 mm` |
| **`convex_obs/diff`**（圆+矩形） | `157` | **`157`** | **True ✅** | **0 / 0** | `204 次` / **`209.5 µs`** | 开环误差 **`3.28e-07`**；前 75 步位置差 `0.000 m`，全程完全一致抵达 |
| **`polygon_robot/diff`**（多边形车） | `251` | **`314`** | **True ✅** | **0 / 0** | `406 次` / **`169.4 µs`** | 开环误差 **`2.83e-07`**；随机障碍图独立生成，平稳无碰抵达 |
