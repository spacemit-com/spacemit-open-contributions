# 面向激光惯性 SLAM 的 SpineKernel FP32 ReduceSum NC 优化

**作者与分工 / Authors and roles**

[GZ89mid](https://github.com/GZ89mid) 为主提交人，负责选题、制定精度和实时性要求、提供 K3 环境与两份实录并确认设备型号。使用 Codex 辅助完成算子实现、板端测试、数据分析和报告整理。

**设备、系统和关键版本 / K1 or K3, OS and software versions**

| 项目 | 实测配置 |
|---|---|
| 设备 | 同一台进迭时空 K3，X100 核 2（VLEN 256 bit）和 A100 核 8（VLEN 1024 bit），独立算子每次使用一个核心 |
| 系统和工具链 | Bianbu 4.0.7，Linux 6.18.3，GCC 15.2.0，GoogleTest 1.17.0 |
| 算子库 | [SpineKernel 00a592a](https://github.com/spacemit-com/spine-kernel/tree/00a592aedc74943edfd7e22deaebedfcbeddd6f2)，[spine-tensor-types 9984de2](https://github.com/spacemit-com/spine-tensor-types/tree/9984de2152bd3b69ebd297fa5ce853901e27ec58) |
| 运行环境 | SpeRT 动态库 0.7.2，[Spine Runtime SDK 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) 头文件 |
| SLAM 应用 | [fastlio2RV c67b569](https://github.com/GZ89mid/fastlio2RV/tree/c67b569cb45d785fb817cf1fe1650aa372d155b9)、ROS 2 Humble、PCL 1.15.1、Eigen 3.4，4 个 X100 和最多 8 个 A100 |
| 关键参数 | C++17，`-O3 -march=rv64gcv_zfh_zvfh_zba_zbb -mabi=lp64d`，FP32 输入、累加和输出 |

[环境与文件哈希](environment.txt)记录了三次运行前后的 CPU 频率和温度。X100 核 2 的调频策略为 userspace，六次采样均为 2 GHz，温度传感器读数为 33–36 °C。未锁定或连续记录 A100 频率。

## 本次贡献 / Contribution

**上游代码 PR**　[spacemit-com/spine-kernel #11](https://github.com/spacemit-com/spine-kernel/pull/11)

**实测数据**　[固定版本 k3-rosbags-v1](https://github.com/GZ89mid/fastlio2RV/releases/tag/k3-rosbags-v1) · [V65（C01）](https://github.com/GZ89mid/fastlio2RV/releases/download/k3-rosbags-v1/c01_new.zip) · [MID-360](https://github.com/GZ89mid/fastlio2RV/releases/download/k3-rosbags-v1/mid360_03.zip) · [SHA-256](slam/SHA256SUMS.txt) · [下载与复现步骤](slam/REPRODUCE.md)

本作品优化现有 FP32 `spe_reduce_sum_nc`，并把同一个算子接入 fastlio2RV 的三维距离计算。在 70 组上游尺寸上，X100 和 A100 单核的几何平均加速分别为 **5.048×** 和 **3.887×**。与上游算子使用相同打包方式时，优化 FP32 归约让 V65 和 MID-360 的**点云近远分流分别加速 4.58× 和 4.54×**。包含分流的体素处理阶段耗时分别减少 41.69% 和 42.79%，到位姿就绪的建图均值分别减少 1.63% 和 3.06%。

[应用实测与限制](SLAM.md) · [算子补丁](slam/upstream.patch) · [SLAM 接入补丁](slam/fastlio2rv-reducesum.patch) · [分帧原始计时](slam/data/)

![相对上游算子的分流和建图耗时对照，原生表达式省去了打包与回读](slam/partition.png)

对于形状为 `[N, C]` 的输入，`spe_reduce_sum_nc` 逐行求和并裁剪输出。上游 [FP32 实现](https://github.com/spacemit-com/spine-kernel/blob/00a592aedc74943edfd7e22deaebedfcbeddd6f2/src/rvv/spe_reduce_sum_nc.cc)调用[通用求和内核](https://github.com/spacemit-com/spine-kernel/blob/00a592aedc74943edfd7e22deaebedfcbeddd6f2/src/rvv/inner-kernel/spe_reduce_inner_kernel.h)，在 m8 寄存器组内分块累加，最后对整组有序归约。对于 C=17 的短行，m8 在 X100 上能容纳 64 个 FP32 元素，在 A100 上能容纳 256 个。归约填充的零占用了额外时间。

本次改动集中在 `src/rvv/spe_reduce_sum_nc.cc` 的 FP32 特化，保留对外接口、FP16 分支和非 RVV 回退。提供两个分别相对同一上游基线生成的补丁，用于区分调整寄存器组和进一步优化的收益。

| 版本 | 处理方法 |
|---|---|
| 上游原版 | 保留 m8 分块累加和全宽有序归约 |
| [中间版](adaptive.patch) | 单组可容纳一行时，按行宽选择 m1、m2、m4 或 m8，仅归约有效元素。长行继续走上游路径 |
| [K3 优化版](k3.patch) | X100 增加跨行并行，逐行路径增加 mf2 和短尾处理，长行内联分块累加 |

**X100 跨行并行。** 当 VLEN=256 bit、行距为正且输入输出区间不重叠时，C≤64 且 N≥4，或 65≤C≤128 且 N≥8，可让每个向量元素负责一行。主体使用 m2，最后 1 至 8 行使用 m1。对跨两个 m8 块的行，先用实际 `vsetvl` 结果确定分界，再配对两块中位置相同的元素，按上游顺序归约。裁剪用比较和选择实现，保留 NaN 和有符号零的处理方式。

**A100 和逐行路径。** A100 保持逐行连续加载。行宽略超寄存器组容量时，先有序归约前缀，再按顺序补加最多 4 个元素。例如 C=33 时，A100 用 m1 归约前 32 个元素，再加最后一个。支持 mf2 的硬件还可用它处理更短的行。

**长行。** 内联原 m8 分块逻辑，按硬件返回的实际向量长度推进指针。用尾部保持模式保留最后一块未覆盖的累加元素，最后执行有序 `vfredosum`。保留该顺序是为了避免浮点重排引入差异。

## 复现方法 / Reproduction

### 直接复算提交的数据

在本目录运行以下命令。仅需 Python 3.9 或更新版本的标准库。脚本校验三份日志、核编号、尺寸覆盖和轮次，重新生成 [shapes.csv](shapes.csv)，并打印几何平均加速比和合计耗时。

```bash
python3 summary.py
python3 slam/analyze.py
```

第二条命令校验两份录包的 12 次整包和 2 次诊断，生成 [SLAM 汇总](slam/slam_summary.csv)。[SLAM 构建、仿真与实录复现步骤](slam/REPRODUCE.md)给出两种输入路径。无实录时可在 K3 上直接生成带真值的测试。独立算子基准不依赖 ROS。

### 在 K3 上从源码重测

板端需准备 G++、GNU patch、taskset、GoogleTest、可用的 SpeRT 运行库及上述 SDK。确保 X100 核 2 可绑核，SpeRT 的单核流可分配到核 8。汇总脚本按本次实测核号检查，若其他机器分配到不同核号，需核对原始 CSV 并相应调整脚本中的 `devices`。在本目录执行以下命令，`SDK` 指向已解压的 RISC-V SDK 头文件绝对路径，其中包含 `spert_arch_info.h`。

```bash
git clone https://github.com/spacemit-com/spine-kernel.git
git -C spine-kernel checkout --detach 00a592aedc74943edfd7e22deaebedfcbeddd6f2
git clone https://github.com/spacemit-com/spine-tensor-types.git
git -C spine-tensor-types checkout --detach 9984de2152bd3b69ebd297fa5ce853901e27ec58
ROOT="$PWD/spine-kernel"
TYPES="$PWD/spine-tensor-types/include"
SDK=/absolute/path/to/spine-runtime/include
bash run.sh "$ROOT" repeat01 "$TYPES" "$SDK"
bash upstream-test.sh "$ROOT" repeat01 "$TYPES" "$SDK"
python3 summary.py repeat01
```

[run.sh](run.sh) 创建新目录 `repeat01`，检查上游算子源文件哈希，将两份补丁**分别应用到原版副本**，再将三版编入同一个程序。重新测量请用新的输出目录。[upstream-test.sh](upstream-test.sh) 在同一输出目录单独构建上游 FP32 单测。若只需集成最终实现，在干净的基线仓库对 [k3.patch](k3.patch) 执行 `git apply --check`，通过后执行 `git apply`。两份补丁不能叠加。

### 输入和计时

- [上游基准](https://github.com/spacemit-com/spine-kernel/blob/00a592aedc74943edfd7e22deaebedfcbeddd6f2/benchmarks/kernels/bench_reduce_sum_nc.cc)的行宽 C 为 16、17、32、33、64、128、1024，行数 N 为 8、9、16、17、32、33、128、256、1024、2048。主结果覆盖全部 70 种组合。另测 N=128 的 31 个边界尺寸，单列为 `extra`。
- [compare.cc](compare.cc) 使用种子 12345，在同一核心上向三版传入相同的连续 FP32 输入。计时输入为 −100 至 100 的整数除以 128，各部分和可精确表示。每个尺寸先校验，再对每版预热 12 次、计时 12 轮。每 6 轮遍历三版全部 6 种执行顺序，各版每轮重复次数相同。
- 计时使用 `CLOCK_MONOTONIC_RAW`，直接调用 RVV 算子。X100 绑定一个核心，A100 计时区间在一个 SpeRT 工作线程内，排除主机派发和等待。结果仅反映单核算子耗时。
- 三次独立启动的原始记录为 [run1.csv](run1.csv)、[run2.csv](run2.csv)、[run3.csv](run3.csv)，合计 7,272 条三版对照。列 `base_ns`、`previous_ns` 和 `new_ns` 依次为上游、中间版、优化版的每轮总纳秒数，除以 `reps` 得到单次调用耗时。
- [summary.py](summary.py) 对每种实现、每个尺寸先取 12 轮中位数，再对 3 次启动的中位数取中位数。加速比为对照耗时除以优化后耗时，最后对所有主测试尺寸等权取几何平均。汇总表中单次耗时的单位为 µs。

## 实测结果 / Results

### 耗时对比（含回退）· 正确性和同机两组原始耗时 / Correctness and raw timings for both cases on the same device, including slowdowns

#### 正确性

| 验证项目 | 结果 |
|---|---|
| X100 上单独编译的[上游 FP32 单测](https://github.com/spacemit-com/spine-kernel/blob/00a592aedc74943edfd7e22deaebedfcbeddd6f2/tests/unit-tests/rvv/test_reduce_sum_nc.cc) | [上游](gtest_base.log)、[中间版](gtest_previous.log)、[优化版](gtest_candidate.log)各通过 90/90，沿用上游比较方法 |
| 自建 FP32 逐位检查 | 每次启动、每类核心均通过 773,104 个与原 RVV 对照的输出检查。覆盖 C=1 至 520、偏移、填充行、部分非正行距、裁剪、消去、负零、次正规数、无穷值及 NaN |
| 读写重叠 | 每次启动、每类核心另验证 4,352 个重叠输出及其缓冲区，优化版与上游逐位一致 |
| 计时输入 | 每次启动、每类核心三版各有 28,965 个输出与上游双精度累加的标量参考逐位一致 |

逐次校验见 [check1.log](check1.log)、[check2.log](check2.log)、[check3.log](check3.log)。三次复用相同种子。一般浮点输入以原 RVV 结果为对照，双精度标量参考的逐位一致性仅针对可精确求和的计时输入。非正行距和重叠用例专测优化版与上游。

#### 性能和回退

| 单核对照，70 组尺寸 | X100 | A100 |
|---|---:|---:|
| 中间版相对上游 | 1.548× | 3.311× |
| **优化版相对上游** | **5.048×** | **3.887×** |
| 优化版相对中间版 | 3.260× | 1.174× |
| 三次各自相对中间版 | 3.2495 / 3.2595 / 3.2525× | 1.1741 / 1.1741 / 1.1743× |
| 汇总后快于上游 | 70 / 70 | 70 / 70 |
| 汇总后快于中间版 | 70 / 70 | 63 / 70 |
| 三次均快于中间版 | 69 / 70 | 58 / 70 |

按行宽分组，下表每格为 10 种行数 N 的几何平均加速比。所有单次用时及逐次倍率见[逐尺寸结果](shapes.csv)。

| C | X100 对上游 | X100 对中间版 | A100 对上游 | A100 对中间版 |
|---:|---:|---:|---:|---:|
| 16 | 13.761× | 3.818× | 8.362× | 1.459× |
| 17 | 16.248× | 7.688× | 6.972× | 1.317× |
| 32 | 7.156× | 3.384× | 5.720× | 1.005× |
| 33 | 8.400× | 7.287× | 5.351× | 1.514× |
| 64 | 3.592× | 3.117× | 3.552× | 1.002× |
| 128 | 1.677× | 1.681× | 2.014× | 1.001× |
| 1024 | 1.032× | 1.032× | 1.051× | 1.048× |

**短行的收益最大。** 例如 N=128、C=33，X100 的上游、中间版、优化版分别耗时 15.652、13.457、1.289 µs，A100 分别为 66.800、18.727、12.191 µs。A100 在 C=32、64、128 时相对中间版基本持平。

**回退范围。** A100 相对中间版有 7 组 (C,N) 汇总后稍慢，分别为 (32,1024)、(32,2048)、(64,32)、(64,128)、(128,17)、(128,32)、(128,1024)。最差为 (128,17)，耗时增加约 0.171%。这 7 组均未在三次独立启动中持续回退。X100 对上游的最小收益出现在 (1024,2048)，约 0.06%，可视为接近持平。未做显著性检验。

**长行会改变总体收益。** 假设每种主测试尺寸各调用一次，将各尺寸耗时中位数累加，X100 从上游的 5.0790 ms 降至 3.1611 ms，A100 从 12.8195 ms 降至 4.5170 ms。C=1024 在优化版合计时间中分别占 77.65% 和 47.82%。实际应用应按调用频次重新加权，并单独计入调度和同步开销。

**补充尺寸。** 另测的 31 个尺寸在两类核心上均快于上游。相对中间版，A100 在 N=128 且 C=21、63、127、133 时的汇总耗时分别增加 0.167%、0.114%、0.061%、0.017%，各尺寸均未连续三次回退。该组不计入 70 组主结果。

独立基准保留格式化前的原始补丁与哈希。代码 PR 版采用库内 clang-format 19.1.6 规则整理空白和单句大括号。两份源码在同一 K3 上使用 [run.sh](run.sh) 中的独立编译参数产生了[逐字节一致的目标文件](slam/format-proof.txt)。下列前端采用整理后的代码 PR 版。

#### 真实 SLAM 输入的应用测试

上游基准的主表不含 C=3。额外固定尺寸 N=128、C=3 的单次耗时在 X100 上为 15.694 → 0.180 µs，在 A100 上为 63.806 → 7.256 µs。下面进一步使用实际去畸变点的坐标平方，在 X100 上每批最多处理 512 点。两路归约在同一输入上按正反顺序各测一次，逐位相同，3 m 阈值判定与原生表达式一致。

| 录包 | 点数 | 每版调用 | 上游合计 ms | 优化合计 ms | 调用加速 | 更快的帧 |
|---|---:|---:|---:|---:|---:|---:|
| V65 | 247,047 | 1036 | 60.233634 | 0.928284 | 64.89× | 169/169 |
| MID-360 | 306,531 | 1350 | 74.434550 | 1.041019 | 71.50× | 169/169 |

接着对 SkylandX RoboLiDAR V65（C01）和 Livox MID-360 分别连续回放完整录包。固定 FP64 滤波及 A100 调度，每路整包测一次。以下是上游与优化版之间的实测变化。

| 录包 | 归约 µs/帧 | 完整分流 µs/帧 | 分流加速 | 分流更快帧 | 建图 ms/帧 | 建图变化 |
|---|---:|---:|---:|---:|---:|---:|
| V65 | 490.11 → 9.28 | 615.43 → 134.38 | 4.58× | 1143/1143 | 23.132 → 22.754 | −1.63% |
| MID-360 | 477.77 → 9.04 | 604.02 → 133.04 | 4.54× | 1414/1414 | 15.387 → 14.916 | −3.06% |

对照 fastlio2RV 原生表达式，接入优化算子后，两份录包的分流耗时分别变化 +29.95% 和 +29.51%，建图均值变化 +0.36% 和 +0.46%。V65 的上游归约占建图均值的 2.12%，优化后归约每帧平均节省 480.8 µs。MID-360 的上游归约占建图均值的 3.11%，优化后归约每帧平均节省 468.7 µs。各工况中含正负变化，接收 P99 及原生基线均保留在下表。负值表示减少。整包是应用观察，不能据单次结果断言小幅变化稳定。

| 同程序对照 | 分流均值 | 建图均值 | 建图 P99 | 接收 P99 | X100 核秒 | A100 核秒 |
|---|---:|---:|---:|---:|---:|---:|
| V65 · base → k3 | −78.16% | −1.63% | −1.84% | +0.68% | −0.38% | +0.48% |
| V65 · native → k3 | +29.95% | +0.36% | −0.12% | +0.08% | +0.17% | +0.29% |
| MID-360 · base → k3 | −77.97% | −3.06% | −1.98% | +0.42% | −1.89% | −0.25% |
| MID-360 · native → k3 | +29.51% | +0.46% | +0.32% | −0.17% | +0.18% | +0.29% |

同一录包的六种完整工况轨迹与局部地图 SHA-256 各自一致。12 次整包回放均通过发布节拍检查，平均发布 9.99919–10.00003 Hz，发布间隔全部落在 95–105 ms。初始化后的位姿和 TF 无缺失，队列溢出为 0，最慢一帧的同机接收延迟为 75.006 ms。订阅端有 11 个接收间隔超出该区间，详见应用报告。真实路线没有外部真值。另用可公开生成的无噪声序列验证 3 m 直线平移。120 帧中输出 109 个位姿，四路轨迹和地图各自一致。无拟合、无尺度修正时，平移 ATE RMSE 为 10.212 mm，1 s 平移 RPE RMSE 为 3.446 mm，旋转 ATE RMSE 为 0.03875°。这组误差仅适用于该仿真。

[应用报告](SLAM.md)另列出 FP64 AbsMax 与增益矩阵分块的独立对照。A100 在前端承担部分并行任务，参赛 FP32 归约在 X100 执行。
