# ALIKED-T16 在 SpacemiT-EP 上的精度归因与 Default 后端 2D 线性 `align_corners` Resize 原生加速

> 模板各字段必填，实测结果按作品类型填写对应项。

### 核心实测结果总览（SpacemiT K3 · 未修改官方 ALIKED-T16 FP16）

| 指标维度 | 官方基线 (`2.1.0-a4`) | 改动版 (`patched_ep`) | 变化 / 结论 |
| --- | --- | --- | --- |
| 端到端 P50（官方 `-x 1` 口径，`t8` / `t4`） | `256.02 ms` / `375.73 ms` | **`137.70 ms`** / **`246.89 ms`** | **`1.859x (-46.22%)`** / **`1.522x (-34.29%)`**（10/10 区组全胜） |
| 端到端 P50（满 CPU 线程对照，`t8` / `t4`） | `169.74 ms` / `300.63 ms` | **`137.05 ms`** / **`246.44 ms`** | **`1.239x (-19.26%)`** / **`1.220x (-18.02%)`**（10/10 区组全胜） |
| `onnxruntime_perf_test` 峰值内存（`t8` / `t4`） | `419.0` / `418.3 MiB` | **`321.5`** / **`320.9 MiB`** | **`-97.6` / `-97.4 MiB` (`-23.3%`)**，首帧 `-45.8%` / `-33.1%` |
| 图分区与回退（独立 Profile） | EP `4` 分区 / CPU `21` 节点（`3` Resize） | **EP `3` 分区 / CPU `12` 节点（`0` Resize）** | 消除 `3` Resize + `6` `InsertedPrecisionFreeCast` 跨分区开销 |
| 视觉几何精度（`graf1→graf3` / 10 场景） | `171/264` / `4041/4127 (97.92%)` | **`171/264`** / **`4044/4129 (97.94%)`** | 精度无退化（同板 CPU：`172/265` / `4049/4134 (97.94%)`） |

## 作者与分工 / Authors and roles

- **XylaAlyx**：选题定位、K3 板端实测、精度归因与视觉几何验证、Default 后端 2D 线性 `align_corners` Resize 标量/RVV 内核与接管实现、单元测试与报告整理。

## 设备、系统和关键版本 / K1 or K3, OS and software versions

- **硬件平台**：SpacemiT K3 (`SpacemiT K3 BS01DCMA`，8×A100 @ 2.2 GHz + 8×X100 @ 1.8 GHz，15 GiB RAM；全部计时前后采样均为满频锁频，无降频)
- **操作系统**：Bianbu 4.0.5，Linux `6.18.3` (riscv64)
- **构建工具链**：`g++ 15.2.0`、`CMake 4.2.3`、`Ninja 1.13.2`、`protobuf-compiler 3.21.12`
- **关键软件版本**：
  - ONNX Runtime：`1.31.1+spacemit.a0`
  - Spine Runtime (`SpeRT`)：`0.7.6`
  - SpacemiT-EP 基线：[v2.1.0-a4](https://github.com/spacemit-com/spacemit-ep/releases/tag/2.1.0-a4)（commit `e301236847dc295742ab40d93578ca3b41ab3d9a`，子模块 `thirdparty/spine-kernel` `d8ed71af333360c2615b16ee292e2d2a304690fd`）
- **目标模型（固定版本链接）**：
  - 官方未修改 ALIKED-T16 FP16：[aliked-t16_512x512_topk512.fp16.onnx](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/aliked/aliked-t16_512x512_topk512.fp16.onnx)（opset 24，含 `DeformConv`，输入 `[1, 3, 512, 512]` FP32，SHA-256 `4f9a9508e61f43eec4ccdf33be9624c93284f48127b86b0b9de349f24804e939`）
- **参考与上游链接**：
  - 官方 K3 精度归档：[accuracy.csv#L74](https://github.com/spacemit-com/spacemit-ep-benchmark/blob/84fc08885c8f4a83e4f9cc9a580e7eaaac418f84/results/k3/ort_default/20261227_96184d4e8/accuracy.csv#L74) · [latest_k3_ort_default.md](https://github.com/spacemit-com/spacemit-ep-benchmark/blob/84fc08885c8f4a83e4f9cc9a580e7eaaac418f84/reports/latest_k3_ort_default.md#L227-L229)
  - 上游历史讨论：[spacemit-ep PR #3](https://github.com/spacemit-com/spacemit-ep/pull/3)
  - 上游代码 PR：本次比赛 PR 随附经 K3 完整复现验证的公开 Release `spacemit-ep v2.1.0-a4` 8 文件补丁 [evidence/default_resize2d_align_corners.patch](evidence/default_resize2d_align_corners.patch)。鉴于上游 `spacemit-ep` PR #52 已将 Resize 内核实现从 `spacemit-ep` 迁入 `spine-kernel`，面向最新 `main` 的上游代码贡献将按新架构拆分为 `spacemit-com/spine-kernel` + `spacemit-com/spacemit-ep main` 两仓 PR，完成复验后单独提交并回链本 PR。

## 本次贡献 / Contribution

围绕官方 K3 Default 归档（`20261227_96184d4e8`）中唯一精度判定为 `FAIL` 的模型 `matching_aliked_t16_fp16`（ALIKED-T16），在未修改原模型前提下完成了两项独立且可复用的工作：

1. **官方精度 FAIL 的真机任务级归因（明确区分自建诊断用例与未公开的官方原始输入）**：
   - 官方归档中 `k3_t8` 的 2 个内部精度测试输入 `.pb` 未公开，因此我们在同一块 K3 上采用 4 组确定性诊断输入（均匀噪声、32px 棋盘格、`graf1`、`graf3`）和 10 组公开 OpenCV 4.12.0 透视变换图像对，对照 ORT CPU 与官方 SpacemiT-EP `2.1.0-a4` 复现了同类现象。
   - 4 组诊断输入逐元素 `--cosine 0.999` 全部失败（关键点余弦 `0.859–0.908`、描述子余弦 `0.375–0.735`），主要源于输出行联合置换（`45.6%–80.3%` 行整行换位）与近重复点（4 图均有 `pixel_dup = 1` 取整像素重复；按 `< 1.0 px` 亚像素间距计，`noise`/`graf1`/`graf3` 各 `1` 对，`checkerboard_32` 基线 `6` 对 / 改动 `7` 对）。按 1-to-1 空间对应对齐后，在 `noise`/`graf1`/`graf3` 上 `510/512` 严格可靠对齐（原始 `<=1px` 为 `511/512`）、对齐位置差中位 `0.0005–0.0009 px`（最大 `<= 0.011 px`）、描述子中位余弦 `0.99996–0.99999`；在对称角点压力用例 `checkerboard_32` 上 `496/512` 严格可靠对齐（原始 `<=1px` 为 `502/512`、中位 `0.0006 px`、最大 `0.986 px`、描述子中位余弦 `0.999985`）。
   - 在真实视角变化图像对（`graf1 → graf3`）与 10 组合场景上，直接真值单应重投影正确匹配分别为 `171/264`（同板 CPU `172/265`）与 `4041/4127`（同板 CPU `4049/4134`，补充 RANSAC 10/10 通过），表明官方逐元素余弦失败并不等同于视觉匹配任务失败。（边界说明：模型输出 `kpt_scores` 系经 `/dkd/GridSample` 重采样，未直接导出内部 `/dkd/TopK` 输入张量，故本文不宣称已证明 TopK 内部成因。）
2. **SpacemiT-EP Default 后端原生支持 2D 线性 `align_corners` Resize，消除 ALIKED 核心性能瓶颈**：
   - 独立 profile 定位到官方 `aliked-t16_512x512_topk512.fp16.onnx` 中 3 处 `Resize(mode=linear, coordinate_transformation_mode=align_corners)`（`/upsample2/Resize`、`/upsample8/Resize`、`/upsample32/Resize`）因 Default 后端仅放行 `asymmetric` 与 `half_pixel` 而回退 CPU，额外引入 6 处 `InsertedPrecisionFreeCast`（FP16↔FP32）并将主干图切为 2 段 EP 分区，带来显著 CPU 回退与跨分区布局转换开销。
   - 在 `spacemit-ep` 最小范围内（8 文件，`+275/-28`，无外部 ABI 改动）实现了 `COORDINATE_MODE_ALIGN_CORNERS`（复用 `spine-kernel` 已有枚举值 `2`）坐标映射、标量（FP32/FP16/INT8）与 RVV（FP32/FP16）内核实例化、分发注册、Default 能力放行与完整单元测试。**能力门控严格限定于 Default 后端 `rank == 4 && mode == "linear"`，完整保留上游现有约束**（3 输入常量 FP32 `scales`、每轴正整数倍上采样 `out[axis] % in[axis] == 0`、`FP32/FP16/INT8`、`antialias=0`、`exclude_outside=0`、无 `axes`、`keep_aspect_ratio_policy=stretch`），不改动 1D/3D、`nearest` 或 TileCompiler；需要说明的是，标量/RVV 内核本身已支持并单测覆盖任意非整数上下采样与单元素轴，能力层保留整数上采样门控是面向 `2.1.0-a4` 零回归边界的有意保守选择。该 2D 线性 `align_corners` 能力亦直接服务于机器人视觉定位前端（Visual SLAM / ALIKED 家族）及广泛使用 PyTorch `bilinear(align_corners=True)` 的语义分割与深度估计解码器。
   - 在保持精度无退化前提下，未修改官方 `aliked-t16_512x512_topk512.fp16.onnx` 在 K3 上 EP 分区由 `4 → 3`、CPU 节点由 `21 → 12`（0 Resize 回退），官方 `-x 1` 口径端到端 P50 分别加速 **`1.859x`（`t8`：`256.02 → 137.70 ms`）** 与 **`1.522x`（`t4`：`375.73 → 246.89 ms`）**；满 CPU 线程对照口径（`intra_op = ep_threads`）仍稳定加速 **`1.239x`（`t8`：`169.74 → 137.05 ms`）** 与 **`1.220x`（`t4`：`300.63 → 246.44 ms`）**；`onnxruntime_perf_test` 同时观测到峰值内存降低约 `97.5 MiB`（`-23.3%`）。（边界说明：当前实测结论仅覆盖 K3 上的 ALIKED-T16 及已测算子用例，不外推至所有模型或所有 `Resize` 形状。）

## 复现方法 / Reproduction

### 1. 公开输入、精确预处理与可移植复现脚本

- 模型：`aliked-t16_512x512_topk512.fp16.onnx`（SHA-256 `4f9a9508e61f43eec4ccdf33be9624c93284f48127b86b0b9de349f24804e939`，链接见文首）。
- 真实图像对与真值单应（均来自 [OpenCV 4.12.0 samples/data](https://github.com/opencv/opencv/tree/4.12.0/samples/data)）：
  - [graf1.png](https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/graf1.png)（`1504b769...`）、[graf3.png](https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/graf3.png)（`492e0e96...`）、[H1to3p.xml](https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/H1to3p.xml)（`9cd961fe...`）。缩放至 `512×512` 后的真值单应严格按 `H13_512 = S_2 @ H13 @ inv(S_1)` 修正，其中 `S_i = [[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]]`、`sx = 512 / W_i`、`sy = 512 / H_i`。
  - 10 组合场景原图：`aloeL.jpg`、`blox.jpg`、`box_in_scene.png`、`building.jpg`、`butterfly.jpg`、`fruits.jpg`、`graf1.png`、`home.jpg`、`left01.jpg`、`sudoku.png`（均取自 OpenCV `4.12.0/samples/data`）。先将原图 `BGR → RGB` 并用 `cv2.resize(..., (512, 512), interpolation=cv2.INTER_LINEAR)` 缩放到 `512×512`，再按固定单应 `H_syn` 执行 `cv2.warpPerspective(rgb, H_syn, (512, 512))`（默认 `INTER_LINEAR`、`BORDER_CONSTANT=0`）；`H_syn` 精确构造为：
    ```python
    H_syn = np.eye(3, dtype=np.float64)
    H_syn[:2] = cv2.getRotationMatrix2D((255.5, 255.5), 7, 0.94)
    H_syn[:2, 2] += [10.4, -7.2]
    H_syn[2, :2] = [5e-5, -7.5e-5]
    ```
- 4 组诊断张量（图像统一采用 `cv2.imread → cv2.cvtColor(BGR2RGB) → cv2.resize((512, 512), cv2.INTER_LINEAR) → NCHW float32 / 255.0`）：
  - `test_case_0`（`noise`）：`[0, 1)` 均匀随机噪声，`numpy.random.default_rng(2026).random((1, 3, 512, 512), dtype=np.float32)`（输入 `.npy` SHA-256 `1803cad2...`）
  - `test_case_1`（`checkerboard_32`）：`32×32 px` 黑白棋盘格，相位严格为 `yy, xx = np.indices((512, 512)); board = (((yy // 32) + (xx // 32)) & 1).astype(np.float32)` 并广播至 `(1, 3, 512, 512)`（输入 `.npy` SHA-256 `83cb7a31...`）
  - `test_case_2`（`graf1`）：OpenCV `graf1.png` 按上述精确预处理（输入 `.npy` SHA-256 `05b07a24...`）
  - `test_case_3`（`graf3`）：OpenCV `graf3.png` 按上述精确预处理（输入 `.npy` SHA-256 `5a29b120...`）
- **同目录独立复现脚本**（零硬编码路径，全部 CLI 参数化）：
  - [scripts/prepare_inputs.py](scripts/prepare_inputs.py)：支持 `--download` 拉取固定版本 OpenCV 4.12.0 图像并校验 SHA-256，生成 4 组诊断 `.npy` 与 10 组 `H_syn` 场景输入及 `manifest.json`。
  - [scripts/check_ort_resize_standalone.py](scripts/check_ort_resize_standalone.py)：构造 5 正例 + 3 反例 `Conv1x1 → Resize` ONNX 用例，在 `session.disable_cpu_ep_fallback=1` 下复现 8/8 接管/拒绝校验。
  - [scripts/verify_aliked_accuracy.py](scripts/verify_aliked_accuracy.py)：`--mode run` 独立子进程跑单组 arm 并记录 `/proc/self/maps` `.so` SHA-256；`--mode analyze` 复现严格 1-to-1 对齐、`graf1→graf3` 与 10 场景视觉几何及保守下界 IoU。
  - [scripts/bench_aliked_interleaved.py](scripts/bench_aliked_interleaved.py)：独立子进程执行关闭 profiling 的 AB/BA 交错计时（支持 `--cpu-threads 1` 与满线程对照、`--disable-op-filter Resize` 消融及 `--profile` 节点分配分析）。

### 2. 在 K3 上应用补丁、原生构建并运行单元测试

先按官方 [SpacemiT-EP Quick Start](https://github.com/spacemit-com/spacemit-ep/blob/main/doc/quick_start.md) 与 [v2.1.0-a4 Release](https://github.com/spacemit-com/spacemit-ep/releases/tag/2.1.0-a4) 准备 K3 riscv64 版 ORT SDK 与 Spine Runtime（`SpeRT 0.7.6`），并设置环境变量 `ORT_SDK`（含 `bin/onnxruntime_perf_test` 与 `lib/libonnxruntime*.so`、`lib/libonnxruntime_ep_spacemit.so.2.1.0-a4`）与 `SPERT_SDK`（含 `lib/libspert.so.0.7.6`），以及指向本作品目录的 `WORK_DIR`。随后在 `spacemit-ep` tag `2.1.0-a4`（commit `e3012368`，初始化子模块 `thirdparty/spine-kernel` `d8ed71af`）上应用附带补丁 [evidence/default_resize2d_align_corners.patch](evidence/default_resize2d_align_corners.patch)（SHA-256 `447738a984043e529e67558a13a45bc7a89d241a5e32aa2a5c45acfc8fb76608`）：

```bash
export WORK_DIR="/path/to/aliked-align-corners-XylaAlyx"
export ORT_SDK="/path/to/spacemit-ort.riscv64.2.1.0-a4"
export SPERT_SDK="/path/to/spine-runtime.riscv64.0.7.6"

git clone https://github.com/spacemit-com/spacemit-ep.git
cd spacemit-ep
git checkout 2.1.0-a4
git submodule update --init --depth 1 thirdparty/spine-kernel
git apply "${WORK_DIR}/evidence/default_resize2d_align_corners.patch"

cmake -G Ninja -S . -B build/rv64-native -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/linux_riscv64.toolchain.cmake" \
  -DONNXRUNTIME_INSTALL_DIR="${ORT_SDK}" \
  -DSPACEMIT_EP_BUILD_TESTS=ON -DSPACEMIT_EP_BUILD_BENCHMARKS=OFF \
  -DSPACEMIT_EP_BUILD_TOOLS=OFF -DSPACEMIT_EP_BUILD_SAMPLES=OFF -DSPACEMIT_EP_BUILD_PYTHON=OFF \
  -DSPACEMIT_EP_KERNEL_DEBUG_PROFILE=OFF -DSPACEMIT_EP_KERNEL_DEBUG_PROFILE_DETAIL=OFF \
  -DSPACEMIT_EP_BUILD_DUMP_IO_TENSOR=OFF

ninja -C build/rv64-native -j 8 \
  spacemit_spekernel_ext_rvv_resize2d_unit_test \
  spacemit_ep_test_backend_default \
  onnxruntime_ep_spacemit

# 运行内核标量/RVV 单测与 Default 后端 Resize 单测（需同时将 src 与 src/spine_kernel_ext 置于 LD_LIBRARY_PATH 最前）
# 注：以下为完整逐例输出（对应 evidence/gtest_*.log）；如需精简摘要可追加 --gtest_brief=1
LD_LIBRARY_PATH="build/rv64-native/src:build/rv64-native/src/spine_kernel_ext:${ORT_SDK}/lib:${SPERT_SDK}/lib" \
  ./build/rv64-native/test/spine_kernel_ext/spacemit_spekernel_ext_rvv_resize2d_unit_test
LD_LIBRARY_PATH="build/rv64-native/src:build/rv64-native/src/spine_kernel_ext:${ORT_SDK}/lib:${SPERT_SDK}/lib" \
  ./build/rv64-native/test/backend/default/spacemit_ep_test_backend_default --gtest_filter='*Resize*'
```

> K3 原生构建排障说明：(1) 若 `isl` 触发缺失的 `aclocal-1.16`，在 `build/rv64-native/_deps/isl-src` 内依次执行 `touch aclocal.m4 && touch configure isl_config.h.in && find . -name Makefile.in -exec touch {} +` 跳过 autotools 重建；(2) 指定 `linux_riscv64.toolchain.cmake` 时 CMake 会按交叉编译下载 x86_64 `protoc` 到 `build/rv64-native/_deps/protoc-src/bin/protoc`（或 `ccpkg` 下载目录），在 K3 原生环境下安装系统 `protobuf-compiler 3.21.12`（与 `_deps/protobuf-src` 同版本）并将下载的 `protoc` 软链替换为 `ln -sf /usr/bin/protoc <downloaded_protoc>` 即可一次编过。

### 3. 使用官方 `onnxruntime_perf_test` 在 K3 上直接对照性能

> **关键防混库说明**：改动版构建出的 `libonnxruntime_ep_spacemit.so.2.1.0-a4` 与 `libspacemit_core.so.2.1.0-a4` 分别位于 `build/rv64-native/src` 与 `build/rv64-native/src/spine_kernel_ext` 两个目录，运行时**必须同时将这两个目录置于 `LD_LIBRARY_PATH` 最前**，否则将误载 `${ORT_SDK}/lib` 中的未改版 `libspacemit_core.so` 导致 `align_corners` 内核分发失败。

```bash
MODEL_PATH="/path/to/aliked-t16_512x512_topk512.fp16.onnx"
THREADS=8  # 对照测试分别取 8 与 4

# 1) 官方基线 (2.1.0-a4)
LD_LIBRARY_PATH="${ORT_SDK}/lib:${SPERT_SDK}/lib" \
  "${ORT_SDK}/bin/onnxruntime_perf_test" \
  --plugin_ep_libs "spacemit_ep|${ORT_SDK}/lib/libonnxruntime_ep_spacemit.so.2.1.0-a4" \
  --plugin_eps "SpacemiTExecutionProvider" \
  --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|${THREADS}" \
  -C "session.qdqisint8allowed|1 optimization.disable_specified_optimizers|WeightBiasQuantization session.intra_op.allow_spinning|0 session.inter_op.allow_spinning|0" \
  -x 1 -y 1 -r 10 -I -S 1 -s -c 1 "${MODEL_PATH}"

# 2) 改动版 (patched_ep，注意双目录 LD_LIBRARY_PATH)
LD_LIBRARY_PATH="build/rv64-native/src:build/rv64-native/src/spine_kernel_ext:${ORT_SDK}/lib:${SPERT_SDK}/lib" \
  "${ORT_SDK}/bin/onnxruntime_perf_test" \
  --plugin_ep_libs "spacemit_ep|build/rv64-native/src/libonnxruntime_ep_spacemit.so.2.1.0-a4" \
  --plugin_eps "SpacemiTExecutionProvider" \
  --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|${THREADS}" \
  -C "session.qdqisint8allowed|1 optimization.disable_specified_optimizers|WeightBiasQuantization session.intra_op.allow_spinning|0 session.inter_op.allow_spinning|0" \
  -x 1 -y 1 -r 10 -I -S 1 -s -c 1 "${MODEL_PATH}"
```

### 4. 精度回归、独立 ORT 校验与关闭 Profile 的 AB/BA 交错计时方法

- 使用 [scripts/prepare_inputs.py](scripts/prepare_inputs.py) 生成 4 组诊断 `.npy` 与 10 场景输入，随后运行 [scripts/check_ort_resize_standalone.py](scripts/check_ort_resize_standalone.py) 在关闭 CPU 回退条件下验证 8/8 算子准入/拒绝。
- 精度回归先于计时：使用 [scripts/verify_aliked_accuracy.py](scripts/verify_aliked_accuracy.py) 在独立子进程中分别运行 `cpu`、`baseline_ep`、`patched_ep`（`t8` 与 `t4` 共 6 组，关闭 profiling），每次运行均核验 `/proc/self/maps` 加载的 `.so` SHA-256（确保零动态库混载），再执行 `--mode analyze` 复核 4 诊断用例、`graf1→graf3` 与 10 组合场景几何指标。
- 正式端到端计时使用 [scripts/bench_aliked_interleaved.py](scripts/bench_aliked_interleaved.py)：全程关闭 `enable_profiling`，固定输入 `graf1`（`test_case_2`），以对称 AB/BA 交错顺序在独立子进程中跑 **10 个配对区组**（每区组 `warmup=4`、`iters=10`，每 arm `n=100` 原始样本），分别覆盖官方 `-x 1` 与满 CPU 线程双口径，并附加 `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=Resize` 消融对照与独立 `--profile` 节点归因。

## 实测结果 / Results

### 1. 算子级与独立 ORT 接管正确性

- **内核标量 + RVV 单元测试**（[evidence/gtest_kernel_rvv_resize2d.log](evidence/gtest_kernel_rvv_resize2d.log)）：**10/10 PASS**（覆盖 `i=1`、`o=1`、末像素精确锚定、非整数上下采样、奇偶尺寸、`C=1,3,16,32,33,40` 与分块/暂存视图，对比双精度参考与标量/RVV 一致性）。
- **Default 后端单元测试**（[evidence/gtest_backend_default_resize.log](evidence/gtest_backend_default_resize.log)）：**63/63 PASS**（原 59 例零回归 + 新增 FP32/FP16/INT8 `align_corners` 参数化与边界单元素轴测试 4 例）。
- **独立 ORT 关闭 CPU 回退验证**（`session.disable_cpu_ep_fallback=1`，[evidence/ort_resize_standalone_check.json](evidence/ort_resize_standalone_check.json)）：**8/8 PASS**（5 正例含 ALIKED `u2`/`u32` FP16 最大绝对差 `<= 0.001953125`、FP32 `<= 5.96e-7`、首末像素位级一致；3 反例 3D / `nearest` / 1.5× 非整数均按预期拒绝）。

### 2. ALIKED-T16 全量精度回归（同 K3、同模型、同输入，profiling OFF）

- **线程确定性**：`patched_ep_t4` vs `patched_ep_t8`、`baseline_ep_t4` vs `baseline_ep_t8` 在 4 诊断用例均 `max_abs = 0.0`（位级一致）。
- **`patched_ep` vs `baseline_ep` 逐用例对比（`t8` 与 `t4` 一致）**：
  - `noise` / `graf1` / `graf3`：严格 1-to-1 可靠对应 `510/512`（原始 MNN `<=1px` 为 `511–512/512`），对齐关键点中位差 **`0.0 px`**（最大 `0.00183–0.00285 px`），对齐描述子中位余弦 **`1.000000`**（对齐描述子 L2 中位差 `0.000130–0.000214`，最大绝对差 `<= 0.0031`）；`graf1` 上消除了基线原有 1 处 `pixel_dup`（`1 → 0`）。
  - `checkerboard_32`：严格可靠 `498/512`（原始 MNN `<=1px` 为 `511/512`），对齐关键点中位差 `0.0 px`、对齐描述子中位余弦 `1.000000`，同时对齐描述子 L2 中位差为 `0.000127`（4 用例为 `0.000127–0.000214`，每图 `353–388/512` 行存在非零微小浮点差），`checkerboard_32` 对齐描述子最大绝对差 `desc_abs_max = 0.031494`；13 个未通过严格门控的歧义点中 12 个坐标差 `0.0`、1 个为 `6.1e-5 px`，且改动版 `< 1 px` 近重复点对由 `6 → 7`（新增近重复点距邻点 `0.9474 px`）挤出 1 个低分点（`base[511]`）。
- **视觉几何匹配任务质量（`t8` 与 `t4` 一致，10 场景明细见 [evidence/synthetic_10_pairs.csv](evidence/synthetic_10_pairs.csv)）**：

| 执行组 | `graf1→graf3` 直接 `H13` 正确/总匹配 | `graf1→graf3` 中位重投影误差 | `graf1→graf3` vs CPU 保守下界 IoU（重合） | 10 组合场景正确/总匹配 (`精度`) | 10 场景补充 RANSAC |
| --- | --- | --- | --- | --- | --- |
| 同板 ORT CPU (`t8`/`t4`) | `172/265` | `1.5148 px` | 基准 | `4049/4134` (`97.94%`) | `10/10` |
| 官方 `baseline_ep 2.1.0-a4` | `171/264` | `1.5150 px` | `0.9827` (`170/173`，重合 `170`) | `4041/4127` (`97.92%`) | `10/10` |
| **改动 `patched_ep`** | **`171/264`** | **`1.5152 px`** | **`0.9942` (`171/172`，重合 `171`)** | **`4044/4129` (`97.94%`)** | **`10/10`** |

> 完整匹配集 IoU 在存在未全对齐/近重复点时按严格门控记为 `indeterminable`（`None`），上表给出不含任何强制补齐的保守全集下界 IoU。

### 3. 节点分配变化（独立 Profile，仅作归因）

| 配置 | EP 分区数 | CPU 节点数 | CPU `Resize` / `Cast` 数 | CPU 节点稳态耗时和 | EP 分区稳态耗时和 |
| --- | --- | --- | --- | --- | --- |
| `baseline_ep_t8` (`intra_op=8`) | `4` | `21` | `3 / 7` | `17.81 ms` | `154.76 ms` |
| **`patched_ep_t8` (`intra_op=8`)** | **`3`** | **`12`** | **`0 / 1`** | **`1.71 ms`** | **`135.44 ms`** |
| `baseline_ep_t4` (`intra_op=4`) | `4` | `21` | `3 / 7` | `27.95 ms` | `274.70 ms` |
| **`patched_ep_t4` (`intra_op=4`)** | **`3`** | **`12`** | **`0 / 1`** | **`1.78 ms`** | **`244.99 ms`** |

接管 3 处 Resize 后消除了 6 处自动插入的 `InsertedPrecisionFreeCast` 并将两段主干 EP 分区合并为一段，连带消除 3 张 `1×16×512×512` 特征图跨分区布局转换开销（EP 侧自身耗时亦分别减少 `19.3 ms` / `29.7 ms`）。

### 4. 同机同输入耗时对比（关闭 Profiling，AB/BA 交错 10 区组 × 10 次 = 100 样本/组）

> 同时提供官方 benchmark 标准 `-x 1` 口径与满 CPU 线程对照口径，避免单一口径放大收益。原始逐次样本见 `evidence/raw_samples_*.csv`。

#### 口径 A：官方 Benchmark 标准线程（`-x 1`，`intra_op_num_threads=1`）

| 线程 | 配置 | `n` | P50 (ms) | P95 (ms) | Min (ms) | Max (ms) | 收益 / 加速比 | 原始样本 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`k3_t8`** | 官方 `baseline_ep 2.1.0-a4` | 100 | `256.02` | `258.39` | `254.49` | `259.71` | 基线 | [raw_samples_x1_t8.csv](evidence/raw_samples_x1_t8.csv) |
| **`k3_t8`** | **改动 `patched_ep`** | 100 | **`137.70`** | **`138.72`** | `137.02` | `140.25` | **`-118.33 ms (-46.22%, 1.859x)`，10/10 区组全胜** | [raw_samples_x1_t8.csv](evidence/raw_samples_x1_t8.csv) |
| **`k3_t8`** | 消融 `DISABLE_OP=Resize` | 30 | `256.36` | `257.94` | `255.80` | `259.08` | 回到基线（归因确认） | [raw_samples_x1_t8.csv](evidence/raw_samples_x1_t8.csv) |
| **`k3_t4`** | 官方 `baseline_ep 2.1.0-a4` | 100 | `375.73` | `377.80` | `374.21` | `379.01` | 基线 | [raw_samples_x1_t4.csv](evidence/raw_samples_x1_t4.csv) |
| **`k3_t4`** | **改动 `patched_ep`** | 100 | **`246.89`** | **`248.29`** | `245.95` | `249.17` | **`-128.84 ms (-34.29%, 1.522x)`，10/10 区组全胜** | [raw_samples_x1_t4.csv](evidence/raw_samples_x1_t4.csv) |
| **`k3_t4`** | 消融 `DISABLE_OP=Resize` | 30 | `375.71` | `377.67` | `374.47` | `378.71` | 回到基线（归因确认） | [raw_samples_x1_t4.csv](evidence/raw_samples_x1_t4.csv) |

官方 C++ `onnxruntime_perf_test`（`-x 1 -y 1 -r 10 -I -S 1 -s -c 1`，`-I` 生成输入，1 次首帧 + 10 次测量，原始日志见 [evidence/onnxruntime_perf_test_crosscheck.txt](evidence/onnxruntime_perf_test_crosscheck.txt)）交叉复核：
- `t8`：P50 `262.07 → 137.85 ms`（**`1.901x`**，Avg `264.72 → 139.11 ms`），首帧 `308 → 167 ms`，峰值内存 **`419.0 → 321.5 MiB`（`-97.6 MiB` / `-23.3%`）**。
- `t4`：P50 `380.74 → 247.51 ms`（**`1.538x`**，Avg `384.08 → 249.47 ms`），首帧 `441 → 295 ms`，峰值内存 **`418.3 → 320.9 MiB`（`-97.4 MiB` / `-23.3%`）**。

#### 口径 B：满 CPU 线程对照（`intra_op_num_threads = ep_threads`，对基线 CPU 回退最有利）

| 线程 | 配置 | `n` | P50 (ms) | P95 (ms) | Min (ms) | Max (ms) | 收益 / 加速比 | 原始样本 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`t8`** | 同板 ORT CPU (`t8`) | 40 | `372.99` | `443.70` | `367.09` | `454.47` | `1.000x` | [raw_samples_t8.csv](evidence/raw_samples_t8.csv) |
| **`t8`** | 官方 `baseline_ep 2.1.0-a4` | 100 | `169.74` | `175.94` | `168.42` | `177.96` | 基线 (`2.197x` vs CPU) | [raw_samples_t8.csv](evidence/raw_samples_t8.csv) |
| **`t8`** | **改动 `patched_ep`** | 100 | **`137.05`** | **`138.45`** | `136.33` | `139.69` | **`-32.69 ms (-19.26%, 1.239x)`** (`2.721x` vs CPU)，10/10 全胜 | [raw_samples_t8.csv](evidence/raw_samples_t8.csv) |
| **`t8`** | 消融 `DISABLE_OP=Resize` | 40 | `170.54` | `176.69` | `168.95` | `178.15` | 回到基线 | [raw_samples_t8.csv](evidence/raw_samples_t8.csv) |
| **`t4`** | 同板 ORT CPU (`t4`) | 40 | `599.29` | `602.85` | `592.47` | `604.42` | `1.000x` | [raw_samples_t4.csv](evidence/raw_samples_t4.csv) |
| **`t4`** | 官方 `baseline_ep 2.1.0-a4` | 100 | `300.63` | `302.48` | `299.14` | `303.51` | 基线 (`1.993x` vs CPU) | [raw_samples_t4.csv](evidence/raw_samples_t4.csv) |
| **`t4`** | **改动 `patched_ep`** | 100 | **`246.44`** | **`247.85`** | `245.23` | `249.09` | **`-54.19 ms (-18.02%, 1.220x)`** (`2.432x` vs CPU)，10/10 全胜 | [raw_samples_t4.csv](evidence/raw_samples_t4.csv) |
| **`t4`** | 消融 `DISABLE_OP=Resize` | 40 | `300.73` | `303.03` | `299.18` | `303.81` | 回到基线 | [raw_samples_t4.csv](evidence/raw_samples_t4.csv) |

> 注：口径 B 表中 `baseline_ep` 与 `patched_ep` 的主对照统计均取 `raw_samples_t{8,4}.csv` 中 `suite=main` 的 `n=100` 配对样本（CSV 中另含 `suite=ctrl` 对照区组用于 CPU 与消融回归）。
