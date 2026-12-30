# spe_reduce_max_nc（FP32 行最大值）RVV 尾块处理与 N×C 适用性扫描

> 模板各字段必填。以下实测均在 SpacemiT K1（riscv64-jdk）上完成。

作者与分工 / Authors and roles

- sendaoYan：全部工作（算子分析、尾块优化、正确性校验、N×C 扫描基准、报告）。

设备、系统和关键版本 / K1 or K3, OS and software versions

- 设备：SpacemiT K1（主机名 riscv64-jdk，8 核），RVV `VLEN=256 bit`（`csrr vlenb` = 32 B）
- 系统：Deepin 25，Linux `6.6.63-k1-spacemit-66y`（riscv64）
- 编译器：clang 19.1.4（原生 riscv64，自带 `riscv_vector.h` 与 `_Float16`）；CMake 3.31.4；Ninja 1.12.1
- 被测代码：`spacemit-com/spine-kernel` v0.5.0（commit `00a592a`，分支 `perf/reduce-max-nc-tail-opt`）

## 本次贡献 / Contribution

- 算子：SpineKernel 的 `spe_reduce_max_nc`（NC 布局，FP32 行最大值，RVV 后端）。NC 布局按行调用通用一维规约 `_spe_reduce_f32_f32_max`。
- 尾块优化：原实现最终 `vfredmax.vs` 始终按满向量宽度（m8/e32，VLEN=256 → 64 个 f32）执行，即使行宽 `C` 小于一个向量宽度，也会对整段 64 个 lane 做对数树归约。改为按实际元素数设置尾块 VL（`vsetvli t0, %[n0], ...`），并让累加器初始化也只写实际宽度（`vsetvli t0, %[n], ...`）。
- 适用性结论：实测得到 RVV 相对 scalar 的加速/回退交叉点——`C≤4` 时 RVV 明显回退，`C≥8` 时 RVV 加速；交叉点位于 `C=4` 与 `C=8` 之间。

## 复现方法 / Reproduction

输入、关键设置和命令或脚本链接：

- 代码：`spacemit-com/spine-kernel`，分支 `perf/reduce-max-nc-tail-opt`（见仓库内 `git diff main`）。上游代码 PR：https://github.com/spacemit-com/spine-kernel/pull/12
- 关键设置：单线程；FP32；scalar 与 RVV 使用同一份输入；`-O2` 且关闭自动向量化（`-fno-vectorize -fno-slp-vectorize`），保证 scalar 参考实现不被编译器向量化。
- 正确性与计时使用随报告提交的自包含脚本 `reduce_max_bench.cc`，直接编译与仓库一致的 `_spe_reduce_f32_f32_max`（原版/优化版）与 scalar 参考，避免依赖整库构建。构建与运行：

```bash
clang++-19 -O2 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d \
  -fno-vectorize -fno-slp-vectorize -std=c++17 reduce_max_bench.cc -o reduce_max_bench
./reduce_max_bench
```

- 计时方法：预热 5 次；自适应确定迭代次数使单次计时 ≥ 30 ms；每组重复 3 次取中位数（median），单位 µs/次 NC 规约。speedup = scalar 耗时 / RVV 耗时（>1 表示 RVV 更快）。
- 说明：官方 `spine_test` 整库构建依赖 SpacemiT 工具链（GCC 14.3+/clang 21.1）。本 K1 板原生仅有 clang 19.1.4 与 gcc 12.3，前者对 depthwise/unary/repack 等 kernel 中省略尾/掩码策略的 `vsetvli` 写法（如 `vsetvli t0, %[c], e16, mf2`）会报错（README 已知的 clang 19.1 问题），后者不支持 `_Float16`。故正确性改用与仓库逐字一致的 kernel 自包含校验。

## 实测结果 / Results

- 正确性：`reduce_max_bench` 覆盖 C∈{1,2,4,8,16,17,21,32,33,53,63,64,65,128,256,1024} × N∈{1,2,4,8,9,16,17,32,33,64,128,256,1024,2048} 共 224 种形状，RVV（原版与优化版）与 scalar 参考结果逐元素完全一致（0 mismatches）。
- 耗时对比（含回退）：同机、同数据、同预热/计时，3 次取中位数，单位 µs。

固定 C=64，扫 N：

| N | scalar (µs) | RVV (µs) | speedup |
|---:|---:|---:|---:|
| 8 | 5.127 | 0.481 | 10.66 |
| 16 | 10.355 | 0.962 | 10.76 |
| 32 | 20.944 | 1.923 | 10.89 |
| 64 | 42.353 | 3.849 | 11.00 |
| 128 | 86.031 | 8.000 | 10.75 |
| 256 | 173.641 | 16.465 | 10.55 |

固定 N=128，扫 C（含回退与交叉点）：

| C | scalar (µs) | RVV (µs) | speedup | 结论 |
|---:|---:|---:|---:|---|
| 1 | 2.252 | 7.610 | 0.296 | 回退 3.4× |
| 2 | 3.335 | 7.635 | 0.437 | 回退 |
| 4 | 5.817 | 7.700 | 0.755 | 回退 |
| 8 | 10.969 | 7.700 | 1.425 | 交叉后加速 |
| 16 | 22.118 | 7.701 | 2.872 | 加速 |
| 32 | 43.728 | 7.708 | 5.673 | 加速 |
| 64 | 86.189 | 7.967 | 10.82 | 加速 |
| 128 | 169.887 | 12.162 | 13.97 | 加速 |

固定 C=8，扫 N：

| N | scalar (µs) | RVV (µs) | speedup |
|---:|---:|---:|---:|
| 8 | 0.672 | 0.482 | 1.40 |
| 16 | 1.337 | 0.961 | 1.39 |
| 32 | 2.671 | 1.924 | 1.39 |
| 64 | 5.377 | 3.845 | 1.40 |
| 128 | 11.008 | 7.708 | 1.43 |
| 256 | 22.949 | 15.394 | 1.49 |
| 1024 | 95.684 | 62.004 | 1.54 |

- 观察：`N=128` 且 `C≤32` 时 RVV 耗时几乎不变（≈7.6–7.7 µs），说明小 C 下每行的固定开销（`vsetvli` + 累加器初始化 + `vfredmax.vs` + `vfmv.f.s` + `fsw`）占主导；`C` 超过一个向量宽度后耗时才开始增长。
- 尾块优化前后对比：优化版与原版在各形状上 `rvv_orig/rvv_opt ≈ 1.000`（0.999–1.002，噪声范围内）。即该尾块处理优化在 K1 上**正确但性能中性**——`vfredmax.vs` 归约宽度从 64 收窄到 8/16/32 并未带来可测收益，因为小 C 的瓶颈是每行固定开销而非归约树深度。此结论与「能说明优化在哪些条件下有效的实测」相符：该优化对 `C<64` 语义更清晰、减少无数据 lane 的触碰，但 K1 上吞吐不变。
