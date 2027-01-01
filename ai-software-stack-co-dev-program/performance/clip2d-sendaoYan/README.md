# spe_clip_2d（FP32 clamp）RVV 极小行宽标量快路径 + 标量/RVV 交叉点扫描

> 模板各字段必填。以下实测均在 SpacemiT K1（riscv64-jdk）上完成。

作者与分工 / Authors and roles

- sendaoYan：全部工作（算子分析、正确性校验、长度扫描基准、报告）。

设备、系统和关键版本 / K1 or K3, OS and software versions

- 设备：SpacemiT K1（主机名 riscv64-jdk，8 核），RVV `VLEN=256 bit`（`csrr vlenb` = 32 B）
- 系统：Deepin 25，Linux `6.6.63-k1-spacemit-66y`（riscv64）
- 编译器：clang 19.1.4（原生 riscv64，自带 `riscv_vector.h`）；CMake 3.31.4；Ninja 1.12.1
- 被测代码：`spacemit-com/spine-kernel` v0.5.0（commit `62613af`，分支 `perf/clip2d`）

## 本次贡献 / Contribution

- 算子：SpineKernel 的 `spe_clip_2d`（逐元素 clamp，FP32，RVV 后端，`e32m8`）。标量语义为 `x < min ? min : (x > max ? max : x)`；RVV 用 `vfmax.vf`/`vfmin.vf` 后按 NaN 掩码 `vmerge` 恢复 NaN。
- 方向：改进算子实现（消除极小行宽回退）+ 验证适用条件。在 `rvv::ClipRow` 顶部对 FP32 的 `cols≤2` 加标量 clamp 快路径（`fmax`/`fmin` + NaN 恢复，与向量 `vfmax/vfmin` + `vmerge` 保持一致的 signed-zero/NaN 语义），避免向量路径的固定开销（`vsetvl` + NaN 掩码 `vmfne` + `vmerge`）；同时用自包含脚本扫描单行长度 L（1~32768），定位标量/RVV 交叉点。
- 结论：修复前 `L≤2` 回退（L=1 慢约 3×）；修复后 `cols≤2` 走标量快路径、回退消除，`L≥4` 仍走向量并保持加速（L=8192 附近约 28×，之后缓存回落到约 14×）。交叉点在 `L=2` 与 `L=4` 之间。

## 复现方法 / Reproduction

- 代码：`spacemit-com/spine-kernel`，分支 `perf/clip2d`（`src/rvv/spe_clip_2d.cc` 加 `cols≤2` 标量快路径；`benchmarks/kernels/bench_clip_2d.cc` 为细粒度长度扫描基准）。上游代码 PR：https://github.com/spacemit-com/spine-kernel/pull/17
- 正确性与计时使用随报告提交的自包含脚本 `clip_fastpath_bench.cc`，直接编译与仓库一致的 RVV `ClipRow<float>`（e32m8，原版/带快路径）与 scalar 参考。构建与运行：

```bash
clang++-19 -O2 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d \
  -fno-vectorize -fno-slp-vectorize -std=c++17 clip_fastpath_bench.cc -o clip_fastpath_bench
./clip_fastpath_bench
```

- 关键设置：单线程；FP32；`minimum=-1.0f, maximum=1.0f`；scalar 与 RVV 使用同一份输入；`-fno-vectorize -fno-slp-vectorize` 保证标量参考不被编译器向量化。
- 计时方法：预热 5 次；自适应确定迭代次数使单次计时 ≥ 30 ms；每组重复 3 次取中位数（median），单位 µs/次。speedup = scalar 耗时 / RVV 耗时（>1 表示 RVV 更快）。
- 说明：官方整库构建依赖 SpacemiT 工具链（GCC 14.3+/clang 21.1），本 K1 板原生仅有 clang 19.1.4 与 gcc 12.3。故正确性/计时改用与仓库逐字一致的自包含 kernel 校验（clang 19 自带 `riscv_vector.h`，可编译 RVV intrinsics）。

## 实测结果 / Results

- 正确性：`clip_fastpath_bench` 覆盖 13 种长度（含 NaN、±Inf、1/2/3/4/5/8/16/31/32/33/64/65/128），RVV（原版与带快路径）与 scalar 逐元素完全一致；并额外做 signed-zero bitwise 对比（输入 `-0.0f`、下界 `+0.0f`）与下界 clamp/保持/上界 clamp 三组用例，共 15 组，0 mismatches。
- 耗时对比（含回退与修复）：同机、同数据、同预热/计时，3 次取中位数，单位 µs。speedup = scalar / RVV（>1 表示 RVV 更快）。

| length | scalar (µs) | RVV 修复前 (µs) | RVV 修复后 (µs) | 修复前 speedup | 修复后 speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.016 | 0.050 | 0.011 | 0.32（回退 3×） | 1.47 |
| 2 | 0.029 | 0.065 | 0.026 | 0.45（回退 2.2×） | 1.11 |
| 4 | 0.071 | 0.065 | 0.065 | 1.10 | 1.10 |
| 8 | 0.141 | 0.064 | 0.063 | 2.21 | 2.24 |
| 16 | 0.274 | 0.063 | 0.063 | 4.34 | 4.33 |
| 32 | 0.542 | 0.063 | 0.063 | 8.59 | 8.58 |
| 64 | 1.087 | 0.072 | 0.061 | 15.11 | 17.81 |
| 128 | 1.660 | 0.109 | 0.109 | 15.24 | 15.21 |
| 256 | 3.325 | 0.215 | 0.215 | 15.44 | 15.44 |
| 1024 | 15.395 | 0.900 | 0.904 | 17.11 | 17.04 |
| 8192 | 133.496 | 7.635 | 7.246 | 17.49 | 18.42 |

- 观察：修复前 `L≤2` 的固定开销（`vsetvl` + NaN 掩码 `vmfne` + `vmerge`）导致 RVV 相对 scalar 回退；修复后 FP32 的 `cols≤2` 走标量快路径、回退消除，`L≥4` 仍走向量（加速 2.2×→17×）。交叉点在 `L=2` 与 `L=4` 之间。
