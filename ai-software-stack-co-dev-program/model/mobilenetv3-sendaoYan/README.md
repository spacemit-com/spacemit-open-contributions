# MobileNetV3-Large 在 SpacemiT-EP（K1）上的适配、HardSwish 子图数值一致性与推理提速验证

作者与分工 / Authors and roles

- `sendaoYan`（个人）

设备、系统和关键版本 / K1 or K3, OS and software versions

| 项目 | 值 |
| --- | --- |
| 设备 | SpacemiT K1 云真机（Spacemit X60，8 核，RVV） |
| 系统 | Deepin 25（beige），Linux 6.6.63+ riscv64，glibc 2.38 |
| SpacemiT-EP | `spacemit-ort.riscv64.2.1.0-a4`（内置 ONNX Runtime 1.31.1 + SpacemiT-EP 2.1.0-a4） |
| SpeRT | `spine-runtime 0.7.6`（`libspert.so.1`） |
| 模型 | MobileNetV3-Large（fp16 ONNX）：https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v3_large.fp16.onnx （约 11 MB，md5 `eb86e3283c41f64f25581aae20460998`） |

## 本次贡献 / Contribution

- 在 K1 上以 **Default Eager** 模式用 SpacemiT-EP 成功运行 MobileNetV3-Large（fp16 ONNX），分类输出正常。
- 重点核对 MobileNetV3 的 **HardSwish** 子图数值一致性。本模型中的 HardSwish 被导出为 `HardSigmoid + Mul` 分解（而非独立 `HardSwish` 算子）：
  - EP（原生 fp16）与 CPU 参考（ORT CPU 对 fp16 模型做 fp32 上采样计算）的 logits **最大绝对偏差 1.40e-2**，均值 3.64e-3，**余弦相似度 0.999996**，**top-1 类别一致（均为 852）**。
  - 通过 `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=HardSigmoid` 将 HardSigmoid 回退 CPU 后，最大绝对偏差由 1.40e-2 降至 **8.82e-3**，说明 HardSigmoid 子图的 fp16 计算贡献了部分偏差，但整体仍处于 fp16 累积舍入误差量级内，**未发现类似已知 Erf 融合的异常数值偏差**。
- 同设备、同输入下测得 EP 相对 CPU 的推理提速：**4 线程下约 6.1x**。

## 复现方法 / Reproduction

输入为固定种子（LCG，`seed=123456789`）生成的 fp32 `(1,3,224,224)` 张量，数值范围 `[-1,1]`，以 npy 形式作为模型输入（`input_0`）。生成与对比脚本见 `scripts/`。

在解压后的 `spacemit-ort` 包根目录执行（`<spine-runtime>` 为 SpeRT 解压目录）：

```bash
export LD_LIBRARY_PATH="$PWD/lib:<spine-runtime>/lib"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"
EP_CFG="session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization"

# 1) CPU 参考输出
./bin/onnx_test_runner -e cpu -I --output_dir cpu_out <test_dir>

# 2) EP 输出
./bin/onnx_test_runner -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
  -i "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4" \
  -C "$EP_CFG" -I --output_dir ep_out <test_dir>

# 3) EP + 禁用 HardSigmoid（隔离实验）
./bin/onnx_test_runner -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
  -i "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_DISABLE_OP_TYPE_FILTER|HardSigmoid" \
  -C "$EP_CFG" -I --output_dir ep_nohs_out <test_dir>

# 4) 耗时对比（CPU 4 线程 / EP 4 线程）
./bin/onnxruntime_perf_test -m times -r 50 -I -x 4 -y 1 <model.onnx>
./bin/onnxruntime_perf_test \
  --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" --plugin_eps SpacemiTExecutionProvider \
  --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
  -C "$EP_CFG" -x 1 -y 1 -m times -r 50 -I <model.onnx>
```

完整可复现脚本见 `scripts/run_cpu_ep.sh`。

## 实测结果 / Results

### 模型适配 · 参考值与板端输出

同一输入（LCG 固定种子，`(1,3,224,224)` fp32）下，CPU 参考与 EP 输出的 logits 对比：

| 指标 | CPU（ORT，fp32 上采样） | EP（原生 fp16） |
| --- | --- | --- |
| top-1 类别 | 852 | 852 |
| top-1 logits | 4.8851 | 4.8906 |
| 最大绝对偏差（max\|Δ\|） | — | 1.40e-2（idx 325，0.5188 vs 0.5327） |
| 平均绝对偏差（mean\|Δ\|） | — | 3.64e-3 |
| 余弦相似度 | — | 0.999996 |

偏差分布（1000 个 logits）：`|Δ|>1e-2` 有 33 个，`>5e-3` 有 268 个，`>1e-3` 有 822 个，与 fp16 累积舍入误差量级一致，不影响分类结果。

### 耗时对比（含回退）

`onnxruntime_perf_test`，50 次，取平均值：

| 配置 | 平均耗时 | 相对 EP 提速 |
| --- | --- | --- |
| CPU 1 线程 | 470.5 ms | 18.3x |
| CPU 4 线程 | 157.2 ms | 6.1x |
| **EP 4 线程（`SPACEMIT_EP_INTRA_THREAD_NUM=4`）** | **25.7 ms** | 1.0x |

说明：CPU 参考对 fp16 模型做 fp32 上采样计算，EP 为原生 fp16 计算，因此提速包含 fp16 与 fp32 的差异部分。

### 数值一致性排查 · HardSigmoid 子图

| 配置 | 与 CPU 参考的最大绝对偏差 |
| --- | --- |
| EP 全量（HardSigmoid 在 EP 上） | 1.40e-2 |
| EP + `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=HardSigmoid` | 8.82e-3 |

结论：HardSigmoid 回退 CPU 后偏差下降约 37%，表明该子图的 fp16 计算是偏差来源之一，但偏差量级仍在 fp16 累积误差范围内，未见类似已知 Erf 融合的异常（约 13.72）数值偏差。

## 附：脚本与材料

- `scripts/npy_tool.py`：纯标准库 npy 读写与对比工具（无需 numpy）。
- `scripts/analyze.py`：CPU/EP 输出详细偏差分析。
- `scripts/run_cpu_ep.sh`：一键复现上述 CPU 参考、EP 输出与耗时测试。
