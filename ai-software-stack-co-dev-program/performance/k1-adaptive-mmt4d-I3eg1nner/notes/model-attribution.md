# 模型级归因：可行性与收益上界

本页只记录只读调研与离线计算，不含新的上板数据。来源：GLM-5.4 子智能体对 `~/code/k3_opt/spacemit-ep`（tag `2.1.0-a4`）与板上库的只读核查；收益上界见第 3 节。

## 1. 现成 EP 如何链接 SpineKernel

- EP 以 `-Wl,--whole-archive` 把 SpineKernel（子模块，a4 固定在 `d8ed71a`）整编进 `libspacemit_core.so.2`，没有独立的内核库。
- EP 插件只引用 4 个工厂符号（如 `get_spe_mmt4d_quantize_function_v2`），它们在 `libspacemit_core` 中是强符号且未设 `-Bsymbolic`；124 个 `spe_mmt4d_entry_v2<…>` 实例都是弱符号，只被库内的静态分派表引用。因此 LD_PRELOAD 必须插入**工厂符号**，插入入口符号无效。
- 可行做法：预加载一个只导出该工厂的桩库（内部链接 V72 的 `libspekernel.a`，其余情况 `dlsym(RTLD_NEXT)` 回落到原实现）。`std::type_index` 按名字比较，跨 DSO 可匹配。更稳的做法是板上只重编 `spacemit_core` 目标（估计 5–15 分钟，未实测），再预加载替换。

## 2. 现成 EP 能否走到补丁路径

- 默认后端是 A100（`spacemit-k3`），`GetSpineCoreArchInfo` 给 A100 的 march 只含 IME2、VLEN 1024，工厂链会跳过 ime1 实例，**V72 默认不可达**。
- `SPERT_BACKEND=spacemit-k3-x100`（Provider Option 或同名环境变量，见 `doc/configuration_reference.md:48`）可让 Default 后端在 X100 核 `{4,5,6,7}` 上运行，march 为 IME1、VLEN 256；与 `SPACEMIT_PERFER_CORE_ARCH/ID` 无关，不要动后者。
- 本板既有记录（`~/code/k3_opt/runs/2026-12-26-w2-b1-spert-backend.md`）：a4 Default 后端加该选项退出码 0、整图 EP、输出与默认后端逐位一致。EPC/AOT 路径拒绝 x100 bundle，不在考虑范围。
- 因此“不改板子系统、不重编 EP”前提下模型级归因**技术上可行**：X100 后端 + 工厂桩，桩开/关对照。

## 3. 收益上界（离线形状分析）

DeepSeek 1214 子智能体用 `build/model-shapes/analysis.py` 在 K3 上只读解析模型库里的 INT8 模型（模型 SHA256 见 `build/model-shapes/models.sha256`，与板上文件一致；原始输出 `build/model-shapes/result.txt`）。口径：M 取第一个输入的前导维之积（batch=1），FLOPs = 2MNK，总 FLOPs 含 Conv；只统计 MatMul/Gemm 与 QDQ MatMulInteger 形态；按下文保守倍率估算**收益**（这不是 FLOPs 覆盖率）。

| 模型 | 文件 | MatMul/Gemm | M 的取值（个数） | mr≤4 算子 | 估算收益上界 |
|---|---|---:|---|---|---:|
| vit_b_16.q.onnx | 86,897,432 B | 73 | 1 (1)、197 (48)、2364 (24) | 25 个，FLOPs 占 4.077% | 0.000208% |
| resnet50.q.onnx | 26,053,357 B | 0（54 个 Conv） | — | 0 | 0 |
| yolov8n.q.onnx | 3,535,915 B | 0 | — | 0 | 0 |

估算方法：对每个 mr≤4 的算子取 `FLOPs 占比 × (1 − 1/倍率)`，倍率用 K1 实测的保守值（K64 1.28、K512 1.11、K1024/2048 1.05，其余最近邻取小），整算子 M≥5 时取 1.00。

解释与限制：
- ViT 的 24 个注意力 MatMul 是 12 头 × 197 token = 2364 行，尾块 mr=4，只有最后 4 行（0.17%）可能受益，表中按整算子 M≥5 记 0；分类头 Gemm M=1 但 FLOPs 只有 1.5 M，占总量的 0.004%，得到表中的 0.000208%。即使把每个 2364 行算子的 4 行尾块也按 1.28× 计入，估算收益约 0.002%。48 个线性层是 M=197、mr=5，不走补丁路径。
- mobilenet_v2、efficientnet_v1_b0 在模型库里只有 fp16，未分析。
- 这是 ONNX 层的静态分析，**未覆盖** EP 内部把 Conv 降为 MMT4D 的情况（ResNet50 的 54 个 Conv、YOLOv8n 的全部算子都在此列，例如 7×7=49 行、mr=1 的 1×1 卷积）。这些小 M 层的 FLOPs 占比推断很小，但没有计算，因此表中 ResNet50/YOLOv8n 的 0 只表示“没有 MatMul/Gemm 算子”，不是收益为 0 的证明。EP 多核 M 切分可能改变尾块大小，只会减少或维持上述估算。
- 板上 `/data/opt/models/llm` 全是 llama.cpp 的 GGUF，不经过 SpineKernel IME1 MMT4D；没有可用的 EP 解码类（M=1 逐 token）负载。

## 4. 决定

对 ViT-B/16，按保守倍率估算的端到端收益上界约 0.002%，远低于端到端 P50 约 1.5% 的抖动，模型级 A/B 只会测到噪声。ResNet50、YOLOv8n 的 Conv 降算未分析，但它们的小 M 层 FLOPs 占比很小（推断，未计算），且现有 EP 在 K3 默认跑 A100/IME2，补丁不可达。因此**不做** K3 X100 上的模型级 A/B；投稿材料保留“没有模型级收益主张”，并以本页作为量化依据，措辞限定为“估算的收益上界”。补丁的适用场景是 M≤4 的解码类调用；若将来出现此类 EP 负载，可按第 2 节路径做归因。ViT-B/16 的 1.4884× 是线程配置对照，与本补丁无关。
