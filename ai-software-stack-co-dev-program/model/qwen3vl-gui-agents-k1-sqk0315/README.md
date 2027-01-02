# 在 K1（Muse Pi Pro）上用 SpacemiT-EP 运行 Qwen3-VL GUI Agent：UI-Venus-1.5-2B 与 GUI-Owl-1.5-2B-Instruct

> 作者与分工 / Authors and roles：sqk0315（主提交人；分工：模型导出与 ONNX 运行时、Host/HF 参考校验、K1 基准测试、报告与投稿材料）
>
> 设备、系统和关键版本 / K1 or K3, OS and software versions：Muse Pi Pro（SpacemiT K1，8× X60 RISC-V，7.7 GiB RAM，8 GiB swap）；Bianbu 2.3.5（Noble Numbat）；内核 6.6.63；glibc 2.39；CPU governor `performance`，1.6 GHz；Python 3.12.3；NumPy 1.26.4；ONNX Runtime `1.31.1+spacemit.a0`；`onnxruntime-ep-spacemit 2.1.0a4`（SpacemiT-EP 2.1.0-a4）；Jinja2 3.1.6；tokenizers 1.0.1；Pillow 10.2.0。
>
> Host 参考环境：x86_64 Linux，Python 3.10.12；torch 2.14.1+cpu；transformers 4.57.6；tokenizers 0.22.2；onnx 1.23.2；onnxruntime 1.23.2；NumPy 2.2.6。

## 本次贡献 / Contribution

在 K1 上完成 **UI-Venus-1.5-2B** 与 **GUI-Owl-1.5-2B-Instruct** 两个 Qwen3-VL-2B GUI Agent 的端到端 ONNX 适配，并验证 SpacemiT-EP 执行路径：

1. **统一的四子图导出**：两个模型均导出为 `vision_encoder.onnx`、`llm_prefill_s<S>.onnx`、`llm_decode_c<C>.onnx`、`lm_head.onnx` 四个 FP16 ONNX 图，约 6.6 GiB；支持视觉 deepstack 三个中间特征，prefill 固定 `seq`、decode 固定长度 KV cache（`past_k/past_v` 形状 `[28,1,8,ctx,128]`，`cache_pos` 写入槽位）。
2. **无 torch/transformers 的运行时**：`vlm_runtime.py` 只用 NumPy、Jinja2、tokenizers 和 Pillow：渲染模型自带 chat template、纯 NumPy 实现 mRoPE 与输入拼接、将 ONNX 视觉输出拼接进文本 embedding、在图像 token 位置注入 deepstack、再用 `lm_head` 做自回归贪心/采样解码。tokenizers 1.0 的 `.compile()` API 已兼容。
3. **参考与板端对照**：
   - UI-Venus：主机 ONNX 与 K1 EP 的完整贪心输出（76 token）**逐 token 一致**；K1 EP 8-token 冒烟结果与主机前 8 token 一致；output 中包含 `Click(box=(505, 324))`。
   - GUI-Owl：主机 ONNX 输出 49 token，包含合法 `<tool_call>`；K1 EP 完整输出 49 token 与主机**逐 token 一致**。
   - HF 参考：视觉编码器四个输出在 FP16 误差内；UI-Venus 文本 prefill 与 HF `Qwen3VLTextModel` 的 top-1 相同（id 198），logits 最大绝对差约 `0.150`；GUI-Owl 的 HF prefill 参考结果见下文。
4. **实测性能**：给出 K1 上 SpacemiT-EP 的原始耗时（vision / prefill / first token / decode）和主机 x86 CPU 参考耗时，并记录 session 加载/编译开销。K1 上同配置的 CPU FP16 8-token 基线在 prefill 阶段运行 693 s（约 11.5 分钟）后仍未完成，已手动终止，因此本次模型适配不宣称同机 CPU/EP 加速比。
5. **可复现的踩坑记录**：
   - decode 图与 prefill 图共用文本权重时，若两个 wrapper 都执行 GQA 的 q/o 权重置换，decode 图会被二次置换并产生乱码；通过让置换幂等修复，重导出 decode 后输出恢复正常。
   - 用 HF 文本模型做数值参考时，`attention_mask=None` 会触发 HF 的 packed-sequence 检测，将 mRoPE 的重复位置误判为序列边界并遮住图像 token；传入显式的全 1 attention mask 后，HF 与 ONNX 的 prefill 对齐。
   - tokenizers 1.0 将 `Tokenizer.from_file()` 拆成 builder + `.compile()`；运行时同时兼容 0.22 和 1.0。

## 复现方法 / Reproduction

### 1. 模型与输入

| 模型 | HF 仓库与固定 revision | 许可 | 说明 |
| --- | --- | --- | --- |
| UI-Venus-1.5-2B | `inclusionAI/UI-Venus-1.5-2B` @ `bc4c6e62a1c545e043761439be95646d801853a4` | Apache-2.0 | 4.6 GiB；Qwen3-VL-2B 架构，单 `model.safetensors` |
| GUI-Owl-1.5-2B-Instruct | `mPLUG/GUI-Owl-1.5-2B-Instruct` @ `528ceaec795bbfbe6103bd79e03db849feadfb24` | MIT | 4.0 GiB；同架构，BF16 权重 |

测试输入为 `samples/synthetic_settings.png`（1280×800，脚本生成的设置界面），包含 Wi-Fi、Bluetooth、Display 等条目。两张提示词分别来自官方仓库：

- UI-Venus web：`models/navigation/utils.py` 中的 `WEB_USER_PROMPT`，输入消息为 user 文本 + `image_url`；任务 “Click on Bluetooth.”。
- GUI-Owl PC：`Mobile-Agent-v3.5/computer_use/utils.py` 中的 `SYSTEM_PROMPT` 和 `build_messages`（system + user 文本 + `image`），任务 “Open the Settings app and turn on Bluetooth.”。

图片预处理：RGB；Pillow bicubic resize 到 704×448（`grid=1,28,44`）；`/255` 后按 `mean=std=0.5` 归一化；时间维度重复 2 次；按 `Qwen2VLImageProcessor` 相同的 2×2 merge 顺序重排为 308 个 patch（每个 3072 维）。`grid=1,28,44` 是静态图约束，所有对照都使用同一网格。

### 2. 导出与校验命令

```bash
# 主机：导出
python scripts/export_vlm_onnx.py --model models/UI-Venus-1.5-2B --dtype float16 \
  --outdir models/onnx/UI-Venus-1.5-2B-s1024 --grid 1,28,44 --seq 1024 --ctx 1024
python scripts/export_vlm_onnx.py --model models/GUI-Owl-1.5-2B-Instruct --dtype float16 \
  --outdir models/onnx/GUI-Owl-1.5-2B-Instruct-s1536 --grid 1,28,44 --seq 1536 --ctx 1536

# 主机：板端 bundle 与视觉/HF 参考
python scripts/make_board_bundle.py models/UI-Venus-1.5-2B models/board/UI-Venus-1.5-2B
python scripts/make_board_bundle.py models/GUI-Owl-1.5-2B-Instruct models/board/GUI-Owl-1.5-2B-Instruct
python scripts/validate_vision.py --model-dir models/UI-Venus-1.5-2B \
  --onnx-dir models/onnx/UI-Venus-1.5-2B-s1024 --image samples/synthetic_settings.png \
  --grid 1,28,44 --threads 4 --json-out results/vision_ui_venus.json

python scripts/make_llm_inputs.py --model-dir models/UI-Venus-1.5-2B \
  --onnx-dir models/onnx/UI-Venus-1.5-2B-s1024 --image samples/synthetic_settings.png \
  --agent ui_venus_web --instruction "Click on Bluetooth." --seq 1024 --out /tmp/ref_inputs.npz
python scripts/hf_prefill_reference.py --model-dir models/UI-Venus-1.5-2B \
  --inputs /tmp/ref_inputs.npz --threads 4 --json-out results/hf_text_ui_venus.json

# GUI-Owl 同样做视觉校验和 HF 文本 prefill 对照
python scripts/validate_vision.py --model-dir models/GUI-Owl-1.5-2B-Instruct \
  --onnx-dir models/onnx/GUI-Owl-1.5-2B-Instruct-s1536 --image samples/synthetic_settings.png \
  --grid 1,28,44 --threads 4 --json-out results/vision_gui_owl.json
python scripts/make_llm_inputs.py --model-dir models/GUI-Owl-1.5-2B-Instruct \
  --onnx-dir models/onnx/GUI-Owl-1.5-2B-Instruct-s1536 --image samples/synthetic_settings.png \
  --agent gui_owl --instruction "Open the Settings app and turn on Bluetooth." --seq 1536 \
  --out /tmp/ref_inputs_gui_owl.npz
python scripts/hf_prefill_reference.py --model-dir models/GUI-Owl-1.5-2B-Instruct \
  --inputs /tmp/ref_inputs_gui_owl.npz --threads 4 --json-out results/hf_text_gui_owl.json
```

完整的导出/校验/板端命令见本文件的复现方法与随附的 `scripts/`、`results/`、`logs/`；模型下载脚本为 `scripts/download_models.py`（固定 revision）。板端需要预先准备好 ORT/EP/SpeRT 和 `~/gui-k1/pylibs` 中的 Jinja2、tokenizers；`source scripts/board_env.sh` 后即可运行 `scripts/vlm_runtime.py`。

### 3. 板端运行参数

- UI-Venus：`--agent ui_venus_web --grid 1,28,44 --seq 1024 --ctx 1024 --max-new-tokens 80 --low-memory --backend ep --threads 4`；完整生成在 76 token 时遇到 EOS，因此实际生成 76 token。
- GUI-Owl：`--agent gui_owl --grid 1,28,44 --seq 1536 --ctx 1536 --max-new-tokens 60 --low-memory --no-mem-arena --backend ep --threads 4`；主机与板端都在 49 token 时遇到 EOS。
- SpacemiT-EP provider options（运行时固定）：`SPACEMIT_EP_IMPL_BACKEND=default`、`SPACEMIT_EP_INTRA_THREAD_NUM=4`、`SPACEMIT_EP_INTER_THREAD_NUM=1`、`SPACEMIT_EP_DENSE_ACCURACY_LEVEL=0`；EP 模式下 ORT 自身的 intra-op 线程数为 1。

```bash
# 板端：source scripts/board_env.sh 后，在 ~/gui-k1 下执行
python3 scripts/vlm_runtime.py --model-dir models/board/UI-Venus-1.5-2B \
  --onnx-dir models/onnx/UI-Venus-1.5-2B-s1024 --image samples/synthetic_settings.png \
  --instruction "Click on Bluetooth." --agent ui_venus_web --backend ep --threads 4 \
  --grid 1,28,44 --seq 1024 --ctx 1024 --max-new-tokens 80 --low-memory \
  --json-out results/board_ep_ui_venus_full.json

python3 scripts/vlm_runtime.py --model-dir models/board/GUI-Owl-1.5-2B-Instruct \
  --onnx-dir models/onnx/GUI-Owl-1.5-2B-Instruct-s1536 --image samples/synthetic_settings.png \
  --instruction "Open the Settings app and turn on Bluetooth." --agent gui_owl \
  --backend ep --threads 4 --grid 1,28,44 --seq 1536 --ctx 1536 --max-new-tokens 60 \
  --low-memory --no-mem-arena --json-out results/board_ep_gui_owl_full.json
```

- 同机 CPU 基线：`--backend cpu --threads 4 --graph-opt disable --no-mem-arena`，避免 ORT CPU 对 FP16 权重做优化时内存爆炸；8-token 预算，与 EP 8-token 冒烟配置保持一致。该配置在本次实测中运行 693 s（约 11.5 分钟）后仍处于 prefill 阶段，被手动终止（rc=143，日志见 `logs/board_cpu_ui_venus_8_aborted.log`），故没有完整的同机 CPU 对照结果。

## 实测结果 / Results

### 1. 模型适配 · 参考值与板端输出

#### UI-Venus-1.5-2B

主机端 ONNX CPU 的 76-token 输出（可对照 `results/host_ui_venus_full.json`）：

```text

<think>To achieve the goal of clicking on Bluetooth, I need to identify the corresponding option in the settings menu. The 'Bluetooth' option is clearly visible among the listed settings.</think>
<action>Click(box=(505, 324))</action>
<conclusion>Click on the 'Bluetooth' option in the settings menu.</conclusion>
```

K1 SpacemiT-EP 输出（`results/board_ep_ui_venus_full.json`）：**76/76 token 与主机完全一致**，文本同上。8-token 冒烟输出（`results/board_ep_ui_venus_8.json`）为 `\n<think>To achieve the goal of clicking`，与主机前 8 token 一致。

HF 参考对照（`results/hf_text_ui_venus.json`、`logs/hf_prefill_ui_venus.log`）：

- 视觉编码器四个输出 vs HF `Qwen3VLVisionModel`：`image_embeds` 最大绝对差 `0.0625`（mean `0.00118`）；`deepstack_0/1/2` 最大绝对差分别为 `0.0078 / 0.1680 / 0.3464`；相应输出数值量级最高约 19.8。
- 文本 prefill：HF 与 ONNX 的末位 hidden 最大绝对差 `0.09375`，top-1 token 均为 id `198`（换行），top-5 logits 最大差 `0.1503`（HF top-1 logit `28.9543`，ONNX `28.9221`）。
- HF 参考必须显式传入 `attention_mask=ones(1,n)`；否则 HF 的 packed-sequence 检测会因 mRoPE 的重复位置产生错误参考。

#### GUI-Owl-1.5-2B-Instruct

主机端 ONNX CPU 的 49-token 输出（`results/host_gui_owl_full.json`）：

```text
Action: Click on the "Bluetooth" option in the Settings list.
<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [206, 323]}}
</tool_call>
```

K1 SpacemiT-EP 输出（`results/board_ep_gui_owl_full.json`）：**49/49 token 与主机完全一致**，文本同上。运行日志中四个会话的 provider 列表均为 `['SpacemiTExecutionProvider', 'CPUExecutionProvider']`（`logs/board_ep_gui_owl_full.log`）。

HF / ONNX 数值参考：文本 prefill（n=1328）的末位 hidden 最大绝对差 `0.125`，top-1 均为 id `2512`（`Action`），top-5 logits 最大差 `0.0969`（HF load `17.67 s`，forward `196.45 s`；HF 同样使用显式 attention mask）。

视觉编码器四个输出 vs HF：`image_embeds` 最大绝对差 `0.1719`、`deepstack_0/1/2` 最大绝对差 `0.0078 / 0.5688 / 0.9907`（`results/vision_gui_owl.json`）。

### 2. 耗时（同一块 K1，4 线程/4 EP worker）

> 所有阶段的计时包含该阶段 ORT session 的加载/初始化；`--low-memory` 下 vision、prefill、decode 串行创建并在用完后释放。`decode` 阶段还包含最后的自回归 token 循环（具体数量见各表括号）。下列原始值见 `results/*.json` 和 `logs/*.log`；阶段耗时汇总也见 `results/timings.csv`。

**UI-Venus-1.5-2B**

| 配置 / 预算 | vision s | prefill s | first token s | decode s (后续 token 数) | 脚本 wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| K1 EP，8 token（冒烟） | 45.97 | 184.64 | 16.87 | 119.39 (7) | 381 |
| K1 EP，完整 76 token | 54.71 | 188.49 | 15.35 | 259.18 (75) | 532 |
| K1 CPU，8 token（中止） | — | 未完成（prefill >11.5 分钟） | — | — | 693（rc=143） |
| 主机 CPU，完整 76 token（参考，不作为同机对比） | 6.95 | 21.06 | 0.48 | 182.88 (75) | ≈211.5（各阶段求和） |

K1 EP 8-token 与完整输出对比：8-token 的 7 个 decode token 阶段为 `119.39 s`，完整运行 75 个 decode token 阶段为 `259.18 s`；增量 68 个 token 约 `139.78 s`，可估算解码稳态约 `2.06 s/token`，decode session 加载约 `105 s`（包含在 `decode` 阶段）。这也说明本实现的主要耗时在 session 初始化以及第一段 prefill，适合低频 GUI 自动化/离线评估，不适合实时 CUA。

**GUI-Owl-1.5-2B-Instruct**

| 配置 / 预算 | vision s | prefill s | first token s | decode s (后续 token 数) | 脚本 wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| K1 EP，完整 49 token | 44.62 | 229.04 | 15.08 | 217.11 (48) | 520 |
| 主机 CPU，完整 49 token（参考，不作为同机对比） | 6.53 | 34.35 | 0.38 | 95.02 (48) | ≈136.3（各阶段求和） |

同机 CPU/EP 比值未计算：K1 CPU 的 FP16 8-token 基线在 UI-Venus 的本次实测中未能在合理时间内完成，未再对 GUI-Owl 重复；这里只报告 EP 与主机参考的原始耗时。

### 3. 环境记录

- 板端环境采集见 `results/env_board.txt`：Bianbu 2.3.5、kernel 6.6.63、riscv64、8 核 Spacemit X60、7.7 GiB RAM、8 GiB swap、glibc 2.39、Python 3.12.3、ORT `1.31.1+spacemit.a0`、EP 2.1.0a4、NumPy 1.26.4、tokenizers 1.0.1、Jinja2 3.1.6、Pillow 10.2.0。
- 主机参考环境见 `results/env_host.txt`。
- 板端 ONNX 与 bundle 的 SHA-256 已与主机逐文件核对（`results/host_sha256_uv.txt`、`results/board_sha256_uv.txt` 等）；传输时使用单个 tar 流，避免并发覆盖。UI-Venus 的这两份记录是传输时快照，之后 `scripts/vlm_runtime.py` 增加了 provider 列表打印，因此当前脚本哈希以 `results/host_sha256_gui_owl.txt` / `results/board_sha256_gui_owl.txt` 为准（GUI-Owl 传输后 21/21 一致）；两个模型的 ONNX 与 bundle 文件哈希在快照中一致。

> 注：`results/*.json` 的 `top1_logit` 是生成结束时最后一个解码步的最大 logit；首 token 的参考对照见 `results/hf_text_ui_venus.json` 和 `results/hf_text_gui_owl.json` 的 `top1_match` / `onnx_top5` / `hf_top5`。

## 限制与说明

1. **静态网格**：`grid=1,28,44` → 704×448。对于 1280×800 的测试图，官方动态 smart_resize 在相同 token 预算下可能选择不同网格；本实验的参照值（HF、主机 ONNX、板端 EP）全部使用同一固定网格，因此比较是自洽的。若需要任意分辨率，必须导出多套静态图或动态 shape 图。
2. **性能**：本报告没有声称实时性能；K1 上 UI-Venus 76 token 的端到端 EP wall time 为 532 s，属于低频/离线 GUI agent 可用范围。若减去 session 加载时间，稳态 decode 约 2 s/token。
3. **模型文件**：两个模型的 FP16 ONNX 与 embedding 包共约 14 GiB，不在代码仓库/PR 中提交；K1 板端根分区只有约 15 GiB 可用，测试时一次只放一套模型。下载与导出命令见根 README。
4. **参考环境**：HF 文本对照只加载 language model（逐张量加载，避免在内存中复制完整模型）；HF 视觉塔对照也只加载 vision tower。Host x86 CPU 的数值耗时只用于说明参考计算量，不能与 K1 直接比较。
