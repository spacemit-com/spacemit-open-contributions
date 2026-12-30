# 在 K1（Muse Pi Pro）上用 SpacemiT-EP 运行 Whisper tiny：端到端适配、性能评估与 Erf 融合子图数值问题定位

> 作者与分工：sqk0315（主提交人；分工：端到端适配、EP 数值定位、基准测试与报告）
> 设备、系统和关键版本：Muse Pi Pro（SpacemiT K1，8× X60，7.7 GiB RAM）；Bianbu 2.3.5（Noble Numbat）；内核 6.6.63；glibc 2.39；CPU governor `performance`、频率 1.6 GHz；Python 3.12.3；ONNX Runtime `1.31.1+spacemit.a0`；`onnxruntime-ep-spacemit 2.1.0a4`（SpacemiT-EP `2.1.0-a4`）；SpeRT 0.7.6；NumPy 1.26.4。

## 本次贡献

在 K1（Muse Pi Pro）上完成了 **Whisper tiny 的端到端 ONNX 适配与性能/正确性评估**，并定位了一个可稳定复现的 EP 数值问题：

1. **端到端流水线**：16 kHz 音频 → 纯 NumPy Whisper log-mel（与 `WhisperFeatureExtractor` 的 NumPy 路径最大绝对差 `1.19e-7`）→ `encoder_model.onnx` → 带 KV cache 的 `decoder_model.onnx` + `decoder_with_past_model.onnx` 贪心解码 → 纯 Python Whisper tokenizer 解码；支持长音频在低能量点切分为 ≤30 s 的片段，并支持 `--lang auto`（首步 logits 选语言；已在 `zh_0` 上验证输出与参考一致，结果在 `results/auto_lang_zh0.json`）。
2. **正确性基准**：同一固定模型、同一输入下，板端 ORT CPU 与 PyTorch `openai/whisper-tiny` 参考在 5 个音频（英文 1 段、中文 3 段、35.4 s 中文长音频 1 段）上**逐 token 一致、CER/WER 均为 0**。
3. **EP 基线路径的问题**：EP Default 在 5 个音频上均出现 token 偏差（英文丢句号，中文 CER 8.3%–20.8%，长音频 103.7%）；同一输入下编码器输出相对 ORT CPU/PyTorch 的最大绝对误差约 `13.72`、cosine `0.9799`（ORT CPU vs PyTorch 仅 `5.6e-4`、cosine `1.0000`）。
4. **问题隔离与规避**：将 `Erf`（或 `Add`、`Mul`、`Div`）排除出 EP 分区后，编码器最大绝对误差降到约 `0.011`、cosine 约 `1.0`，5 个音频的输出全部恢复为**逐 token 一致（CER 0）**。独立的 Erf/GELU 最小 ONNX 模型在 CPU/EP 上误差为 0，因此问题位于包含这些逐元素算子的 EP 融合子图/分区路径，而非单算子 Erf 本身。规避方式：
   `SPACEMIT_EP_IMPL_BACKEND=default` + `SPACEMIT_EP_DENSE_ACCURACY_LEVEL=0` + `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=Erf`。
5. **性能与节点分配**：在 4 线程/4 EP worker 下，EP+Erf 相对 ORT CPU 有明显端到端加速（见下表）；ORT profile 显示编码器的 5 个 EP 融合节点承担了几乎全部计算，CPU 仅剩 12 个 `Reshape`；解码器仍有大量 CPU 形状/控制算子，token-by-token 解码是 EP 的相对弱项。

## 复现方法

### 1. 板端环境

```bash
# 解压已校验的发布包到项目根目录（示例布局）
tar -xzf spacemit-ort.riscv64.2.1.0-a4.tar.gz -C ep --strip-components=1
tar -xzf spine-runtime.riscv64.0.7.6.tar.gz -C spert --strip-components=1

# 冻结到 EP 2.1.0-a4 匹配的 ORT（避免与系统自带 1.24 混用）
python3 -m pip install --no-deps --target pylibs \
  --index-url https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple \
  "onnxruntime==1.31.1+spacemit.a0"
python3 -m pip install --no-deps --target pylibs \
  ep/python/onnxruntime_ep_spacemit-2.1.0a4-py3-none-linux_riscv64.whl

source scripts/board_env.sh
```

发布包与校验值：`spacemit-ort.riscv64.2.1.0-a4.tar.gz`（SHA-256 按其 `.sha256` 文件校验通过）；`spine-runtime.riscv64.0.7.6.tar.gz`（SHA-1 `8773b6a9709a33ff390fe8b35653f4c72b5b730e` 校验通过）。板端运行只需要 Python 3.12、NumPy、ONNX Runtime 与上述 EP/SpeRT；**不需要 torch/transformers**。

### 2. 模型（固定版本）

- 基础模型：`openai/whisper-tiny`（ONNX 导出仓库 `onnx-community/whisper-tiny`）。
- ONNX revision：`ff4177021cc41f7db950912b73ea4fdf7d01d8e7`（固定，不跟随 main）。
- 使用的三个 ONNX 文件及 SHA-256（完整列表见 `models/whisper-tiny/SHA256SUMS`）：
  - `encoder_model.onnx`：`6642befb640f950d4a8cbbd17834d59e7e75f575b81ccf213e06b050623ab1dd`
  - `decoder_model.onnx`：`ab79e3f2a9a3d98f159f853a3172120a38af7eb5f7863d706aa7d39c228f009e`
  - `decoder_with_past_model.onnx`：`0485135066eb1d36dcb04dbabd0cc1141c7cd8c442217abd0798d55fe2bc6bed`
- 重新获取：`scripts/download_model.sh`（按每个文件的 SHA-256 校验）。`mel_filters_80.npy` 由 `scripts/make_mel_filters.py` 从同一 `openai/whisper-tiny` 的 `WhisperFeatureExtractor` 生成并随项目固定。

### 3. 主机参考与板端命令

```bash
# 主机（x86_64）生成 PyTorch 参考转录；本仓库结果见 results/reference.json
python3 scripts/make_reference.py --revision 169d4a4341b33bc18d8881c4b69c2e104e1cc0af \
  --out results/reference.json

# 板端：CPU / EP 基线 / EP+Erf 规避的单条推理
python3 scripts/run_whisper.py --audio audio/jfk_16k.wav --lang en --backend cpu --threads 4
python3 scripts/run_whisper.py --audio audio/jfk_16k.wav --lang en --backend ep --threads 4
python3 scripts/run_whisper.py --audio audio/jfk_16k.wav --lang en --backend ep --threads 4 \
  --ep-option SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=Erf

# 与参考逐 chunk 对比（CPU/EP/EP+Erf）
python3 scripts/evaluate.py --threads 4 --out results/eval.json
# 重复计时（先预热；每个请求都包含 WAV 读取、log-mel、编码器与贪心解码）
python3 scripts/benchmark.py --backends cpu,ep,ep_erf --threads 4 --repeats 3 --warmup 1 \
  --out-prefix results/bench_all
# 数值问题隔离；最小 Erf/GELU 对照
python3 scripts/compare_precision.py --out results/precision_isolation.json
python3 scripts/minimal_erf.py --out results/minimal_erf.json
```

未设置过滤选项时即为 EP 发布包的默认行为；`run_whisper.py` 里的 `--ep-option KEY=VALUE` 可复现实验中的过滤设置。

### 4. 输入与预处理

- 所有测试音频转为单声道 16-bit PCM、16 kHz WAV；来源与 SHA-256 见 `audio/README.md` 和 `audio/SHA256SUMS`。
- 每段音频按 30 s 窗口补齐/截断；超过 30 s 时在 20–30 s 区间内选择 RMS 最低的 20 ms 帧作为切分点（`audio/long_zh.wav` 35.4 s 被切为 `0–23.33 s` 与 `23.33–35.40 s` 两段）。
- 语言在调用时显式指定（`en` / `zh`），解码 prompt 为 `[SOT, language, transcribe, notimestamps]`；贪心解码，抑制 `suppress_tokens` 与首步 `begin_suppress_tokens`，最大 200 个新 token。

## 实测结果

下文中 **EP 基线** 指 SpacemiT-EP Default Eager 且固定 `SPACEMIT_EP_DENSE_ACCURACY_LEVEL=0`；**EP+Erf** 指在 EP 基线上再加 `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=Erf`。在 jfk 上已确认 `SPACEMIT_EP_DENSE_ACCURACY_LEVEL` 为 0 或 1 时编码器输出与转录完全一致（编码器输出逐元素相同），因此为统一对照固定为 0。线程语义：CPU 侧为 ORT `intra_op_num_threads=threads`、inter=1；EP 侧为 ORT intra=1 且 `SPACEMIT_EP_INTRA_THREAD_NUM=threads`、inter=1（EP 发布包推荐默认）。

### 1. 输出正确性（vs PyTorch 参考）

参考环境：torch `2.14.1+cpu`、transformers `5.20.2`、`openai/whisper-tiny` revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`。`run_whisper.py` 与参考均使用相同语言、贪心参数与切分点。

| 音频 | 时长 s | 参考 tokens | CPU 逐 token | EP 基线逐 token | EP 基线 CER | EP+Erf 逐 token | EP+Erf CER |
| --- | ---: | ---: | --- | --- | ---: | --- | ---: |
| jfk | 11.00 | 23 | 是 | 否 | 0.95% | 是 | 0.00% |
| zh_0 | 5.61 | 22 | 是 | 否 | 20.83% | 是 | 0.00% |
| zh_1 | 5.16 | 23 | 是 | 否 | 8.33% | 是 | 0.00% |
| zh_2 | 4.53 | 20 | 是 | 否 | 15.79% | 是 | 0.00% |
| long_zh | 35.40 | 126 | 是 | 否 | 103.73% | 是 | 0.00% |

说明：`CPU 逐 token` 指 `run_whisper.py --backend cpu` 与 PyTorch 参考每个 chunk 的 token 序列完全一致；`EP+Erf` 指 `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=Erf`。`long_zh` 的 126 个参考 token 为两个 chunk 合计（86+40）。

### 2. 性能（同一块 K1，4 线程/4 worker，预热 1 次后重复 3 次取中位数）

每个请求计时包含：WAV 读取、NumPy log-mel、编码器、完整贪心解码；**不包含**模型加载/Session 创建（创建耗时另列在 `results/bench_*_summary.json` 的 `session_init_ms`）。前端约 0.15 s；下表中的编码器/解码器/总耗时为中位数。

| 音频 | 配置 | 总耗时中位数 ms (min–max) | 编码器中位数 ms | 解码器中位数 ms | 前端中位数 ms | RTF | 相对 CPU 4T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| jfk | cpu | 9728.6 (9705.6–9857.7) | 7865.0 | 1695.6 | 173.8 | 0.884 | 1.00x |
| jfk | ep | 4937.0 (4930.2–4970.9) | 2103.4 | 2679.1 | 154.7 | 0.449 | 1.97x |
| jfk | ep_erf | 5338.8 (5327.0–5351.8) | 2416.2 | 2769.7 | 153.2 | 0.485 | 1.82x |
| zh_0 | cpu | 9699.1 (9656.2–9707.3) | 7861.5 | 1666.7 | 164.7 | 1.727 | 1.00x |
| zh_0 | ep | 5500.9 (5498.1–5521.6) | 2102.4 | 3256.9 | 151.4 | 0.980 | 1.76x |
| zh_0 | ep_erf | 5222.5 (5205.9–5225.3) | 2406.3 | 2666.4 | 149.9 | 0.930 | 1.86x |
| zh_1 | cpu | 9747.4 (9740.2–9752.5) | 7872.1 | 1705.2 | 164.0 | 1.890 | 1.00x |
| zh_1 | ep | 5052.1 (5034.5–5070.2) | 2097.0 | 2806.1 | 150.3 | 0.980 | 1.93x |
| zh_1 | ep_erf | 5322.8 (5316.9–5330.5) | 2391.7 | 2782.4 | 149.7 | 1.032 | 1.83x |
| zh_2 | cpu | 9650.9 (9605.0–9711.0) | 7927.3 | 1559.6 | 164.0 | 2.132 | 1.00x |
| zh_2 | ep | 4679.3 (4583.0–4712.8) | 2169.8 | 2360.5 | 149.5 | 1.034 | 2.06x |
| zh_2 | ep_erf | 5016.1 (4956.2–5052.8) | 2414.5 | 2452.5 | 149.1 | 1.108 | 1.92x |
| long_zh | cpu | 23006.4 (22915.7–23175.8) | 15808.2 | 6844.6 | 341.1 | 0.650 | 1.00x |
| long_zh | ep | 32396.7 (32380.1–32420.8) | 4198.3 | 27880.3 | 313.7 | 0.915 | 0.71x |
| long_zh | ep_erf | 19736.5 (19726.9–20032.0) | 4833.1 | 14597.7 | 312.3 | 0.558 | 1.17x |

> Session 创建耗时（不含在上表）：CPU 约 5.0–5.3 s，EP/EP+Erf 约 6.0–6.4 s（`bench_*_summary.json` 的 `session_init_ms`）；实际部署只需加载一次。
>
> 注意：EP 基线与 CPU 的输出**不一致**，因此 EP 基线的耗时只作为原始记录，不应与 CPU 做“同正确性”加速比较；正确的性能结论以 **EP+Erf** 为准。`long_zh` 的 EP 基线行为还生成了不同长度的文本，进一步放大了耗时差异。

**线程/worker 扫描（jfk，11 s 音频，3 次中位数）：**

| 配置 | 线程 | 总耗时中位数 ms | 编码器 ms | 解码器 ms | RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| cpu | 1 | 31696.9 | 27016.5 | 4511.3 | 2.882 |
| cpu | 2 | 16514.0 | 13775.0 | 2588.1 | 1.501 |
| cpu | 4 | 9668.5 | 7856.8 | 1657.3 | 0.879 |
| cpu | 8 | 6149.5 | 4620.7 | 1373.5 | 0.559 |
| ep | 1 | 7380.0 | 4072.0 | 3150.3 | 0.671 |
| ep | 2 | 4886.7 | 2282.6 | 2452.9 | 0.444 |
| ep | 4 | 5005.9 | 2155.2 | 2697.0 | 0.455 |
| ep | 8 | 5016.9 | 2184.5 | 2685.1 | 0.456 |
| ep_erf | 1 | 7791.6 | 4366.0 | 3283.0 | 0.708 |
| ep_erf | 2 | 5299.4 | 2587.0 | 2557.9 | 0.482 |
| ep_erf | 4 | 5415.9 | 2487.6 | 2773.2 | 0.492 |
| ep_erf | 8 | 5402.6 | 2458.9 | 2790.0 | 0.491 |

- 在相同 4 线程/worker 下，EP+Erf 相对 ORT CPU 的加速比见上表；但如果允许 ORT CPU 用满 8 核，CPU 8 线程与 EP 4 worker 的差距明显缩小（见 jfk 扫描），因此报告同时给出两种基线。
- EP 会把 >4 的 `SPACEMIT_EP_INTRA_THREAD_NUM` 截断到 4（SpeRT CC cores = 4），所以 EP 8 与 EP 4 结果接近；ORT CPU 可使用 8 个硬件线程。
- 解码器 token-by-token 是 EP 的弱项：EP 的 22 个（首步）/9 个（带 past）节点在每个解码 step 都有调度/调用开销，因而 EP 解码器反而慢于 ORT CPU；编码器是 EP 的主要收益来源。

**图表：**

![线程/worker 扩展](charts/thread_scaling.png)

![分阶段耗时（前端/编码器/解码器）](charts/stage_breakdown.png)

![精度对比（CER）](charts/accuracy_cer.png)

![全音频延迟对比](charts/all_clips.png)

### 3. EP 执行分配（ORT profile）

使用 `SPACEMIT_EP_DUMP_SUBGRAPHS=1` 与 ORT profiling 在 jfk 上采集。节点按 `provider` 统计（profile 事件中的 `args.provider`）：

| 会话（jfk，profile 最多记录 2 个新 token） | 配置 | EP 节点数 | CPU 节点数 | EP kernel 合计 ms | CPU kernel 合计 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 编码器 | EP 基线 | 5 | 12 | 2413.51 | 0.73 |
| 解码器首步 | EP 基线 | 22 | 74 | 260.56 | 4.63 |
| 解码器 with past（2 步） | EP 基线 | 9 | 34 | 240.68 | 3.97 |
| 编码器 | EP+Erf | 11 | 18 | 2431.63 | 285.32 |
| 解码器首步 | EP+Erf | 26 | 78 | 255.71 | 5.58 |
| 解码器 with past（2 步） | EP+Erf | 13 | 38 | 236.43 | 5.10 |

- 编码器：EP 接管了 5 个融合节点（包含 Conv、LayerNorm、Attention、FFN 等），CPU 只剩 12 个 `Reshape`；因此编码器速度提升主要来自 EP。
- 解码器：EP 接管 22 个（首步）/9 个（带 past）节点，CPU 仍有 74/34 个形状与控制类节点（`Reshape`、`Gather`、`Shape`、`Slice`、`Unsqueeze`、`Concat` 等）。因此 `session.disable_cpu_ep_fallback=1` 会在创建会话时报错（不是全图 EP）。
- 排除 Erf 后，EP 的分区发生变化（Erf 节点回到 CPU），但编码器耗时仅小幅增加、端到端精度恢复；这给出了“精度优先”的可复现配置。

### 4. 数值问题定位（可复现的 Bug / 规避条件）

**现象**：固定输入 `results/jfk_input_features.npy`（`[1,80,3000]`，SHA-256 `bad1fa30...`），`encoder_model.onnx` 在 EP 基线与 ORT CPU 上的输出明显不同：

| 从 EP 排除的 op type | 编码器 max abs | mean abs | cosine | 相对 L2 | 编码器耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无（EP 基线） | 13.72 | 0.18496 | 0.979877 | 0.2060 | 2294 |
| Erf | 0.01062 | 3.613e-05 | 1.000000 | 0.0001 | 2639 |
| Add | 0.009541 | 3.6252e-05 | 1.000000 | 0.0001 | 3040 |
| Mul | 0.009445 | 3.623e-05 | 1.000000 | 0.0001 | 2998 |
| Div | 0.01039 | 3.6306e-05 | 1.000000 | 0.0001 | 2897 |
| Softmax | 13.73 | 0.18496 | 0.979877 | 0.2060 | 2981 |
| MatMul | 6.105 | 0.068599 | 0.997230 | 0.0744 | 25616 |
| Conv | 15.08 | 0.17536 | 0.981672 | 0.1962 | 3689 |

- ORT CPU 与 PyTorch 编码器输出一致（max abs `5.6e-4`，cosine `1.0000`），因此不是模型/前端问题。
- 排除 `Erf`、`Add`、`Mul` 或 `Div` 后，EP 编码器输出与 CPU 对齐（max abs 约 `0.011`，cosine 接近 1.0）；排除 `Softmax`、`MatMul`、`Conv`、`ReduceMean`、`Sqrt`、`Pow`、`Transpose`、`Reshape` 等不能解决问题。
- 独立的最小 `Erf` 和 GELU-like ONNX 模型（`models/test/erf/`）在 CPU 与 EP 上**逐元素完全相同（max abs 0）**（见 `results/minimal_erf.json`）。因此根因不在独立 Erf 算子，而在 EP 对包含 Erf/Add/Mul/Div 的大融合子图的处理（可能与融合/分块/精度调度有关）；`SPACEMIT_EP_DENSE_ACCURACY_LEVEL=0` 与 `SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE=1` 均未改变该偏差。
- 该偏差在任务层面表现为：英文丢最后一个句号、中文 CER 8%–21%、长音频文本明显偏离；使用 `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=Erf` 后 5 个音频全部与参考逐 token 一致。

**影响与意义**：这是“能让模型跑起来”之外的关键可用性问题——若只看输出不比对参考，EP 基线路径会静默给出质量下降的转录。本报告同时给出问题定位与可用规避配置；已整理可直接附到上游 Issue 的复现说明（`upstream_issue.md`）。

### 5. 长音频切分

`audio/long_zh.wav`（35.4 s，6 段中文语音和 0.8 s 停顿拼接）在低能量点切为：

- chunk 0：`0.00–23.33 s`，86 tokens
- chunk 1：`23.33–35.40 s`，40 tokens

CPU 与 EP+Erf 两个配置对两个 chunk 均逐 token 匹配 PyTorch 参考（总 CER 0）；EP 基线在两个 chunk 均出现偏差（总 CER 103.7%，且 token 数不同）。时间数字见性能表。

## 复现材料与可访问性

- 脚本：`scripts/`（`whisper_frontend.py`、`run_whisper.py`、`evaluate.py`、`benchmark.py`、`compare_precision.py`、`minimal_erf.py`、`analyze_profile.py`）
- 原始结果：`results/eval.json`、`results/bench_all_raw.csv`、`results/bench_all_summary.csv`、`results/bench_sweep_summary.csv`、`results/precision_isolation.json`、`results/minimal_erf.json`、`results/profile_summary.json`、`results/reference.json`
- 模型/音频哈希：`models/whisper-tiny/SHA256SUMS`、`audio/SHA256SUMS`
- 复现实验输入：`results/jfk_input_features.npy`；音频在 `audio/`（小文件，已随报告提供；来源与许可见 `audio/README.md`）
- 大模型不直接放入本仓库：`models/whisper-tiny/SHA256SUMS` + `scripts/download_model.sh` 固定 revision 获取。

## 限制与后续

- 本报告只测了 K1（Muse Pi Pro）；未测 K3/EPC AOT/量化模型（FP16/INT8）。
- 每请求耗时包含前端与解码；不含 Session 创建（约 5–6 s，见汇总 JSON）。CPU/EP 的调度与频率固定在同一 `performance` governor 下（1.6 GHz），但未做热室/长时间稳定性测试；温度在测试期间约 66–67 °C。
- 语言在测试中固定为已知的 `en`/`zh`，未启用自动语言检测；长音频按低能量点切分而非词级时间戳对齐。
- `decoder_model_merged.onnx` 未被本实现采用；本实现使用 `decoder_model.onnx` + `decoder_with_past_model.onnx` 两个明确分工的 decoder 文件。
- 根因结论基于 EP `2.1.0-a4` + ORT `1.31.1+spacemit.a0` 的可复现现象与算子过滤实验；独立 Erf/GELU 精确这一事实表明不应简单归因于单算子，建议上游结合融合/分区实现进一步确认。升级 EP/ORT 后需重新验证并复测。

## 参考链接

- 活动仓库：<https://github.com/spacemit-com/spacemit-open-contributions>
- 模型赛道指南：<https://github.com/spacemit-com/spacemit-open-contributions/blob/main/ai-software-stack-co-dev-program/model/README.md>
- SpacemiT-EP：<https://github.com/spacemit-com/spacemit-ep>
- SpacemiT-EP 配置参考：<https://github.com/spacemit-com/spacemit-ep/blob/main/doc/configuration_reference.md>
- ONNX 模型：<https://huggingface.co/onnx-community/whisper-tiny/tree/ff4177021cc41f7db950912b73ea4fdf7d01d8e7>
- 基础模型：<https://huggingface.co/openai/whisper-tiny>
- ORT riscv64 包索引：<https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple/onnxruntime/>
