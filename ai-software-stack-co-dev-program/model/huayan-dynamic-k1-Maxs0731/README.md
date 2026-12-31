# K1 上的中文 Piper 花燕合成：总长度一致，逐位置时长仍可能出错

在 MUSE Pi Pro 上连续合成 20 条设备播报短句，默认 SpacemiT-EP 有 **6 条长度变化，另有 2 条总长度相同但内部帧分配变化**。在本次固定输入上，给 EP 会话配置加上 `SPACEMIT_EP_DISABLE_QUICK_GELU=1` 后，20 条的输出长度和逐位置时长全部与同机 ORT CPU 参考一致，最低波形余弦为 0.9999969。四个基础用例两批实测，调整后 EP 的推理中位耗时相对同机 CPU 加速 **2.72–3.05×**。

[报名记录](https://github.com/spacemit-com/spacemit-open-contributions/issues/1#issuecomment-8239468188) · [逐句对照](results/accuracy.csv) · [跨整数边界的位置](results/crossings.csv) · [原始计时与输出索引](evidence/runs.csv) · [性能汇总](results/timing.csv)

**作者与分工**　Maxs0731，个人参赛，提供自有 K1、中文离线播报场景并确定实验方向。使用 OpenAI Codex 协助编写代码、操作实机、整理数据和撰写报告。

**设备、系统和关键版本**　SpacemiT K1 MUSE Pi Pro，riscv64，8 核在线，performance，采集时 CPU0 为 1.6 GHz。Bianbu 2.3.5，Linux 6.6.63，glibc 2.39，G++ 13.2，Python 3.12.3，NumPy 2.4.6。使用 SpacemiT-ORT 2.1.0-a4 随包的 ORT 1.31.1、SpacemiT-EP 2.1.0-a4 和 spine-runtime 0.7.6。[环境与库摘要](evidence/board.txt) · [各进程配置和加载耗时](evidence/sessions.csv)

## 本次贡献

- 为中文 `zh_CN-huayan-x_low` 构造了同一会话下的等长换句、同句变速、长短交替和回切测试。另提供可单独触发偏差的 21 ID 输入，以及 20 条设备提示语的冻结输入。
- 用只添加两个输出的诊断图，定位到时长预测在 `Ceil` 前已跨越整数边界，实测一帧对应 256 个采样点。提供能抓到帧数相互抵消的逐位置检查，并用原图波形校验诊断图。
- 对照[官方已有的 Quick GELU 开关](https://github.com/spacemit-com/spacemit-ep/blob/2.1.0-a4/doc/configuration_reference.md)，给出这个模型的会话配置、精度收益和耗时。未修改算子、权重或系统级配置。

![电量不足，CPU 和调整后的 EP 在位置 34 到 38 各分配 2、2、2、2、1 帧，默认 EP 为 1、2、2、2、2](alignment.svg)

## 复现方法

### 1. 在普通电脑离线复算已提交的数据

进入本目录，使用 Python 3.12 和 NumPy（复算环境为 2.2.0）。无需模型、开发板或 ONNX Runtime。所有命令的输出目录请使用新名字。

```bash
python -B analyze.py --out checked
```

[分析脚本](analyze.py) 检查序列完整性、形状、有限值、张量摘要、同配置重复输出、诊断图与原图波形、逐位置取整、帧数与采样点关系、EP 执行事件和调整后的波形。将生成的四张 CSV 与 [results](results/) 对照。默认 EP 的偏差会列出。调整后的检查要求长度相同、每个位置的取整值相同、波形余弦至少 0.99999，这是本案例的回归阈值。

### 2. 准备固定版本

在 K1 上从下面的链接取得三个文件，放进新建的 `deps` 子目录。下载模型前请查看[模型卡](https://huggingface.co/rhasspy/piper-voices/blob/2f8dbe0bb0dde986411632bf014a13cdbe6596e7/zh/zh_CN/huayan/x_low/MODEL_CARD)，其中训练数据集许可标为未知。本目录只包含测试代码、输入和合成推理数据。

- [zh_CN-huayan-x_low.onnx，固定版本 2f8dbe0](https://huggingface.co/rhasspy/piper-voices/resolve/2f8dbe0bb0dde986411632bf014a13cdbe6596e7/zh/zh_CN/huayan/x_low/zh_CN-huayan-x_low.onnx)
- [spacemit-ort.riscv64.2.1.0-a4.tar.gz](https://github.com/spacemit-com/spacemit-ep/releases/download/2.1.0-a4/spacemit-ort.riscv64.2.1.0-a4.tar.gz)
- [spine-runtime.riscv64.0.7.6.tar.gz](https://github.com/spacemit-com/spine-runtime/releases/download/0.7.6/spine-runtime.riscv64.0.7.6.tar.gz)

```bash
(
  set -e
  cd deps
  sha256sum -c <<'EOF'
d30b143fac66d821a1285aa013295adf5cd129d3cc11d70334e51c7b20662c37  zh_CN-huayan-x_low.onnx
879030eaf1dc2e1059c58fa65dc51a7dffcaac220865c493d6c0f8e3dccef5dd  spacemit-ort.riscv64.2.1.0-a4.tar.gz
deb7757884089a4e263799f57acdcc87b3f1cbf95c7ad9e75d0422cae9beefea  spine-runtime.riscv64.0.7.6.tar.gz
EOF
  tar -xzf spacemit-ort.riscv64.2.1.0-a4.tar.gz
  tar -xzf spine-runtime.riscv64.0.7.6.tar.gz
)
export MODEL="$PWD/deps/zh_CN-huayan-x_low.onnx"
export SDK="$PWD/deps/spacemit-ort.riscv64.2.1.0-a4"
export RUNTIME="$PWD/deps/spine-runtime.riscv64.0.7.6"
```

### 3. 单句最小复现

K1 需要 Bash、G++、Python 3 和 NumPy。使用干净的 shell，避免继承其他 EP 调优选项。[run.sh](run.sh) 在子进程中指定库路径，编译 [bench.cpp](bench.cpp)。`cpu` 只用 CPU EP，`ep` 使用默认后端，`fixed` 仅比 `ep` 多传一个 provider 选项。

```bash
bash run.sh quick one
python3 -B collect.py --quick pack-one one
python3 -B analyze.py --quick pack-one
```

查看 `one/isolated_{cpu,ep,fixed}/runs.csv`。每个后端独立进程，单线程，只输入 A 两次。期望的参考形状为 `1×1×1×11520`，默认 EP 两次都得到 `1×1×1×11264`，调整后两次都恢复到参考长度。单句模式只查波形与长度。无需先切换不同长度，故不能仅凭该现象推断有动态缓存问题。

### 4. 全量复验

在可安装 ONNX 的电脑上，用同一份模型生成诊断副本，复制到 K1 的 `deps/diagnostic.onnx`。此步骤实测为 Windows x86-64、Python 3.12.10、onnx 1.19.1。K1 无需安装 Python 版 ONNX。

```bash
python -m pip install onnx==1.19.1
python tap.py deps/zh_CN-huayan-x_low.onnx deps/diagnostic.onnx
```

回到 K1，保留前面的三个环境变量。

```bash
export TAP="$PWD/deps/diagnostic.onnx"
bash run.sh full trial
python3 -B collect.py pack trial
python3 -B analyze.py pack --out summary
```

要像本次投稿一样独立跑两批，重复 `bash run.sh full trial2`，之后运行 `python3 -B collect.py pack2 trial trial2` 及 `python3 -B analyze.py pack2 --out summary2`。跨批检查要求相同后端、相同输入逐字节稳定，换软件或硬件时请分批分析。

### 输入和计时边界

- [inputs.py](inputs.py) 固定 A（你好）、B（语音）、S（与 A 相同的 ID，时长系数改为 0.8）和 L（99 个 ID 的较长序列）。每轮同一会话按 `A → B → A → S → A → L → A` 调用。
- [heldout.txt](heldout.txt) 按 a 至 t 固定 20 条额外短句，原文见 [heldout.py](heldout.py)。使用 eSpeak NG 1.51+dfsg-12build1 的 `cmn-Latn-pinyin`、NFD 规范化和[配套字典](https://huggingface.co/rhasspy/piper-voices/resolve/2f8dbe0bb0dde986411632bf014a13cdbe6596e7/zh/zh_CN/huayan/x_low/zh_CN-huayan-x_low.onnx.json)生成。可选复建命令为 `python3 heldout.py zh_CN-huayan-x_low.onnx.json > regenerated.txt`。实际对照直接读冻结 ID，避免前端差异。
- 输入依次为 `input`（int64，1×N）、`input_lengths`（int64，[N]）、`scales`（FP32，[0, 时长系数, 0]）。除 S 外系数为 1。两个噪声系数都置零，输出为 16 kHz 单声道 FP32。比较同一输入的完整波形，长度不同时不截断、不计算余弦或误差。
- ORT 顺序执行，intra-op 4、inter-op 1，EP 也设置为 4 和 1，关闭线程自旋。只计 `Session::Run`，排除加载、前端、写盘、播放和 profiling。RTF = 推理毫秒数 × 16 / 采样点数。每一批先按 CPU、默认 EP、调整后 EP 各预热 1 轮再测 3 轮，再按相反次序新建进程各预热 1 轮、测 7 轮。每后端每批共 70 次计时，其中 A 有 40 次，B、S、L 各 10 次。P95 使用 NumPy 线性插值，小样本只作描述。20 条扩展句每批各测一次，单独做正确性检查。

## 实测结果

### 时长误差在哪里出现

[诊断脚本](tap.py) 保留原输出，追加 `/Mul_1_output_0` 与 `/Ceil_output_0`。原图的 `/dp/` 中有 24 个 Erf。对每个输入位置，取整前时长经 `Ceil` 向上取整，`ReduceSum` 求出帧数。三级转置卷积的步长依次为 8、8、4。在所有被测样本中，波形长度都等于取整后求和乘 256。每差一帧就是 16 ms。

| 用例、从 0 开始的位置 | CPU 取整前 → 后 | 默认 EP | 调整后 EP |
| --- | ---: | ---: | ---: |
| A，2 | 1.055456 → 2 | 0.813685 → 1 | 1.055451 → 2 |
| B，3 | 1.884849 → 2 | 2.116324 → 3 | 1.884840 → 2 |
| a，34 | 1.036172 → 2 | 0.733686 → 1 | 1.036560 → 2 |
| a，38 | 0.626269 → 1 | 1.094543 → 2 | 0.626234 → 1 |

| 用例 | ID 数 | CPU 采样点 | 默认 EP | 调整后 EP | 调整后对 CPU 余弦 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 21 | 11520 | 11264 | 11520 | 0.9999970 |
| B | 21 | 9728 | 9984 | 9728 | 0.9999995 |
| S | 21 | 9984 | 9984 | 9984 | 0.9999963 |
| L | 99 | 26880 | 26880 | 26880 | 0.9999983 |

A 的总帧数从 45 变为 44，B 从 38 变为 39。S 和 A 使用同一串 ID，仅改变时长系数，本次 S 在两种后端之间没有取整分歧。

### 为什么需要逐位置检查

| 额外 20 句，每批均得到相同结果 | 默认 EP | 调整后 EP |
| --- | ---: | ---: |
| 与 CPU 总长度一致 | 14/20 | 20/20 |
| 与 CPU 的每个位置帧数都一致 | 12/20 | 20/20 |
| 等长样本最低余弦 | 0.9630373（14 条） | 0.9999969（20 条） |

- `c h i j n p` 各差一帧。`a`（电量不足）和 `k`（距离终点还有五米）分别在位置 34/38 和 81/84 出现 −1/+1 帧，长度校验会放过这两条。默认 EP 的波形余弦分别为 0.965182 和 0.963037，调整后分别为 0.9999997 和 0.9999997。
- 全部 24 个输入中，每一后端的诊断图波形和原图逐字节相同。调整后与 CPU 之间仍有浮点差异，24 例最大绝对误差约 0.006294，最大 RMSE 约 0.0002713。按每条原始波形分别计算，不做归一化或时间对齐。
- 官方文档说明该开关会让适用的浮点 GELU 从 QuickGelu 回到 GeluErf。这里能确定的是，切换该选项会改变取整前的数值，且在本组输入上消除了离散时长偏差。尚未隔离每个融合子图，不能断言某个具体内核有缺陷。噪声非零、其他权重、不同后端和主观听感仍需单独验证。

### 四线程稳态耗时

单位为 ms，列出每批中位数。加速比只计算同机 CPU 中位数除以调整后 EP 中位数。默认 EP 的 A、B 输出长度有变，耗时仅供诊断。

| 批次 | 用例 | CPU | 默认 EP | 调整后 EP | 加速比 | 调整后 RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A | 563.798 | 197.439 | 204.194 | 2.761× | 0.28360 |
| 1 | B | 490.047 | 179.072 | 178.535 | 2.745× | 0.29364 |
| 1 | S | 498.581 | 179.290 | 179.894 | 2.772× | 0.28829 |
| 1 | L | 1312.629 | 428.954 | 429.925 | 3.053× | 0.25591 |
| 2 | A | 562.782 | 196.944 | 201.830 | 2.788× | 0.28032 |
| 2 | B | 488.147 | 180.474 | 179.396 | 2.721× | 0.29506 |
| 2 | S | 499.582 | 180.394 | 180.022 | 2.775× | 0.28850 |
| 2 | L | 1309.100 | 427.386 | 429.383 | 3.049× | 0.25559 |

调整后相对 CPU 的稳态加速比为 **2.72–3.05×**。对默认 EP 与调整后 EP 都等长的 S、L，调整前后中位数相差不到 0.5%。尾部耗时有波动，例如第一批 L 的 P95 从 431.629 ms 升到 502.430 ms，第二批从 432.908 ms 升到 435.900 ms。样本有限，不能据此保证尾延迟。会话加载也有成本，本次 EP 约 9 秒，CPU 约 18 秒。设备连续播报时建议复用会话。

### 复核执行分配和原始数据

单独对原图开启 ORT profiling，顺序为 ABA。每批每种 EP 配置均有 231 个 SpacemiTExecutionProvider 事件和 2409 个 CPUExecutionProvider 事件。可看到 EP 融合子图，以及 CPU 上的 Shape、Gather、Slice、Expand 等。融合子图可包含多个节点，不能由事件个数推导原图算子覆盖率、NPU 利用率或某个算子的确切归属。

- [执行记录](evidence/events.csv.gz) 是从 ORT JSON 逐事件提取的 gzip CSV，仅保留批次、模式、步骤、provider、算子名、节点名、时间戳和耗时。[逐步汇总](results/placement.csv) 单列两种 EP 配置。
- [runs.csv](evidence/runs.csv) 保留每次调用的计时、形状、线程、温度、峰值 RSS 等，附批次、进程名和输出 SHA-256。每批 405 次，含单句 6、基准 252（含预热）、跟踪 6、基础诊断 21、扩展句原图与诊断图 120。第一批分步采集，第二批使用 [run.sh](run.sh) 从头编译重跑。只有 `cpu4/ep4/fixed4` 和 `repeat_*` 中 `phase=measure` 的行用于稳态统计。
- [collect.py](collect.py) 将相同字节的输出只存一份。[tensors.npz](evidence/tensors.npz) 为小端 FP32 一维数组，可用 `numpy.load(..., allow_pickle=False)` 后按 CSV 中的 `wave`、`pre`、`post` 摘要读取完整波形、取整前和取整后张量。空字段表示该次未要求中间输出。两批的相同输入、相同配置输出逐字节稳定，包含预热、回切和插桩对照。
