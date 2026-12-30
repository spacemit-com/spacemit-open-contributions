# 在 K1 上适配 MiDaS v2.1 Small 4:3 单目深度，复现 Resize 坐标偏移

**作者与分工**　@RickSanchezC5163（个人投稿），负责模型转换、板端实验和输出复核。脚本与记录整理使用了 AI 辅助。模型来自 [MiDaS v2.1 发布页](https://github.com/isl-org/MiDaS/releases/tag/v2_1)，未重新训练。

**设备与环境**　MUSE Pi Pro / SpacemiT K1，Bianbu 2.3.3，Python 3.12.3，NumPy 1.26.4，OpenCV 4.6.0，ONNX Runtime 1.24.0+spacemit.a3，spacemit_ort。参考机为 macOS ARM64，ORT CPU 1.19.2，ONNX 1.17.0。本次 CPU 复核使用 NumPy 2.3.5、OpenCV 4.10.0。

## 本次贡献

640×480 相机需要保持 4:3 视野。原模型为固定输入、opset 10，修改分辨率和算子版本时，仅通过模型检查仍可能得到不同的深度边界。这里提供两档可重建的 ONNX 图、K1 实测记录和一项可单独复现的坐标回归测试。没有证据表明所有版本的 EP 都无法运行原模型。

[转换脚本](convert.py) 分别设置 256×192 和 384×288 的输入输出，移除旧的中间形状标注。升级至 opset 11 时把 48 个 Clip 的上下限、5 个 Pad 的填充参数改成显式输入。5 个 Resize 保留线性插值，补齐 ROI，显式设置 `asymmetric`。相同尺寸下保留 opset 10 图作参考。没有改学习权重。

**为什么需要回归测试？** 只移除这 5 处坐标属性、让 opset 11 使用默认规则后，图依然能通过检查。下表是桌面 CPU 实际比较默认规则与显式规则的相对 L2 差异。该对照隔离图转换的影响，不将差异归因于 EP。

| 输入 | 规则网格 | 固定随机输入 |
|---|---:|---:|
| 256×192 | 2.831% | 3.823% |
| 384×288 | 5.712% | 7.493% |

## 复现方法

在本目录下操作。主机准备 Python 3.12 环境，原始 [model-small.onnx](https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx) 由脚本检查 SHA-256。只检查已提交的板端日志时执行 `python3 check_records.py` 即可。

```sh
python3 -m pip install numpy==2.3.5 onnx==1.17.0 onnxruntime==1.19.2
curl -fL https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx -o model-small.onnx
python3 convert.py
python3 verify.py
python3 resize_guard.py
```

将 `verify.py` 和两份 `midas-*-ep.onnx` 复制到已装 SpacemiT 版 ORT、spacemit_ort 和 NumPy 的 K1 同一目录。保留板端厂商运行时。用下列命令对公开可生成的图案先做 CPU 与 EP 输出检查，再做独立前向计时。

```sh
taskset -c 0-3 python3 verify.py --ep --count 10 > k1-recheck.json
```

[复核脚本](verify.py) 生成周期网格及固定种子 20261230 的随机张量。检查形状、有限数、非平坦输出和相对 L2。EP 模式以 1% 作为复测停止线，随后预热 4 次，保留每次毫秒值。这是便于复测的门槛。现场测量为独立视频流，未将新图案标为板端已测。

## 实测结果

2026-12-19 实体 K1 运行两档 SpacemiT-EP，允许 CPU 处理未覆盖节点。线程配置为 intra 4、inter 1，EP intra 4，开屏，各预热 4 次。两套会话均检查提供者列表，并禁用会话初始化后的自动回退。未采逐算子 profile，不能推断全部节点均由 EP 执行。

| 尺寸 | 原始计时 | 不同帧数 / 窗口 | 前向中位数 | 新结果每秒 | 留存末帧对参考相对 L2 |
|---|---|---:|---:|---:|---:|
| 256×192 | [CSV](records/256x192.csv) · [环境及校验](records/256x192.json) | 16 / 12.571 s | 754.67 ms | 1.273 | 4.15e-7 |
| 384×288 | [CSV](records/384x288.csv) · [环境及校验](records/384x288.json) | 8 / 13.502 s | 1644.03 ms | 0.592 | 2.14e-4 |

- 原始相机帧按 OpenCV 三次插值缩放，BGR 转 RGB、NCHW FP32、除以 255。前向测量仅包围 `session.run` 及取出单通道输出。窗口速率按已完成独立帧数除以整段耗时，包含等帧与后处理。预热和加载不计。两段输入不同，不计算两档加速比。
- 原转换记录在同尺寸 opset 10 与 11 间按 CPU 参考比较实拍、两份随机和全零输入，各档四例的最大绝对差均为零。两档模型哈希与板端记录逐一对应。
- 12 月 30 日新增 [Resize 负对照](records/resize.json)、[参考输出复核](records/compare.json) 和[日志复算](check_records.py)。在同一张留存图上按以上步骤重新预处理，用桌面 ORT CPU 计算参考，与该档末帧的 K1 原始浮点预测比较。相对 L2 为差值范数除以参考范数。不同版本的缩放实现也可能贡献误差。每档只留了一对，约束限于这两个样例，不代表真实距离精度。
- 记录去除了本机路径与会话标识。室内图像和权重不随报告上传。可用脚本中的公开输入复现转换行为及负对照。自备成对记录时，可用 `python3 verify.py --pairs DIR` 读取各 `DIR/mi-WxH/` 下的 source.png、prediction.npy 和含 sha256、backend 字段的 report.json，需安装 OpenCV。

## 同一输入的成对输出

每个分辨率使用对应实测留存的同一张末帧。下表取原始预测图对角线上四分之一、中心、四分之三处，坐标从左上角的零开始。数值为未归一化的模型输出，不能直接读作米。CPU 侧对同一源图重做预处理。完整精度的采样值、源图与输出文件摘要、全图误差见 [compare.json](records/compare.json) 的 archived 字段。

| 输入 | 坐标 (x, y) | ORT CPU 参考 | K1 实测 | 绝对差 |
|---|---|---:|---:|---:|
| 256×192 | (64, 48) | 248.614395 | 248.614334 | 0.000061 |
| 256×192 | (128, 96) | 441.865173 | 441.865295 | 0.000122 |
| 256×192 | (192, 144) | 468.513824 | 468.513763 | 0.000061 |
| 384×288 | (96, 72) | 202.006348 | 202.055878 | 0.049530 |
| 384×288 | (192, 144) | 586.898682 | 586.868591 | 0.030090 |
| 384×288 | (288, 216) | 621.053650 | 621.072815 | 0.019165 |
