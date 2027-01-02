# 模型与 ONNX 产物（不提交）

以下文件体积较大，不随报告/PR 提交；可用 `scripts/download_models.py` 和 `scripts/export_vlm_onnx.py` 重新生成。

| 路径 | 说明 | 约占用 |
| --- | --- | ---: |
| `models/UI-Venus-1.5-2B/` | HF checkpoint（固定 revision） | 4.6 GiB |
| `models/GUI-Owl-1.5-2B-Instruct/` | HF checkpoint（固定 revision，BF16） | 4.0 GiB |
| `models/onnx/UI-Venus-1.5-2B-s1024/` | 4 个 FP16 ONNX 子图（s1024/c1024） | 6.6 GiB |
| `models/onnx/GUI-Owl-1.5-2B-Instruct-s1536/` | 4 个 FP16 ONNX 子图（s1536/c1536） | 6.6 GiB |
| `models/board/UI-Venus-1.5-2B/` | 板端 bundle（含 622 MB `embed_tokens.npy`） | 605 MiB |
| `models/board/GUI-Owl-1.5-2B-Instruct/` | 板端 bundle（含 594 MB `embed_tokens.npy`） | 605 MiB |

传输到 K1 时的 ONNX/bundle/脚本 SHA-256 记录见 `results/host_sha256_uv.txt`、`results/board_sha256_uv.txt`、`results/host_sha256_gui_owl.txt` 与 `results/board_sha256_gui_owl.txt`。
