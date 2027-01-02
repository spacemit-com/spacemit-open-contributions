# E0 官方单 tile 微内核原样抽取（`micro_extract`）

- 实验文件：`01_E0_micro_extract.md`
- 状态/决策：保留为基线参考，未注册进最终主候选；作为后续派生起点
- 单因素修改：把官方最终编译产物中 784 单 tile 微内核指令序列（`_spe_hpgemm_impl_m16n32k8_{bias_minmax,hp_bias_minmax}` 实际内联体）原样抽成独立汇编函数，外层仍用 C++ 49×16 网格 wrapper。源码/asm：`src/official_fused_asm/self_mmt4d_f16_official_micro_extract_{add,hp}.s`（在 contrib `experiments/official_shortk_biaspre/src/official_fused_asm/` 下归档）。对象大小 ADD/HP 1474B、403 指令。
- 正确性与 TCM：非零随机输入逐位对拍（784×512×128，官方 Ime2 vs 候选）：`PAIR_VERIFY exact=401408/401408 bad=0 max_abs=0`；TCM 实际路径：`TCM_AUDIT ... requested_bytes=331776 shared_bytes=331776 path=tcm fallback=none`，与官方同路径。
- 性能探针（同二进制同轮、正反轮序）：probe2（同二进制同轮，warm=5 rounds=80）：ADD official 268696 ns vs micro_extract 267446 ns（ratio 0.995348）；HP official 250072 ns vs micro_extract 248988 ns（ratio 0.995665）。
- 反汇编/差异归因：与 golden 归一化指令流有 382/490 条连续匹配（0.780），证明抽取保真；但 C++ wrapper 仍保留 49×16 tile 外层、每 tile 指针计算与栈访问，另加独立函数 ABI prologue，约 0.5% 的差异与布局/调用开销同量级，未显示可应用收益。
- 证据：`records/raw_probe_logs/` 与 `records/audit/`（哈希见同目录 SHA256SUMS）；派生生成脚本 `gen_official_fused.py`；最终结果 `results/official_fp16_*`。
