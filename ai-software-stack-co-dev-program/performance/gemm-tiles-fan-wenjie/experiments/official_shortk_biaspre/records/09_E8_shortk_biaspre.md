# E8 最终候选 `self_m16n32_shortk_biaspre`

- 实验文件：`09_E8_shortk_biaspre.md`
- 状态/决策：最终唯一应用候选（784×512×128 ADD/HP 均稳定胜出，非 784 回落既有候选）；保留 E6 作为 null-bias fallback
- 单因素修改：E7 基础上只加入口 null-bias 语义：`bnez a2, body; j p2b_m16n32_official_micro_fused_ep_unroll_ptrs_{add,hp}`；bias!=NULL 走 E7 的提前 load 快路径，bias==NULL 走 E6 fallback（保留官方 null-bias 行为）。最终 fork 文件 `benchmarks/kernels/self_mmt4d_f16_official_shortk_biaspre_{add,hp}.s`，连同 E6 fallback asm 文件。
- 正确性与 TCM：非零随机输入逐位对拍（784×512×128，官方 Ime2 vs 候选）：`PAIR_VERIFY exact=401408/401408 bad=0 max_abs=0`；TCM 实际路径：`TCM_AUDIT ... requested_bytes=331776 shared_bytes=331776 path=tcm fallback=none`，与官方同路径。
- 性能探针（同二进制同轮、正反轮序）：最终 clean 二进制 `4560bff...` 的 3-session 官方打印值（logs/official_fp16/final_3s）：ADD official Ime2 268078 ns / 383.322 GOPS/s vs m16n32_shortk_biaspre 252756 ns / 406.56 GOPS/s（3 session 252674/252756/252771 ns，稳定约 -5.7% Time / +6.1% GOPS）；HP official 247148 ns / 415.786 vs m16n32_shortk_biaspre 234754 ns / 437.737（234754/235041/234722 ns，稳定约 -5.0% Time / +5.3% GOPS）。其他 3 个官方形状：m16n32_shortk_biaspre 回落 m16n32_b_prefetch，与 b_prefetch 同内核且无回退。
- 反汇编/差异归因：E8 相对 E7 增加 8B（入口 bnez + tail-jump），函数 1882/1884B、503/504 指令，mod64=32/58；与官方 golden（1718B/490 指令、mod64=4/12、SHA 不同）不字节一致；归一化 LCS 仅 80/490。E8 最终收益来自 E7 bias load 延迟隐藏 + E1/E6 的外层/常量清理，而不是布局或同字节；同二进制同轮 3 sessions 复现排除偶然布局。
- 证据：`records/raw_probe_logs/` 与 `records/audit/`（哈希见同目录 SHA256SUMS）；派生生成脚本 `gen_official_fused.py`；最终结果 `results/official_fp16_*`。
