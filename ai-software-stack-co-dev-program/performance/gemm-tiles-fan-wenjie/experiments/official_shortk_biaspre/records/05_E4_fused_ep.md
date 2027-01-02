# E4 精简 epilogue 冗余 `vsetvli`（`fused_ep`）

- 实验文件：`05_E4_fused_ep.md`
- 状态/决策：约 0.1–0.2% 小幅收益；累积保留进后续 E5/E6 及最终 E8
- 单因素修改：E2 基础上只改 epilogue：ADD 删除第二个冗余 `vsetvli t0,a0,e32,m1`；HP 删除第二个冗余 `vsetvli t0,a0,e16,mf2`，但保留 convert 前必需的 `vsetvli`（此前误删必需 vsetvli 曾触发 illegal instruction，已修复）。对象 1358B、375 指令。
- 正确性与 TCM：非零随机输入逐位对拍（784×512×128，官方 Ime2 vs 候选）：`PAIR_VERIFY exact=401408/401408 bad=0 max_abs=0`；TCM 实际路径：`TCM_AUDIT ... requested_bytes=331776 shared_bytes=331776 path=tcm fallback=none`，与官方同路径。
- 性能探针（同二进制同轮、正反轮序）：probe9：ADD official 270445 vs fused_ep 261655 ns（0.967498）；HP official 249780 vs fused_ep 241405 ns（0.966470）。相对 E2（probe6 ADD 260237 / HP 242114）ADD 略慢受轮次差影响、HP -709 ns（约 -0.3%），属于小幅收益。
- 反汇编/差异归因：epilogue 的 pack/convert/min/max 已固定，删冗余 vsetvli 只减少极少量标量/配置指令，不改变向量算术顺序和输出；保留是因为正确性逐位通过且对后续不增成本。该改动不是 784 主要收益来源。
- 证据：`records/raw_probe_logs/` 与 `records/audit/`（哈希见同目录 SHA256SUMS）；派生生成脚本 `gen_official_fused.py`；最终结果 `results/official_fp16_*`。
