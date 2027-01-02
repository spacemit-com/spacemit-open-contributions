# E5 固定 kc=16 完全展开（`fused_ep_unroll`）

- 实验文件：`06_E5_fused_ep_unroll.md`
- 状态/决策：无收益；作为 E6 派生前中间体，未单独应用
- 单因素修改：E4 基础上把固定 kc=16 完全展开（无循环/尾部分支），对象 1880B、504 指令。
- 正确性与 TCM：非零随机输入逐位对拍（784×512×128，官方 Ime2 vs 候选）：`PAIR_VERIFY exact=401408/401408 bad=0 max_abs=0`；TCM 实际路径：`TCM_AUDIT ... requested_bytes=331776 shared_bytes=331776 path=tcm fallback=none`，与官方同路径。
- 性能探针（同二进制同轮、正反轮序）：probe10：ADD official 268695 vs fused_ep_unroll 260321 ns（0.968835）；HP official 250363 vs fused_ep_unroll 242197 ns（0.967383）。相对 E4（260321 / 242072）ADD 持平、HP +125 ns（约 +0.05%），无收益。
- 反汇编/差异归因：完全展开使静态代码达到 1880B/504 指令，I-cache 占用增加，而循环控制开销已很小；动态执行路径未减少，故无收益。保留未作为独立优化，只作为 E6 指针清理的载体。
- 证据：`records/raw_probe_logs/` 与 `records/audit/`（哈希见同目录 SHA256SUMS）；派生生成脚本 `gen_official_fused.py`；最终结果 `results/official_fp16_*`。
