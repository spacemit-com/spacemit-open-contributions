# E2 去 M<16/LT store 分支（`fused_m16`）

- 实验文件：`03_E2_fused_m16.md`
- 状态/决策：无独立显著收益；作为后续 E3/E4 累积简化中间体，未单独应用
- 单因素修改：E1 基础上只删除 M<16 与 LT store 分支（784×512×128 全部为 16×32 满 tile，M=16 常量），对象 1362B、376 指令。
- 正确性与 TCM：非零随机输入逐位对拍（784×512×128，官方 Ime2 vs 候选）：`PAIR_VERIFY exact=401408/401408 bad=0 max_abs=0`；TCM 实际路径：`TCM_AUDIT ... requested_bytes=331776 shared_bytes=331776 path=tcm fallback=none`，与官方同路径。
- 性能探针（同二进制同轮、正反轮序）：probe2：ADD official 268696 vs fused_m16 260237 ns（0.968518）；HP official 250072 vs fused_m16 242114 ns（0.968177）。相对 E1（261029 / 242446）差异约 -792 ns ADD / -332 ns HP，量级 <0.3%，未改变动态主体。
- 反汇编/差异归因：删掉的是可预测且每 tile 只走一次的边界分支及死代码块，动态节省很小；静态代码从 1562B 降到 1362B/376 指令，但未带来稳定的独立收益。保留该删除是为了后续固定 kc/展开时没有 M-tail 分支干扰。
- 证据：`records/raw_probe_logs/` 与 `records/audit/`（哈希见同目录 SHA256SUMS）；派生生成脚本 `gen_official_fused.py`；最终结果 `results/official_fp16_*`。
