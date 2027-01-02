# E3 固定 kc=16 展开（`fused_kc16`）

- 实验文件：`04_E3_fused_kc16.md`
- 状态/决策：无显著收益；作为 E4/E5 累积中间体，未单独应用
- 单因素修改：E2 基础上固定 kc=16：preload + 3×4kc loop + tail4，删除 K-tail 分支，并假设 bias 非空以简化控制流（bias 语义由后续 E8 入口 fallback 处理）。对象 ADD 1882B/504 指令、HP 1884B/505 指令。
- 正确性与 TCM：非零随机输入逐位对拍（784×512×128，官方 Ime2 vs 候选）：`PAIR_VERIFY exact=401408/401408 bad=0 max_abs=0`；TCM 实际路径：`TCM_AUDIT ... requested_bytes=331776 shared_bytes=331776 path=tcm fallback=none`，与官方同路径。
- 性能探针（同二进制同轮、正反轮序）：probe6：ADD official 268696 vs fused_kc16 260238 ns（0.968522）；HP official 250447 vs fused_kc16 241697 ns（0.965062）。相对 E2（260237 / 242114）ADD 持平、HP 约 -0.2%，无统计显著收益。
- 反汇编/差异归因：K 固定后少了循环/尾部分支，但静态指令数反而增加（展开增大代码体积，1882B/504 指令），I-cache 压力抵消分支收益；说明 16 个 K8 块的分支开销不是官方 784 的主要瓶颈。保留展开是为了 E5 完全展开与 E6/E7 的固定地址推进。
- 证据：`records/raw_probe_logs/` 与 `records/audit/`（哈希见同目录 SHA256SUMS）；派生生成脚本 `gen_official_fused.py`；最终结果 `results/official_fp16_*`。
