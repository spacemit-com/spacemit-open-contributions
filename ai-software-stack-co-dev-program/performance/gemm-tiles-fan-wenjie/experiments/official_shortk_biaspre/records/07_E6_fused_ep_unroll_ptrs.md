# E6 外层指针/常量清理（`fused_ep_unroll_ptrs`）

- 实验文件：`07_E6_fused_ep_unroll_ptrs.md`
- 状态/决策：相对官方约 3.5–3.9% 收益；作为 E7 基底，并在 E8 中保留为 bias==NULL fallback
- 单因素修改：E5 基础上只清理外层：tile 指针/常量改为寄存器保存与递增（4096 用 a5 保存以避免 t3 被内部覆盖），减少每 tile 重复 lui/add/地址计算；修复过 4096 被 t3 覆盖的 bug。对象 1876B、502 指令。
- 正确性与 TCM：非零随机输入逐位对拍（784×512×128，官方 Ime2 vs 候选）：`PAIR_VERIFY exact=401408/401408 bad=0 max_abs=0`；TCM 实际路径：`TCM_AUDIT ... requested_bytes=331776 shared_bytes=331776 path=tcm fallback=none`，与官方同路径。
- 性能探针（同二进制同轮、正反轮序）：probe11：ADD official 268529 vs fused_ptrs 259029 ns（0.964626）；HP official 250488 vs fused_ptrs 240739 ns（0.961080），相对官方约 3.5–3.9% 快。
- 反汇编/差异归因：去掉了 tile 循环中重复的常量构造、基址重算与相关依赖链，缩短标量地址生成路径；微内核算术/load/store 顺序保持不变，TCM 路径一致。E6 的收益是后续 E7 的基础，但 E6 本体的 3.5–3.9% 仍明显小于 E7 的约 6%。
- 证据：`records/raw_probe_logs/` 与 `records/audit/`（哈希见同目录 SHA256SUMS）；派生生成脚本 `gen_official_fused.py`；最终结果 `results/official_fp16_*`。
