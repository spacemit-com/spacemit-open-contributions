# E1 官方主体 + 49×16 网格外层融合（`fused`）

- 实验文件：`02_E1_fused_grid.md`
- 状态/决策：累积中间体；作为后续 E2/E3 基线，未单独进入最终候选
- 单因素修改：在 E0 基础上只改外层：把 49×16 tile 循环直接融合进汇编函数，常量/指针推进留在汇编内（M-outer/N-inner，预计算 4096/8192/16384/128/64B 步进），不再经过 C++ wrapper 与每 tile 重新调用。对象 1562B、441 指令。
- 正确性与 TCM：非零随机输入逐位对拍（784×512×128，官方 Ime2 vs 候选）：`PAIR_VERIFY exact=401408/401408 bad=0 max_abs=0`；TCM 实际路径：`TCM_AUDIT ... requested_bytes=331776 shared_bytes=331776 path=tcm fallback=none`，与官方同路径。
- 性能探针（同二进制同轮、正反轮序）：probe2：ADD official 268696 vs fused 261029 ns（0.971466）；HP official 250072 vs fused 242446 ns（0.969505），约 2.9–3.0% 快。
- 反汇编/差异归因：外层融合删除了官方 C++ 内联体中每 tile 的运行时参数重算、min/mr/nr 分支、栈参数/指针重载（约百余条非主体指令），并固定 784 满 tile 的循环边界；公共微内核主体仍与 golden 382 条连续匹配。收益来自外层循环/地址计算消除，而非算术顺序变化。
- 证据：`records/raw_probe_logs/` 与 `records/audit/`（哈希见同目录 SHA256SUMS）；派生生成脚本 `gen_official_fused.py`；最终结果 `results/official_fp16_*`。
