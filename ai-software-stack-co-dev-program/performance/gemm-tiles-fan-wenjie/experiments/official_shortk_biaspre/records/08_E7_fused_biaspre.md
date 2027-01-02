# E7 bias load 提前与去 per-tile null 分支（`fused_biaspre`）

- 实验文件：`08_E7_fused_biaspre.md`
- 状态/决策：相对官方约 6% 收益，验证为有效单因素；并入 E8 最终候选
- 单因素修改：E6 基础上只改 bias 处理：删除每 tile bias-null 分支；把 bias load 提前到 pack 释放 v0 后/HP convert 前：ADD 在 `smt.vpack.vv v16,v0,v2,3` 后立即 `vle32.v v0,(a3)`；HP 在最后 `smt.vpack.vv v30,v13,v15,3` 后、16 条 `vfnvct` 前 `vle16.v v0,(a3)`。对象 ADD 1874B/501 指令、HP 1876B/502 指令。
- 正确性与 TCM：非零随机输入逐位对拍（784×512×128，官方 Ime2 vs 候选）：`PAIR_VERIFY exact=401408/401408 bad=0 max_abs=0`；TCM 实际路径：`TCM_AUDIT ... requested_bytes=331776 shared_bytes=331776 path=tcm fallback=none`，与官方同路径。
- 性能探针（同二进制同轮、正反轮序）：probe12：ADD official 268696 vs fused_biaspre 252488 ns（0.939679）；HP official 249822 vs fused_biaspre 233864 ns（0.936123）。同轮缓存/轮次交错下约 6.0–6.4% 快，明显大于 E6 的 3.5–3.9%。
- 反汇编/差异归因：bias load 原本在 pack/convert 后串行等待，现在提前到向量寄存器空闲后立即发射，被后续 7 条 pack（约 15 cycles ADD）/16 条 convert（约 15 cycles HP）掩盖 load 延迟；同时每 tile 少一次 bias-null 分支与相应控制依赖。算术顺序、输出 packed 布局、epilogue 语义未改。
- 证据：`records/raw_probe_logs/` 与 `records/audit/`（哈希见同目录 SHA256SUMS）；派生生成脚本 `gen_official_fused.py`；最终结果 `results/official_fp16_*`。
