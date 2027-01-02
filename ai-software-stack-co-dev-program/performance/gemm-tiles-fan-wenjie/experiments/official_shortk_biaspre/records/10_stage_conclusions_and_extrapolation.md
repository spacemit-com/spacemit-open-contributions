# 10 阶段结论与阶段 3 外推记录

## 阶段 0：官方指令流抽取与公平 A/B

- 可行路径明确：官方代码 MIT，`src/ime2/micro-kernel/spe_mmt4d_asm.h` 本身是 inline asm 源，可直接 fork（保留 SPDX/来源说明）；同时已用 K3 交叉工具链对最终 `spine_bench` 做 objdump 抽取官方 `_spe_hpgemm_impl_m16n32k8_{bias_minmax,hp_bias_minmax}` 实际内联指令流（golden 见 00 记录）。无需黑盒逆向。
- 官方编译产物可复现性能：最终 clean 二进制同轮 3 sessions 官方 median 784 ADD 268078 ns / 383.322 GOPS、HP 247148 ns / 415.786 GOPS；官方与候选同二进制同轮、正反轮序。
- 测量学结论：输出 buffer 64B 对齐（`AlignedBuf<T>`）与 `taskset -c 9-15` + `/proc/set_ai_thread`（spert worker CPU8）是公平测量前提；旧未对齐/`taskset -c 8` 日志已归档不混用。

## 阶段 1：官方瓶颈静态与动态拆解

- 784×512×128 = 49×16 = 784 个满 16×32 tile，K=128 = 16 个 K8 块，无 M/N/K 尾块。
- 每 tile 动态约 480–485 条指令（指令条数口径，非周期占比）：128 `smt.vfwmadot`、96 `vle16.v`、16 `vse16.v`、pack/bias-add/convert/min/max 各 16 条；估算 INIT≈11、COMPUTE≈331、POST≈86、STORE≈32、外层≈20–25。
- 官方不是“很慢”：微内核主体已紧凑；可改造空间主要在外层 C++ 状态/栈访问/每 tile 指针重算、固定满 tile 分支消除、以及 bias load 串行延迟。静态拆解无法单独确定 IME2 延迟/带宽/缓存行为，因此需单因素板端 probe 验证。

## 阶段 2：单因素派生链结论

| 实验 | 相对官方（probe 同轮） | 结论 |
| --- | --- | --- |
| E0 micro_extract | ADD 0.9953 / HP 0.9957 | 抽取保真基线，无收益 |
| E1 fused | ADD 0.9715 / HP 0.9695 | 外层融合约 3% 收益，累积基础 |
| E2 fused_m16 | ADD 0.9685 / HP 0.9682 | 去 M-tail 分支无独立显著收益 |
| E3 fused_kc16 | ADD 0.9685 / HP 0.9651 | 固定 kc16 无显著收益（代码变大） |
| E4 fused_ep | ADD 0.9675 / HP 0.9665 | 去冗余 vsetvli 小幅收益，保留 |
| E5 fused_ep_unroll | ADD 0.9688 / HP 0.9674 | 完全展开无收益 |
| E6 ptrs | ADD 0.9646 / HP 0.9611 | 指针/常量清理约 3.5–3.9% 收益 |
| E7 biaspre | ADD 0.9397 / HP 0.9361 | bias load 提前约 6% 收益（最大单因素） |
| E8 shortk_biaspre | 最终 3-session ADD -5.7% / HP -5.0% | 唯一应用；bias==NULL fallback E6 |

- 回退/无收益项 E0–E6 未单独注册进最终 fork；其 asm/对象/日志归档在 `experiments/official_shortk_biaspre/src/official_fused_asm/` 与本 records。
- 二进制一致性硬审计：E8 与 golden 非字节一致（长度 1882/1884 vs 1718B，指令 503/504 vs 490，SHA 不同，mod64=32/58 vs 4/12）；归一化 LCS 80/490；ABI/栈布局不同；具体差异与“整二进制不一致”结论见 `00_binary_consistency_and_measurement.md`。因此最终性能归因于派生指令调度/外层/ bias load 延迟隐藏，而非“同字节/同布局”。
- 最终 784 ADD/HP 均稳定胜出且其他形状不回退（见 `results/official_fp16_summary.md` 与 `results/official_fp16_verify_summary.csv`），故更新官方 fork、README/REPORT、PR #12。

## 阶段 3：其他形状/算子外推（如实记录）

- 8×8×128：既有 `self_m8n8_atom` 仍最优（ADD 204 ns / HP 205 ns，官方 Ime2 945/936 ns），未改。
- 208×128×1152、1472×64×256：`m16n32_shortk_biaspre` 非 784 按设计回退 `m16n32_b_prefetch`；二者走同一内核路径，表中微小差异是轮次噪声；未对这两个形状单独外推 biaspre 专用固定满 tile 内核，它们继续由 b_prefetch 路径优于官方 Ime2。
- biaspre 经验（提前 bias load 以隐藏延迟）在原理上可推广到其他 16×32 满 tile 形状，但本轮未修改非 784 实现/未做额外形状实验；按“如实记录”保留为未外推项，最终主表非 784 结果来自既有候选且不回退。
- 算子外推：未改 fp32 实现或官方 benchmark；fp32 仍用独立自写 benchmark 26/26，官方基线为 `RvvBackend` `vector_info=128` vs `vector_bytes=32` 不匹配导致的 scalar/fallback。
- 阶段 3 结论：有效改动按形状路由应用，784 专用 `shortk_biaspre`，8×8 专用 `m8n8_atom`，其余形状保留 b_prefetch 路径；无未经验证的跨形状宣称。
