# 构建、部署与板端运行记录（最终版）

官方上游 `spacemit-com/spine-kernel` 基线 `ca3f8b07ed1764970353993b1ae415da3ed73c4d`；官方 fork `fan-wenjie/spine-kernel` 分支 `gemm-tiles-fan-wenjie`，最终提交 `e5a51dc632cf52556a1d379efa5fc85191065527`；patch `patches/official_fp16_self_mmt4d.patch`。候选语义名：`m16n32_b_prefetch`、`m16n32_b_pair`、`m8n8_atom`、`m16n32_shortk_biaspre`（benchmark 注册名 `self_<短名>`）；`m16n32_shortk_biaspre` 仅 784 专用，非 784 回落 `m16n32_b_prefetch`。

## 1. 交叉编译（VM）

```bash
cd /home/user/Doubao/chats/38462875178598402/official-spine-kernel
export RISCV_ROOT_PATH=/home/user/Doubao/chats/38462875178598402/k3-toolchain/spacemit-toolchain-linux-glibc-x86_64-v1.1.2
cmake --build build/rv64-gcc112 --target spine_bench -j 8
```

- 工具链 `riscv64-unknown-linux-gnu-`（GCC 14.3.0）；自研 `.s` flags：`-O3 -DNDEBUG -fPIC -march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause -mabi=lp64d`。
- 最终 clean 重建日志 `logs/official_fp16/final_build.log`（重新编译 `bench_mmt4d_f16f16.cc.o` 并链接 `spine_bench`）。
- 最终哈希：
  - `spine_bench` SHA256 `4560bff25b0515d3aa5f3654c58b3f06c9a7b78088ae0262ebca4b5d85b70c1e`
  - `libspert.so.1`（由 `libspert.so.0.7.6` 重命名）SHA256 `6bcfe4b576065790a91a5e501431041200c5709d3aaa9ee805dd8f0da3533738`

## 2. K3 最终 3-session 验收

- 实验目录：`/home/bianbu/gemm-bench/exp/official_fp16_biaspre_final2_20270102/`；文件：`spine_bench`、`libspert.so.1`、`logs/final_3s/session_{1,2,3}.log|json`、`logs/final_3s/meta.log`、`logs/final_3s/launch.log`。
- 运行协议：
  - `exec 9>/home/bianbu/gemm-bench/board.lock; flock -w 1800 9`；写 `board.lock.owner` 并在退出清理；`OMP_NUM_THREADS=1`；
  - 每 session：`timeout 600 sh -c 'echo $$ > /proc/set_ai_thread || exit 9; exec taskset -c 9-15 ./spine_bench --benchmark_color=false --benchmark_filter="$1" --benchmark_out="$2" --benchmark_out_format=json' sh "$FILTER" "$json"`；主 benchmark 线程 CPU9-15，spert worker CPU8（不采用 `taskset -c 8`）；
  - `--benchmark_filter='^(bench_mmt4d<|bench_mmt4d_self_)'`，覆盖官方 Ime2 8 项 + 4 候选 26 项 = 每 session 34 条官方打印行。
- 日志归档：`logs/official_fp16/final_3s/`（`meta.log` 记录 `BIN_SHA256=4560bff... LIB_SHA256=6bcfe4b5...`；`launch.log` 记录协议）；校验和 `logs/official_fp16/SHA256SUMS`。
- 完整性：每 session 34 条打印行、154 条 `SELF_VERIFY` 行、198 条 `TCM_AUDIT` 行；3 sessions 共 462 条 `SELF_VERIFY`，去重 26 个唯一自研配置全部 PASS；`meta.log` 二进制/库 SHA 与最终构建一致。

## 3. 结果解析（官方打印值直取）

```bash
cd /home/user/Doubao/chats/38462875178598402/ref-contrib/ai-software-stack-co-dev-program/performance/gemm-tiles-fan-wenjie
python3 scripts/summarize_official_fp16.py --log-dir logs/official_fp16/final_3s --out-dir results
```

- `results/official_fp16_raw.csv`：102 条原始打印行（3 sessions × 34 cases），保留 `time_printed`、`gops_printed`、`raw_result_line`；
- `results/official_fp16_summary.{md,csv,json}`：34 条汇总行，3-session 官方打印 Time/GOPS 中位数，无换算/无重算；
- `results/official_fp16_tcm_audit*.csv`：逐 case 与逐形状 TCM 审计，全部一致；
- `results/official_fp16_verify*.csv`：462 条原始 `SELF_VERIFY`，26 个唯一配置全 PASS。

## 4. 候选实现与 784 派生实验资料

- 最终 fork 汇编：`self_mmt4d_f16_m16n32_b_prefetch.s`、`self_mmt4d_f16_m16n32_b_pair.s`、`self_mmt4d_f16_m8n8_atom.s`、`self_mmt4d_f16_official_micro_fused_ep_unroll_ptrs_{add,hp}.s`（E6 fallback）、`self_mmt4d_f16_official_shortk_biaspre_{add,hp}.s`（E8 最终候选）。
- 单因素实验记录与二进制一致性硬审计：`experiments/official_shortk_biaspre/records/00..10_*.md`、`records/audit/`、`records/raw_probe_logs/`；生成脚本 `experiments/official_shortk_biaspre/gen_official_fused.py`；阶段 1 审计 `experiments/official_shortk_biaspre/stage1_audit.md`。
- 历史负结果归档：`experiments/official_tile_loop/`、`results/official_fp16_grid_experiment/`、`results/official_fp16_tile_loop_experiment/`、`experiments/official_shortk_biaspre/superseded_logs/`；不进入最终 fork/主表。
- 汇报口径：`README.md` 每个形状只列官方 Ime2 与采用的最优方案；`m16n32_b_pair` 等完整候选对照保留在 REPORT/冻结日志，冻结二进制与结果未改动。

## 5. 独立自写 benchmark（fp32 唯一来源；fp16 仅 REPORT 补充）

- 脚本：`scripts/build_self_bench.sh`、`scripts/run_self_bench.sh`、`scripts/summarize_self_bench.py`；日志 `logs/self_bench/final_3s3r/`，结果 `results/self_*`，详见 `REPORT.md` §6。
- 源码一致性整理（不新增编译/计时/板端运行）：`bench/self_bench.cc` 旧 `shortk_tcm` 引用改为当前 `p2b_m16n32_official_shortk_biaspre_{add,hp}` / `self_m16n32_shortk_biaspre`；`scripts/run_self_bench.sh` 改为 `/proc/set_ai_thread` 后 `taskset -c 9-15`；`scripts/summarize_self_bench.py` 兼容旧日志列 `self_m16n32_shortk_tcm` 与新列 `self_m16n32_shortk_biaspre`；旧源归档 `experiments/official_shortk_biaspre/legacy_src/self_bench_20270101.cc` 与 `summarize_self_bench_20270101.py`；`logs/self_bench/final_3s3r/` 与 `results/self_*` 保持冻结，未重跑。
- fp32 使用 `CLOCK_MONOTONIC_RAW`、3 sessions × 3 rounds 正反轮序、median；fp32 pack 计时外；`GOPS=2MNK/per_call_ns`；官方基线为 K3 上实际执行的 `scalar_fallback`（`vector_info=128` vs `vector_bytes=32` 不匹配），不是官方优化 RVV 内核。
