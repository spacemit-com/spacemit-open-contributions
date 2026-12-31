# 复现说明

> 配套 [`README.md`](README.md)（V7 作品稿）。路径相对本文件：`../scripts`、`../patches`、`../results`、`../build`、`../notes`。
> 下列命令在 `submission/` 目录内执行即可（各脚本会自行切到仓库根）。
> 离线核验运行 `bash ../scripts/replay.sh`。重新测量使用全新目录，复制 `scripts/`、`submission/`、`patches/`，运行 `git clone https://github.com/spacemit-com/spine-kernel ../spine-kernel`、`git -C ../spine-kernel checkout 00a592aedc74943edfd7e22deaebedfcbeddd6f2` 和 `mkdir -p ../results ../build`。准备下述工具链卷、两台已配置 SSH 别名的 K1，再执行 `python3 ../scripts/deps.py` 和 `python3 -m pip download ninja==1.13.2 --platform manylinux2014_x86_64 --only-binary=:all: --no-deps -d ../build/`。

## 0. 前置与安全

1. **不要覆盖被钉住的二进制**：`../build/formal-v0`（`4f809d49…`）、`../build/formal-v7`（`be585124…`）、`../build/dequant-test-cmake-v7`（`bf13c3d0…`）。`formal_report.py` 会断言 10 个日志首两行与这两个 `formal-*` 二进制的 SHA256 一致；覆盖后断言即失效。仅做重建核对时请改用未占用的后缀（如 `formal -repro0`）。
2. `python3 ../scripts/formal_report.py v7` **必须不带 `-O`**（脚本自身检查 `__debug__`，否则报错）；它会重写 `../results/v7-formal.csv` 与 `.md`。
3. `formal_audit.py` 只读：不写文件、不上板、不 import 项目模块，退出码 0 = 全部通过。
4. `../scripts/formal.sh` 每批前检查仓库根是否存在 `STOP` 文件（存在即退出）；空闲门失败（退出码 4）时每批最多重试 3 次，其他错误直接退出。
5. `../scripts/stage.py v0` / `v7` 用 `mkdir(exist_ok=False)`，`../build/src-v0` / `../build/src-v7` 已存在时会直接报错；要重建须先移走旧目录。
6. 不要用 `spine-kernel/` 工作树当基线或 V7 的源码（该工作树是脏的）；基线与 V7 一律来自隔离源码树。

## 1. 环境

首次准备 Docker 环境：预拉取 `docker pull --platform linux/amd64 ubuntu:22.04`，将 SpacemiT GCC 和 CMake 的 Linux x86_64 发行包解压到同一个目录，按下表中 `/w` 下的相对路径放置。运行 `bash ../scripts/prepare-volume.sh /path/to/extracted` 初始化卷。脚本遇到同名卷会直接退出；本次实测复用了已有卷，未执行此初始化步骤。宿主需要 Python 3.12、Bash、Git、curl、支持解压 zip 的 bsdtar、unzip 和 shasum。

| 项 | 值 |
|---|---|
| 设备 | K1（16 GB），Bianbu 2.3，内核 `6.6.63-cloud`，ISA 含 `_ime`（IME1），`__riscv_vlenb()==32`；单核 CPU0（`taskset -c 0`） |
| 板卡标签 | `K1_R1`、`K1_R2`（脚本通过本地 SSH 别名访问；连接信息不写入投稿材料） |
| 容器 | Docker `ubuntu:22.04`，`--platform linux/amd64`，`--network=none`，卷 `k1b-vol` 只读挂到 `/w` |
| 工具链 | `/w/tc/spacemit-toolchain-linux-glibc-x86_64-v1.2.4`（`riscv64-unknown-linux-gnu-g++`），CMake `/w/cmake-3.31.6-linux-x86_64/bin` |
| 依赖 | `../build/deps/{googletest,spine_runtime_riscv64,spine_tensor_types}`，由 `../scripts/deps.py` 按 `spine-kernel/cmake/deps.txt` 的 sha256 拉取 |
| 板端串行与门控 | `flock /root/k1-bench.lock`；起跑前连续两次空闲率 ≥0.95；每臂前记录 `env <UTC> <scaling_cur_freq> <thermal_zone0>` |

## 2. 源码与补丁

| | 基线（V0） | V7（正式实测） | V72（拟合入） |
|---|---|---|---|
| 定义 | 未改动的上游 `spacemit-com/spine-kernel` @ `00a592aedc74943edfd7e22deaebedfcbeddd6f2` | 基线 + `../patches/v7.patch` | 基线 + `../patches/v72.patch`，含注释、局部标签改名和扩展单测 |
| 隔离树 | `../build/src-v0` | `../build/src-v7` | `../build/src-v72` |
| 生成 | `python3 ../scripts/stage.py v0` | `python3 ../scripts/stage.py v7` | `python3 ../scripts/stage.py v72` |
| 改动文件 | — | `src/ime1/inner-kernel/spe_mmt4d_quantize_x8x8_dequant_inner_kernel.h`（仅 `_spe_mmt4d_quantize_s8s8f32_m8n16k8_exact_dq_colrow_bias_clip`） | 同上 + `tests/include/mmt4d_dequant_v2_test.h` |

## 3. 构建（宿主侧交叉编译）

```bash
python3 ../scripts/deps.py                       # 依赖，写 ../build/deps
python3 ../scripts/stage.py v0                   # 基线源码树（已存在则报错）
python3 ../scripts/stage.py v7                   # V7 源码树（已存在则报错）

SOURCE="$PWD/../build/src-v0" bash ../scripts/scan-build.sh formal -v0   # -> ../build/formal-v0（会覆盖被钉住的二进制，见 0.1）
SOURCE="$PWD/../build/src-v7" bash ../scripts/scan-build.sh formal -v7   # -> ../build/formal-v7
bash ../scripts/build.sh v7                      # CMake + Ninja -> ../build/dequant-test-cmake-v7（官方单测 spine_test_ime1）
```

- `scan-build.sh` 的模式与后缀：`formal → ../build/formal$SUFFIX`（源码 `../scripts/formal.cc`）；另有 `test|scan|diff|hold|rotate|fresh`。
- `build.sh` 从 `../build/src-$V` 配置 CMake（`SPINE_KERNEL_BUILD_TEST=ON`、`IME2=OFF`、`AME=OFF`），在容器内 `/tmp/rv` 构建后把 `spine_test_ime1` 拷到 `../build/dequant-test-cmake-$V`。
- 基线完整测试：`bash ../scripts/build.sh v0` 后执行 `bash ../scripts/check.sh K1_R1 full -cmake-v0`，R2 同理。V7 将命令中的 v0 替换为 v7。

## 4. 板端运行

```bash
# 官方单测（Scalar + Native 必须都 OK，日志末行 complete）
bash ../scripts/check.sh K1_R1 test -cmake-v7
bash ../scripts/check.sh K1_R2 test -cmake-v7

# 正式配对：每板 5 批；每批 = pair.sh <board> v7 formal-v0（ref=formal-v0 基线，alt=formal-v7，24 臂）
bash ../scripts/formal.sh K1_R1 v7
bash ../scripts/formal.sh K1_R2 v7
```

`pair.sh` 行为（`formal-*` 参照）：臂序 `[ref alt alt ref alt ref ref alt]` 重复 3 次 → 24 臂；每臂前写 `env` 行；日志写到 `../results/<board>-pair-v7-formal-v0-<UTC>.txt`（`SERIES` 环境变量可加前缀）。

## 5. 汇总与独立复核

重做复测时，两条 `formal.sh` 及相应 `formal_report.py`、`formal_audit.py` 的命令都加 `SERIES=repeat-` 前缀。重做 A/A 时，在新的构建目录运行 `cp ../build/formal-v0 ../build/formal-v90`，不设 `SERIES`，将两条 `formal.sh` 和两个报告脚本的参数改为 `v90`。三组均完成后运行 `python3 ../scripts/summary.py`。

```bash
python3 ../scripts/formal_report.py v7     # 校验 10 个日志并写 ../results/v7-formal.csv 与 .md（必须不带 -O）
python3 ../scripts/formal_audit.py v7      # 独立只读复核：自带解析与估计量，不 import 项目模块；rc 0 = AUDIT PASSED
```

本次只读运行的 `formal_audit.py v7` 输出要点：

```
formal audit: version=v7 ref=formal-v0 alt=formal-v7
K1_R1: logs=5 complete=5
K1_R2: logs=5 complete=5
CSV max abs diff: base_us=0 opt_us=0 speedup=4.44e-16 mad=4.44e-16 lhs_us=0 rhs_us=0; mismatching rows=0
K1_R1: geo_all=1.0386 geo_M1-4=1.1547 min=0.9706@(128, 512, 64) regressions=0
K1_R2: geo_all=1.0445 geo_M1-4=1.1644 min=0.9435@(127, 512, 64) regressions=1
  diagnostic (not a CSV check): 5-batch-median estimator changes verdict on 10 shapes   # K1_R1
  diagnostic: regression shapes not <0.95 in all 5 batch medians: 0                      # K1_R1
  diagnostic (not a CSV check): 5-batch-median estimator changes verdict on 15 shapes   # K1_R2
  diagnostic: regression shapes not <0.95 in all 5 batch medians: 1 [(127, 512, 64)]    # K1_R2
markdown summary checked: v7-formal.md
AUDIT PASSED
```

（原始输出里两条 diagnostic 各带形状列表；此处按板合并为要点，数值未改。）

## 6. 口径

| 项 | 定义 |
|---|---|
| 形状 | M ∈ {1,2,3,4,5,7,8,9,11,15,16,17,31,32,33,64,127,128,129} × (N,K) ∈ {(512,64),(512,512),(2048,1024),(1024,2048)} = 76 |
| 输入 | 确定性 INT8（`(i*13+j*5+2)%19-9`、`(i*11+j*7+1)%17-8`），每 19 行 / 17 列重复；`scale=0.125f`；`cols_sum` 全零；无 bias / row_sum；clip ±1e8 |
| 正确性 | 每进程每形状预热前调用一次，逐元素比较 `out[i]` 与 `ref[i/n%19][i%n%17]·0.125f`，未覆盖区须保持 `-999999.f`；不符返回 3 |
| 预热 / 计时 | 10 × reps 次预热 + 1 个计时块 reps 次调用，`steady_clock`，ns/call；`reps = clamp(4000000/(N·K·⌈M/8⌉), 1, 100)` |
| 臂序 | 每批 24 臂 = `[A B B A B A A B] × 3`，A=`formal-v0`，B=`formal-v7` |
| 轮与估计量 | 每 4 臂一轮（ABBA 或 BAAB），轮内两对倍率取几何均值 `sqrt(A1·A2/(B1·B2))`；每批 6 轮，5 批 → 30 轮；逐形状取 30 轮中位与 MAD |
| `base_us` / `opt_us` | 每进程以计时块总时间除以 reps，再分别取 A / B 各 60 个均值的中位，µs/次 |
| `positive_batches` | 6 轮中位 >1 的批次数（0–5） |
| verdict | <0.95 → regression；> 1+max(3%, 2·MAD) → gain；其余 uncertain |
| 打包列 | `lhs_us` / `rhs_us`：独立朴素拷贝（8 字节 `memcpy`），不计分配；RHS 每组 (N,K) 打包一次并共享；不计入 `base_us` / `opt_us` |
| 汇总 | 全 76 形状等权几何平均；`M≤4` 的 16 形状等权几何平均 |

V72 与 V7 的正式驱动 `.text` 逐字节一致（`../results/v72-text.sha256`），因此上文 V7 的实测数字即 V72 的机器码；V72 另有注释、局部标签与扩展单测，不影响机器码。

上游 PR 提交的 [V72f](../patches/v72f.patch) 是 V72 按 clang-format 19.1.6 规整后的版本（仅空白差异），正式驱动 ELF 与 V72 整文件相同、`.text` 与 V7 一致（`../results/v72f-text.sha256`）。复现：`python3 ../scripts/v72f.py`（生成 `build/src-v72f` 与补丁）→ `SOURCE=build/src-v72f bash ../scripts/scan-build.sh formal -v72f` → `bash ../scripts/text-check.sh`；单测 `bash ../scripts/build.sh v72f`、`bash ../scripts/check.sh K1_R1 full -cmake-v72f`（两板）；差分 `bash ../scripts/check.sh K1_R1 diff -v72f`。基于 main 的核对：`git -C spine-kernel fetch <upstream> main` 后归档到 `build/src-main72f` 并应用 `patches/v72f.patch`，`TREE=build/src-main72f OUT=dequant-test-cmake-main72f bash ../scripts/build.sh v72f`，两板各 2,888 项通过。图表：`python3 ../scripts/figures.py`（需要 matplotlib；只用归档的 CSV 与日志）。

## 7. 证据清单

| 内容 | 文件 |
|---|---|
| 逐形状结果 | `../results/v7-formal.csv`（152 行 = 2 板 × 76 形状） |
| 汇总、日志清单、频率与温度 | `../results/v7-formal.md` |
| 10 份配对日志 | `../results/K1_R1-pair-v7-formal-v0-20261231T01{0130,0223,0315,0407,0459}Z.txt`、`../results/K1_R2-pair-v7-formal-v0-20261231T01{0130,0223,0319,0410,0503}Z.txt`（各 24 臂、24 个 `complete`、末行 `done`；首两行为 `formal-v0` / `formal-v7` 的 SHA256） |
| 官方单测日志 | `../results/K1_R{1,2}-test-cmake-v7-20261231T010620Z.txt` |
| 跨日批结论（另一形状集 54 形状） | 在项目根目录运行 `python3 scripts/armstate.py tail results/K1_R1-pair-v7-fresh-v0-*.txt`；按需替换为 `mixed`、`non` 或 `K1_R2` |
| 补丁 | `../patches/v7.patch`（正式实测）、`../patches/v72.patch`（拟合入）、`../patches/v72f.patch`（上游 PR 内容 = V72 + clang-format 19.1.6，仅空白差异） |
| 图表 | `../figures/fig1…fig9*.png`；生成 `python3 ../scripts/figures.py` |
| K3 X100 补验（单独列示，不混入双 K1 汇总） | `../notes/k3.md`、`../results/v72-formal.md`、`../results/v72-formal.csv`、`../results/K3_X100-pair-v72-formal-v0-*.txt`；复算 `../scripts/k3-report.py`，重跑 `../scripts/k3-verify.sh`；证据包 `k3-x100-supplement.zip` |
| K3 A100 专项与配置对照 | `../notes/a100.md`、`../a100/README.md`、`../a100/round2.md`；证据包 `k3-a100-spert.zip`、`k3-a100-rsi.zip` |

`../results/repeat-*` 系列是原样复测（见 README.md 第 2 节与 VALIDATION.md），V8 是被淘汰的探索候选，仅作对照说明；两者都不并入首轮主表。

## 8. 脚本版本（本次核对时）

| 文件 | SHA256 | mtime |
|---|---|---|
| `../scripts/formal.cc` | `40a2fa420a2d1c8b5e7dbec1e36d5772832e27aba7554098173600fcb10f29da` | 2026-12-31 09:00:37 |
| `../scripts/scan-build.sh` | `a879c9344f304c8a6228648e353c461c81a11bfba6d5dde057d6d1dc660a8699` | 2026-12-31 09:00:28 |
| `../scripts/build.sh` | `61aecc6161f873b5243676f6cc19dfedaa9244874a6493ba6650d870b4989612` | 2026-12-31 09:03:09 |
| `../scripts/formal.sh` | `67ce83cd65e9a36ac68acf380e5ede6167b6d3e4df45c6a008c35094c9334744` | 2026-12-31 09:01:21 |
| `../scripts/pair.sh` | `d28357b64ddd90059a9934bf0e1d7b772220a4432bcd73502459695d4f91ef32` | 2026-12-31 09:07:01 |
| `../scripts/check.sh` | `c79b96c043442a49ed5f92c7e08814d6c21c91a18421a987900cb11e2ae1ee6d` | 2026-12-31 09:07:01 |
| `../scripts/formal_report.py` | `01774cf27313f5ec10bf226466bd54232274fe7aa0506f2b02e07ff4e6fb6500` | 2026-12-31 09:07:01 |
| `../scripts/formal_audit.py` | `d0076fccacd737880035355e3f63c410210c6d7615e5b9b217daca448a0208f3` | 2026-12-31 09:12:39 |
| `../scripts/stage.py` | `9fc0c23d658747e9c9aa6f2d8ed1514cbf73d61da01b89c59e286c2673e23010` | 2026-12-31 00:27:14 |
| `../scripts/deps.py` | `f368ea227332852d846fb61bf97864fb8248659ae8285b96673e263d5cf2303e` | 2026-12-30 23:34:05 |

`../results/v7-formal.csv` 与 `.md` 生成于 2026-12-31 09:06:20，早于 `formal_report.py` 的最后一次修改（09:07:01）；用当前 `formal_audit.py` 独立复算与已发布 CSV 逐项一致（最大绝对差 4.44e-16，不一致行 0）。
