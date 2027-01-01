# 跨日批「固定分析链」预演：链可跑通，但按字面执行会静默降级并产生伪告警；Z 变 5 批后第 4 步必然报 MISMATCH

预登记见 [notes/v7-chaindry-prereg.md](v7-chaindry-prereg.md)（分析开始后判据未改）。本轮**不上板**：开轮时板端 UTC 实测 K1_R1 `2026-12-30T23:26:13Z`、K1_R2 `2026-12-30T23:26:34Z`，两板均仍是 2026-12-30 UTC，跨日门槛（[notes/v7-crossday-prereg.md](v7-crossday-prereg.md)）**未满足**，按台账规则继续只读。两板 `/root/k1-bench.lock` 无持有进程、无本项目进程（`ps -eo pid,comm` 无 `fresh|scan|hold|rotate|diff`），温度 R1 24.0 °C、R2 28.0 °C，频率 1.6 GHz。锁 `build/agent.lock` 已建，结束释放。

产物：只读脚本 `scripts/chaindry.py`（预登记口径）与 `scripts/chaindry_posthoc.py`（**事后、未预登记**，见第 4 节）、`results/v7-chaindry.txt`、`results/v7-chaindry-posthoc.txt`。两个脚本都不 import `armstate`/`nullperm`/`longk`，只把 `paired.py` 当外部裁判、把三个分析脚本当**子进程**执行（测的是它们的真实命令行，不是本文件的再实现）；不写 `results/` 以外的文件，**不创建任何名字匹配 `K1_R*-pair-*.txt` 的文件**（`crossbin.py`/`armprofile.py` 会自动 glob 该模式）。本轮结束时 `results/` 配对日志数仍为 49。

## 1. H1（链可执行）：成立

- 8 个 Z 日志（两板各 4 批）结构断言全过：8 臂、54 形状；首两行 SHA256 与本地二进制**逐条 MATCH**（`fresh-v0` `badc850c…`、`fresh-v7` `24dd4850…`）；与 `paired.py` 逐格最大差 0。
- 预登记第 1 步 `python3 scripts/paired.py results/K1_R{1,2}-pair-v7-fresh-v0-*.txt` rc 0。
- 第 2 步三条命令在**字面**（两板日志一次传入）与**分板**两种形式下 rc 全 0。

## 2. H2（产物可解析）：按字面**不成立**——链会静默降级并产生一条结构性伪告警

`indepnull.read_published` 解析出的节数（armstate / nullperm / longk）：

| 产物来源 | armstate | nullperm | longk |
|---|---|---|---|
| 已发布 `results/v7-period4-*.txt` | 6 | 2 | 2 |
| 第 2 步**字面**命令的 stdout | **0** | **0** | **1** |
| 分板执行 + 表头行 | 6 | 2 | 2 |

两条机制（都是代码事实）：

1. `armstate.py`/`nullperm.py` **不打印板头**（只打印 `group non shapes 12 logs 8`），而预登记把两板日志写在同一条命令里 → 产物把两板**池化**（`logs 8`），数值本身就已经错，且 `read_published` 因缺 `=== K1_Rx group=…` / `=== K1_Rx non-target` 表头而解析出 0 节。
2. `longk.py --base 4` 一次传 8 个日志时，表头按 `paths[0]` 写成 `=== K1_R1 tail M in {1,2,3,4}: 4-batch (16 arms/role) vs 8-batch (32 arms/role)`——**声称 K1_R1 却池化两板 8 批**（排序后前 4 个日志恰好是 R1 的 4 批，所以 `--base 4` 一侧是纯 R1、另一侧是两板混合）。

端到端后果（`python3 scripts/indepnull.py --draws 500 --base 4 …`，500 次仅验证管道，包络宽度不引用）：

| 产物 | rc | 结构性 PROBLEM | 「no published section」行 |
|---|---|---|---|
| 字面 | **1** | **`PROBLEM: longk mismatch K1_R1`**（伪告警） | 6 |
| 分板 + 表头 | 0 | 无 | 0 |

分板 + 表头时只剩 8 条 R2 包络型 PROBLEM（`observed max outside p90` / `group median outside null p10..p90`，方案 A/B/C/D），与已发布 R2 结论一致，不是管道缺陷。**因此：字面执行第 2 步会（a）静默丢掉 armstate/nullperm 的已发布值交叉核对，（b）报出一条与数据无关的 `longk mismatch` 并让 `indepnull.py` 以 1 退出——很容易被误读成复现失败。**

### 已验证可用的确切命令（供下一轮直接使用）

```bash
# 第 2 步：必须分板执行并加表头（read_published 的正则只要求 `=== K1_Rx group=<g>` 与
# `=== K1_Rx non-target` 前缀，括号里的批次数可写 5）
for b in K1_R1 K1_R2; do
  for g in tail non mixed; do
    echo "=== $b group=$g (5 batches) ==="
    python3 scripts/armstate.py $g results/$b-pair-v7-fresh-v0-*.txt
  done
done > results/v7-crossday-armstate.txt

for b in K1_R1 K1_R2; do
  echo "=== $b non-target (M in {5,8}), 5 batches pooled ==="
  python3 scripts/nullperm.py non results/$b-pair-v7-fresh-v0-*.txt
done > results/v7-crossday-nullperm.txt

for b in K1_R1 K1_R2; do   # longk.py 自带 `=== K1_Rx tail` 表头，不要再额外 echo
  python3 scripts/longk.py --base 4 results/$b-pair-v7-fresh-v0-*.txt
done > results/v7-crossday-longk.txt

# 第 3 步（默认 2000 次，种子 111/222/333 由脚本固定）
python3 scripts/indepnull.py --base 4 \
  --armstate results/v7-crossday-armstate.txt \
  --longk results/v7-crossday-longk.txt \
  --nullperm results/v7-crossday-nullperm.txt \
  results/K1_R{1,2}-pair-v7-fresh-v0-*.txt
```

（上述形式在本轮用现有 4 批验证过：解析节数 6/2/2，与已发布一致，`indepnull.py` rc 0。）

## 3. H3（数据集增长不产生伪告警）：**不成立**——第 4 步在跨日批之后必然报 MISMATCH

`crossbin.py` 的 `PUBLISHED_Z` 是 4 批硬编码值，判据为 `|Δgmed| ≤ 0.0005 and |Δomax| ≤ 0.0005 and argmax cell 相同`。用留一批（4→3 批）作代理，**两板各 4 个子集全部打破该判据**：

| 板 | 留一批 Δgmed | 留一批 Δomax | 打破判据的子集 |
|---|---|---|---|
| K1_R1 | −0.0027 … +0.0098 | −0.0024 … +0.0293 | 4/4 |
| K1_R2 | −0.0044 … +0.0009 | −0.0043 … +0.0191 | 4/4 |

即：跨日批把 Z 从 4 批变成 5 批后，`python3 scripts/crossbin.py` 必然打印 `published Z values: MISMATCH` 并追加 `PROBLEM: published Z values not reproduced on K1_R1/R2`。这是**代码事实 + 已测灵敏度**，与数据质量无关：不得读成复现失败，也**不得**靠改 `PUBLISHED_Z` 或改已发布 `results/` 来消除（改脚本需先单独预登记）。5 批的 Z 值改用独立路径复核（见第 5 节）。

## 4. H4 与事后（未预登记）稳健性：批选择敏感度

预登记口径（`results/v7-chaindry.txt` 第 3 节）：4 批合并值复现已发布 Z（R1 1.0044 / 0.0332 @ (8,768,96)，R2 1.0120 / 0.0386 @ (5,768,768)，`PUBLISHED_Z` 检查 PASS）；2000 次、种子 111/222/333 的 A/D/C 包络复现已发布 `results/v7-crossbin.txt` 的 Z 包络（R1 A p90 0.0585；R2 A p90 0.0390/0.0375/0.0390）。单批与留一批的组中位跨度：R1 单批 0.9828..1.0366（跨度 0.0538）、留一批 1.0017..1.0142（0.0125）；R2 单批 0.9986..1.0375（0.0390）、留一批 1.0077..1.0129（0.0052）。

**方法学更正（我自己的分析缺陷，如实记录）**：`results/v7-chaindry.txt` 把 3 批子集的组中位与**4 批池**的包络比较，这是不成立的检验（3 批池的包络更宽）。因此新增事后脚本 `scripts/chaindry_posthoc.py`，对每个子集（4 批、每个 3 批留一、每个单批）用**它自己的**包络（方案 A/D 2000 次、种子 111/222/333，C 精确 15；joint 规则 = A 与 D 全部行）重算，产物 `results/v7-chaindry-posthoc.txt`：

- **R2 的「组中位越界」在批选择上稳定**：4 个 3 批子集在各自包络下 joint A&D 全部越界（gmed 1.0129 / 1.0081 / 1.0077 / 1.0087）。
- **R1 的「带内」不稳健**：去掉 172832Z 批后 gmed 1.0142 越界（该子集 A 0.9914..1.0087、D 0.9934..1.0065），且 max|dev| 0.0625 同时越过 D 的 p90。
- **单批判定两板都翻转**：R1 4 批中 1 带内 / 3 越界；R2 4 批中 2 带内 / 2 越界。**单批（8 臂）没有独立判别力**，跨日批只能作为五批合并的第五批（与预登记第 47 行的自述一致，此处首次给出实测支撑）。

## 5. 限制

1. 全部数据同属 2026-12-30 UTC，本轮不是跨日复验；跨日批仍是第一动作，门槛不变。
2. 批子集分析用的是**同一批 4 个批次**，只能说明「批选择敏感度」，不能说明跨日持续性。
3. `indepnull.py` 预演用 500 次置换，其包络宽度**不引用**；只使用结构性结论（解析节数、rc、PROBLEM 类型）。
4. 未改 `pair.sh`/`paired.py`/`cycle.py`/`confirm.py`/`armstate.py`/`nullperm.py`/`longk.py`/`indepnull.py`/`crossbin.py`/`armprofile.py`/`layout.py`，未重建任何二进制，未动上游工作树、板端、调度与其他项目；不收窄也不放宽 V7 适用范围，不否决 V7，不写「非目标形状无影响」，不回改任何已发布结论。
5. 两个新脚本的单批标签最初因文件名切片写错而四行同名（`esh-v0-2`）；修正后重跑，与修正前逐行 diff 显示**只有标签字段变化，全部数值逐项相同**（旧副本留在 `build/chaindry.prev.txt`、`build/chaindry-posthoc.prev.txt`）。
6. `scripts/chaindry.py` 断言「每板 4 批 Z 日志」，是本轮专用口径；**不得**在 5 批数据上原样重跑（会报伪 PROBLEM），若要复用需先单独预登记修改。
7. 本轮可写的表述上限不变：非目标形状偏移 ≤1.3%（已发表观察），未触发 5% 否决门；机制在排除臂位、估计量、共享体对齐之后仍未确定，本轮另加「批选择」这一维度的实测敏感度。

## 6. 下轮动作（可执行）

1. **跨日批仍是第一动作**，门槛、命令与作废条件不变：板端 UTC ≥ `2026-12-31T00:00Z`；`bash scripts/pair.sh K1_R1 v7 fresh-v0` 与 R2 同命令各一批；跑前 `shasum -a 256 build/fresh-v0 build/fresh-v7` 必须为 `badc850c…`/`24dd4850…`；R2 起跑 ≥31 °C 或空闲门不过即作废。
2. **第 2 步必须分板执行并加表头**（第 2 节的确切命令），否则第 3 步静默失去已发布值核对并报伪 `longk mismatch K1_R1`。
3. **第 4 步 `crossbin.py` 预期出现** `published Z values: MISMATCH` 与 `PROBLEM: published Z values not reproduced on K1_R{1,2}`，按已知产物记录；不得改 `PUBLISHED_Z`、不得改已发布 `results/`；5 批 Z 值用独立路径复核（例如按 `chaindry.py` 第 3 节的口径重算 gmed/omax/argmax 并与 `crossbin.py` 的 Z 行对照）。
4. 分类表与非目标硬门不变；跨日批**自身的单批判定只记录、不作证据**（本轮实测单批判定两板都翻转）。
5. 若跨日批仍复现 R2 非目标偏移，下一轮第一动作改为**同板同时段自对照（V7 对 V7 或 V0 对 V0）测测量链底噪**——本轮新证据（R2 越界对批选择稳定、R1 带内判定脆弱、单批判定翻转）支持先测底噪再谈机制；改 `pair.sh` 的 ref 正则前必须先单独预登记。
6. 不要重跑 V6 官方测试，不要重复 V6/V7 的五批确认；引用偏移时按 V6/V7 家族表述。
