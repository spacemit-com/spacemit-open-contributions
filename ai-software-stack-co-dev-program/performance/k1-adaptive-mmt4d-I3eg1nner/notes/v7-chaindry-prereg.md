# 跨日批「固定分析链」可执行性预演（只读）预登记

预登记时间：板端 UTC 实测 K1_R1 `2026-12-30T23:26:13Z`、K1_R2 `2026-12-30T23:26:34Z`，**在本轮任何数据分析运行之前写入**；分析开始后本文件的判据部分不得修改，只允许在文末追加结果。

## 触发与范围

- 跨日门槛（[notes/v7-crossday-prereg.md](v7-crossday-prereg.md)：板端 UTC ≥ `2026-12-31T00:00Z`）**未满足**，按台账规则本轮**不上板**，改做只读核验。
- 两板 `/root/k1-bench.lock` 无持有进程、无本项目进程；温度 R1 24.0 °C、R2 28.0 °C；频率 1.6 GHz。锁 `build/agent.lock` 已建，结束释放。
- **只读**：不改 `pair.sh`/`paired.py`/`cycle.py`/`confirm.py`/`armstate.py`/`nullperm.py`/`longk.py`/`indepnull.py`/`crossbin.py`/`armprofile.py`/`layout.py`，不重建任何二进制，不动上游工作树、板端临时目录、调度与其他项目；不启动 V6，不重复已完成的五批确认。
- 唯一新增：`scripts/chaindry.py`（只读脚本，除 stdout 外只写一个临时目录并在退出时删除）、`results/v7-chaindry.txt`、`notes/v7-chaindry.md`。
- **硬约束**：不得在 `results/` 下创建任何名字匹配 `K1_R*-pair-*.txt` 的文件——`scripts/crossbin.py` 与 `scripts/armprofile.py` 会自动 glob 该模式，任何此类文件都会被当成真实批次纳入后续数据集。
- 分析开始前已做的**代码级**检查（不含数据结论，仅记录）：读 `armstate.py`/`nullperm.py`/`longk.py`/`indepnull.py`/`crossbin.py`/`armprofile.py`/`pair.sh` 源码；用 `crossbin.classify()` 纯函数确认下一轮预期文件名 `K1_R{1,2}-pair-v7-fresh-v0-20261231T00xxxxZ.txt` 会被归入数据集 Z；确认 `results/v7-period4-{armstate,longk,nullperm}.txt` 的节头格式。

## 假设

- **H1（链可执行）**：[v7-crossday-prereg.md](v7-crossday-prereg.md) 第 1–4 步的每条命令在现有 4 批 Z 日志（两板各 4 批）上都能跑通；`paired.py` 复算通过；日志首两行 SHA256 与本地二进制 MATCH。
- **H2（产物可解析）**：把第 2 步**字面**命令（`armstate.py non|tail|mixed`、`nullperm.py non`、`longk.py --base 4`，直接 stdout）作为 `--armstate/--longk/--nullperm` 传给 `indepnull.py` 时，`indepnull.read_published` 解析出的节与 `results/v7-period4-*.txt` 相同（armstate 6 节 = 2 板 × 3 组、nullperm 2 节、longk 2 节）。
- **H3（数据集增长不产生伪告警）**：`crossbin.py` 的 `PUBLISHED_Z` 是 4 批硬编码值，Z 加入跨日批后变 5 批；判据为 `|Δgmed| ≤ 0.0005 and |Δomax| ≤ 0.0005 and argmax cell 相同`。用**留一批**（4→3 批）作代理：若任一留一批子集已使该判据不成立，则第 4 步在跨日批之后必然打印 `published Z values: MISMATCH` 并追加 `PROBLEM`。
- **H4（分辨率）**：单批（8 臂）对合并非目标组中位的移动量（留一批 Δ 与单批值）决定跨日批的判别力；预期单批值跨度与 4 批合并值同量级（≥0.005）。

## 判据与否决条件

- H1：任一步非零退出或 `paired.py` 复算失败 → 记「链不可执行」，下一轮第一动作改为**先修脚本（先单独预登记）再上板**。
- H2：解析节数少于已发布，或 `indepnull.py` 因产物格式而报出与数据无关的 `PROBLEM`/非零退出 → 记「链静默降级或伪告警」，并给出能产出可解析产物的**确切命令**；**本轮不修改任何现有脚本**（改脚本需先单独预登记）。
- H3：若全部留一批子集都落在容差内 → 记「PUBLISHED_Z 检查可能存活」，只记录不改判据。
- H4：只作记录，**不作否决条件**；不得据此改判任何已发布结论，不得收窄或放宽 V7 适用范围。

## 明确不做

不上板、不重建、不改脚本、不改已发布 `results/`、不重跑 V6 官方测试、不重复 V6/V7 五批确认、不动其他项目、不外发。预演里 `indepnull.py` 的置换次数**降低**到 500（仅验证管道，不引用其包络宽度）；包络宽度只引用 2000 次、种子 111/222/333 的复算结果。

## 结果（分析完成后追加，判据部分未改）

分析于本文件写入之后运行；结论见 [notes/v7-chaindry.md](v7-chaindry.md)，产物 `results/v7-chaindry.txt`（预登记口径）与 `results/v7-chaindry-posthoc.txt`（事后，未预登记）。H1 成立；H2 按字面不成立（分板加表头后成立）；H3 不成立（即第 4 步在 Z 变 5 批后必然报 MISMATCH）；H4 只作记录，另由事后脚本补上「每个子集用它自己的包络」的稳健性检查。
