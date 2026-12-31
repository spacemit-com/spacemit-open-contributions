"""Print reproducible Markdown tables from two validated full measurements."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
import k3sm_compare as c


def tables(first, second):
    results = list(c.compare(first, second))
    h = first[0]
    layout = "组内逐行" if h.get("layout")=="serial" else "二维分块"
    print("## 双轮统计 ·", layout, "·", h["mode"])
    print()
    print("设备", h["model"], h["system"]["os"], h["kernel"], h["machine"])
    print()
    print("Python", h["python"], "· NumPy", h["numpy"], "· triton", h["triton"],
          "· 主线程绑定 CPU", h["allowed_cpu"])
    print()
    print("驱动参数", " · ".join(f"{k}={v}" for k,v in h["runtime"].items()))
    masks=Counter(tuple(sorted(row["thread_masks"].items())) for run in (first,second)
                  for row,_ in run[1].values())
    print()
    print("按形状采样的线程亲和性（不能据此判断同时运行的线程数）")
    print()
    for mask, count in masks.items():
        print(f"- {count} 次快照均为", "、".join(f"CPU {k} × {v}" for k,v in mask))
    print()
    print("|行数分块|最大逐项误差|最大行和偏差|末四行最大误差|与逐行最大差|")
    print("|---:|---:|---:|---:|---:|")
    for k in "124":
        tests = [row for run in (first,second) for row,_ in run[1].values()]
        peaks = [max(r["checks"][k][i] for r in tests) for i in range(3)]
        peaks.append(max(r["deltas"][k] for r in tests))
        print("|"+k+"|"+"|".join("%.6g"%x for x in peaks)+"|")
    print()
    print("形状等权。比值大于 1 表示候选更快，范围包含所有回退。")
    print()
    print("|基线→候选|稳定更快|稳定更慢|不确定|加速比中位数|最小值|最大值|")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for a,b in (("1","4"),("1","2"),("2","4")):
        group=[r for r in results if r["base"]==a and r["tile"]==b]
        counts=Counter(r["conclusion"] for r in group)
        xs=[r["speedup"] for r in group]
        print(f'|{a}→{b}|{counts["gain"]}|{counts["regression"]}|{counts["unclear"]}|'
              f'{median(xs):.3f}|{min(xs):.3f}|{max(xs):.3f}|')
    for k in ("4","2"):
        print()
        print("### 逐行与每组 "+k+" 行的配对加速比")
        print()
        print("↑ 双轮均更快，↓ 双轮均更慢，· 未达到双轮判据。")
        print()
        grid={(r["rows"],r["cols"]):r for r in results if r["base"]=="1" and r["tile"]==k}
        cols=sorted({col for n,col in grid})
        print("|行数 / 列数|"+"|".join(map(str,cols))+"|")
        print("|---:|"+"---:|"*len(cols))
        for n in sorted({n for n,col in grid}):
            cells=[]
            for col in cols:
                v=grid[n,col]
                mark={"gain":"↑","regression":"↓","unclear":"·"}[v["conclusion"]]
                cells.append(f'{mark}{v["speedup"]:.3f}')
            print(f"|{n}|"+"|".join(cells)+"|")
    print()
    print("### 四行版跨列宽边界")
    print()
    print("保持行数不变。下表先对每个行数求跨界后的耗时与跨界前的比，再取行数间中位数。")
    print()
    print("|列宽变化|逐行耗时倍数|四行耗时倍数|四行版从稳定更快变为稳定更慢的行数|")
    print("|---|---:|---:|---|")
    grid={(r["rows"],r["cols"]):r for r in results if r["base"]=="1" and r["tile"]=="4"}
    ns=sorted({n for n,col in grid})
    for w in (32,64,128):
        for lo,hi in ((w-1,w),(w,w+1)):
            a,b=[median(grid[n,hi][k]/grid[n,lo][k] for n in ns) for k in ("ref_ns","tile_ns")]
            flips=[str(n) for n in ns if grid[n,lo]["conclusion"]=="gain"
                   and grid[n,hi]["conclusion"]=="regression"]
            print(f'|{lo}→{hi}|{a:.3f}|{b:.3f}|{", ".join(flips) or "无"}|')


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first",type=Path)
    parser.add_argument("second",type=Path)
    args=parser.parse_args()
    tables(c.read_run(args.first),c.read_run(args.second))
