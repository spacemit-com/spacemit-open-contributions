"""Summarize grouped effects, keeping process batches distinct from rounds."""
from pathlib import Path
import csv,os,statistics as st
os.chdir(Path(__file__).resolve().parents[1])
out=['# 双板复验与反例','', '每组等权汇总逐形状的 30 轮中位加速比；各列单独计算，不合并板卡。括号内为组内最小值。A/A 为两份相同原版。','', '| 板 | 范围 | 首测 | 复测 | A/A |','|---|---|---:|---:|---:|']
groups={'全部':lambda m,k:True,'M1–4':lambda m,k:m<=4,'M5–8 余行或整块':lambda m,k:m%8 not in (1,2,3,4),'整块加 1–4 行':lambda m,k:m>8 and m%8 in (1,2,3,4),'M127 K64':lambda m,k:m==127 and k==64}
for k in (64,512,1024,2048):
    groups[f'M1–4 K{k}']=lambda m,j,k=k:m<=4 and j==k
    groups[f'M1 K{k}']=lambda m,j,k=k:m==1 and j==k
for board in ('K1_R1','K1_R2'):
    series=[]
    for tag in ('v7','repeat-v7','v90'):
        with open('results/'+tag+'-formal.csv') as f:
            data={(int(r['m']),int(r['k'])):float(r['speedup']) for r in csv.DictReader(f) if r['board']==board}
        assert len(data)==76;series.append(data)
    for name,match in groups.items():
        row=[board,name]
        for d in series:
            vals=[x for key,x in d.items() if match(*key)]
            row.append(f'{st.geometric_mean(vals):.4f} ({min(vals):.4f})')
        out.append('| '+' | '.join(row)+' |')
    print(board,'AA range',min(series[2].values()),max(series[2].values()))
out+=['','原始值及每形状 MAD、五批方向、A/B 耗时和独立打包耗时：[首测](v7-formal.csv)、[复测](repeat-v7-formal.csv)、[自对照](v90-formal.csv)。','', '五批分别起进程，轮次用于描述离散程度。每形状按中位倍率 > 1 + max(3%, 2×MAD) 标记 gain；低于 0.95 标记回退告警。组均值不代替逐项判定。热态朴素打包只测有效行，不含补零和分配。']
Path('results/summary.md').write_text('\n'.join(out)+'\n')
