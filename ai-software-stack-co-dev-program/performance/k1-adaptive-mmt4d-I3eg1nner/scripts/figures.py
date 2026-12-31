"""Generate figures/*.png from the archived CSVs and raw pair logs only (no board access).

Run from the report root:  python3 scripts/figures.py
Chinese labels are used when a CJK font is available, otherwise English.
"""
import csv,glob,math,os,statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
root=Path(__file__).resolve().parents[1]
os.chdir(root)
out=Path('figures');out.mkdir(exist_ok=True)
cjk=next((f for f in ('Hiragino Sans GB','PingFang SC','Noto Sans CJK SC','Source Han Sans SC','Microsoft YaHei','Arial Unicode MS','STHeiti','Songti SC')
          if f in {x.name for x in fm.fontManager.ttflist}),None)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25,
                     'figure.dpi':130,'savefig.dpi':130,'savefig.bbox':'tight','axes.unicode_minus':False})
if cjk:plt.rcParams['font.family']=[cjk,'Arial Unicode MS','DejaVu Sans']
Z=cjk is not None
T=(lambda zh,en:zh if Z else en)
def load(name):
    return {(r['board'],int(r['m']),int(r['n']),int(r['k'])):r for r in csv.DictReader(open(f'results/{name}'))}
first=load('v7-formal.csv');repeat=load('repeat-v7-formal.csv');aa=load('v90-formal.csv');k3=load('v72-formal.csv')
SHAPES=sorted({(m,n,k) for (_,m,n,k) in first});GROUPS=[(512,64),(512,512),(2048,1024),(1024,2048)]
MS=[1,2,3,4,5,7,8,9,11,15,16,17,31,32,33,64,127,128,129]
def sp(d,b,s):return float(d[(b,*s)]['speedup'])
def geo(v):return math.exp(sum(map(math.log,v))/len(v))
C={'K1_R1':'#1f77b4','K1_R2':'#d62728','K3_X100':'#2ca02c'};L=tuple(C)

def group_axis(ax,names,title_y=1.0,compact=False):
    """x ticks = short per-bar names; group titles above the axes; separators between groups."""
    ax.set_xticks(range(len(names)));ax.set_xticklabels(names,fontsize=7.5)
    for g,(n,k) in enumerate(GROUPS):
        ax.text(g*4+1.5,title_y,(f'N{n},K{k}' if compact else f'N={n}, K={k}'),transform=ax.get_xaxis_transform(),ha='center',fontsize=7 if compact else 8)
        if g:ax.axvline(g*4-.5,color='#999',lw=.6,ls='--')
    ax.set_xlim(-.6,len(names)-.4)

def save(fig,name):
    fig.savefig(out/name);plt.close(fig);print(name,(out/name).stat().st_size//1024,'KB')
def rounds(board):
    """Per-round speedups (base/opt, geometric mean of the two pairs) from the five raw batch logs."""
    res={}
    for path in sorted(glob.glob(f'results/{board}-pair-v7-formal-v0-*.txt')):
        arms=[];cur=None
        for line in open(path):
            if line.startswith('arm '):cur={};arms.append(cur)
            elif line.startswith('row ') and cur is not None:
                p=line.split();cur[(int(p[1]),int(p[2]),int(p[3]))]=float(p[5])
        assert len(arms)==24 and [a for a in arms if a]
        for r in range(6):
            q=arms[4*r:4*r+4];assert all(len(a)==76 for a in q)
            for s in SHAPES:
                if r%2==0:v=math.sqrt(q[0][s]/q[1][s]*q[3][s]/q[2][s])
                else:v=math.sqrt(q[1][s]/q[0][s]*q[2][s]/q[3][s])
                res.setdefault(s,[]).append(v)
    assert all(len(v)==30 for v in res.values());return res
R={b:rounds(b) for b in L[:2]}

# 1. Speedup vs M for every (N,K) group ---------------------------------------------------------
fig,axes=plt.subplots(2,2,figsize=(10,7.2));axs=axes.flat
for ax,(n,k) in zip(axs,GROUPS):
    ax.axvspan(-.5,3.5,color='#fff3b0',alpha=.7,zorder=0)
    for b,ls,alpha in (('K1_R1','-',1),('K1_R2','-',1),('K1_R1','--',.55),('K1_R2','--',.55)):
        d=first if ls=='-' else repeat;y=[sp(d,b,(m,n,k)) for m in MS]
        ax.plot(range(len(MS)),y,ls,marker='o',ms=3.2,lw=1.3 if ls=='-' else 1,alpha=alpha,color=C[b],
                label=T(f'{b} 首测' if ls=='-' else f'{b} 复测',f'{b} first' if ls=='-' else f'{b} repeat'))
    for b in L[:2]:
        for i,m in enumerate(MS):
            if sp(first,b,(m,n,k))<.95:ax.plot(i,sp(first,b,(m,n,k)),'x',color=C[b],ms=9,mew=2)
    ax.axhline(1,color='k',lw=.8);ax.axhline(.95,color='#d62728',lw=.8,ls=':');ax.axhline(1.03,color='#555',lw=.6,ls=':')
    ax.set_xticks(range(len(MS)));ax.set_xticklabels(MS,fontsize=6.8);ax.set_ylim(.9,1.65)
    ax.set_title(T(f'N={n}, K={k}',f'N={n}, K={k}'),fontsize=10);ax.set_xlabel(T('M（行数）','M (rows)'));ax.set_ylabel(T('加速比（原版 / V7，30 轮中位）','Speedup (base / V7, median of 30 rounds)'))
    ax.text(2,1.60,T('M≤4：mr≤4 专用路径','M≤4: mr≤4 fast path'),ha='center',fontsize=7.5,color='#8a6d00')
axes[0,0].legend(fontsize=7,loc='upper right',ncol=2);fig.suptitle(T('图 1  76 个形状的加速比随 M 的变化（两板首测与原样复测；× 为 <0.95 的格）','Fig. 1  Speedup vs M for all 76 shapes (both boards, first and repeat; × marks <0.95)'),fontsize=10)
fig.tight_layout();save(fig,'fig1_speedup_by_m.png')

# 2. The 16 target shapes ----------------------------------------------------------------------
tgt=[(m,n,k) for (n,k) in GROUPS for m in (1,2,3,4)]
lab=lambda b,d,ls:T('K3 X100' if b=='K3_X100' else f"{b} "+('首测' if d is first else '复测' if d is repeat else 'X100'),'K1_R1 first' if (b=='K1_R1' and d is first) else 'K1_R1 repeat' if b=='K1_R1' else 'K1_R2 first' if d is first else 'K1_R2 repeat' if b=='K1_R2' else 'K3 X100')
def bars(ax,items,ylim,compact=False):
    w=.8/len(items)
    for i,(b,d,ls) in enumerate(items):
        vals=[sp(d,b,s) for s in tgt];pos=[j+(i-(len(items)-1)/2)*w for j in range(len(tgt))]
        ax.bar(pos,vals,w,color=C[b],alpha=1 if ls=='-' else .55,label=lab(b,d,ls))
        for p,v in zip(pos,vals):ax.text(p,v+.008,f'{v:.2f}',ha='center',fontsize=6,rotation=90)
    ax.axhline(1,color='k',lw=.8);ax.set_ylim(.9,ylim);ax.set_ylabel(T('加速比（30 轮中位）','Speedup (median of 30 rounds)'))
    group_axis(ax,[f'M{m}' for m in (1,2,3,4)]*4,compact=compact);ax.legend(fontsize=7.5,loc='upper right')
fig,(a1,a2)=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[2,1]})
bars(a1,[('K1_R1',first,'-'),('K1_R1',repeat,'--'),('K1_R2',first,'-'),('K1_R2',repeat,'--')],1.72);a1.set_title(T('两块 K1（首测与原样复测）','Two K1 boards (first and repeat)'),fontsize=9,pad=20)
bars(a2,[('K3_X100',k3,'-')],2.9,compact=True);a2.set_title(T('K3 X100（单板单时段，单独列示）','K3 X100 (one board, one session; listed separately)'),fontsize=9,pad=20)
fig.suptitle(T('图 2  M=1–4 的 16 个目标形状','Fig. 2  The 16 target shapes (M=1–4)'),fontsize=10);fig.tight_layout();save(fig,'fig2_target16.png')

# 3. Raw timings of the two arms on the 16 target shapes -------------------------------------
fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for ax,b in zip(axes,L[:2]):
    for q,s in enumerate(tgt):
        r=first[(b,*s)];base=float(r['base_us']);opt=float(r['opt_us'])
        ax.bar(q-.2,base,.38,color='#9a9a9a',label=T('原版 V0','Baseline V0') if q==0 else None)
        ax.bar(q+.2,opt,.38,color=C[b],label=T('V7（V72 机器码相同）','V7 (same machine code as V72)') if q==0 else None)
        ax.text(q,max(base,opt)*1.04,f'{float(r["speedup"]):.2f}×',ha='center',fontsize=6.3)
    ax.set_yscale('log');ax.set_ylim(3,2500);group_axis(ax,[f'M{m}' for m in (1,2,3,4)]*4)
    ax.set_title(f'{b}',pad=20);ax.set_ylabel(T('每次调用耗时（µs，对数轴；60 次进程内批均耗时的中位数）','Time per call (µs, log scale; median of 60 in-process batch means)'))
axes[0].legend(fontsize=8,loc='upper left');fig.suptitle(T('图 3  两组原始耗时（同板、同输入；柱上为加速比）','Fig. 3  Raw timings of both arms on the same board with the same input (speedup above each pair)'),fontsize=10);fig.tight_layout(rect=(0,0,1,0.93))
save(fig,'fig3_raw_time_target.png')

# 4. Round-to-round spread ---------------------------------------------------------------------
sel=[(1,512,64),(4,512,64),(1,512,512),(4,2048,1024),(1,1024,2048),(64,512,64),(127,512,64),(128,512,64)]
fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
for ax,b in zip(axes,L[:2]):
    data=[R[b][s] for s in sel]
    bp=ax.boxplot(data,widths=.55,showfliers=False,medianprops=dict(color='k'),boxprops=dict(color='#777'),whiskerprops=dict(color='#777'),capprops=dict(color='#777'))
    for i,d in enumerate(data):
        ax.scatter([i+1+((j%7)-3)*.03 for j in range(len(d))],d,s=6,color=C[b],alpha=.6,zorder=3)
    for i,s in enumerate(sel):
        med=st.median(data[i]);ax.text(i+1,.612,f'{med:.3f}',ha='center',fontsize=6.5)
    ax.axhline(1,color='k',lw=.8);ax.axhline(.95,color='#d62728',lw=.8,ls=':');ax.axhline(1.03,color='#555',lw=.6,ls=':')
    ax.set_xticks(range(1,len(sel)+1));ax.set_xticklabels([f'M{m}\nN{n}\nK{k}' for m,n,k in sel],fontsize=7);ax.set_ylim(.6,1.85);ax.set_title(f'{b}')
    ax.set_ylabel(T('单轮加速比（轮内两对倍率几何平均；每形状 30 轮）','Per-round speedup (geometric mean of the two pairs in a round; 30 rounds per shape)'))
fig.suptitle(T('图 4  轮间离散度：同一形状的 30 轮倍率（点为单轮，箱体为四分位；底部数字为 30 轮中位）','Fig. 4  Round-to-round spread of the speedup for selected shapes (dots: rounds; box: quartiles; number: median of 30)'),fontsize=10)
fig.tight_layout();save(fig,'fig4_round_ratios.png')

# 5. First campaign vs repeat -------------------------------------------------------------------
fig,ax=plt.subplots(figsize=(6.6,6.2))
ax.plot([.9,1.65],[.9,1.65],color='k',lw=.8);ax.axvline(1,color='k',lw=.5,ls=':');ax.axhline(1,color='k',lw=.5,ls=':');ax.axvline(.95,color='#d62728',lw=.6,ls=':');ax.axhline(.95,color='#d62728',lw=.6,ls=':')
for b in L[:2]:
    xs=[sp(first,b,s) for s in SHAPES];ys=[sp(repeat,b,s) for s in SHAPES]
    ax.scatter(xs,ys,s=16,color=C[b],alpha=.75,label=T(f'{b}（76 形状）',f'{b} (76 shapes)'))
    for s in SHAPES:
        if sp(first,b,s)<.95 or sp(repeat,b,s)<.95 or s==(127,512,64):
            ax.annotate(f'{b[-2:]} M{s[0]} N{s[1]} K{s[2]}: {sp(first,b,s):.3f} → {sp(repeat,b,s):.3f}',(sp(first,b,s),sp(repeat,b,s)),fontsize=6.5,xytext=(1.2,1.02) if b=='K1_R1' else (1.2,.93),textcoords='data',arrowprops=dict(arrowstyle='-',lw=.6,color='#555'))
ax.set_xlim(.9,1.65);ax.set_ylim(.9,1.65);ax.set_aspect('equal')
ax.set_xlabel(T('首测加速比','First campaign speedup'));ax.set_ylabel(T('原样复测加速比','Repeat campaign speedup'));ax.legend(fontsize=8,loc='upper left')
ax.set_title(T('图 5  首测 vs 复测（逐形状 30 轮中位；对角线为完全一致）','Fig. 5  First campaign vs repeat (per-shape median of 30 rounds; diagonal = identical)'),fontsize=10)
save(fig,'fig5_first_vs_repeat.png')

# 6. Verdict map: speedup vs MAD ---------------------------------------------------------------
fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
col={'gain':'#2ca02c','uncertain':'#8c8c8c','regression':'#d62728'}
for ax,b in zip(axes,L[:2]):
    xs=[1.03+ i*(1.65-1.03)/200 for i in range(201)]
    ax.fill_between(xs,[0]*len(xs),[(x-1)/2 for x in xs],color='#2ca02c',alpha=.10)
    ax.plot(xs,[(x-1)/2 for x in xs],color='#2ca02c',lw=.8)
    ax.axvline(.95,color='#d62728',lw=.8,ls=':');ax.axvline(1,color='k',lw=.6);ax.axvline(1.03,color='#555',lw=.6,ls=':')
    for v in ('uncertain','gain','regression'):
        pts=[(s,first[(b,*s)]) for s in SHAPES if first[(b,*s)]['verdict']==v]
        ax.scatter([float(r['speedup']) for s,r in pts],[float(r['mad']) for s,r in pts],s=18,color=col[v],label={'gain':T('gain','gain'),'uncertain':T('uncertain','uncertain'),'regression':T('regression（<0.95）','regression (<0.95)')}[v])
    for s in SHAPES:
        if first[(b,*s)]['verdict']=='regression':ax.annotate(f'M{s[0]} N{s[1]} K{s[2]} {sp(first,b,s):.3f}',(sp(first,b,s),float(first[(b,*s)]['mad'])),fontsize=6.5,xytext=(1.07,.2),textcoords='data',arrowprops=dict(arrowstyle='-',lw=.6,color='#555'))
    ax.set_xlim(.9,1.65);ax.set_ylim(0,.3);ax.set_title(f'{b}');ax.set_xlabel(T('30 轮中位加速比','Speedup (median of 30 rounds)'))
    ax.text(1.63,.14,T('gain 区（斜线下方）：倍率 > 1 + max(3%, 2·MAD)','gain region (below the line): speedup > 1 + max(3%, 2·MAD)'),fontsize=7,color='#2ca02c',ha='right')
axes[0].set_ylabel(T('MAD（30 轮倍率的中位绝对偏差）','MAD of the 30 round speedups'));axes[0].legend(fontsize=8,loc='lower right')
fig.suptitle(T('图 6  判定图：倍率与离散度（gain / uncertain / regression）','Fig. 6  Verdict map: speedup vs dispersion (gain / uncertain / regression)'),fontsize=10)
fig.tight_layout();save(fig,'fig6_verdict_map.png')

# 7. ECDF: V7 vs same-binary A/A ---------------------------------------------------------------
fig,ax=plt.subplots(figsize=(7.2,5))
def ecdf(ax,v,**kw):
    v=sorted(v);ax.step([v[0]]+v+[v[-1]],[0]+[(i+1)/len(v) for i in range(len(v))]+[1],where='post',**kw)
for b in L[:2]:
    ecdf(ax,[sp(first,b,s) for s in SHAPES],color=C[b],lw=1.6,label=T(f'V7 {b}',f'V7 {b}'))
    ecdf(ax,[sp(aa,b,s) for s in SHAPES],color=C[b],lw=1.1,ls='--',label=T(f'A/A 同二进制 {b}',f'A/A same binary {b}'))
for x in (.95,1.0,1.05):ax.axvline(x,color='k' if x==1 else '#888',lw=.7,ls=':' if x!=1 else '-')
ax.set_xlim(.9,1.65);ax.set_ylim(0,1);ax.set_xlabel(T('加速比（76 形状，各 30 轮中位）','Speedup (76 shapes, median of 30 rounds each)'));ax.set_ylabel(T('累计形状占比','Fraction of shapes ≤ x'));ax.legend(fontsize=7.5,loc='lower right')
aav=[sp(aa,b,s) for b in L[:2] for s in SHAPES];vv=[sp(first,b,s) for b in L[:2] for s in SHAPES]
ax.set_title(T(f'图 7  V7 与同二进制 A/A 的分布：A/A 的 152 个值落在 {min(aav):.3f}–{max(aav):.3f}，V7 为 {min(vv):.3f}–{max(vv):.3f}',f'Fig. 7  Distribution of V7 vs the same-binary A/A control (A/A {min(aav):.3f}–{max(aav):.3f}; V7 {min(vv):.3f}–{max(vv):.3f})'),fontsize=9.5)
save(fig,'fig7_aa_ecdf.png')

# 8. K3 X100 vs K1 -----------------------------------------------------------------------------
fig,ax=plt.subplots(figsize=(6.8,6.2))
ax.plot([.9,2.8],[.9,2.8],color='k',lw=.8);ax.axhline(1,color='k',lw=.5,ls=':');ax.axvline(1,color='k',lw=.5,ls=':')
for grp,mask,c in (('M1–4',lambda s:s[0]<=4,'#1f77b4'),('M≥5',lambda s:s[0]>4,'#8c8c8c')):
    xs=[math.sqrt(sp(first,'K1_R1',s)*sp(first,'K1_R2',s)) for s in SHAPES if mask(s)];ys=[sp(k3,'K3_X100',s) for s in SHAPES if mask(s)]
    ax.scatter(xs,ys,s=18,color=c,alpha=.8,label=T(f'{grp}（{len(xs)} 形状）',f'{grp} ({len(xs)} shapes)'))
    if grp=='M1–4':
        for s in SHAPES:
            if mask(s) and (s[0]==1 or s[2]==64):ax.annotate(f'M{s[0]} N{s[1]} K{s[2]}',(math.sqrt(sp(first,"K1_R1",s)*sp(first,"K1_R2",s)),sp(k3,"K3_X100",s)),fontsize=6,xytext=(1.85,sp(k3,"K3_X100",s)),textcoords='data',arrowprops=dict(arrowstyle='-',lw=.5,color='#777'))
ax.set_xlim(.9,2.85);ax.set_ylim(.9,2.85);ax.set_aspect('equal');ax.set_xlabel(T('K1 加速比（两板首测几何平均）','K1 speedup (geometric mean of the two boards)'));ax.set_ylabel(T('K3 X100 加速比（V72 对 V0，五批）','K3 X100 speedup (V72 vs V0, five batches)'))
ax.legend(fontsize=8,loc='upper left');ax.set_title(T('图 8  K3 X100 与 K1 的加速比对照（单板单时段，不并入 K1 汇总）','Fig. 8  K3 X100 vs K1 speedup (single board and session; not pooled with K1)'),fontsize=10)
save(fig,'fig8_k3_vs_k1.png')

# 9. Group geometric means ---------------------------------------------------------------------
def groups(d,b):
    """Same partition as results/summary.md: 16 + 40 + 20 = 76."""
    g={T('全部 (76)','all (76)'):[sp(d,b,s) for s in SHAPES]}
    for k in (64,512,1024,2048):g[f'M1–4 K{k}']=[sp(d,b,(m,n,k)) for m in (1,2,3,4) for n in (512,2048,1024) if (m,n,k) in SHAPES]
    g[T('M1–4 (16)','M1–4 (16)')]=[sp(d,b,s) for s in SHAPES if s[0]<=4]
    g[T('mr≥5 余行或整块 (40)','mr≥5 rows/tiles (40)')]=[sp(d,b,s) for s in SHAPES if s[0] in (5,7,8,15,16,31,32,64,127,128)]
    g[T('整块+1–4 行尾 (20)','M≥9, 1–4-row tail (20)')]=[sp(d,b,s) for s in SHAPES if s[0] in (9,11,17,33,129)]
    assert len(g[T('M1–4 (16)','M1–4 (16)')])+len(g[T('mr≥5 余行或整块 (40)','mr≥5 rows/tiles (40)')])+len(g[T('整块+1–4 行尾 (20)','M≥9, 1–4-row tail (20)')])==76
    return g
order=list(groups(first,'K1_R1'))
fig,(a1,a2)=plt.subplots(1,2,figsize=(12,5.4),gridspec_kw={'width_ratios':[1.7,1]})
def gbars(ax,items,ylim,rot=0):
    w=.8/len(items)
    for i,(b,d,ls) in enumerate(items):
        g=groups(d,b);vals=[geo(g[k]) for k in order];pos=[q+(i-(len(items)-1)/2)*w for q in range(len(order))]
        ax.bar(pos,vals,w,color=C[b],alpha=1 if ls=='-' else .55,label=lab(b,d,ls))
        for q,(pp,v) in enumerate(zip(pos,vals)):ax.text(pp,v+.006,f'{v:.4f}' if q==0 else f'{v:.3f}',ha='center',fontsize=5.8,rotation=90,bbox=dict(facecolor='white',edgecolor='none',pad=.6))
    ax.set_xticks(range(len(order)));ax.set_xticklabels(order,fontsize=7.6,rotation=rot,ha='right' if rot else 'center');ax.axhline(1,color='k',lw=.8);ax.set_ylim(.9,ylim);ax.legend(fontsize=7.5,loc='upper right')
    ax.set_ylabel(T('组内等权几何平均','Geometric mean within the group (equal weight per shape)'))
gbars(a1,[('K1_R1',first,'-'),('K1_R1',repeat,'--'),('K1_R2',first,'-'),('K1_R2',repeat,'--')],1.47,rot=18);a1.set_title(T('两块 K1（首测与原样复测）','Two K1 boards (first and repeat)'),fontsize=9)
gbars(a2,[('K3_X100',k3,'-')],2.2,rot=22);a2.set_title(T('K3 X100（单板单时段，单独列示）','K3 X100 (one board, one session; listed separately)'),fontsize=9)
fig.suptitle(T('图 9  分组几何平均（各组、各板单独计算，不合并；16 + 40 + 20 = 76）','Fig. 9  Group geometric means (each group and board computed separately; 16 + 40 + 20 = 76)'),fontsize=10);fig.tight_layout()
save(fig,'fig9_group_summary.png')
print('font:',cjk or 'English fallback')
