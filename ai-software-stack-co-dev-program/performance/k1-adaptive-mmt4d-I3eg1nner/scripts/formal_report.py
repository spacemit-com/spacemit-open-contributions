"""Validate complete runs and publish one row per board/shape. Run without -O."""
import csv, hashlib, itertools, math, os, statistics as st, sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
if not __debug__: raise RuntimeError('validation requires asserts')
v=sys.argv[1]
prefix=os.environ.get('SERIES','')
# Binary family for non-default drivers; defaults reproduce the dequant runs.
fam=os.environ.get('FAMILY','formal-');ref=os.environ.get('BASE','v0');tag=os.environ.get('TAG','')
expected=set((m,n,k) for m in (1,2,3,4,5,7,8,9,11,15,16,17,31,32,33,64,127,128,129) for n,k in [(512,64),(512,512),(2048,1024),(1024,2048)])
if os.environ.get('SHAPES')=='rem':expected=set((m,512,k) for m in (1,2,3,4,5,7,8,9) for k in (8,24,25,33,41,56,65))  # remainder-depth sweep
if os.environ.get('SHAPES')=='tiny':expected=set((m,n,k) for m in (1,2,3,4,5,7,8,9) for n,k in ((15,32),(15,41),(17,32),(17,41)))  # small-width sweep
med=st.median
geo=st.geometric_mean
def parse(path):
    lines=path.read_text().splitlines()
    if not lines or lines[-1]!='done':
        print('incomplete',path);return
    a,b=fam+ref,fam+v
    for line,name in zip(lines[:2],[a,b]):
        assert line.split()==[hashlib.sha256(Path('build',name).read_bytes()).hexdigest(),name]
    idle=[float(l.split()[1]) for l in lines if l.startswith('idle ')]
    assert len(idle)>=2 and min(idle[-2:])>=.95
    order=[a,b,b,a,b,a,a,b]*3
    runs=[];active=False;env=[]
    for l in lines:
        if l.startswith('env '):env.append(l.split()[1:])
        elif l.startswith('arm '):
            assert not active and order[len(runs)]==l.split()[1]
            active=True;runs.append({})
        elif l.startswith('row '):
            _,m,n,k,reps,ns,lhs,rhs=l.split();key=tuple(map(int,(m,n,k)))
            assert active and key not in runs[-1] and int(reps)==max(1,min(100,4000000//(int(n)*int(k)*((int(m)+7)//8))))
            values=tuple(map(float,(ns,lhs,rhs)))
            assert all(math.isfinite(x) and x>0 for x in values)
            runs[-1][key]=values
        elif l=='complete':
            assert active and set(runs[-1])==expected;active=False
    assert not active and len(runs)==len(env)==24
    return runs,env

rows=[];summary=['# '+v+' / V0：单核已打包耗时','', '每板 5 批 × 6 轮，ABBA 和 BAAB 各 15 轮。每轮两对倍率取几何均值，逐形状报告 30 轮中位和 MAD。批间方向为六轮中位超过 1 的批次数。耗时和打包列单位为微秒。打包是独立的朴素拷贝，不计分配；RHS 每组 N,K 共享。','']
for board in ['K1_R1','K1_R2']:
    batches=[];env=[];files=[]
    for path in sorted(Path('results').glob(f'{prefix}{board}-pair-{v}-{fam+ref}-*.txt')):
        parsed=parse(path)
        if parsed:
            runs,e=parsed;batches.append(runs);env+=e;files.append(path.name)
    assert len(batches)==5,(board,len(batches))
    stats={}
    for key in sorted(expected):
        ratios=[];base=[];opt=[];lhs=[];rhs=[];direction=0
        for runs in batches:
            batch=[]
            for i in range(0,24,4):
                seq=[r[key] for r in runs[i:i+4]]
                if i%8:seq=seq[1:2]+seq[0:1]+seq[3:4]+seq[2:3]
                x,y,z,w=[r[0] for r in seq];base.extend([x,w]);opt.extend([y,z]);batch.append(math.sqrt(x*w/(y*z)))
                lhs.extend(r[1] for r in seq);rhs.extend(r[2] for r in seq)
            direction+=med(batch)>1;ratios+=batch
        s=med(ratios);mad=med(abs(x-s) for x in ratios);stats[key]=s
        verdict='regression' if s<.95 else 'gain' if s>1+max(.03,2*mad) else 'uncertain'
        rows.append([board,*key,med(base)/1000,med(opt)/1000,s,mad,direction,med(lhs)/1000,med(rhs)/1000,verdict])
    summary+=['## '+board,'',f'全 76 形状等权几何平均 {geo(stats.values()):.4f}×，M1–4 的 16 形状 {geo(s for k,s in stats.items() if k[0]<=4):.4f}×。',f'低于 0.95：{[(k,round(s,4)) for k,s in stats.items() if s<.95]}。',f'频率读数 kHz：{sorted(set(e[1] for e in env))}；thermal_zone0 原始值：{sorted(set(e[2] for e in env))}。','',*[f'- [{f}]({f})' for f in files],'']
with open(f'results/{prefix}{v}{tag}-formal.csv','w') as f:
    w=csv.writer(f);w.writerow('board m n k base_us opt_us speedup mad positive_batches lhs_us rhs_us verdict'.split());w.writerows(rows)
Path(f'results/{prefix}{v}{tag}-formal.md').write_text('\n'.join(summary));print('\n'.join(summary))
