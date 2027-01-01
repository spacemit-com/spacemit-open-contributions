import csv,statistics as st,hashlib,re,os
import gzip,json,collections
from pathlib import Path
from collections import defaultdict
os.chdir(Path(__file__).resolve().parent)
assert __debug__
med=st.median
def parse(name):
    log=Path(name+'.log').read_text()
    for file in ['grid','grid-c2']:
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()+'  '+file+'\n' in log
    parts=log.split('\narm ')[1:];out={}
    for part in parts:
        arm=part.splitlines()[0];assert 'complete' in part.splitlines() and arm not in out
        data=defaultdict(dict)
        for line in part.splitlines():
            if not line.startswith('ns '):continue
            b,c,m,n,k,z,*times=map(int,line.split()[1:]);key=(m,n,k,c,z)
            assert len(times)==9 and min(times)>0 and b not in data[key]
            data[key][b]=med(times)/1000
        assert len(data)==(45 if arm=='grid dma' else 68) and all(set(r)==set(range(5)) for r in data.values())
        out[arm]={key:[r[i] for i in range(5)] for key,r in data.items()}
    return out
def ratio(x,y):
    a=[u/v for u,v in zip(x,y)];s=med(a);d=med(abs(v-s) for v in a);pos=sum(v>1 for v in a)
    return s,d,pos,s>1+max(.05,2*d) and pos>=4
with open('measurements.csv','w') as f:
    w=csv.writer(f);w.writerow('round comparison m n k cores base_us candidate_us ratio mad positive gain'.split())
    for name in ['screen','pair','reverse','dma','dma2']:
        arms=parse(name);dma=name.startswith('dma')
        if name in ('pair','reverse'):assert list(arms)==(['grid','grid-c2'] if name=='pair' else ['grid-c2','grid'])
        data=arms['grid dma' if dma else 'grid']
        for key,v in sorted(data.items()):
            m,n,k,c,z=key
            def row(tag,x,y):w.writerow([name,tag,m,n,k,c,med(x),med(y),*ratio(x,y)])
            if z<0:row('empty',data[m,n,k,1,z],v)
            elif z:row(['','serial','overlap'][z],data[m,n,k,c,0],v)
            else:
                row('scale',data[m,n,k,1,0],v)
                if 'grid-c2' in arms:row('C2',v,arms['grid-c2'][key])
                if c==4 and m<=4 and k==64:row('schedule',data[m,n,k,8,0],v)
models=defaultdict(list)
for name in ['model','model-repeat']:
    txt=Path(name+'.log').read_text()
    for run in txt.split('\nSPACEMIT_EP_IMPL_BACKEND|default ')[1:]:
        t=int(run.split('|')[1].split()[0]);assert 'Succeeded: 2' in run and 'Failed: 0' in run
        models[t].append([float(re.search('P%d Latency: ([.0-9]+) s'%q,run)[1])*1000 for q in (50,90)])
for t in (4,8):
    assert len(models[t])==5
    print(t,*map(med,zip(*models[t])))
print('P50 paired',ratio(*[[v[0] for v in models[t]] for t in (4,8)]))
copy=Path('copy.log').read_text()
assert 'complete' in copy and hashlib.sha256(Path('copy.cc').read_bytes()).hexdigest() in copy
for line in copy.splitlines():
    if line.startswith('copy '):
        n,mode,*samples=map(int,line.split()[1:]);assert len(samples)==9 and min(samples)>0
        print('copy GB/s',n,mode,round(n*32/med(samples),3))
checks=Path('check.log').read_text()
assert hashlib.sha256(Path('check-c2').read_bytes()).hexdigest() in checks
assert 'checked_calls=216' in checks and '[  PASSED  ] 2 tests.' in checks
for c,total in [(4,1702),(8,3398)]:
    raw=gzip.decompress(Path(f'trace{c}.json.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest() in Path('archive.log').read_text()
    events=json.loads(raw)
    assert len(events)==total and collections.Counter(e['tid'] for e in events if e.get('name')=='pd_op.matmul_mmt4d_constant')==dict.fromkeys(range(1,c+1),24)
