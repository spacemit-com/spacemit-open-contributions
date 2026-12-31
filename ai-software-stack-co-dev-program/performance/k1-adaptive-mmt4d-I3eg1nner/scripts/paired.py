from pathlib import Path
from statistics import median
import hashlib, itertools, sys, math

def scores(path):
    lines=Path(path).read_text().splitlines()
    names=[]
    for line in lines[:2]:
        digest,name=line.split()
        assert hashlib.sha256((Path(__file__).resolve().parents[1]/'build'/name).read_bytes()).hexdigest()==digest
        names.append(name)
    a,b=names
    assert a!=b and lines[-1]=='done'
    expected=set(itertools.product([1,3,8,9,11,17],[255,1025],[72,264,1032]) if a.startswith('hold') else itertools.product([1,2,4,7,8,9,15,16,17],[512],[64,256,1024]))
    runs=[]; active=False
    if a.startswith('fresh'):
        expected=set(itertools.product([1,2,3,4,5,8,10,11,12],[384,768],[96,320,768]))
    if a.startswith('rotate'):
        expected={(m,512,k,c) for m in (1,8,9) for k in (64,256,1024) for c in (1,16384//k)}
    for line in lines:
        if line.startswith('arm '):
            assert not active and line.split()[1]==[a,b,b,a,b,a,a,b][len(runs)]
            active=True; runs.append({})
        elif line.startswith('sample '):
            _,*key,i,t=line.split(); assert active and math.isfinite(float(t)) and float(t)>0
            x=runs[-1].setdefault(tuple(map(int,key)),[]); assert int(i)==len(x);x.append(float(t))
        elif line=='complete':
            assert active and set(runs[-1])==expected and all(len(x)==5 for x in runs[-1].values());active=False
    assert not active and len(runs)==8
    return {key:median(median(runs[i][key])/median(runs[j][key]) for i,j in [(0,1),(3,2),(5,4),(6,7)]) for key in sorted(expected)}

if __name__=='__main__':
    for path in sys.argv[1:]:
        s=scores(path);print(path, 'min', min(s.values()),[(key,round(x,3)) for key,x in s.items() if key[0]<=4 or x<.95])
