"""Recompute the same-binary A/B/A sessions from the raw logs (round2-prereg.md §3 E1)."""
import csv,hashlib,math,statistics as st,sys
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent
assert __debug__
med=st.median
SHA=hashlib.sha256((root/'toggle').read_bytes()).hexdigest()
def parse(name):
    log=(root/(name+'.log')).read_text()
    assert SHA+'  toggle\n' in log and 'exit 0' in log and 'complete' in log.splitlines()
    assert log.count('0/8 blk (0%)')>=2
    data=defaultdict(dict)
    for line in log.splitlines():
        if not line.startswith('ns '):continue
        b,arm,c,m,n,k,*t=line.split()[1:];b,c,m,n,k=map(int,(b,c,m,n,k))
        assert arm in ('A1','B','A2') and len(t)==9 and min(map(int,t))>0
        key=(m,n,k,c);assert (b,arm) not in data[key]
        data[key][b,arm]=med(map(int,t))/1000
    assert len(data)==56 and all(len(r)==15 for r in data.values())
    return data
def stats(v):
    s=med(v);d=med(abs(x-s) for x in v);pos=sum(x>1 for x in v)
    return s,d,pos,'gain' if s>1+max(.05,2*d) and pos>=4 else 'regression' if s<.95 else 'uncertain'
sessions=[parse(n) for n in sys.argv[1:]]
rows=[]
for si,data in enumerate(sessions):
    for key,v in sorted(data.items()):
        ratio=[math.sqrt(v[b,'A1']*v[b,'A2'])/v[b,'B'] for b in range(5)]
        aa=[v[b,'A1']/v[b,'A2'] for b in range(5)]
        rows.append([si,*key,med(v[b,'B'] for b in range(5)),*stats(ratio),*stats(aa)[:2],min(aa),max(aa)])
with (root/'toggle.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow('session m n k cores c2_us ratio mad positive verdict aa_median aa_mad aa_min aa_max'.split());w.writerows(rows)
def verdict(si):
    r=[x for x in rows if x[0]==si and x[4]==1];primary=[x for x in r if x[1]<=4 and x[2]==512 and x[3]==64]
    return all(x[9]=='gain' for x in primary),[tuple(x[1:4]) for x in r if x[9]=='regression']
for si in range(len(sessions)):
    r=[x for x in rows if x[0]==si]
    print(f'session {si}: primary_all_gain={verdict(si)[0]} secondary_regressions={verdict(si)[1]}')
    print('  primary (m,ratio,mad,verdict):',[(x[1],round(x[6],4),round(x[7],4),x[9][:3]) for x in r if x[4]==1 and x[1]<=4 and x[2]==512 and x[3]==64])
    print('  single-core ratio:',[(x[1],x[2],x[3],round(x[6],3)) for x in r if x[4]==1])
    a=[x for x in r if x[4]==1]
    print('  A/A median<0.95:',[(x[1],x[2],x[3],round(x[10],3)) for x in a if x[10]<.95],' >1.05:',[(x[1],x[2],x[3],round(x[10],3)) for x in a if x[10]>1.05])
    print('  A/A per-batch min/max over single-core cells: %.3f %.3f'%(min(x[12] for x in a),max(x[13] for x in a)))
print('KEEP C2' if len(sessions)==2 and all(verdict(i)[0] and not verdict(i)[1] for i in range(2)) else 'REJECT C2 (status unchanged)')
