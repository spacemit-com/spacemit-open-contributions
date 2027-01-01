"""Score the K3 X100 sweeps (five batches, 24 arms each) with the formal estimator."""
import csv,hashlib,math,statistics as st,sys
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parents[1];os_root=root
for sweep,shapes in (('rem',set((m,512,k) for m in (1,2,3,4,5,7,8,9) for k in (8,24,25,33,41,56,65))),
                     ('tiny',set((m,n,k) for m in (1,2,3,4,5,7,8,9) for n,k in ((15,32),(15,41),(17,32),(17,41))))):
    ref,alt=f'formal-{sweep}-v0',f'formal-{sweep}-v72g'
    dig={n:hashlib.sha256((root/'build'/n).read_bytes()).hexdigest() for n in (ref,alt)}
    paths=sorted((root/'results').glob(f'K3_X100-{sweep}-pair-v72g-{ref}-*.txt'));assert len(paths)==5,len(paths)
    rounds=defaultdict(list);env=[]
    for p in paths:
        arms=[];cur=None
        for l in p.read_text().splitlines():
            if l.startswith('arm '):cur={};arms.append((l.split()[1],cur))
            elif l.startswith('env '):env.append(l.split())
            elif l.startswith('row ') and cur is not None:
                f=l.split();cur[(int(f[1]),int(f[2]),int(f[3]))]=float(f[5])
        assert arms[-1][1] and all(arms[-1][0]==a for a in [arms[-1][0]]) and len(arms)==24
        assert [a for a,_ in arms]==[ref,alt,alt,ref,alt,ref,ref,alt]*3 and all(set(c)==shapes for _,c in arms)
        for i in range(0,24,4):
            q=arms[i:i+4]
            for key in shapes:
                a=[c[key] for _,c in q];x,y,z,w=a if i%8==0 else (a[1],a[0],a[3],a[2])
                rounds[key].append(math.sqrt(x*w/(y*z)))
    rows=[]
    for key in sorted(shapes):
        v=rounds[key];assert len(v)==30;m=st.median(v);mad=st.median(abs(x-m) for x in v);pos=sum(x>1 for x in v)
        rows.append([key[0],key[1],key[2],round(m,4),round(mad,4),pos,'gain' if m>1+max(.03,2*mad) and pos>=24 else 'regression' if m<.95 else 'uncertain'])
    with (root/f'results/K3_X100-{sweep}-v72g-formal.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['m','n','k','speedup','mad','positive_rounds','verdict']);w.writerows(rows)
    freq=sorted(set(e[2] for e in env));temp=[int(e[3]) for e in env]
    g=st.geometric_mean
    print(f'== K3 X100 {sweep}: batches 5, env lines {len(env)}, cpu7 kHz {freq}, thermal {min(temp)}-{max(temp)}')
    print('   gain/uncertain/regression:',sum(r[6]=='gain' for r in rows),sum(r[6]=='uncertain' for r in rows),sum(r[6]=='regression' for r in rows))
    if sweep=='rem':
        for name,sel in (('M1-4 all 28',lambda r:r[0]<=4),('M1-4 nonempty tail 24',lambda r:r[0]<=4 and ((r[2]+7)//8)%4),('M5/7/8',lambda r:r[0] in (5,7,8)),('M9',lambda r:r[0]==9)):
            v=[r[3] for r in rows if sel(r)];print(f'   {name}: n={len(v)} geo {g(v):.4f} min {min(v):.4f} max {max(v):.4f}')
        for r in rows:
            if (r[0],r[2]) in ((1,41),(4,41)):print(f'   M{r[0]} K={r[2]}: {r[3]}')
    else:
        for m in (1,2,3,4,5,7,8,9):print(f'   M{m}: '+'  '.join(f'N{r[1]}K{r[2]} {r[3]}' for r in rows if r[0]==m))
