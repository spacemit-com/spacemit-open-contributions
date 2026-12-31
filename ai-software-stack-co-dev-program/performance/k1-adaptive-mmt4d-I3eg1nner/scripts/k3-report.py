"""K3 supplement. Do not add K3 to the frozen two-board K1 dataset."""
import csv,hashlib,math,os,statistics as st,sys
from pathlib import Path
import formal_audit as audit
os.chdir(Path(__file__).resolve().parents[1])
if not __debug__:raise RuntimeError('assertions required')
board='K3_X100'
audit.BOARDS=(board,)
audit.PREFIX=''
root=Path('results')
checks=(root/'K3-check.txt').read_text()
full=(root/'K3-full.txt').read_text()
confirm=root/'K3-full-confirm.txt'
if confirm.exists():
    text=confirm.read_text()
    assert 'Cpus_allowed_list:\t7\n' in text and 'X100' in text and 'isa\t' in text
    assert text.endswith('complete\n') and text.count('[       OK ]')==5246
    assert text.count('[  PASSED  ] 2623 tests.')==2 and '[  SKIPPED ]' not in text
    for name in ('dequant-test-cmake-v0','dequant-test-cmake-v72'):
        assert hashlib.sha256(Path('build',name).read_bytes()).hexdigest()+'  '+name in text
ime2=root/'K3-ime2-filter.txt'
if ime2.exists():
    log=ime2.read_text()
    assert log.startswith(hashlib.sha256(Path('build/k3-ime2-v72').read_bytes()).hexdigest())
    assert '[       OK ] Ime2Mmt4dDequantV2.Scalar' in log and 'Requires VLEN=1024' in log
    assert '[  SKIPPED ] Ime2Mmt4dDequantV2.Native' in log
assert checks.count('shapes=302 configs=9664\ncomplete')==2
assert checks.count('diff ok ')==604
assert full.count('[  PASSED  ] 2623 tests.')==2 and full.count('[       OK ]')==5246
assert full.count('[       OK ] Ime1Mmt4dDequantV2.Native ')==2
assert '[  SKIPPED ]' not in full and '[  FAILED  ]' not in full
for name in ('dequant-test-cmake-v0','dequant-test-cmake-v72','diff-multi0','diff-v72','formal-v0','formal-v72'):
    digest=hashlib.sha256(Path('build',name).read_bytes()).hexdigest()
    assert f'{digest}  {name}' in checks
paths=sorted(root.glob('K3_X100-pair-v72-formal-v0-*.txt'))
batches=[];env=[];files=[]
for path in paths:
    lines=path.read_text().splitlines()
    if not lines or lines[-1]!='done':continue
    arms=[]
    for line in lines:
        if line.startswith('arm '):arms.append({})
        if line.startswith('env '):env.append(line.split())
        if line.startswith('row '):
            _,m,n,k,r,t,lhs,rhs=line.split()
            arms[-1][int(m),int(n),int(k)]=tuple(map(float,(t,lhs,rhs)))
    assert len(arms)==24 and all(set(a)==audit.EXPECTED_KEYS for a in arms)
    batches.append(arms);files.append(path.name)
assert len(batches)==5 and len(env)==120
med=st.median
rows=[]
for key in sorted(audit.EXPECTED_KEYS):
    ratios=[];base=[];opt=[];lhs=[];rhs=[];positive=0
    for arms in batches:
        values=[]
        for i in range(0,24,4):
            q=[a[key] for a in arms[i:i+4]]
            x,y,z,w=[r[0] for r in q]
            if i%8:x,y,z,w=y,x,w,z
            values.append(math.sqrt(x*w/(y*z)))
            base.extend((x,w));opt.extend((y,z));lhs.extend(r[1] for r in q);rhs.extend(r[2] for r in q)
        positive+=med(values)>1;ratios+=values
    s=med(ratios);mad=med(abs(x-s) for x in ratios)
    verdict='regression' if s<.95 else 'gain' if s>1+max(.03,2*mad) else 'uncertain'
    rows.append([board,*key,med(base)/1000,med(opt)/1000,s,mad,positive,med(lhs)/1000,med(rhs)/1000,verdict])
with (root/'v72-formal.csv').open('w',newline='') as f:
    writer=csv.writer(f,lineterminator='\n');writer.writerow('board m n k base_us opt_us speedup mad positive_batches lhs_us rhs_us verdict'.split());writer.writerows(rows)
gm=st.geometric_mean
summary=['# K3 X100 · IME1 V72 / V0','',f'全 76 形状等权几何平均 {gm(r[6] for r in rows):.4f}×，M1–4 的 16 形状 {gm(r[6] for r in rows if r[1]<=4):.4f}×。',f'低于 0.95：{[(tuple(r[1:4]),round(r[6],4)) for r in rows if r[6]<.95]!r}。',f'频率读数 kHz：{sorted({e[2] for e in env})}；thermal_zone0 原始值：{sorted({e[3] for e in env})}。','','|M|N|K|原版 µs|V72 µs|倍率|MAD|正向批数|判定|','|---:|---:|---:|---:|---:|---:|---:|---:|---|']
for _,m,n,k,b,v,s,mad,p,_,_,verdict in rows:
    if m<=4 or s<.95:summary.append(f'|{m}|{n}|{k}|{b:.3f}|{v:.3f}|{s:.4f}|{mad:.4f}|{p}/5|{verdict}|')
summary+=['','[全部形状](v72-formal.csv)','',*[f'- [{p}]({p})' for p in files]]
(root/'v72-formal.md').write_text('\n'.join(summary)+'\n')
print('\n'.join(summary[:5]))
sys.exit(audit.main(['formal_audit.py','v72']))
