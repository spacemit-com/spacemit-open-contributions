#!/bin/bash
# Offline replay from an extracted evidence archive. No network or board required.
set -euo pipefail
unset PYTHONOPTIMIZE SERIES
cd "$(dirname "$0")/.."
if [[ -e SHA256SUMS ]]; then shasum -a 256 -c SHA256SUMS > /dev/null; fi
python3 scripts/formal_audit.py v7
SERIES=repeat- python3 scripts/formal_audit.py v7
python3 scripts/formal_audit.py v90
cmp build/formal-v0 build/formal-v90
python3 - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,'scripts')
from paired import scores
from armstate import arms, GROUPS
from statistics import median,geometric_mean
import hashlib, struct
def text_section(version):
    data=Path('build/formal-'+version).read_bytes()
    assert data[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',data,18)[0]==243
    offset,=struct.unpack_from('<Q',data,40)
    stride,count,names=struct.unpack_from('<HHH',data,58)
    headers=[struct.unpack_from('<IIQQQQ',data,offset+i*stride) for i in range(count)]
    def content(h):return data[h[4]:h[4]+h[5]]
    table=content(headers[names])
    section,=[content(h) for h in headers if table[h[0]:].startswith(b'.text\0')]
    return section
code=text_section('v7')
assert code==text_section('v72') and len(code)==155780
assert [line.split()[0] for line in Path('results/v72-text.sha256').read_text().splitlines()]==[hashlib.sha256(code).hexdigest()]*2
print('ELF .text MATCH',len(code),hashlib.sha256(code).hexdigest())
digests={tuple(line.split()[:2]):line.split()[2] for line in Path('results/verified-binaries.txt').read_text().splitlines()}
for board in ['K1_R1','K1_R2']:
    for tag in ['v0','v7','v72']:
        files=list(Path('results').glob(f'{board}-full-cmake-{tag}-*.txt'))
        assert files
        for f in files:
            text=f.read_text()
            assert text.splitlines()[4]==digests[tag,'full-cmake']
            assert '[  PASSED  ] 2623 tests.' in text and text.endswith('complete\n')
            assert text.count('[       OK ]')==2623 and '[  SKIPPED ]' not in text
            assert '[       OK ] Ime1Mmt4dDequantV2.Native ' in text
    for tag in ['multi0','v7','v72']:
        files=list(Path('results').glob(f'{board}-diff-{tag}-*.txt'))
        assert all(f.read_text().splitlines()[4]==digests['v0' if tag=='multi0' else tag,'diff'] for f in files)
        assert files and all(f.read_text().endswith('shapes=302 configs=9664\ncomplete\n') for f in files)
    logs=sorted(Path('results').glob(f'{board}-pair-v7-fresh-v0-*.txt'))
    assert len(logs)==5 and all(len(scores(p))==54 for p in logs)
    batches=[arms(p) for p in logs]
    ratios={k:median(d[k][i] for d in batches for i in (0,3,5,6))/median(d[k][i] for d in batches for i in (1,2,4,7)) for k in batches[0]}
    expected=(1.1760,1.0448,1.0012) if board=='K1_R1' else (1.1878,1.0330,1.0026)
    for group,value in zip(('tail','mixed','non'),expected):
        assert round(median(x for k,x in ratios.items() if k[0] in GROUPS[group]),4)==value
    screen,=Path('results').glob(f'{board}-pair-v8-scan-v7-*.txt')
    trial=scores(screen)
    assert len(trial)==27
    assert round(geometric_mean(x for k,x in trial.items() if k[0]<=4),4)==(0.9890 if board=='K1_R1' else 1.0026)
    print(board,'full IME1, differential and cross-period records validated')
PY
