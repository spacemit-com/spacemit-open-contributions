"""Round-2 A100 archive: every text file in a100/ plus the round-2 driver binary.
The round-1 archive k3-a100-rsi.zip keeps its own copies and is not modified."""
from pathlib import Path
import os,zipfile,hashlib,subprocess,tempfile,re,posixpath
os.chdir(Path(__file__).resolve().parents[1])
skip={'grid','grid-c2','check-c2','__pycache__'}
files=sorted(p for p in Path('a100').iterdir() if p.is_file() and p.name not in skip)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
out=Path('k3-a100-round2.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p)
    z.writestr('SHA256SUMS',''.join(f'{sha(p)}  {p}\n' for p in files))
with tempfile.TemporaryDirectory(dir='build') as tmp:
    with zipfile.ZipFile(out) as z:
        names=z.namelist();z.extractall(tmp)
    subprocess.run(['shasum','-a','256','-c','SHA256SUMS'],cwd=tmp,check=True,stdout=subprocess.DEVNULL)
    extracted=Path(tmp)
    for name in names:
        if name.endswith('.md'):
            for link in re.findall(r'\]\(([^)]+)\)',(extracted/name).read_text()):
                assert link.startswith('http') or posixpath.normpath(posixpath.join(posixpath.dirname(name),link)) in names,(name,link)
    subprocess.run(['python3','a100/toggle-report.py','toggle1','toggle2'],cwd=tmp,check=True,stdout=subprocess.DEVNULL)
    assert (Path(tmp)/'a100/toggle.csv').read_bytes()==Path('a100/toggle.csv').read_bytes()
Path('ROUND2-SHA256SUMS').write_text(f'{sha(out)}  {out}\n')
print(len(files),'files',Path('ROUND2-SHA256SUMS').read_text(),end='')
