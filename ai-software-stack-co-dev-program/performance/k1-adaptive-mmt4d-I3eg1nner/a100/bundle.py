from pathlib import Path
import os,zipfile,hashlib,subprocess,tempfile
os.chdir(Path(__file__).resolve().parents[1])
files=sorted(p for p in Path('a100').iterdir() if p.is_file() and not p.name.startswith('.'))
files+=list(map(Path,['scripts/a100-build.py','patches/v72.patch','build/src-v72/LICENSE','build/deps/googletest/LICENSE']))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
out=Path('k3-a100-rsi.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p)
    z.writestr('SHA256SUMS',''.join(f'{sha(p)}  {p}\n' for p in files))
with tempfile.TemporaryDirectory(dir='build') as tmp,zipfile.ZipFile(out) as z:
    z.extractall(tmp)
    subprocess.run(['python3','a100/report.py'],cwd=tmp,check=True)
    subprocess.run(['shasum','-a','256','-c','SHA256SUMS'],cwd=tmp,check=True,stdout=subprocess.DEVNULL)
Path('A100-RSI-SHA256SUMS').write_text(f'{sha(out)}  {out}\n')
print(len(files),'files verified',sha(out))
