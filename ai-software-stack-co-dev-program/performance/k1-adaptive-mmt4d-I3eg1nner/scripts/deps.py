from pathlib import Path
import hashlib, subprocess, concurrent.futures
root=Path(__file__).resolve().parents[1]
d=root/'build'/'deps'
d.mkdir(parents=True,exist_ok=True)
def get(line):
    name,urls,sha=line.split(';')
    if name not in ['googletest','spine_tensor_types','spine_runtime_riscv64']:return
    archive=d/(name+('.zip' if name=='googletest' else '.tar.gz'))
    for url in reversed(urls.split('|')):
        if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest()!=sha:
            subprocess.run(['curl','-fsSL','--max-time','250','--retry','2','-o',str(archive),url])
        if archive.exists() and hashlib.sha256(archive.read_bytes()).hexdigest()==sha: break
    else: raise ValueError(name)
    (d/name).mkdir(exist_ok=True)
    subprocess.run(['tar','xf',str(archive),'-C',str(d/name),'--strip-components','1'],check=True)
    print(name,sha,flush=True)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    list(pool.map(get,(root/'spine-kernel/cmake/deps.txt').read_text().splitlines()[1:]))
