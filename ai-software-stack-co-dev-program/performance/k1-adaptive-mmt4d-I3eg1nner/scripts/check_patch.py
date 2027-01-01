"""Check the public patch against an isolated upstream archive and staged inputs."""
import io,os,tarfile,subprocess as sp,tempfile
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
base='00a592aedc74943edfd7e22deaebedfcbeddd6f2'
with tempfile.TemporaryDirectory(dir='build') as d:
    root=Path(d)
    with tarfile.open(fileobj=io.BytesIO(sp.check_output(['git','-C','spine-kernel','archive',base]))) as t:
        t.extractall(root,filter='data')
    patch=Path('patches/v72.patch').read_bytes()
    sp.run(['git','apply','--whitespace=error','-'],cwd=d,input=patch,check=True)
    files=[p.relative_to(root) for p in root.rglob('*') if p.is_file()]
    for p in files:
        if (root/p).read_bytes()!=(Path('build/src-v72')/p).read_bytes():raise ValueError(p)
    print('PATCH REPLAY PASSED:',len(files),'files')
