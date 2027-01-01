"""Create an isolated, reproducible source directory for a candidate."""
import difflib,os,subprocess as sp,sys,re,importlib,tarfile,io
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
v=sys.argv[1]
assert re.fullmatch('v[0-9]+',v)
root=Path('build')/('src-'+v)
root.mkdir(exist_ok=False)
src='src/ime1/inner-kernel/spe_mmt4d_quantize_x8x8_dequant_inner_kernel.h'
archive=sp.check_output(['git','-C','spine-kernel','archive','00a592aedc74943edfd7e22deaebedfcbeddd6f2'])
with tarfile.open(fileobj=io.BytesIO(archive)) as t:t.extractall(root,filter='data')
header=root/src
before=header.read_text()
def apply(tag):
    sp.run(['git','apply','-'],cwd=root,input=Path('patches',tag+'.patch').read_bytes(),check=True)
patch=Path('patches',v+'.patch')
if patch.exists():apply(v)
elif v!='v0':
    apply('v4')
    after=importlib.import_module(v).transform(header.read_text())
    assert after!=header.read_text()
    header.write_text(after)
    patch.write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/'+src,'b/'+src)))
print(root.absolute())
