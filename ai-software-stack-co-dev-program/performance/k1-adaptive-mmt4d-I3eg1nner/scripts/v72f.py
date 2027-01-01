"""Produce patches/v72f.patch: V72 with its two files passed through clang-format 19.1.6,
which is what the upstream pre-commit hook runs (mirrors-clang-format rev v19.1.6).
Only whitespace/line-wrapping may change; the script proves that by comparing the
files with all whitespace removed and by the .text check done after building."""
import io,os,re,subprocess as sp,tarfile,tempfile,shutil,hashlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
base='00a592aedc74943edfd7e22deaebedfcbeddd6f2'
files=['src/ime1/inner-kernel/spe_mmt4d_quantize_x8x8_dequant_inner_kernel.h','tests/include/mmt4d_dequant_v2_test.h']
clang_format=Path('build/cf-venv/bin/clang-format')
assert clang_format.exists(),'install clang-format 19.1.6 into build/cf-venv first'
assert sp.run([str(clang_format),'--version'],capture_output=True,text=True).stdout.strip().endswith('19.1.6')
root=Path('build/src-v72f')
if root.exists():shutil.rmtree(root)
root.mkdir()
with tarfile.open(fileobj=io.BytesIO(sp.check_output(['git','-C','spine-kernel','archive',base]))) as t:
    t.extractall(root,filter='data')
before={f:(root/f).read_text() for f in files}
sp.run(['git','apply','--whitespace=error','-'],cwd=root,input=Path('patches/v72.patch').read_bytes(),check=True)
v72={f:(root/f).read_text() for f in files}
# Upstream tree must be clang-format clean already, otherwise the hook would flag untouched lines.
for f in files:
    pristine=sp.check_output(['git','-C','spine-kernel','show',f'{base}:{f}'])
    assert pristine==sp.run([str(clang_format),'--style=file:'+str(root/'.clang-format'),'-'],input=pristine,capture_output=True).stdout, f'{f}: upstream file is not clang-format clean'
sp.run([str(clang_format),'-i','--style=file:'+str(root/'.clang-format'),*[str(root/f) for f in files]],check=True)
for f in files:
    fmt=(root/f).read_text()
    assert re.sub(r'\s+','',fmt)==re.sub(r'\s+','',v72[f]), f'{f}: clang-format changed more than whitespace'
    assert fmt!=v72[f], f'{f}: expected a formatting change'
    # The asm string literals are concatenated by the preprocessor; whitespace between them is free.
    assert re.findall(r'"(?:[^"\\]|\\.)*"',fmt)==re.findall(r'"(?:[^"\\]|\\.)*"',v72[f]), f'{f}: string literal content changed'
# Unified diff in the same a/ b/ form as v72.patch (git apply compatible).
with tempfile.TemporaryDirectory(dir='build') as d:
    for f in files:
        (Path(d)/f).parent.mkdir(parents=True,exist_ok=True);(Path(d)/f).write_text(before[f])
    sp.run(['git','init','-q',d],check=True)
    sp.run(['git','-C',d,'add','-A'],check=True)
    sp.run(['git','-C',d,'-c','user.name=x','-c','user.email=x@x','commit','-q','-m','base'],check=True)
    for f in files:(Path(d)/f).write_text((root/f).read_text())
    sp.run(['git','-C',d,'add','-A'],check=True)
    text=sp.check_output(['git','-C',d,'diff','--cached','--no-color']).decode()
    assert text.count('diff --git ')==2
Path('patches/v72f.patch').write_text(text)
# Replay on a pristine archive and compare with the staged tree.
with tempfile.TemporaryDirectory(dir='build') as d:
    with tarfile.open(fileobj=io.BytesIO(sp.check_output(['git','-C','spine-kernel','archive',base]))) as t:
        t.extractall(d,filter='data')
    sp.run(['git','apply','--whitespace=error','-'],cwd=d,input=text.encode(),check=True)
    for f in files:
        assert (Path(d)/f).read_bytes()==(root/f).read_bytes(),f
    sp.run(['git','apply','--check','-R',str(Path('patches/v72f.patch').resolve())],cwd=d,check=True)
print('v72f.patch',hashlib.sha256(text.encode()).hexdigest(),len(text.splitlines()),'lines; whitespace-only vs v72; replay OK')
print('tree',root.absolute())
