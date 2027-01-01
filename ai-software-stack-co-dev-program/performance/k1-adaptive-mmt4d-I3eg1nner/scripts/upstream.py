"""Prepare a reviewable V7 patch with upstream regression cases. Never edit the checkout."""
import difflib,os,subprocess as sp,tarfile,io
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
base='00a592aedc74943edfd7e22deaebedfcbeddd6f2'
root=Path('build/src-v72');root.mkdir(exist_ok=False)
with tarfile.open(fileobj=io.BytesIO(sp.check_output(['git','-C','spine-kernel','archive',base]))) as t:t.extractall(root,filter='data')
src='src/ime1/inner-kernel/spe_mmt4d_quantize_x8x8_dequant_inner_kernel.h'
test='tests/include/mmt4d_dequant_v2_test.h'
old={p:(root/p).read_text() for p in (src,test)}
sp.run(['git','apply','-'],input=Path('patches/v7.patch').read_bytes(),cwd=root,check=True)
text=(root/src).read_text()
def replace(s,a,b):
    if s.count(a)!=1:raise ValueError(a)
    return s.replace(a,b)
text=replace(text,'        "li t0, 1\\n\\t"\n        "bne %[mr], t0, 6f', '''        // IME1 computes four rows per A register. The first four rows need only
        // the first 32 bytes of each 64-byte packed tile. Each pair v16:v17,
        // v18:v19, v20:v21, v22:v23 accumulates four adjacent columns.
        // Keep the single-row path separate to minimize decode latency.
        "li t0, 1\\\\n\\\\t"\n        "bne %[mr], t0, 6f'''.replace('\\\\','\\'))
text=replace(text,'        "6:\\n\\t"\n        "li t0, 4', '        "6:\\n\\t"\n        // Two to four rows: keep accumulators live until the last valid store.\n        "li t0, 4')
text=replace(text,'        "L_v6_extract%=:', '        // Within each register the low and high halves hold consecutive rows.\n        "L_v6_extract%=:')
text=text.replace('L_v6_', 'L_dq4_')
start=text.index('        // IME1 computes four rows')
end=text.index('\n}',start)
text=text[:start]+text[start:end].replace('","v','", "v')+text[end:]
segment=text[start:end]
for num,name in enumerate(('tail','extract','scaled','clip','multi','done','rem','loop'),2):
    label='L_dq1_'+name+'%='
    segment=replace(segment,f'"{num}:',f'"{label}:')
    segment=segment.replace(f' {num}f\\n',f' {label}\\n').replace(f' {num}b\\n',f' {label}\\n')
text=text[:start]+segment+text[end:]
(root/src).write_text(text)
a=old[test];a=replace(a,'std::array<std::array<int64_t, 3>, 4>', 'std::array<std::array<int64_t, 3>, 9>')
a=replace(a,'{ MB + 3, NB + 5, 2 * KB + 1 } }','''{ MB + 3, NB + 5, 2 * KB + 1 },
           { 2, NB + 1, 4 * KB }, { 3, NB - 1, 4 * KB + 1 }, { 4, NB, 7 * KB },
           { MB + 1, NB + 3, 8 * KB }, { MB + 4, NB + 1, 8 * KB + 1 } }''')
(root/test).write_text(a)
patch=''.join(''.join(difflib.unified_diff(old[p].splitlines(True),(root/p).read_text().splitlines(True),'a/'+p,'b/'+p)) for p in old)
Path('patches/v72.patch').write_text(patch)
