"""Generate V72g: V72f refactored per the upstream review (spacemit-com/spine-kernel#18).

Source-level change only:
  * the two identical K accumulation loops become one parameterised macro,
  * the per-row select / postprocess sequences become parameterised macros,
  * the assembly strings follow the column layout of the existing IME1 macros,
  * two test shapes are added (M=1 and M=5 with N=15, K=41).
The generated machine code must stay byte-identical to the measured revision;
scripts/text-check.sh compares the .text of formal-v7 and formal-v72g afterwards.
"""
import difflib,hashlib,io,os,shutil,subprocess as sp,tarfile,tempfile
from collections import Counter
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
base='00a592aedc74943edfd7e22deaebedfcbeddd6f2'
ASM='src/ime1/micro-kernel/spe_mmt4d_quantize_x8x8_asm.h'
DQ='src/ime1/inner-kernel/spe_mmt4d_quantize_x8x8_dequant_inner_kernel.h'
TEST='tests/include/mmt4d_dequant_v2_test.h'
def archive(dest):
    with tarfile.open(fileobj=io.BytesIO(sp.check_output(['git','-C','spine-kernel','archive',base]))) as t:
        t.extractall(dest,filter='data')
root=Path('build/src-v72g')
if root.exists():shutil.rmtree(root)
root.mkdir();archive(root)
sp.run(['git','apply','--whitespace=error','-'],cwd=root,input=Path('patches/v72f.patch').read_bytes(),check=True)
with tempfile.TemporaryDirectory(dir='build') as d:
    archive(d);pristine={f:(Path(d)/f).read_text() for f in (ASM,DQ,TEST)}

# ------------------------------------------------------------------ column layout
# Macro body lines: `\n\t` starts at source column 74 and the continuation backslash sits
# where the existing macros put it; operands start at column 17 of the assembled text.
src=pristine[ASM].split('\n')
BACK=Counter(l.rindex('\\') for l in src[72:330] if l.rstrip().endswith('\\') and '\\n\\t' in l).most_common(1)[0][0]
NT=74
def ml(*segs):
    """Macro body line from segments: ('lit', text) | ('alias', NAME) | ('par', name) -> #name | ('reg', name) -> name.
    Adjacent literals are merged; the padding spaces and `\n\t` continue the last literal."""
    merged=[]
    for kind,val in segs:
        if kind=='lit' and merged and merged[-1][0]=='lit':merged[-1]=('lit',merged[-1][1]+val)
        else:merged.append((kind,val))
    out='    ';prev=None
    for kind,val in merged:
        tok={'lit':f'"{val}"','alias':val,'par':f'#{val}','reg':val}[kind]
        if prev is not None:out+=' '
        out+=tok;prev=tok
    if out.endswith('"'):
        pad=NT-len(out)+1;out=out[:-1]+' '*max(pad,0)+'\\n\\t"'   # the escape continues the literal
    else:pad=NT-len(out)-1;out+='"'+' '*max(pad,0)+'\\n\\t"'                       # escape opens a new literal
    out+=' '*max(1,BACK-len(out))+'\\'
    return out
def dfl(name):
    """`#define NAME(args)` line with the continuation backslash at the common column."""
    line='#define '+name;return line+' '*max(1,BACK-len(line))+'\\'
def op17(mnem):return ('lit',(mnem+' '*17)[:17])
def ik(mnem,ops):
    """Inner-kernel literal: operands at column 21, text padded to 54 (IMЕ1 example layout)."""
    return '        "'+((mnem+' '*21)[:21]+ops).ljust(54)+'\\n\\t"'
def ikl(text):return '        "'+(text+':').ljust(54)+'\\n\\t"'
def iks(mnem,*segs):
    """Inner-kernel line mixing register alias tokens and literal operands; the padding keeps
    the expanded text 54 columns wide, like the plain literal lines."""
    alias_text={'_SM_OUT':'t2'}
    parts=[];width=21
    for g in segs:
        if g.startswith('_'):parts.append(' '+g+' ');width+=len(alias_text[g])
        else:parts.append('"'+g+'"');width+=len(g)
    pad=54-width;assert pad>=0,(mnem,segs)
    out='        "'+(mnem+' '*21)[:21]+'"'+''.join(parts)
    return out[:-1]+' '*pad+'\\n\\t"'

# ------------------------------------------------------------------ asm header additions
aliases='''/* Scalar register aliases — small-M paths (mr <= 4) of the M8N16K8 dequant kernel */
#define _SM_A        "t1"    // Packed LHS tile pointer (only the first 32 of 64 bytes are read)
#define _SM_B        "t2"    // Packed RHS tile pointer during the K loop
#define _SM_K        "t3"    // Remaining K8 tiles
#define _SM_STEP     "t4"    // K8 tiles per unrolled iteration (4)
#define _SM_OUT      "t2"    // Output row pointer (the same register as _SM_B, dead after the K loop)
'''
anchor_alias='#define _TMP_VL     "t0"    // Temporary: vsetvli result / loop counter\n'
assert pristine[ASM].count(anchor_alias)==1
def ld(a,b):
    """Load one LHS half tile and one RHS tile, advance both pointers."""
    return [ml(op17('vle8.v'),('lit',a+', ('),('alias','_SM_A'),('lit',')')),
            ml(op17('vl4re8.v'),('lit',b+', ('),('alias','_SM_B'),('lit',')')),
            ml(op17('addi'),('alias','_SM_A'),('lit',', '),('alias','_SM_A'),('lit',', 64')),
            ml(op17('addi'),('alias','_SM_B'),('lit',', '),('alias','_SM_B'),('lit',', 128'))]
def dot(x,y):
    """Four IME1 dot products: the A register x against the four RHS register groups y..y+3."""
    return [ml(op17('smt.vmadot'),('lit',f'v{16+2*i}, {x}, v{int(y[1:])+i}')) for i in range(4)]
body=['// ========== MMT4D QUANTIZE M8N16K8 small-M (mr <= 4) Modular Macros ==========',
      '// Shared by the one-row and two-to-four-row paths of the INT8 -> FP32 dequant',
      '// kernel. Each path instantiates the macros with its own label tag, so the two',
      '// machine-code paths stay separate.',
      '',
      '// COMPUTE: four K8 tiles per iteration. IME1 computes four rows per A register, so',
      '// only the first 32 bytes of each 64-byte packed LHS tile are read. The pairs',
      '// v16:v17, v18:v19, v20:v21 and v22:v23 accumulate four adjacent column groups.',
      '// `tag` prefixes the loop, remainder and extract labels. Like the M8N16K8 macros',
      '// above, these rely on the IME1 vector length of 256 bits (a precondition of the',
      '// IME1 backend): one 128-byte RHS tile fills v0..v3 (vl4re8.v), and each',
      '// accumulator pair holds four rows of four INT32 lanes each, consecutive rows in',
      '// the low and high half of a register.',
      dfl('MMT4D_QUANTIZE_M8N16K8_SMALLM_COMPUTE_S8(tag)'),
      ml(op17('mv'),('alias','_SM_A'),('lit',', '),('alias','_A')),
      ml(op17('mv'),('alias','_SM_B'),('lit',', '),('alias','_B')),
      ml(op17('mv'),('alias','_SM_K'),('lit',', '),('alias','_K')),
      ml(op17('vsetvli'),('alias','_TMP_VL'),('lit',', zero, e32, m8, ta, ma')),
      ml(op17('vmv.v.i'),('lit','v16, 0')),
      ml(op17('vsetvli'),('alias','_TMP_VL'),('lit',', zero, e8, m1, ta, ma')),
      ml(op17('li'),('alias','_SM_STEP'),('lit',', 4')),
      ml(op17('blt'),('alias','_SM_K'),('lit',', '),('alias','_SM_STEP'),('lit',', L_'),('par','tag'),('lit','_rem%='))]
# Label lines that contain the stringized parameter.
def plbl(text):return ml(('lit',text[:text.index('" #tag "')]),('par','tag'),('lit',text[text.index('" #tag "')+8:]+':'))
body+=[plbl('L_" #tag "_loop%=')]
body+=ld('v8','v0')+ld('v9','v4')+dot('v8','v0')+ld('v8','v0')+dot('v9','v4')+ld('v9','v4')+dot('v8','v0')+dot('v9','v4')
body+=[ml(op17('sub'),('alias','_SM_K'),('lit',', '),('alias','_SM_K'),('lit',', '),('alias','_SM_STEP')),
       ml(op17('bge'),('alias','_SM_K'),('lit',', '),('alias','_SM_STEP'),('lit',', L_'),('par','tag'),('lit','_loop%=')),
       plbl('L_" #tag "_rem%='),
       ml(op17('beqz'),('alias','_SM_K'),('lit',', L_'),('par','tag'),('lit','_extract%=')),
       plbl('L_" #tag "_tail%=')]+ld('v8','v0')+dot('v8','v0')+[
       ml(op17('addi'),('alias','_SM_K'),('lit',', '),('alias','_SM_K'),('lit',', -1')),
       ml(op17('bnez'),('alias','_SM_K'),('lit',', L_'),('par','tag'),('lit','_tail%=')),
       plbl('L_" #tag "_extract%='),'',
      '// SELECT_LO / SELECT_HI: move one accumulated row into v0:v1 (e32, m2). The low halves',
      '// of the accumulator pairs hold rows 0 and 2, the high halves rows 1 and 3; r0..r3 name',
      '// the four pairs (v16/v18/v20/v22 for rows 0 and 1, v17/v19/v21/v23 for rows 2 and 3).',
      dfl('MMT4D_QUANTIZE_M8N16K8_SMALLM_SELECT_LO(r0, r1, r2, r3)'),
      ml(op17('vsetvli'),('alias','_TMP_VL'),('lit',', zero, e32, m1, tu, mu')),
      ml(op17('vmv.v.v'),('lit','v0, '),('reg','r0')),
      ml(op17('vmv.v.v'),('lit','v1, '),('reg','r2')),
      ml(op17('vslideup.vi'),('lit','v0, '),('reg','r1'),('lit',', 4')),
      ml(op17('vslideup.vi'),('lit','v1, '),('reg','r3'),('lit',', 4')),'',
      dfl('MMT4D_QUANTIZE_M8N16K8_SMALLM_SELECT_HI(r0, r1, r2, r3)'),
      ml(op17('vsetvli'),('alias','_TMP_VL'),('lit',', zero, e32, m1, tu, mu')),
      ml(op17('vslidedown.vi'),('lit','v0, '),('reg','r0'),('lit',', 4')),
      ml(op17('vslidedown.vi'),('lit','v2, '),('reg','r1'),('lit',', 4')),
      ml(op17('vslideup.vi'),('lit','v0, v2, 4')),
      ml(op17('vslidedown.vi'),('lit','v1, '),('reg','r2'),('lit',', 4')),
      ml(op17('vslidedown.vi'),('lit','v2, '),('reg','r3'),('lit',', 4')),
      ml(op17('vslideup.vi'),('lit','v1, v2, 4')),'',
      '// POSTPROCESS_F32 (one row): column sum, optional row sum (the 4-byte entry `off`),',
      '// scale, optional bias, clip, and the store to `out`. `tmp` and `bias_tmp` are scratch',
      '// vector registers; `row` keeps the two optional-path labels unique per row.',
      dfl('MMT4D_QUANTIZE_M8N16K8_SMALLM_POSTPROCESS_F32(tag, row, off, tmp, bias_tmp, out)'),
      ml(op17('vsetvli'),('alias','_TMP_VL'),('lit',', '),('alias','_NB'),('lit',', e32, m2, tu, mu')),
      ml(op17('vle32.v'),('reg','tmp'),('lit',', ('),('alias','_COLSUM'),('lit',')')),
      ml(op17('vadd.vv'),('lit','v0, v0, '),('reg','tmp')),
      ml(op17('beqz'),('alias','_ROWSUM'),('lit',', L_'),('par','tag'),('lit','_norow'),('par','row'),('lit','%=')),
      ml(op17('lw'),('alias','_TMP_VL'),('lit',', '),('par','off'),('lit','('),('alias','_ROWSUM'),('lit',')')),
      ml(op17('vadd.vx'),('lit','v0, v0, '),('alias','_TMP_VL'))]
def rlbl(tag,n):return ml(('lit',f'L_'),('par',tag),('lit',f'_{n}'),('par','row'),('lit','%=:'))
body+=[rlbl('tag','norow'),
       ml(op17('vfcvt.f.x.v'),('lit','v0, v0')),
       ml(op17('vle32.v'),('reg','tmp'),('lit',', ('),('alias','_SCALE'),('lit',')')),
       ml(op17('vfmul.vv'),('lit','v0, v0, '),('reg','tmp')),
       ml(op17('beqz'),('alias','_BIAS'),('lit',', L_'),('par','tag'),('lit','_nobias'),('par','row'),('lit','%=')),
       ml(op17('vle32.v'),('reg','bias_tmp'),('lit',', ('),('alias','_BIAS'),('lit',')')),
       ml(op17('vfadd.vv'),('lit','v0, v0, '),('reg','bias_tmp')),
       rlbl('tag','nobias'),
       ml(op17('vfmax.vf'),('lit','v0, v0, '),('alias','_FMIN')),
       ml(op17('vfmin.vf'),('lit','v0, v0, '),('alias','_FMAX')),
       ml(op17('vse32.v'),('lit','v0, '),('reg','out'))]
new_asm=pristine[ASM].replace(anchor_alias,anchor_alias+aliases)
anchor_macro='\n\n// TODO implement\n#define MMT4D_QUANTIZE_U8_8x8x16_I'
assert pristine[ASM].count(anchor_macro)==1
new_asm=new_asm.replace(anchor_macro,'\n\n'+'\n'.join(body)+'\n\n// TODO implement\n#define MMT4D_QUANTIZE_U8_8x8x16_I')
(root/ASM).write_text(new_asm)

# ------------------------------------------------------------------ inner-kernel body
dq=(root/DQ).read_text()
start=dq.index('    __asm__ volatile(\n        // IME1 computes four rows per A register.')
tail='        :\n        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k), [nb] "r"(valid_n), [mr] "r"(valid_m),'
end=dq.index(tail)
K='MMT4D_QUANTIZE_M8N16K8_SMALLM_COMPUTE_S8';LO='MMT4D_QUANTIZE_M8N16K8_SMALLM_SELECT_LO';HI='MMT4D_QUANTIZE_M8N16K8_SMALLM_SELECT_HI';PP='MMT4D_QUANTIZE_M8N16K8_SMALLM_POSTPROCESS_F32'
lo0=f'{LO}("v16", "v18", "v20", "v22")';hi0=f'{HI}("v16", "v18", "v20", "v22")'
lo2=f'{LO}("v17", "v19", "v21", "v23")';hi3=f'{HI}("v17", "v19", "v21", "v23")'
new_body='\n'.join(['    __asm__ volatile(',
 '        // IME1 computes four rows per A register. The first four rows need only',
 '        // the first 32 bytes of each 64-byte packed tile. Each pair v16:v17,',
 '        // v18:v19, v20:v21, v22:v23 accumulates four adjacent columns.',
 '        // Keep the single-row path separate to minimize decode latency.',
 '        // Callers pass 1 <= mr <= 8: spe_mmt4d_quantize_v2 returns for m <= 0 and derives',
 '        // mr from std::min(m - mi, mb), so no zero-row tile reaches this kernel.',
 ik('li','t0, 1'),
 ik('bne','%[mr], t0, L_dq1_multi%='),
 f'        {K}(dq1)',
 f'        {lo0}',
 '        // After the row select the accumulators are dead, so the single-row path uses',
 '        // v18 and v20 as scratch and stores straight to %[out]. The two-to-four-row',
 '        // path must keep v16..v23 live, so its rows use v2 and store through _SM_OUT.',
 f'        {PP}(dq1, 0, 0, "v18", "v20", "(%[out])")',
 ik('j','L_dq1_done%='),
 ikl('L_dq1_multi%='),
 '        // Two to four rows: keep accumulators live until the last valid store.',
 ik('li','t0, 4'),
 ik('bgt','%[mr], t0, L_dq4_m8%='),
 f'        {K}(dq4)',
 '        // Within each register the low and high halves hold consecutive rows.',
 iks('mv','_SM_OUT',', %[out]'),
 f'        {lo0}',f'        {PP}(dq4, 0, 0, "v2", "v2", "(" _SM_OUT ")")',
 iks('add','_SM_OUT',', ','_SM_OUT',', %[out_stride1]'),
 f'        {hi0}',f'        {PP}(dq4, 1, 4, "v2", "v2", "(" _SM_OUT ")")',
 ik('li','t0, 2'),ik('beq','%[mr], t0, L_dq4_done%='),
 iks('add','_SM_OUT',', ','_SM_OUT',', %[out_stride1]'),
 f'        {lo2}',f'        {PP}(dq4, 2, 8, "v2", "v2", "(" _SM_OUT ")")',
 ik('li','t0, 3'),ik('beq','%[mr], t0, L_dq4_done%='),
 iks('add','_SM_OUT',', ','_SM_OUT',', %[out_stride1]'),
 f'        {hi3}',f'        {PP}(dq4, 3, 12, "v2", "v2", "(" _SM_OUT ")")',
 ikl('L_dq4_done%='),
 ik('j','L_dq1_done%='),
 '        "L_dq4_m8%=:\\n\\t" MMT4D_QUANTIZE_M8N16K8_PREPROCESS MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8',
 '            MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32 MMT4D_QUANTIZE_M8N16K8_STORE_F32 "L_dq1_done%=:\\n\\t"'])+'\n'
(root/DQ).write_text(dq[:start]+new_body+dq[end:])

# ------------------------------------------------------------------ test shapes
t=(root/TEST).read_text()
old='             { MB + 4, NB + 1, 8 * KB + 1 } }'
assert t.count(old)==1 and t.count('std::array<std::array<int64_t, 3>, 9>')==1
t=t.replace(old,'''             { MB + 4, NB + 1, 8 * KB + 1 },
             // Four unrolled depth tiles followed by a nonempty remainder (IME1: K = 41 is
             // six K8 tiles). One row takes the single-row path, five rows the M8 path.
             { 1, 15, 41 },
             { 5, 15, 41 } }''').replace('std::array<std::array<int64_t, 3>, 9>','std::array<std::array<int64_t, 3>, 11>')
(root/TEST).write_text(t)

# ------------------------------------------------------------------ clang-format (CI hook version)
cf=Path('build/cf-venv/bin/clang-format')
assert cf.exists() and sp.run([str(cf),'--version'],capture_output=True,text=True).stdout.strip().endswith('19.1.6')
sp.run([str(cf),'-i','--style=file:'+str(root/'.clang-format'),str(root/DQ),str(root/TEST)],check=True)
for f in (ASM,DQ,TEST):  # every touched file must already satisfy the hook
    assert (root/f).read_bytes()==sp.run([str(cf),'--style=file:'+str(root/'.clang-format'),str(root/f)],capture_output=True).stdout,f

# ------------------------------------------------------------------ patch + replay
patch=''.join(''.join(difflib.unified_diff(pristine[f].splitlines(True),(root/f).read_text().splitlines(True),'a/'+f,'b/'+f)) for f in (ASM,DQ,TEST))
Path('patches/v72g.patch').write_text(patch)
with tempfile.TemporaryDirectory(dir='build') as d:
    archive(d);sp.run(['git','apply','--whitespace=error','-'],cwd=d,input=patch.encode(),check=True)
    for f in (ASM,DQ,TEST):assert (Path(d)/f).read_bytes()==(root/f).read_bytes(),f
print('v72g.patch',hashlib.sha256(patch.encode()).hexdigest(),len(patch.splitlines()),'lines; replay OK; tree',root.absolute())
