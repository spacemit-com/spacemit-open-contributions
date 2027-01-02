#!/usr/bin/env python3
"""Generate fused outer-loop variants derived from the extracted official Ime2 inline-asm body.

Modes:
  fused       : E1 outer 49x16 tile loop + per-call prologue hoisted; official per-tile body verbatim.
  fused_m16   : E1 + M=16-only store path (drop LT store block/branch, t4 store count, srli).
  fused_kc16  : fused_m16 + fixed kc=16 compute path (preload + 3x loop body + tail4, no kc branches)
                + non-null bias path (caller guarantees bias != null).
Arithmetic order, packed layout, epilogue semantics are inherited verbatim from official compiled asm.
"""
from pathlib import Path
import re, sys

REPO = Path('/home/user/Doubao/chats/38462875178598402/official-spine-kernel')
KDIR = REPO / 'benchmarks/kernels'

def parse(epi):
    tag = 'ADD' if epi == 'add' else 'HP'
    src = KDIR / f'self_mmt4d_f16_official_micro_extract_{epi}.s'
    lines = src.read_text().splitlines()
    # body from first vsetvli e32,m8 through END label inclusive
    start = next(i for i,l in enumerate(lines) if 'vsetvli' in l and 'e32, m8' in l)
    end = next(i for i,l in enumerate(lines) if re.search(r'EXP_%s_END\d+:' % tag, l))
    body = lines[start:end+1]
    return tag, body

def drop_m16_branch(body, tag):
    # Remove bnez t2, STORE_M16 + LT block + STORE_M16 label + END label; keep M16 store block.
    m_store_b = next(i for i,l in enumerate(body) if re.search(r'bnez\s+t2,\s*EXP_%s_STORE_M16\d+' % tag, l))
    m_store_lbl = next(i for i,l in enumerate(body) if re.search(r'EXP_%s_STORE_M16\d+:' % tag, l))
    m_end = next(i for i,l in enumerate(body) if re.search(r'EXP_%s_END\d+:' % tag, l))
    m16_block = body[m_store_lbl+1:m_end]
    new = body[:m_store_b] + m16_block
    return new

def drop_srli_t4(body):
    out=[]
    for l in body:
        s=l.strip()
        if re.match(r'srli\s+t2,\s*t4,\s*4', s):
            continue
        out.append(l)
    return out


def drop_dup_ep_vsetvli(body, tag):
    # Keep one vsetvli per VL/element-width setup in POST (N=32 full tile).
    out=[]
    seen_a0_e32=False
    seen_a0_e16=False
    for l in body:
        st=l.strip()
        if tag == 'ADD' and st == 'vsetvli            t0, a0, e32, m1':
            if not seen_a0_e32:
                seen_a0_e32=True
                continue  # previous vsetvli t0,zero,e32,m1 already sets VL=VLMAX=32
        if tag == 'HP' and st == 'vsetvli            t0, a0, e16, mf2':
            if seen_a0_e16:
                continue  # previous identical vsetvli e16,mf2 already active
            seen_a0_e16 = True
        out.append(l)
    return out

def make_kc16(body, tag):
    # body already m16-only; locate boundaries by textual markers
    lines=body
    # strip labels / branch prefix: find setup prefix up to srli t2,a7,2
    idx_srli = next(i for i,l in enumerate(lines) if re.match(r'\s*srli\s+t2,\s*a7,\s*2', l))
    prefix = lines[:idx_srli]
    idx_pre_start = next(i for i,l in enumerate(lines) if i>idx_srli and 'vle16.v' in l)
    idx_t2dec1 = next(i for i,l in enumerate(lines) if i>idx_pre_start and 'addi               t2, t2, -1' in l)
    preload = lines[idx_pre_start:idx_t2dec1]
    idx_loop_lbl = next(i for i,l in enumerate(lines) if re.search(r'EXP_%s_LOOP_KC4\d+:' % tag, l))
    idx_loop_end = next(i for i,l in enumerate(lines) if i>idx_loop_lbl and 'addi               t2, t2, -1' in l)
    loop_body = lines[idx_loop_lbl+1:idx_loop_end]
    idx_tail4_lbl = next(i for i,l in enumerate(lines) if re.search(r'EXP_%s_TAIL_KC4\d+:' % tag, l) and i>idx_loop_end)
    idx_tail1_lbl = next(i for i,l in enumerate(lines) if re.search(r'EXP_%s_TAIL_KC1\d+:' % tag, l) and i>idx_tail4_lbl)
    tail4 = lines[idx_tail4_lbl+1:idx_tail1_lbl]
    # epilogue after tail1: start at POST_PROCESS label
    idx_post_lbl = next(i for i,l in enumerate(lines) if re.search(r'EXP_%s_POST_PROCESS\d+:' % tag, l) and i>idx_tail1_lbl)
    epi = lines[idx_post_lbl+1:]
    # drop bias null branch and CLIP label (bias guaranteed non-null by caller)
    epi2=[]
    for l in epi:
        s=l.strip()
        if re.match(r'beq\s+a3,\s*zero,\s*EXP_%s_CLIP\d+' % tag, s):
            continue
        if re.search(r'EXP_%s_CLIP\d+:' % tag, l):
            continue
        epi2.append(l)
    out = prefix + preload + loop_body*3 + tail4 + epi2
    return out


def make_kc16_unrolled(body, tag):
    # Fully unrolled fixed kc=16 tile: prefix + preload + 3x 4-kc loop body + tail4 + epilogue.
    lines = body
    idx_srli = next(i for i,l in enumerate(lines) if re.match(r'\s*srli\s+t2,\s*a7,\s*2', l))
    prefix = [l for l in lines[:idx_srli]]
    idx_pre_start = next(i for i,l in enumerate(lines) if i>idx_srli and 'vle16.v' in l)
    idx_t2dec1 = next(i for i,l in enumerate(lines) if i>idx_pre_start and 'addi               t2, t2, -1' in l)
    preload = lines[idx_pre_start:idx_t2dec1]
    idx_loop_lbl = next(i for i,l in enumerate(lines) if re.search(r'EXP_%s_LOOP_KC4\d+:' % tag, l))
    idx_loop_end = next(i for i,l in enumerate(lines) if i>idx_loop_lbl and 'addi               t2, t2, -1' in l)
    loop_body = lines[idx_loop_lbl+1:idx_loop_end]
    # drop loop control instructions inside loop_body if any (none expected)
    idx_tail4_lbl = next(i for i,l in enumerate(lines) if re.search(r'EXP_%s_TAIL_KC4\d+:' % tag, l) and i>idx_loop_end)
    idx_tail1_lbl = next(i for i,l in enumerate(lines) if re.search(r'EXP_%s_TAIL_KC1\d+:' % tag, l) and i>idx_tail4_lbl)
    tail4 = lines[idx_tail4_lbl+1:idx_tail1_lbl]
    idx_post_lbl = next(i for i,l in enumerate(lines) if re.search(r'EXP_%s_POST_PROCESS\d+:' % tag, l) and i>idx_tail1_lbl)
    epi = lines[idx_post_lbl:]
    return prefix + preload + loop_body*3 + tail4 + epi

def emit(tag, epi, body, fname, sym):
    biastag = 'ADD' if epi=='add' else 'HP'
    bias_step = 128 if epi=='add' else 64
    txt=[]
    txt.append('# SPDX-License-Identifier: MIT')
    txt.append(f'# Generated from official src/ime2/spe_mmt4d_v2.cc compiled inline-asm ({biastag}, GCC 11.2 K3 flags).')
    txt.append('# Official per-tile instruction sequence is preserved verbatim; only the outer 49x16 tile loop')
    txt.append('# (fixed M=784, N=512, K=128, MB=16, NB=32, KB=8) and its prologue/pointer updates are fused.')
    txt.append('    .text')
    txt.append(f'    .globl {sym}')
    txt.append(f'    .type {sym}, @function')
    txt.append(f'{sym}:')
    txt.append('    addi sp, sp, -128')
    for i in range(12):
        txt.append(f'    sd s{i}, {i*8}(sp)')
    txt.append('    sd a1, 96(sp)')   # B base
    txt.append('    sd a2, 104(sp)')  # bias base
    txt.append('    mv s0, a0')        # A row base
    txt.append('    mv s6, a3')        # C current tile ptr
    txt.append('    mv s8, a4')        # cs bytes
    txt.append('    fmv.h fa4, fa1')   # hi (max) -> official fa4 used by vfmin
    txt.append('    fmv.h fa5, fa0')   # lo (min) -> official fa5 used by vfmax
    txt.append('    li a0, 32')
    txt.append('    li a7, 16')
    txt.append('    li t4, 16')
    txt.append('    li s10, 49')
    txt.append(f'{sym}_M_LOOP:')
    txt.append('    ld s5, 96(sp)')
    txt.append('    ld s7, 104(sp)')
    txt.append('    li s9, 16')
    txt.append(f'{sym}_N_LOOP:')
    txt.append('    mv t6, s0')
    txt.append('    mv a4, s5')
    txt.append('    mv a3, s7')
    txt.append('    mv t1, s6')
    txt.append('    mv t5, s8')
    txt.extend(body)
    txt.append('    addi s6, s6, 64')
    txt.append('    li t3, 8192')
    txt.append('    add s5, s5, t3')
    txt.append(f'    addi s7, s7, {bias_step}')
    txt.append('    addi s9, s9, -1')
    txt.append(f'    bnez s9, {sym}_N_LOOP')
    txt.append('    li t3, 15360')
    txt.append('    add s6, s6, t3')
    txt.append('    li t3, 4096')
    txt.append('    add s0, s0, t3')
    txt.append('    addi s10, s10, -1')
    txt.append(f'    bnez s10, {sym}_M_LOOP')
    for i in range(12):
        txt.append(f'    ld s{i}, {i*8}(sp)')
    txt.append('    addi sp, sp, 128')
    txt.append('    ret')
    txt.append(f'    .size {sym}, .-{sym}')
    (KDIR / fname).write_text('\n'.join(txt)+'\n')
    print('wrote', fname, len(txt), 'lines')

for epi in ['add','hp']:
    tag, body = parse(epi)
    # E1
    emit(tag, epi, body, f'self_mmt4d_f16_official_micro_fused_{epi}.s',
         f'p2b_m16n32_official_micro_fused_{epi}')
    # E2
    body_e2 = drop_srli_t4(drop_m16_branch(body, tag))
    emit(tag, epi, body_e2, f'self_mmt4d_f16_official_micro_fused_m16_{epi}.s',
         f'p2b_m16n32_official_micro_fused_m16_{epi}')
    # E3
    body_e3 = make_kc16(body_e2, tag)
    emit(tag, epi, body_e3, f'self_mmt4d_f16_official_micro_fused_kc16_{epi}.s',
         f'p2b_m16n32_official_micro_fused_kc16_{epi}')
    # E4: E2 + remove duplicate epilogue vsetvli (single-factor epilogue change)
    body_e4 = drop_dup_ep_vsetvli(body_e2, tag)
    emit(tag, epi, body_e4, f'self_mmt4d_f16_official_micro_fused_ep_{epi}.s',
         f'p2b_m16n32_official_micro_fused_ep_{epi}')
    # E5: E4 + fixed kc=16 fully unrolled tile (no K loop branches / K-tail check)
    body_e5 = make_kc16_unrolled(body_e4, tag)
    emit(tag, epi, body_e5, f'self_mmt4d_f16_official_micro_fused_ep_unroll_{epi}.s',
         f'p2b_m16n32_official_micro_fused_ep_unroll_{epi}')
    # E6: E5 + outer-loop pointer/constant cleanup (remove 2 redundant pointer mvs,
    # hoist li 8192 out of N loop; identical per-tile arithmetic/load order)
    f5 = (KDIR / f'self_mmt4d_f16_official_micro_fused_ep_unroll_{epi}.s').read_text()
    f6 = f5.replace('official_micro_fused_ep_unroll', 'official_micro_fused_ep_unroll_ptrs')
    f6 = f6.replace('    mv s8, a4\n', '    mv s8, a4\n    li s11, 8192\n    li t3, 15360\n    li a5, 4096\n', 1)
    f6 = f6.replace('''    mv t6, s0
    mv a4, s5
    mv a3, s7
    mv t1, s6
    mv t5, s8
''', '    mv a3, s7\n    mv t1, s6\n    mv t5, s8\n', 1)
    import re as _re
    f6 = _re.sub(r'\taddi\s+a1,\s*t6,\s*0\s*\n\taddi\s+a2,\s*t6,\s*8\*8\*2\s*\n\taddi\s+s1,\s*a4,\s*0\s*\n\taddi\s+s2,\s*a4,\s*8\*8\*2\s*\n\taddi\s+s3,\s*a4,\s*8\*8\*4\s*\n\taddi\s+s4,\s*a4,\s*8\*8\*6\s*\n',
                  '\taddi               a1, s0, 0                        \n\taddi               a2, s0, 8*8*2                    \n\taddi               s1, s5, 0                        \n\taddi               s2, s5, 8*8*2                    \n\taddi               s3, s5, 8*8*4                    \n\taddi               s4, s5, 8*8*6                    \n', f6, count=1)
    f6 = f6.replace('    li t3, 8192\n    add s5, s5, t3\n', '    add s5, s5, s11\n', 1)
    f6 = f6.replace('    li t3, 15360\n    add s6, s6, t3\n', '    add s6, s6, t3\n', 1)
    f6 = f6.replace('    li t3, 4096\n    add s0, s0, t3\n', '    add s0, s0, a5\n', 1)
    (KDIR / f'self_mmt4d_f16_official_micro_fused_ep_unroll_ptrs_{epi}.s').write_text(f6)
    print('wrote E6', epi)
    # E7 (experiment, assumes bias != null): prefetch bias into v0 right after
    # the pack instruction that releases v0, hiding bias load behind pack/convert.
    f7 = f6.replace('official_micro_fused_ep_unroll_ptrs', 'official_micro_fused_ep_unroll_ptrs_biaspre')
    import re as _re2
    f7 = _re2.sub(r'^\tbeq\s+a3,\s*zero,\s*EXP_%s_(CLIP|MINMAX)\d+.*\n' % tag, '', f7, flags=_re2.M)
    f7 = _re2.sub(r'^\tEXP_%s_(CLIP|MINMAX)\d+:.*\n' % tag, '', f7, flags=_re2.M)
    if epi == 'add':
        f7 = _re2.sub(r'^\tvle32\.v\s+v0,\s*\(a3\)\s*\n', '', f7, flags=_re2.M)
        f7 = _re2.sub(r'^(\tsmt\.vpack\.vv\s+v16,\s+v0,\s+v2,\s+3[^\n]*\n)', r'\1\tvle32.v            v0, (a3)\n', f7, count=1, flags=_re2.M)
    else:
        f7 = _re2.sub(r'^\tvle16\.v\s+v0,\s*\(a3\)\s*\n', '', f7, flags=_re2.M)
        f7 = _re2.sub(r'^(\tsmt\.vpack\.vv\s+v30,\s+v13,\s+v15,\s+3[^\n]*\n)', r'\1\tvle16.v            v0, (a3)\n', f7, count=1, flags=_re2.M)
    (KDIR / f'self_mmt4d_f16_official_micro_fused_ep_unroll_ptrs_biaspre_{epi}.s').write_text(f7)
    print('wrote E7', epi)
    # E8: E7 + null-bias safety via entry tail-jump to E6 (per-tile guarded fallback).
    f8 = f7.replace('official_micro_fused_ep_unroll_ptrs_biaspre', 'official_shortk_biaspre')
    f8 = f8.replace(f'p2b_m16n32_official_shortk_biaspre_{epi}:\n',
                    f'p2b_m16n32_official_shortk_biaspre_{epi}:\n    beqz a2, p2b_m16n32_official_micro_fused_ep_unroll_ptrs_{epi}\n', 1)
    (KDIR / f'self_mmt4d_f16_official_shortk_biaspre_{epi}.s').write_text(f8)
    print('wrote E8', epi)
