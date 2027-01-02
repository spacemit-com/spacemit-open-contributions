# SPDX-License-Identifier: MIT
# self_mmt4d_f16_m8n8_atom.s — fp16 IME2 8x8x128 专用单 8x8 原子内核。
# 仅支持 M=N=8、K%8=0；A8/B8 紧凑 pack，每个 kc 均为 128B 步长。
# 调用约定：void p2b_m8n8_atom(size_t m, size_t n, size_t kc,
#                         const void* a, const void* b, void* c, size_t cs)

.text
.option push
.option arch, +v

.macro S8_STORE_PAIR src, done_label
        vsetvli t0, a1, e32, m1, tu, mu
        vsetvli t0, a1, e16, mf2, tu, mu
        vfncvt.f.f.w v16, \src
        vse16.v v16, (a5)
        add     a5, a5, a6
        addi    a0, a0, -1
        blez    a0, \done_label

        vsetvli t0, zero, e32, m1, tu, mu
        vslidedown.vi v18, \src, 16
        vsetvli t0, a1, e16, mf2, tu, mu
        vfncvt.f.f.w v16, v18
        vse16.v v16, (a5)
        add     a5, a5, a6
        addi    a0, a0, -1
        blez    a0, \done_label
.endm

.macro S8C4_LOAD regA, regB
        vsetvli t0, zero, e16, m4, tu, mu
        vl4re16.v \regA, (a3)
        addi    a3, a3, 512
        vl4re16.v \regB, (a4)
        addi    a4, a4, 512
        vsetvli t0, zero, e16, m1, tu, mu
.endm

.globl p2b_m8n8_atom
p2b_m8n8_atom:
    vsetvli t0, zero, e32, m8, tu, mu
    vxor.vv v16, v16, v16
    vxor.vv v24, v24, v24
    vsetvli t0, zero, e16, m1, tu, mu

    srli    t2, a2, 2
    li      t3, 0
    beqz    t2, .Lm8n8_atom_tail

    S8C4_LOAD v0, v8

.Lm8n8_atom_group:
    addi    t4, t2, -1
    beqz    t4, .Lm8n8_atom_compute
    beqz    t3, .Lm8n8_atom_load_even

    # 当前组在 v4/v12；预取的下一组写入 v0/v8。
    S8C4_LOAD v0, v8
    j       .Lm8n8_atom_compute

.Lm8n8_atom_load_even:
    # 当前组在 v0/v8；预取的下一组写入 v4/v12。
    S8C4_LOAD v4, v12

.Lm8n8_atom_compute:
    beqz    t3, .Lm8n8_atom_compute_even

    smt.vfwmadot v16, v4, v12
    smt.vfwmadot v16, v5, v13
    smt.vfwmadot v16, v6, v14
    smt.vfwmadot v16, v7, v15
    j       .Lm8n8_atom_after

.Lm8n8_atom_compute_even:
    smt.vfwmadot v16, v0, v8
    smt.vfwmadot v16, v1, v9
    smt.vfwmadot v16, v2, v10
    smt.vfwmadot v16, v3, v11

.Lm8n8_atom_after:
    addi    t2, t2, -1
    beqz    t2, .Lm8n8_atom_post
    xori    t3, t3, 1
    j       .Lm8n8_atom_group

.Lm8n8_atom_tail:
    andi    t2, a2, 3
    beqz    t2, .Lm8n8_atom_post

.Lm8n8_atom_tail1:
    vsetvli t0, zero, e16, m1, tu, mu
    vle16.v v0, (a3)
    addi    a3, a3, 128
    vle16.v v8, (a4)
    addi    a4, a4, 128
    smt.vfwmadot v16, v0, v8
    addi    t2, t2, -1
    bnez    t2, .Lm8n8_atom_tail1

.Lm8n8_atom_post:
    vsetvli t0, zero, e32, m1, tu, mu
    smt.vpack.vv v0, v16, v18, 2
    smt.vpack.vv v4, v17, v19, 2

    S8_STORE_PAIR v0, .Lm8n8_atom_done
    S8_STORE_PAIR v1, .Lm8n8_atom_done
    S8_STORE_PAIR v4, .Lm8n8_atom_done
    S8_STORE_PAIR v5, .Lm8n8_atom_done

.Lm8n8_atom_done:
    ret

.option pop
.section .note.GNU-stack,"",@progbits
