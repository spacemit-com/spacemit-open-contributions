# SPDX-License-Identifier: MIT
# self_mmt4d_f32_lm2c_blocked.s - 官方 transb Out=8x16 分块输出变体
#   B 布局: [n64][kc][8 k][64 n]; 每次用 m8 vle32 装 4 个 k-slice (1024B)，
#   两半双缓冲 v16..v23 / v24..v31；ALU 保持 m2 (VL=64) 8 条 vfmacc.vf。
#   每半个 k-block 头: vsetvli m8; vle32.v m8; addi; vsetvli m2
#
# void k_fp32_m8n64_lm2c_blocked(size_t m, size_t kc, const float *a, const float *b64,
#                                 float *c_block, int64_t unused_block_stride,
#                                 const float *bias, float lo, float hi)
# c_block 指向 8x64 输出区域：4 个连续的 8x16 分块（每块 512B）

    .text
    .option push
    .option arch, +v

.macro LOADA_E2 off
    flw ft0, \off(s1)
    flw ft1, \off(s2)
    flw ft2, \off(s3)
    flw ft3, \off(s4)
    flw ft4, \off(s5)
    flw ft5, \off(s6)
    flw ft6, \off(s7)
    flw ft7, \off(s8)
.endm

.macro LOADA_O2 off
    flw fa2, \off(s1)
    flw fa3, \off(s2)
    flw fa4, \off(s3)
    flw fa5, \off(s4)
    flw ft8, \off(s5)
    flw ft9, \off(s6)
    flw ft10, \off(s7)
    flw ft11, \off(s8)
.endm

.macro KSTEP2C b, f0, f1, f2, f3, f4, f5, f6, f7
    vfmacc.vf v0, \f0, \b
    vfmacc.vf v2, \f1, \b
    vfmacc.vf v4, \f2, \b
    vfmacc.vf v6, \f3, \b
    vfmacc.vf v8, \f4, \b
    vfmacc.vf v10, \f5, \b
    vfmacc.vf v12, \f6, \b
    vfmacc.vf v14, \f7, \b
.endm

    .globl k_fp32_m8n64_lm2c_blocked
    .type k_fp32_m8n64_lm2c_blocked, @function
    .align 2
k_fp32_m8n64_lm2c_blocked:
    addi sp, sp, -112
    sd ra, 0(sp)
    sd s0, 8(sp)
    sd s1, 16(sp)
    sd s2, 24(sp)
    sd s3, 32(sp)
    sd s4, 40(sp)
    sd s5, 48(sp)
    sd s6, 56(sp)
    sd s7, 64(sp)
    sd s8, 72(sp)
    sd s9, 80(sp)
    sd s10, 88(sp)

    mv    s0, a0
    mv    s1, a2
    addi  s2, s1, 32
    addi  s3, s1, 64
    addi  s4, s1, 96
    addi  s5, s1, 128
    addi  s6, s1, 160
    addi  s7, s1, 192
    addi  s8, s1, 224
    mv    s9, a3
    mv    t0, a1
    mv    a0, a4
    mv    a1, a5
    mv    a2, a6

    vsetvli t1, zero, e32, m2, tu, mu
    vmv.v.i v0, 0
    vmv.v.i v2, 0
    vmv.v.i v4, 0
    vmv.v.i v6, 0
    vmv.v.i v8, 0
    vmv.v.i v10, 0
    vmv.v.i v12, 0
    vmv.v.i v14, 0

    # 预取 k0..k3 -> v16..v23 ; A k0
    vsetvli t1, zero, e32, m8, tu, mu
    vle32.v v16, (s9)
    addi  s9, s9, 1024
    vsetvli t1, zero, e32, m2, tu, mu
    LOADA_E2 0

.L_lm2c_loop:
    # half A: prefetch k4..k7 -> v24..v31
    vsetvli t1, zero, e32, m8, tu, mu
    vle32.v v24, (s9)
    addi  s9, s9, 1024
    vsetvli t1, zero, e32, m2, tu, mu
    LOADA_O2 4
    KSTEP2C v16, ft0, ft1, ft2, ft3, ft4, ft5, ft6, ft7
    LOADA_E2 8
    KSTEP2C v18, fa2, fa3, fa4, fa5, ft8, ft9, ft10, ft11
    LOADA_O2 12
    KSTEP2C v20, ft0, ft1, ft2, ft3, ft4, ft5, ft6, ft7
    LOADA_E2 16
    KSTEP2C v22, fa2, fa3, fa4, fa5, ft8, ft9, ft10, ft11
    # half B: prefetch next k-block k0..k3 -> v16..v23
    vsetvli t1, zero, e32, m8, tu, mu
    vle32.v v16, (s9)
    addi  s9, s9, 1024
    vsetvli t1, zero, e32, m2, tu, mu
    LOADA_O2 20
    KSTEP2C v24, ft0, ft1, ft2, ft3, ft4, ft5, ft6, ft7
    LOADA_E2 24
    KSTEP2C v26, fa2, fa3, fa4, fa5, ft8, ft9, ft10, ft11
    LOADA_O2 28
    KSTEP2C v28, ft0, ft1, ft2, ft3, ft4, ft5, ft6, ft7
    LOADA_E2 256
    KSTEP2C v30, fa2, fa3, fa4, fa5, ft8, ft9, ft10, ft11

    addi  s1, s1, 256
    addi  s2, s2, 256
    addi  s3, s3, 256
    addi  s4, s4, 256
    addi  s5, s5, 256
    addi  s6, s6, 256
    addi  s7, s7, 256
    addi  s8, s8, 256
    addi  t0, t0, -1
    bnez  t0, .L_lm2c_loop

    # epilogue: bias / min / max / store
    beqz  a2, .L_lm2c_nobias
    vle32.v v16, 0(a2)
    vfadd.vv v0, v0, v16
    vfadd.vv v2, v2, v16
    vfadd.vv v4, v4, v16
    vfadd.vv v6, v6, v16
    vfadd.vv v8, v8, v16
    vfadd.vv v10, v10, v16
    vfadd.vv v12, v12, v16
    vfadd.vv v14, v14, v16
.L_lm2c_nobias:
    vfmin.vf v0, v0, fa1
    vfmax.vf v0, v0, fa0
    vfmin.vf v2, v2, fa1
    vfmax.vf v2, v2, fa0
    vfmin.vf v4, v4, fa1
    vfmax.vf v4, v4, fa0
    vfmin.vf v6, v6, fa1
    vfmax.vf v6, v6, fa0
    vfmin.vf v8, v8, fa1
    vfmax.vf v8, v8, fa0
    vfmin.vf v10, v10, fa1
    vfmax.vf v10, v10, fa0
    vfmin.vf v12, v12, fa1
    vfmax.vf v12, v12, fa0
    vfmin.vf v14, v14, fa1
    vfmax.vf v14, v14, fa0

    li    t2, 16
    mv    t1, a0
.macro STORE_ROW_BLOCKED reg
    # q=0: lanes 0..15
    vsetvli t0, t2, e32, m1, tu, mu
    vse32.v \reg, 0(t1)
    # q=1: lanes 16..31
    vsetvli t0, zero, e32, m1, tu, mu
    vslidedown.vi v16, \reg, 16
    vsetvli t0, t2, e32, m1, tu, mu
    addi  t4, t1, 512
    vse32.v v16, 0(t4)
    # q=2: lanes 32..47
    vsetvli t0, zero, e32, m2, tu, mu
    li    t3, 32
    vslidedown.vx v16, \reg, t3
    vsetvli t0, t2, e32, m1, tu, mu
    addi  t4, t1, 1024
    vse32.v v16, 0(t4)
    # q=3: lanes 48..63
    vsetvli t0, zero, e32, m2, tu, mu
    li    t3, 48
    vslidedown.vx v16, \reg, t3
    vsetvli t0, t2, e32, m1, tu, mu
    addi  t4, t1, 1536
    vse32.v v16, 0(t4)
    addi  t1, t1, 64
    addi  s0, s0, -1
    beqz  s0, .L_lm2c_done
.endm
    STORE_ROW_BLOCKED v0
    STORE_ROW_BLOCKED v2
    STORE_ROW_BLOCKED v4
    STORE_ROW_BLOCKED v6
    STORE_ROW_BLOCKED v8
    STORE_ROW_BLOCKED v10
    STORE_ROW_BLOCKED v12
    STORE_ROW_BLOCKED v14
.L_lm2c_done:
    ld    ra, 0(sp)
    ld    s0, 8(sp)
    ld    s1, 16(sp)
    ld    s2, 24(sp)
    ld    s3, 32(sp)
    ld    s4, 40(sp)
    ld    s5, 48(sp)
    ld    s6, 56(sp)
    ld    s7, 64(sp)
    ld    s8, 72(sp)
    ld    s9, 80(sp)
    ld    s10, 88(sp)
    addi  sp, sp, 112
    ret
    .size k_fp32_m8n64_lm2c_blocked, .-k_fp32_m8n64_lm2c_blocked

    .option pop
    .section .note.GNU-stack,"",@progbits
