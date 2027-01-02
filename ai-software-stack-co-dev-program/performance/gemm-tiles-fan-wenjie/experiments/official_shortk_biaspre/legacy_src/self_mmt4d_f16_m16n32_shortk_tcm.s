# SPDX-License-Identifier: MIT
# self_mmt4d_f16_m16n32_shortk_tcm.s
# fp16 IME2 16x32x8 persistent TCM path for the short-K / large-output
# official shape 784x512x128 (K=128 -> kc=16, 49x16 full tiles).
#
# Mechanisms:
#   * single persistent assembly call for the whole GEMM tile grid, no
#     per-tile C++ call and no K tail / M-N bounds branches for this shape;
#   * fixed kc=16 software pipeline (A 3-kc ahead, B 1-kc double buffer),
#     128B unit-stride TCM loads;
#   * epilogue keeps e32,m1 (VL=32) through unpack + FP32 bias add, then one
#     vsetvli e16,mf2 for convert/clip/store (removes redundant vsetvli).
#
# ABI:
#   void p2b_m16n32_shortk_tcm_{add,hp}(const void* a, const void* b,
#       const void* bias, void* c, size_t cs, _Float16 lo, _Float16 hi);
#   inputs are the packed official A/B TCM layout, output row stride cs bytes.

.text
.option push
.option arch, +v
.globl p2b_m16n32_shortk_tcm_add
.type p2b_m16n32_shortk_tcm_add, @function
p2b_m16n32_shortk_tcm_add:
    addi sp, sp, -96
    sd s0, 0(sp)
    sd s1, 8(sp)
    sd s2, 16(sp)
    sd s3, 24(sp)
    sd s4, 32(sp)
    sd s5, 40(sp)
    sd s6, 48(sp)
    sd s7, 56(sp)
    sd s8, 64(sp)
    sd s9, 72(sp)
    mv s0, a0
    mv s1, a1
    mv s2, a2
    mv s3, a3
    mv s4, a4
    li s5, 49
    slli t1, s4, 4
    mv s7, s2
    mv s8, s3
    mv s9, s1
    li s6, 16
.Ltile_add:
    vsetvli t0, zero, e32, m8, tu, mu
    vxor.vv v16, v16, v16
    vxor.vv v24, v24, v24
    vsetvli t0, zero, e16, m1, tu, mu
    mv a1, s0
    addi a2, a1, 128
    mv a3, s9
    addi a4, a3, 128
    addi a5, a3, 256
    addi a6, a3, 384
    vle16.v v0, (a1)
    addi a1, a1, 256
    vle16.v v1, (a2)
    addi a2, a2, 256
    vle16.v v2, (a1)
    addi a1, a1, 256
    vle16.v v3, (a2)
    addi a2, a2, 256
    vle16.v v4, (a1)
    addi a1, a1, 256
    vle16.v v5, (a2)
    addi a2, a2, 256
    vle16.v v8, (a3)
    addi a3, a3, 512
    vle16.v v9, (a4)
    addi a4, a4, 512
    vle16.v v10, (a5)
    addi a5, a5, 512
    vle16.v v11, (a6)
    addi a6, a6, 512
    vle16.v v12, (a3)
    addi a3, a3, 512
    vle16.v v13, (a4)
    addi a4, a4, 512
    vle16.v v14, (a5)
    addi a5, a5, 512
    vle16.v v6, (a1)
    addi a1, a1, 256
    vle16.v v7, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v0, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v1, v11
    vle16.v v0, (a1)
    addi a1, a1, 256
    vle16.v v1, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v2, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v3, v15
    vle16.v v2, (a1)
    addi a1, a1, 256
    vle16.v v3, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v4, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v5, v8
    smt.vfwmadot v18, v4, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v5, v9
    smt.vfwmadot v20, v4, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v5, v10
    smt.vfwmadot v22, v4, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v5, v11
    vle16.v v4, (a1)
    addi a1, a1, 256
    vle16.v v5, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v6, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v7, v12
    smt.vfwmadot v18, v6, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v7, v13
    smt.vfwmadot v20, v6, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v7, v14
    smt.vfwmadot v22, v6, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v7, v15
    vle16.v v6, (a1)
    addi a1, a1, 256
    vle16.v v7, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v0, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v1, v11
    vle16.v v0, (a1)
    addi a1, a1, 256
    vle16.v v1, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v2, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v3, v15
    vle16.v v2, (a1)
    addi a1, a1, 256
    vle16.v v3, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v4, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v5, v8
    smt.vfwmadot v18, v4, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v5, v9
    smt.vfwmadot v20, v4, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v5, v10
    smt.vfwmadot v22, v4, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v5, v11
    vle16.v v4, (a1)
    addi a1, a1, 256
    vle16.v v5, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v6, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v7, v12
    smt.vfwmadot v18, v6, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v7, v13
    smt.vfwmadot v20, v6, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v7, v14
    smt.vfwmadot v22, v6, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v7, v15
    vle16.v v6, (a1)
    addi a1, a1, 256
    vle16.v v7, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v0, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v1, v11
    vle16.v v0, (a1)
    addi a1, a1, 256
    vle16.v v1, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v2, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v3, v15
    vle16.v v2, (a1)
    addi a1, a1, 256
    vle16.v v3, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v4, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v5, v8
    smt.vfwmadot v18, v4, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v5, v9
    smt.vfwmadot v20, v4, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v5, v10
    smt.vfwmadot v22, v4, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v5, v11
    vle16.v v4, (a1)
    addi a1, a1, 256
    vle16.v v5, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v6, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v7, v12
    smt.vfwmadot v18, v6, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v7, v13
    smt.vfwmadot v20, v6, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v7, v14
    smt.vfwmadot v22, v6, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v7, v15
    vle16.v v6, (a1)
    addi a1, a1, 256
    vle16.v v7, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v0, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v1, v11
    smt.vfwmadot v16, v2, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v3, v15
    smt.vfwmadot v16, v4, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v5, v8
    smt.vfwmadot v18, v4, v9
    smt.vfwmadot v26, v5, v9
    smt.vfwmadot v20, v4, v10
    smt.vfwmadot v28, v5, v10
    smt.vfwmadot v22, v4, v11
    smt.vfwmadot v30, v5, v11
    smt.vfwmadot v16, v6, v12
    smt.vfwmadot v24, v7, v12
    smt.vfwmadot v18, v6, v13
    smt.vfwmadot v26, v7, v13
    smt.vfwmadot v20, v6, v14
    smt.vfwmadot v28, v7, v14
    smt.vfwmadot v22, v6, v15
    smt.vfwmadot v30, v7, v15
    vsetvli t0, zero, e32, m1, tu, mu
    smt.vpack.vv v0, v16, v18, 2
    smt.vpack.vv v2, v20, v22, 2
    smt.vpack.vv v4, v17, v19, 2
    smt.vpack.vv v6, v21, v23, 2
    smt.vpack.vv v8, v24, v26, 2
    smt.vpack.vv v10, v28, v30, 2
    smt.vpack.vv v12, v25, v27, 2
    smt.vpack.vv v14, v29, v31, 2
    smt.vpack.vv v16, v0, v2, 3
    smt.vpack.vv v18, v1, v3, 3
    smt.vpack.vv v20, v4, v6, 3
    smt.vpack.vv v22, v5, v7, 3
    smt.vpack.vv v24, v8, v10, 3
    smt.vpack.vv v26, v9, v11, 3
    smt.vpack.vv v28, v12, v14, 3
    smt.vpack.vv v30, v13, v15, 3
    beqz s7, .Lno_bias_add
    vle32.v v0, (s7)
    vfadd.vv v16, v16, v0
    vfadd.vv v17, v17, v0
    vfadd.vv v18, v18, v0
    vfadd.vv v19, v19, v0
    vfadd.vv v20, v20, v0
    vfadd.vv v21, v21, v0
    vfadd.vv v22, v22, v0
    vfadd.vv v23, v23, v0
    vfadd.vv v24, v24, v0
    vfadd.vv v25, v25, v0
    vfadd.vv v26, v26, v0
    vfadd.vv v27, v27, v0
    vfadd.vv v28, v28, v0
    vfadd.vv v29, v29, v0
    vfadd.vv v30, v30, v0
    vfadd.vv v31, v31, v0
.Lno_bias_add:
    vsetvli t0, zero, e16, mf2, tu, mu
    vfncvt.f.f.w v16, v16
    vfncvt.f.f.w v17, v17
    vfncvt.f.f.w v18, v18
    vfncvt.f.f.w v19, v19
    vfncvt.f.f.w v20, v20
    vfncvt.f.f.w v21, v21
    vfncvt.f.f.w v22, v22
    vfncvt.f.f.w v23, v23
    vfncvt.f.f.w v24, v24
    vfncvt.f.f.w v25, v25
    vfncvt.f.f.w v26, v26
    vfncvt.f.f.w v27, v27
    vfncvt.f.f.w v28, v28
    vfncvt.f.f.w v29, v29
    vfncvt.f.f.w v30, v30
    vfncvt.f.f.w v31, v31
    vfmin.vf v16, v16, fa1
    vfmin.vf v17, v17, fa1
    vfmin.vf v18, v18, fa1
    vfmin.vf v19, v19, fa1
    vfmin.vf v20, v20, fa1
    vfmin.vf v21, v21, fa1
    vfmin.vf v22, v22, fa1
    vfmin.vf v23, v23, fa1
    vfmin.vf v24, v24, fa1
    vfmin.vf v25, v25, fa1
    vfmin.vf v26, v26, fa1
    vfmin.vf v27, v27, fa1
    vfmin.vf v28, v28, fa1
    vfmin.vf v29, v29, fa1
    vfmin.vf v30, v30, fa1
    vfmin.vf v31, v31, fa1
    vfmax.vf v16, v16, fa0
    vfmax.vf v17, v17, fa0
    vfmax.vf v18, v18, fa0
    vfmax.vf v19, v19, fa0
    vfmax.vf v20, v20, fa0
    vfmax.vf v21, v21, fa0
    vfmax.vf v22, v22, fa0
    vfmax.vf v23, v23, fa0
    vfmax.vf v24, v24, fa0
    vfmax.vf v25, v25, fa0
    vfmax.vf v26, v26, fa0
    vfmax.vf v27, v27, fa0
    vfmax.vf v28, v28, fa0
    vfmax.vf v29, v29, fa0
    vfmax.vf v30, v30, fa0
    vfmax.vf v31, v31, fa0
    mv a0, s8
    vse16.v v16, (a0)
    add a0, a0, s4
    vse16.v v17, (a0)
    add a0, a0, s4
    vse16.v v18, (a0)
    add a0, a0, s4
    vse16.v v19, (a0)
    add a0, a0, s4
    vse16.v v20, (a0)
    add a0, a0, s4
    vse16.v v21, (a0)
    add a0, a0, s4
    vse16.v v22, (a0)
    add a0, a0, s4
    vse16.v v23, (a0)
    add a0, a0, s4
    vse16.v v24, (a0)
    add a0, a0, s4
    vse16.v v25, (a0)
    add a0, a0, s4
    vse16.v v26, (a0)
    add a0, a0, s4
    vse16.v v27, (a0)
    add a0, a0, s4
    vse16.v v28, (a0)
    add a0, a0, s4
    vse16.v v29, (a0)
    add a0, a0, s4
    vse16.v v30, (a0)
    add a0, a0, s4
    vse16.v v31, (a0)
    addi s8, s8, 64
    addi s7, s7, 128
    slli t2, s4, 3
    add s9, s9, t2
    addi s6, s6, -1
    beqz s6, .Lrow_done_add
    j .Ltile_add
.Lrow_done_add:
    slli t2, s4, 2
    add s0, s0, t2
    add s3, s3, t1
    li s6, 16
    mv s7, s2
    mv s8, s3
    mv s9, s1
    addi s5, s5, -1
    bnez s5, .Ltile_add
    ld s0, 0(sp)
    ld s1, 8(sp)
    ld s2, 16(sp)
    ld s3, 24(sp)
    ld s4, 32(sp)
    ld s5, 40(sp)
    ld s6, 48(sp)
    ld s7, 56(sp)
    ld s8, 64(sp)
    ld s9, 72(sp)
    addi sp, sp, 96
    ret
.size p2b_m16n32_shortk_tcm_add, .-p2b_m16n32_shortk_tcm_add

.globl p2b_m16n32_shortk_tcm_hp
.type p2b_m16n32_shortk_tcm_hp, @function
p2b_m16n32_shortk_tcm_hp:
    addi sp, sp, -96
    sd s0, 0(sp)
    sd s1, 8(sp)
    sd s2, 16(sp)
    sd s3, 24(sp)
    sd s4, 32(sp)
    sd s5, 40(sp)
    sd s6, 48(sp)
    sd s7, 56(sp)
    sd s8, 64(sp)
    sd s9, 72(sp)
    mv s0, a0
    mv s1, a1
    mv s2, a2
    mv s3, a3
    mv s4, a4
    li s5, 49
    slli t1, s4, 4
    mv s7, s2
    mv s8, s3
    mv s9, s1
    li s6, 16
.Ltile_hp:
    vsetvli t0, zero, e32, m8, tu, mu
    vxor.vv v16, v16, v16
    vxor.vv v24, v24, v24
    vsetvli t0, zero, e16, m1, tu, mu
    mv a1, s0
    addi a2, a1, 128
    mv a3, s9
    addi a4, a3, 128
    addi a5, a3, 256
    addi a6, a3, 384
    vle16.v v0, (a1)
    addi a1, a1, 256
    vle16.v v1, (a2)
    addi a2, a2, 256
    vle16.v v2, (a1)
    addi a1, a1, 256
    vle16.v v3, (a2)
    addi a2, a2, 256
    vle16.v v4, (a1)
    addi a1, a1, 256
    vle16.v v5, (a2)
    addi a2, a2, 256
    vle16.v v8, (a3)
    addi a3, a3, 512
    vle16.v v9, (a4)
    addi a4, a4, 512
    vle16.v v10, (a5)
    addi a5, a5, 512
    vle16.v v11, (a6)
    addi a6, a6, 512
    vle16.v v12, (a3)
    addi a3, a3, 512
    vle16.v v13, (a4)
    addi a4, a4, 512
    vle16.v v14, (a5)
    addi a5, a5, 512
    vle16.v v6, (a1)
    addi a1, a1, 256
    vle16.v v7, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v0, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v1, v11
    vle16.v v0, (a1)
    addi a1, a1, 256
    vle16.v v1, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v2, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v3, v15
    vle16.v v2, (a1)
    addi a1, a1, 256
    vle16.v v3, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v4, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v5, v8
    smt.vfwmadot v18, v4, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v5, v9
    smt.vfwmadot v20, v4, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v5, v10
    smt.vfwmadot v22, v4, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v5, v11
    vle16.v v4, (a1)
    addi a1, a1, 256
    vle16.v v5, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v6, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v7, v12
    smt.vfwmadot v18, v6, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v7, v13
    smt.vfwmadot v20, v6, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v7, v14
    smt.vfwmadot v22, v6, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v7, v15
    vle16.v v6, (a1)
    addi a1, a1, 256
    vle16.v v7, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v0, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v1, v11
    vle16.v v0, (a1)
    addi a1, a1, 256
    vle16.v v1, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v2, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v3, v15
    vle16.v v2, (a1)
    addi a1, a1, 256
    vle16.v v3, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v4, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v5, v8
    smt.vfwmadot v18, v4, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v5, v9
    smt.vfwmadot v20, v4, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v5, v10
    smt.vfwmadot v22, v4, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v5, v11
    vle16.v v4, (a1)
    addi a1, a1, 256
    vle16.v v5, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v6, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v7, v12
    smt.vfwmadot v18, v6, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v7, v13
    smt.vfwmadot v20, v6, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v7, v14
    smt.vfwmadot v22, v6, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v7, v15
    vle16.v v6, (a1)
    addi a1, a1, 256
    vle16.v v7, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v0, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v1, v11
    vle16.v v0, (a1)
    addi a1, a1, 256
    vle16.v v1, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v2, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v3, v15
    vle16.v v2, (a1)
    addi a1, a1, 256
    vle16.v v3, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v4, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v5, v8
    smt.vfwmadot v18, v4, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v5, v9
    smt.vfwmadot v20, v4, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v5, v10
    smt.vfwmadot v22, v4, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v5, v11
    vle16.v v4, (a1)
    addi a1, a1, 256
    vle16.v v5, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v6, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v7, v12
    smt.vfwmadot v18, v6, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v7, v13
    smt.vfwmadot v20, v6, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v7, v14
    smt.vfwmadot v22, v6, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v7, v15
    vle16.v v6, (a1)
    addi a1, a1, 256
    vle16.v v7, (a2)
    addi a2, a2, 256
    smt.vfwmadot v16, v0, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    vle16.v v8, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    vle16.v v9, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    vle16.v v10, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v1, v11
    smt.vfwmadot v16, v2, v12
    vle16.v v11, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    vle16.v v12, (a3)
    addi a3, a3, 512
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    vle16.v v13, (a4)
    addi a4, a4, 512
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    vle16.v v14, (a5)
    addi a5, a5, 512
    smt.vfwmadot v30, v3, v15
    smt.vfwmadot v16, v4, v8
    vle16.v v15, (a6)
    addi a6, a6, 512
    smt.vfwmadot v24, v5, v8
    smt.vfwmadot v18, v4, v9
    smt.vfwmadot v26, v5, v9
    smt.vfwmadot v20, v4, v10
    smt.vfwmadot v28, v5, v10
    smt.vfwmadot v22, v4, v11
    smt.vfwmadot v30, v5, v11
    smt.vfwmadot v16, v6, v12
    smt.vfwmadot v24, v7, v12
    smt.vfwmadot v18, v6, v13
    smt.vfwmadot v26, v7, v13
    smt.vfwmadot v20, v6, v14
    smt.vfwmadot v28, v7, v14
    smt.vfwmadot v22, v6, v15
    smt.vfwmadot v30, v7, v15
    vsetvli t0, zero, e32, m1, tu, mu
    smt.vpack.vv v0, v16, v18, 2
    smt.vpack.vv v2, v20, v22, 2
    smt.vpack.vv v4, v17, v19, 2
    smt.vpack.vv v6, v21, v23, 2
    smt.vpack.vv v8, v24, v26, 2
    smt.vpack.vv v10, v28, v30, 2
    smt.vpack.vv v12, v25, v27, 2
    smt.vpack.vv v14, v29, v31, 2
    smt.vpack.vv v16, v0, v2, 3
    smt.vpack.vv v18, v1, v3, 3
    smt.vpack.vv v20, v4, v6, 3
    smt.vpack.vv v22, v5, v7, 3
    smt.vpack.vv v24, v8, v10, 3
    smt.vpack.vv v26, v9, v11, 3
    smt.vpack.vv v28, v12, v14, 3
    smt.vpack.vv v30, v13, v15, 3
    vsetvli t0, zero, e16, mf2, tu, mu
    vfncvt.f.f.w v16, v16
    vfncvt.f.f.w v17, v17
    vfncvt.f.f.w v18, v18
    vfncvt.f.f.w v19, v19
    vfncvt.f.f.w v20, v20
    vfncvt.f.f.w v21, v21
    vfncvt.f.f.w v22, v22
    vfncvt.f.f.w v23, v23
    vfncvt.f.f.w v24, v24
    vfncvt.f.f.w v25, v25
    vfncvt.f.f.w v26, v26
    vfncvt.f.f.w v27, v27
    vfncvt.f.f.w v28, v28
    vfncvt.f.f.w v29, v29
    vfncvt.f.f.w v30, v30
    vfncvt.f.f.w v31, v31
    beqz s7, .Lno_bias_hp
    vle16.v v0, (s7)
    vfadd.vv v16, v16, v0
    vfadd.vv v17, v17, v0
    vfadd.vv v18, v18, v0
    vfadd.vv v19, v19, v0
    vfadd.vv v20, v20, v0
    vfadd.vv v21, v21, v0
    vfadd.vv v22, v22, v0
    vfadd.vv v23, v23, v0
    vfadd.vv v24, v24, v0
    vfadd.vv v25, v25, v0
    vfadd.vv v26, v26, v0
    vfadd.vv v27, v27, v0
    vfadd.vv v28, v28, v0
    vfadd.vv v29, v29, v0
    vfadd.vv v30, v30, v0
    vfadd.vv v31, v31, v0
.Lno_bias_hp:
    vfmin.vf v16, v16, fa1
    vfmin.vf v17, v17, fa1
    vfmin.vf v18, v18, fa1
    vfmin.vf v19, v19, fa1
    vfmin.vf v20, v20, fa1
    vfmin.vf v21, v21, fa1
    vfmin.vf v22, v22, fa1
    vfmin.vf v23, v23, fa1
    vfmin.vf v24, v24, fa1
    vfmin.vf v25, v25, fa1
    vfmin.vf v26, v26, fa1
    vfmin.vf v27, v27, fa1
    vfmin.vf v28, v28, fa1
    vfmin.vf v29, v29, fa1
    vfmin.vf v30, v30, fa1
    vfmin.vf v31, v31, fa1
    vfmax.vf v16, v16, fa0
    vfmax.vf v17, v17, fa0
    vfmax.vf v18, v18, fa0
    vfmax.vf v19, v19, fa0
    vfmax.vf v20, v20, fa0
    vfmax.vf v21, v21, fa0
    vfmax.vf v22, v22, fa0
    vfmax.vf v23, v23, fa0
    vfmax.vf v24, v24, fa0
    vfmax.vf v25, v25, fa0
    vfmax.vf v26, v26, fa0
    vfmax.vf v27, v27, fa0
    vfmax.vf v28, v28, fa0
    vfmax.vf v29, v29, fa0
    vfmax.vf v30, v30, fa0
    vfmax.vf v31, v31, fa0
    mv a0, s8
    vse16.v v16, (a0)
    add a0, a0, s4
    vse16.v v17, (a0)
    add a0, a0, s4
    vse16.v v18, (a0)
    add a0, a0, s4
    vse16.v v19, (a0)
    add a0, a0, s4
    vse16.v v20, (a0)
    add a0, a0, s4
    vse16.v v21, (a0)
    add a0, a0, s4
    vse16.v v22, (a0)
    add a0, a0, s4
    vse16.v v23, (a0)
    add a0, a0, s4
    vse16.v v24, (a0)
    add a0, a0, s4
    vse16.v v25, (a0)
    add a0, a0, s4
    vse16.v v26, (a0)
    add a0, a0, s4
    vse16.v v27, (a0)
    add a0, a0, s4
    vse16.v v28, (a0)
    add a0, a0, s4
    vse16.v v29, (a0)
    add a0, a0, s4
    vse16.v v30, (a0)
    add a0, a0, s4
    vse16.v v31, (a0)
    addi s8, s8, 64
    addi s7, s7, 64
    slli t2, s4, 3
    add s9, s9, t2
    addi s6, s6, -1
    beqz s6, .Lrow_done_hp
    j .Ltile_hp
.Lrow_done_hp:
    slli t2, s4, 2
    add s0, s0, t2
    add s3, s3, t1
    li s6, 16
    mv s7, s2
    mv s8, s3
    mv s9, s1
    addi s5, s5, -1
    bnez s5, .Ltile_hp
    ld s0, 0(sp)
    ld s1, 8(sp)
    ld s2, 16(sp)
    ld s3, 24(sp)
    ld s4, 32(sp)
    ld s5, 40(sp)
    ld s6, 48(sp)
    ld s7, 56(sp)
    ld s8, 64(sp)
    ld s9, 72(sp)
    addi sp, sp, 96
    ret
.size p2b_m16n32_shortk_tcm_hp, .-p2b_m16n32_shortk_tcm_hp

.option pop
