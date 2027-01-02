# SPDX-License-Identifier: MIT
# p2b_m16n32_b_pair.s — fp16 IME2 16x32x8，B 每 2 个 kc 合并为一条 m8 load。
#
# 变体 p2b_m16n32_b_pair（单缓冲 B m8）：
#   * A 仍按 4 个 kc 连续 1024B 用一条 vl8re16.v 装入 v0..v7；
#   * 同一 packed B tile 中相邻 kc 连续，每 2 个 kc 共 1024B，用一条
#     vl8re16.v 装入 v8..v15（vd=8，满足 m8 目标对齐）；
#   * 取消 m16n32_b_prefetch 的 B 双缓冲预取：先载入 k0/k1，计算 k0/k1，再载入 k2/k3；
#   * 16 个 fp32 累加器 v16..v31、A/B 寄存器映射、smt 顺序、vpack、
#     窄化和存储语义均与 m16n32_b_prefetch/官方一致。
#
# 调用约定：
#   void p2b_m16n32_b_pair(size_t m, size_t n, size_t kc,
#                    const void* a, const void* b, void* c, size_t cs)

.text
.option push
.option arch, +v

.globl p2b_m16n32_b_pair
p2b_m16n32_b_pair:
    vsetvli t0, zero, e32, m8, tu, mu
    vxor.vv v16, v16, v16
    vxor.vv v24, v24, v24
    vsetvli t0, zero, e16, m1, tu, mu

    # t2 = kc/4。主循环每次处理 4 个 kc：A 一次 m8，B 两次 m8。
    srli    t2, a2, 2
    blez    t2, .Ltail

.Lloop4:
    # A: k0..k3，连续 4*256B=1024B -> v0..v7。
    vsetvli t0, zero, e16, m8, tu, mu
    vl8re16.v v0, (a3)
    addi      a3, a3, 1024

    # B: k0/k1，连续 2*512B=1024B -> v8..v15。
    vl8re16.v v8, (a4)
    addi      a4, a4, 1024
    vsetvli t0, zero, e16, m1, tu, mu

    # ---- k0：A v0,v1 × B v8..v11（官方 M1 顺序）----
    smt.vfwmadot v16, v0, v8
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    smt.vfwmadot v30, v1, v11

    # ---- k1：A v2,v3 × B v12..v15（官方 M2 顺序）----
    smt.vfwmadot v16, v2, v12
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    smt.vfwmadot v30, v3, v15

    # k0/k1 的 B 已全部消费，载入 k2/k3。
    vsetvli t0, zero, e16, m8, tu, mu
    vl8re16.v v8, (a4)
    addi      a4, a4, 1024
    vsetvli t0, zero, e16, m1, tu, mu

    # ---- k2：A v4,v5 × B v8..v11（官方 M3 顺序）----
    smt.vfwmadot v16, v4, v8
    smt.vfwmadot v24, v5, v8
    smt.vfwmadot v18, v4, v9
    smt.vfwmadot v26, v5, v9
    smt.vfwmadot v20, v4, v10
    smt.vfwmadot v28, v5, v10
    smt.vfwmadot v22, v4, v11
    smt.vfwmadot v30, v5, v11

    # ---- k3：A v6,v7 × B v12..v15（官方 M4 顺序）----
    smt.vfwmadot v16, v6, v12
    smt.vfwmadot v24, v7, v12
    smt.vfwmadot v18, v6, v13
    smt.vfwmadot v26, v7, v13
    smt.vfwmadot v20, v6, v14
    smt.vfwmadot v28, v7, v14
    smt.vfwmadot v22, v6, v15
    smt.vfwmadot v30, v7, v15

    addi    t2, t2, -1
    bnez    t2, .Lloop4

# ---- kc%4 尾块：每 kc 一条 vl2re(A=256B) + 一条 vl4re(B=512B)。 ----
.Ltail:
    andi    t2, a2, 3
    blez    t2, .Lpost
.Ltail1:
    vsetvli t0, zero, e16, m2, tu, mu
    vl2re16.v v0, (a3)
    addi      a3, a3, 256
    vsetvli t0, zero, e16, m4, tu, mu
    vl4re16.v v8, (a4)
    addi      a4, a4, 512
    vsetvli t0, zero, e16, m1, tu, mu
    smt.vfwmadot v16, v0, v8
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    smt.vfwmadot v30, v1, v11
    addi    t2, t2, -1
    bnez    t2, .Ltail1

.Lpost:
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

    vsetvli t0, a1, e32, m1, tu, mu
    vsetvli t0, a1, e16, mf2, tu, mu
    srli    t2, a0, 4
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

    bnez    t2, .Lstore_full

    vse16.v v16, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v17, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v18, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v19, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v20, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v21, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v22, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v23, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v24, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v25, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v26, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v27, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v28, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v29, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v30, (a5)
    add     a5, a5, a6
    addi    a0, a0, -1
    blez    a0, .Ldone
    vse16.v v31, (a5)
    jal     x0, .Ldone

.Lstore_full:
    vse16.v v16, (a5)
    add     a5, a5, a6
    vse16.v v17, (a5)
    add     a5, a5, a6
    vse16.v v18, (a5)
    add     a5, a5, a6
    vse16.v v19, (a5)
    add     a5, a5, a6
    vse16.v v20, (a5)
    add     a5, a5, a6
    vse16.v v21, (a5)
    add     a5, a5, a6
    vse16.v v22, (a5)
    add     a5, a5, a6
    vse16.v v23, (a5)
    add     a5, a5, a6
    vse16.v v24, (a5)
    add     a5, a5, a6
    vse16.v v25, (a5)
    add     a5, a5, a6
    vse16.v v26, (a5)
    add     a5, a5, a6
    vse16.v v27, (a5)
    add     a5, a5, a6
    vse16.v v28, (a5)
    add     a5, a5, a6
    vse16.v v29, (a5)
    add     a5, a5, a6
    vse16.v v30, (a5)
    add     a5, a5, a6
    vse16.v v31, (a5)

.Ldone:
    ret

.option pop
