# SPDX-License-Identifier: MIT
# p2b_m16n32_b_prefetch.s — 自研 IME2 fp16 16x32x8 宽 load 微内核（整寄存器宽 load + 4-kc 展开）。
#
# 与官方 spe_mmt4d_asm.h 的差异（仅 load/指针/展开方式，计算与收尾语义不变）：
#   * 每个 k-slice：A=256B（两半行各 128B，连续），B=512B（4 个 8 列组各 128B，连续）。
#     官方每 kc 用 2 条 vle16(m1,128B)+2 addi(A) 与 4 条 vle16+4 addi(B)。
#     本内核把连续 4 个 kc 的 A 合并为 1 条 vl8re16（1024B）；B 每个 kc 一条
#     vl4re16（512B），并按 k0/k1 先载入、计算中预取 k2/k3 的软件流水组织。
#     每 4 个 kc：A 1 条宽 load+1 addi，B 4 条 vl4re+4 addi（其中 2 条与计算重叠）。
#   * smt.vfwmadot 必须在 e16,m1 下执行（IME 规范：LMUL=1、Vd 偶数、Vd/Vd+1 与源不重叠），
#     因此宽 load 前后用 vsetvli 切到 m8，计算前切回 m1；vsetvli 不移动向量数据。
#   * 8 条 smt 的操作数/目标寄存器映射、fp32 累加顺序、vpack 收尾、fp16 转换与行存储
#     均与官方 M1..M4/UNPACK/CONVERT/STORE 完全一致，相同输入下累加顺序相同。
#
# 调用约定（与 _spe_hpgemm_impl_m16n32k8_none 相同）：
#   void p2b_m16n32_b_prefetch(size_t m, size_t n, size_t kc,
#                       const void* a, const void* b, void* c, size_t cs)
#   a0=m  a1=n  a2=kc  a3=a  a4=b  a5=c  a6=cs
# 布局：A [kc][16][8] fp16（每 slice 256B），B [kc][32][8] fp16（每 slice 512B），
#       C 行主序 fp16，行步长 cs 字节。m/n 为实际有效行列。

.text
.option push
.option arch, +v

.globl p2b_m16n32_b_prefetch
p2b_m16n32_b_prefetch:
    # ---- 初始化：清零 16 个 fp32 累加器 v16..v31（e32,m8）----
    vsetvli t0, zero, e32, m8, tu, mu
    vxor.vv v16, v16, v16
    vxor.vv v24, v24, v24
    vsetvli t0, zero, e16, m1, tu, mu

    # t2 = kc/4 组数。
    srli    t2, a2, 2
    blez    t2, .Ltail

.Lloop4:
    # A：连续 4 个 k-slice（1024B）-> v0..v7，一次性预取。
    vsetvli t0, zero, e16, m8, tu, mu
    vl8re16.v v0, (a3)
    addi      a3, a3, 1024
    # B：k0 -> v8..v11，k1 -> v12..v15（各 512B）。
    vsetvli t0, zero, e16, m4, tu, mu
    vl4re16.v v8, (a4)
    addi      a4, a4, 512
    vl4re16.v v12, (a4)
    addi      a4, a4, 512
    vsetvli t0, zero, e16, m1, tu, mu

    # ---- k0：A v0,v1 × B v8..v11（与官方 M1 同序）----
    smt.vfwmadot v16, v0, v8
    smt.vfwmadot v24, v1, v8
    smt.vfwmadot v18, v0, v9
    smt.vfwmadot v26, v1, v9
    smt.vfwmadot v20, v0, v10
    smt.vfwmadot v28, v1, v10
    smt.vfwmadot v22, v0, v11
    smt.vfwmadot v30, v1, v11

    # k0 已用完 v8..v11：预取 k2 的 B（与 k1 计算重叠）。
    vsetvli t0, zero, e16, m4, tu, mu
    vl4re16.v v8, (a4)
    addi      a4, a4, 512
    vsetvli t0, zero, e16, m1, tu, mu

    # ---- k1：A v2,v3 × B v12..v15（官方 M2）----
    smt.vfwmadot v16, v2, v12
    smt.vfwmadot v24, v3, v12
    smt.vfwmadot v18, v2, v13
    smt.vfwmadot v26, v3, v13
    smt.vfwmadot v20, v2, v14
    smt.vfwmadot v28, v3, v14
    smt.vfwmadot v22, v2, v15
    smt.vfwmadot v30, v3, v15

    # k1 已用完 v12..v15：预取 k3 的 B（与 k2 计算重叠）。
    vsetvli t0, zero, e16, m4, tu, mu
    vl4re16.v v12, (a4)
    addi      a4, a4, 512
    vsetvli t0, zero, e16, m1, tu, mu

    # ---- k2：A v4,v5 × B v8..v11（官方 M3）----
    smt.vfwmadot v16, v4, v8
    smt.vfwmadot v24, v5, v8
    smt.vfwmadot v18, v4, v9
    smt.vfwmadot v26, v5, v9
    smt.vfwmadot v20, v4, v10
    smt.vfwmadot v28, v5, v10
    smt.vfwmadot v22, v4, v11
    smt.vfwmadot v30, v5, v11

    # ---- k3：A v6,v7 × B v12..v15（官方 M4）----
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
    # ---- 收尾：与官方 POSTPROCESS_NONE 相同（UNPACK/CONVERT）----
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

    # ---- 存储：m==16 全 16 行；否则按有效行数逐行（与官方 LT16 一致）----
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
