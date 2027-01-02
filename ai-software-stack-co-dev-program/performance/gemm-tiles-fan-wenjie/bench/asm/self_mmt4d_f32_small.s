# SPDX-License-Identifier: MIT
# kernels_f32_small.s - 小 MN（8x8）专用、不 shuffle 的 fp32 微内核（A100 RVV）
#
# 思路（详见 results/fp32_small/RESULTS.md）：
#   输出 tile 固定 8 行 x 8 列，K 为 4 的倍数（harness 要求 K%8==0）。
#   把 4 个 k-slice 打进一个 32-lane 向量，lane 排列为 [s=0..3][n=0..7]：
#     - B 预打包：B_pack[g][s*8+n]，即原 B 行主序在 4-k 组内的自然顺序，
#       每组 32 个 float（128B），一条 m1 vle32 载入。
#     - A 预复制（pack 阶段完成，不计时）：A_pack[g][m][s*8+n]，
#       每个 A[m,4g+s] 复制到该 s 槽的 8 个 n lane；每组 8 行 x32 =256 float
#       （1024B），一条 m8 vle32 载入 v0..v7，v_m 即第 m 行的广播向量。
#   每行一个 32-lane 累加器 x_m（v16..v23），对每个 4-k 组做
#   vfmacc.vv x_m, A_m, B_g。K 方向所有组累加完后，x_m 的 4 个 s 块
#   （每块 8 个 n）用两次 vslidedown+add 水平归约成 8 个 C 元素，
#   加 bias（可选）后以 vl=8 按行写回。
#
#   与“每 k 一条 vf 标量广播、只用 8/32 lane”相比，FMA 指令数减少到 1/4：
#   K=128 时 8 行 x32 组 =256 条 vfmacc.vv。
#
# 函数签名（C 调用）：
#   void k_f32_small_m8n8(size_t k4,            // a0: K/4
#                         const float* a_pack,  // a1: A_pack，每组 1024B
#                         const float* b_pack,  // a2: B_pack，每组 128B
#                         float* c,             // a3: C 首元素（行主序，N 列）
#                         int64_t c_stride_b,   // a4: 行步长（字节）= N*4
#                         const float* bias);   // a5: 8 个 bias，可为 0
#
# 仅使用向量寄存器与整数寄存器，无标量 FP 指令，无需保存 FPR。

    .text
    .option push
    .option arch, +v

    .globl k_f32_small_m8n8
    .type  k_f32_small_m8n8, @function
    .align 2
k_f32_small_m8n8:
    # 累加器 x0..x7 = v16..v23 清零（m1, vl=32）。
    vsetvli t6, zero, e32, m1, tu, mu
    vmv.v.i v16, 0
    vmv.v.i v17, 0
    vmv.v.i v18, 0
    vmv.v.i v19, 0
    vmv.v.i v20, 0
    vmv.v.i v21, 0
    vmv.v.i v22, 0
    vmv.v.i v23, 0

    mv   t1, a1          # A 游标
    mv   t2, a2          # B 游标

    # k4=K/4；harness 保证 K%8==0，故 k4 为偶数，按“偶/奇”两组软件流水。
    # 寄存器：A0=v0..v7, A1=v8..v15（各 1024B）；B0=v24, B1=v25（各 128B）；
    #         累加器 v16..v23。K 循环结束后 v24/v25 复用为归约 scratch。
    # prologue：载入第 0 组到 A0/B0。
    vsetvli t6, zero, e32, m8, tu, mu
    vle32.v v0, (t1)
    addi    t1, t1, 1024
    vsetvli t6, zero, e32, m1, tu, mu
    vle32.v v24, (t2)
    addi    t2, t2, 128

    srli  t0, a0, 1       # t0 = k4/2 个 pair
    beqz  t0, .Lsmall_done

.Lsmall_pair:
    # 预取“奇数组”到 A1/B1，随后 FMA 当前“偶数组” A0/B0（load 与 FMA 重叠）。
    vsetvli t6, zero, e32, m8, tu, mu
    vle32.v v8, (t1)
    addi    t1, t1, 1024
    vsetvli t6, zero, e32, m1, tu, mu
    vle32.v v25, (t2)
    addi    t2, t2, 128

    vfmacc.vv v16, v0, v24
    vfmacc.vv v17, v1, v24
    vfmacc.vv v18, v2, v24
    vfmacc.vv v19, v3, v24
    vfmacc.vv v20, v4, v24
    vfmacc.vv v21, v5, v24
    vfmacc.vv v22, v6, v24
    vfmacc.vv v23, v7, v24

    addi  t3, t0, -1
    beqz  t3, .Lsmall_last    # 最后一个 pair：不再预取下一偶数组

    # 预取“下一偶数组”到 A0/B0（A0 已被上面 FMA 读完），再 FMA 奇数组 A1/B1。
    vsetvli t6, zero, e32, m8, tu, mu
    vle32.v v0, (t1)
    addi    t1, t1, 1024
    vsetvli t6, zero, e32, m1, tu, mu
    vle32.v v24, (t2)
    addi    t2, t2, 128

    vfmacc.vv v16, v8, v25
    vfmacc.vv v17, v9, v25
    vfmacc.vv v18, v10, v25
    vfmacc.vv v19, v11, v25
    vfmacc.vv v20, v12, v25
    vfmacc.vv v21, v13, v25
    vfmacc.vv v22, v14, v25
    vfmacc.vv v23, v15, v25

    addi  t0, t0, -1
    bnez  t0, .Lsmall_pair
    j     .Lsmall_done

.Lsmall_last:
    # 最后一个 pair 的奇数组：A1/B1 已预取。
    vfmacc.vv v16, v8, v25
    vfmacc.vv v17, v9, v25
    vfmacc.vv v18, v10, v25
    vfmacc.vv v19, v11, v25
    vfmacc.vv v20, v12, v25
    vfmacc.vv v21, v13, v25
    vfmacc.vv v22, v14, v25
    vfmacc.vv v23, v15, v25
    addi  t0, t0, -1

.Lsmall_done:

    # ---- 水平归约：每个 x_m 的 4 个 s 块（每块 8 lane）求和到低 8 lane ----
    # x = [s0(8), s1(8), s2(8), s3(8)]
    # t24 = slide8(x)；x 低 8 = s0+s1
    # t25 = slide16(x)；x 低 8 = (s0+s1)+(s2+s3)
    vslidedown.vi v24, v16, 8
    vfadd.vv       v16, v16, v24
    vslidedown.vi v25, v16, 16
    vfadd.vv       v16, v16, v25

    vslidedown.vi v24, v17, 8
    vfadd.vv       v17, v17, v24
    vslidedown.vi v25, v17, 16
    vfadd.vv       v17, v17, v25

    vslidedown.vi v24, v18, 8
    vfadd.vv       v18, v18, v24
    vslidedown.vi v25, v18, 16
    vfadd.vv       v18, v18, v25

    vslidedown.vi v24, v19, 8
    vfadd.vv       v19, v19, v24
    vslidedown.vi v25, v19, 16
    vfadd.vv       v19, v19, v25

    vslidedown.vi v24, v20, 8
    vfadd.vv       v20, v20, v24
    vslidedown.vi v25, v20, 16
    vfadd.vv       v20, v20, v25

    vslidedown.vi v24, v21, 8
    vfadd.vv       v21, v21, v24
    vslidedown.vi v25, v21, 16
    vfadd.vv       v21, v21, v25

    vslidedown.vi v24, v22, 8
    vfadd.vv       v22, v22, v24
    vslidedown.vi v25, v22, 16
    vfadd.vv       v22, v22, v25

    vslidedown.vi v24, v23, 8
    vfadd.vv       v23, v23, v24
    vslidedown.vi v25, v23, 16
    vfadd.vv       v23, v23, v25

    # ---- 可选 bias：vl=8，只处理低 8 lane ----
    vsetivli t6, 8, e32, m1, tu, mu
    beqz a5, .Lsmall_nobias
    vle32.v v24, (a5)
    vfadd.vv v16, v16, v24
    vfadd.vv v17, v17, v24
    vfadd.vv v18, v18, v24
    vfadd.vv v19, v19, v24
    vfadd.vv v20, v20, v24
    vfadd.vv v21, v21, v24
    vfadd.vv v22, v22, v24
    vfadd.vv v23, v23, v24
.Lsmall_nobias:

    # ---- 按行写回 8 个 float，行步长 a4 字节 ----
    mv   t1, a3
    vse32.v v16, (t1)
    add  t1, t1, a4
    vse32.v v17, (t1)
    add  t1, t1, a4
    vse32.v v18, (t1)
    add  t1, t1, a4
    vse32.v v19, (t1)
    add  t1, t1, a4
    vse32.v v20, (t1)
    add  t1, t1, a4
    vse32.v v21, (t1)
    add  t1, t1, a4
    vse32.v v22, (t1)
    add  t1, t1, a4
    vse32.v v23, (t1)

    ret
    .size k_f32_small_m8n8, .-k_f32_small_m8n8

    # 诊断探针（只累加第 0 行 v16）：
    #   out[0..255]  = 第 0 个 k 组 m8 载入的 v0..v7（每行 32 lane）
    #   out[256..287]= K 循环结束、归约前的 v16（32 lane，按 s 块）
    #   out[288..295]= 两次 slide+add 归约后的低 8 lane
    # a0=k4, a1=A, a2=B, a3=out（>=320 float）
    .globl k_f32_small_probe
    .type  k_f32_small_probe, @function
    .align 2
k_f32_small_probe:
    vsetvli t6, zero, e32, m1, tu, mu
    vmv.v.i v16, 0
    mv   t0, a0
    mv   t1, a1
    mv   t2, a2
    # 先载入第 0 组 A，并用一条 m8 store 把整组 v0..v7（256 float）落盘
    vsetvli t6, zero, e32, m8, tu, mu
    vle32.v v0, (t1)
    vse32.v v0, (a3)
    addi a3, a3, 1024           # a3 现位于 out[256]
.Lprobe_loop:
    vsetvli t6, zero, e32, m8, tu, mu
    vle32.v v0, (t1)
    addi t1, t1, 1024
    vsetvli t6, zero, e32, m1, tu, mu
    vle32.v v8, (t2)
    addi t2, t2, 128
    vfmacc.vv v16, v0, v8
    addi t0, t0, -1
    bnez t0, .Lprobe_loop
    # 归约前 v16（32 lane）-> out[256]
    vse32.v v16, (a3)
    addi a3, a3, 128
    # v24 = slide8(v16) -> out[288]
    vslidedown.vi v24, v16, 8
    vse32.v v24, (a3)
    addi a3, a3, 128
    # v16 += v24 -> out[320]
    vfadd.vv v16, v16, v24
    vse32.v v16, (a3)
    addi a3, a3, 128
    # v25 = slide16(v16) -> out[352]
    vslidedown.vi v25, v16, 16
    vse32.v v25, (a3)
    addi a3, a3, 128
    # v16 += v25 -> out[384]
    vfadd.vv v16, v16, v25
    vse32.v v16, (a3)
    ret
    .size k_f32_small_probe, .-k_f32_small_probe

    .globl k_f32_small_diag
    .type  k_f32_small_diag, @function
    .align 2
k_f32_small_diag:
    vsetvli t6, zero, e32, m1, tu, mu
    vmv.v.i v16, 0
    vsetvli t6, zero, e32, m8, tu, mu
    vle32.v v0, (a0)
    vsetvli t6, zero, e32, m1, tu, mu
    vle32.v v8, (a1)
    vfmacc.vv v16, v0, v8
    vse32.v v0, (a2)
    addi a2, a2, 128
    vse32.v v8, (a2)
    addi a2, a2, 128
    vse32.v v16, (a2)
    ret
    .size k_f32_small_diag, .-k_f32_small_diag

    .option pop
    .section .note.GNU-stack,"",@progbits
