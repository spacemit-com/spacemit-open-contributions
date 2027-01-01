#pragma once

#include <riscv_vector.h>

#include <cstddef>
#include <cstdint>

namespace tanh_proto {

struct TanhConstants {
    float LowerRange = -9.0f;
    float UpperRange = 9.0f;
    float alpha_13   = -2.76076847742355e-16f;
    float alpha_11   = 2.00018790482477e-13f;
    float alpha_9    = -8.60467152213735e-11f;
    float alpha_7    = 5.12229709037114e-08f;
    float alpha_5    = 1.48572235717979e-05f;
    float alpha_3    = 6.37261928875436e-04f;
    float alpha_1    = 4.89352455891786e-03f;
    float beta_6     = 1.19825839466702e-06f;
    float beta_4     = 1.18534705686654e-04f;
    float beta_2     = 2.26843463243900e-03f;
    float beta_0     = 4.89352518554385e-03f;
};

static constexpr TanhConstants kTanhConst{};

// ============================================================================
// Baseline: Exact SpineKernel _spe_unary_f32f32_tanh (e32m8 + 11 vfmv + vfdiv)
// Wrapped noinline because original uses non-local labels (_TANH_LEN_LPST).
// ============================================================================
__attribute__((noinline)) static void tanh_f32_baseline(const float* in, float* out, int64_t size) {
    if (size <= 0) return;
    __asm__ volatile(
        "mv                     t3, %[LEN]                  \n\t"
        "mv                     s1, %[SRC]                  \n\t"
        "mv                     s2, %[DST]                  \n\t"
        ".align 4                                           \n\t"
        "1:                                                 \n\t"
        "vsetvli                t0, t3, e32, m8, tu, mu     \n\t"
        "vle32.v                v0, (s1)                    \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmul.vv               v8, v0, v0                  \n\t"
        "vfmv.v.f               v16, %[alpha_13]            \n\t"
        "vfmv.v.f               v24, %[alpha_11]            \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_9]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_7]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_5]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_3]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_1]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmul.vv               v16, v16, v0                \n\t"
        "vfmv.v.f               v0, %[beta_6]               \n\t"
        "vfmv.v.f               v24, %[beta_4]              \n\t"
        "vfmadd.vv              v0, v8, v24                 \n\t"
        "vfmv.v.f               v24, %[beta_2]              \n\t"
        "vfmadd.vv              v0, v8, v24                 \n\t"
        "vfmv.v.f               v24, %[beta_0]              \n\t"
        "vfmadd.vv              v0, v8, v24                 \n\t"
        "vfdiv.vv               v16, v16, v0                \n\t"
        "vse32.v                v16, (s2)                   \n\t"
        "sub                    t3, t3, t0                  \n\t"
        "slli                   t0, t0, 2                   \n\t"
        "add                    s1, s1, t0                  \n\t"
        "add                    s2, s2, t0                  \n\t"
        "bgtz                   t3, 1b                      \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [LEN] "r"(size),
          [LowerRange] "f"(kTanhConst.LowerRange), [UpperRange] "f"(kTanhConst.UpperRange),
          [alpha_13] "f"(kTanhConst.alpha_13), [alpha_11] "f"(kTanhConst.alpha_11),
          [alpha_9] "f"(kTanhConst.alpha_9), [alpha_7] "f"(kTanhConst.alpha_7),
          [alpha_5] "f"(kTanhConst.alpha_5), [alpha_3] "f"(kTanhConst.alpha_3),
          [alpha_1] "f"(kTanhConst.alpha_1), [beta_6] "f"(kTanhConst.beta_6),
          [beta_4] "f"(kTanhConst.beta_4), [beta_2] "f"(kTanhConst.beta_2),
          [beta_0] "f"(kTanhConst.beta_0)
        : "memory", "cc", "s1", "s2", "t0", "t3",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// ============================================================================
// V1: e32m2 + Hoisted Constants (7 vec regs = 14 physical) + Interleaved Horner + vfdiv
// Register budget: 7*2 (const) + 4*2 (x, x2, p, q) = 22 / 32 vector regs
// ============================================================================
__attribute__((noinline)) static void tanh_f32_v1_m2_div(const float* in, float* out, int64_t size) {
    if (size <= 0) return;
    const size_t vlmax = __riscv_vsetvlmax_e32m2();
    const vfloat32m2_t va9 = __riscv_vfmv_v_f_f32m2(kTanhConst.alpha_9, vlmax);
    const vfloat32m2_t va7 = __riscv_vfmv_v_f_f32m2(kTanhConst.alpha_7, vlmax);
    const vfloat32m2_t va5 = __riscv_vfmv_v_f_f32m2(kTanhConst.alpha_5, vlmax);
    const vfloat32m2_t va3 = __riscv_vfmv_v_f_f32m2(kTanhConst.alpha_3, vlmax);
    const vfloat32m2_t va1 = __riscv_vfmv_v_f_f32m2(kTanhConst.alpha_1, vlmax);
    const vfloat32m2_t vb2 = __riscv_vfmv_v_f_f32m2(kTanhConst.beta_2, vlmax);
    const vfloat32m2_t vb0 = __riscv_vfmv_v_f_f32m2(kTanhConst.beta_0, vlmax);

    int64_t rem = size;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(rem));
        vfloat32m2_t x = __riscv_vle32_v_f32m2(in, vl);
        x = __riscv_vfmax_vf_f32m2(x, kTanhConst.LowerRange, vl);
        x = __riscv_vfmin_vf_f32m2(x, kTanhConst.UpperRange, vl);
        vfloat32m2_t x2 = __riscv_vfmul_vv_f32m2(x, x, vl);

        // Interleave P(x^2) and Q(x^2) to hide FMA latency
        vfloat32m2_t p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(x2, kTanhConst.alpha_13, vl),
                                                kTanhConst.alpha_11, vl);
        vfloat32m2_t q = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(x2, kTanhConst.beta_6, vl),
                                                kTanhConst.beta_4, vl);
        p = __riscv_vfmadd_vv_f32m2(p, x2, va9, vl);
        q = __riscv_vfmadd_vv_f32m2(q, x2, vb2, vl);
        p = __riscv_vfmadd_vv_f32m2(p, x2, va7, vl);
        q = __riscv_vfmadd_vv_f32m2(q, x2, vb0, vl);
        p = __riscv_vfmadd_vv_f32m2(p, x2, va5, vl);
        p = __riscv_vfmadd_vv_f32m2(p, x2, va3, vl);
        p = __riscv_vfmadd_vv_f32m2(p, x2, va1, vl);
        p = __riscv_vfmul_vv_f32m2(p, x, vl);

        vfloat32m2_t y = __riscv_vfdiv_vv_f32m2(p, q, vl);
        __riscv_vse32_v_f32m2(out, y, vl);

        in += vl;
        out += vl;
        rem -= static_cast<int64_t>(vl);
    }
}

// ============================================================================
// V2: e32m2 + Hoisted Constants (8 vec groups = 16 regs) + Interleaved Horner + vfrec7 + 2 NR
// Register budget: 8*2 (const) + 4*2 (working) = 24 / 32 vector regs
// ============================================================================
__attribute__((noinline)) static void tanh_f32_v2_m2_nr2(const float* in, float* out, int64_t size) {
    if (size <= 0) return;
    const size_t vlmax = __riscv_vsetvlmax_e32m2();
    const vfloat32m2_t va9  = __riscv_vfmv_v_f_f32m2(kTanhConst.alpha_9, vlmax);
    const vfloat32m2_t va7  = __riscv_vfmv_v_f_f32m2(kTanhConst.alpha_7, vlmax);
    const vfloat32m2_t va5  = __riscv_vfmv_v_f_f32m2(kTanhConst.alpha_5, vlmax);
    const vfloat32m2_t va3  = __riscv_vfmv_v_f_f32m2(kTanhConst.alpha_3, vlmax);
    const vfloat32m2_t va1  = __riscv_vfmv_v_f_f32m2(kTanhConst.alpha_1, vlmax);
    const vfloat32m2_t vb2  = __riscv_vfmv_v_f_f32m2(kTanhConst.beta_2, vlmax);
    const vfloat32m2_t vb0  = __riscv_vfmv_v_f_f32m2(kTanhConst.beta_0, vlmax);
    const vfloat32m2_t vone = __riscv_vfmv_v_f_f32m2(1.0f, vlmax);

    int64_t rem = size;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(rem));
        vfloat32m2_t x = __riscv_vle32_v_f32m2(in, vl);
        x = __riscv_vfmax_vf_f32m2(x, kTanhConst.LowerRange, vl);
        x = __riscv_vfmin_vf_f32m2(x, kTanhConst.UpperRange, vl);
        vfloat32m2_t x2 = __riscv_vfmul_vv_f32m2(x, x, vl);

        vfloat32m2_t p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(x2, kTanhConst.alpha_13, vl),
                                                kTanhConst.alpha_11, vl);
        vfloat32m2_t q = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(x2, kTanhConst.beta_6, vl),
                                                kTanhConst.beta_4, vl);
        p = __riscv_vfmadd_vv_f32m2(p, x2, va9, vl);
        q = __riscv_vfmadd_vv_f32m2(q, x2, vb2, vl);
        p = __riscv_vfmadd_vv_f32m2(p, x2, va7, vl);
        q = __riscv_vfmadd_vv_f32m2(q, x2, vb0, vl);

        // Start vfrec7(q) early so it overlaps with remaining P(x^2) Horner steps!
        vfloat32m2_t r = __riscv_vfrec7_v_f32m2(q, vl);
        p = __riscv_vfmadd_vv_f32m2(p, x2, va5, vl);
        vfloat32m2_t e = __riscv_vfnmsac_vv_f32m2(vone, q, r, vl);  // e1 = 1 - q*r0
        p = __riscv_vfmadd_vv_f32m2(p, x2, va3, vl);
        r = __riscv_vfmacc_vv_f32m2(r, r, e, vl);                  // r1 = r0 + r0*e1
        p = __riscv_vfmadd_vv_f32m2(p, x2, va1, vl);
        e = __riscv_vfnmsub_vv_f32m2(q, r, vone, vl);              // e2 = 1 - q*r1 (q dead!)
        p = __riscv_vfmul_vv_f32m2(p, x, vl);
        r = __riscv_vfmacc_vv_f32m2(r, r, e, vl);                  // r2 = r1 + r1*e2

        vfloat32m2_t y = __riscv_vfmul_vv_f32m2(p, r, vl);
        __riscv_vse32_v_f32m2(out, y, vl);

        in += vl;
        out += vl;
        rem -= static_cast<int64_t>(vl);
    }
}

// ============================================================================
// V3: 4-way unrolled e32m1 + Hoisted Constants (8 regs) + vfrec7 + 2 NR
// Register budget: 8 (const) + 4*4 (4 streams) = 24 / 32 vector regs
// Processes 4*VLMAX(e32m1) = 128 floats/iter on A100, 32 floats/iter on X100.
// ============================================================================
__attribute__((noinline)) static void tanh_f32_v3_m1x4_nr2(const float* in, float* out, int64_t size) {
    if (size <= 0) return;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vfloat32m1_t va9  = __riscv_vfmv_v_f_f32m1(kTanhConst.alpha_9, vlmax);
    const vfloat32m1_t va7  = __riscv_vfmv_v_f_f32m1(kTanhConst.alpha_7, vlmax);
    const vfloat32m1_t va5  = __riscv_vfmv_v_f_f32m1(kTanhConst.alpha_5, vlmax);
    const vfloat32m1_t va3  = __riscv_vfmv_v_f_f32m1(kTanhConst.alpha_3, vlmax);
    const vfloat32m1_t va1  = __riscv_vfmv_v_f_f32m1(kTanhConst.alpha_1, vlmax);
    const vfloat32m1_t vb2  = __riscv_vfmv_v_f_f32m1(kTanhConst.beta_2, vlmax);
    const vfloat32m1_t vb0  = __riscv_vfmv_v_f_f32m1(kTanhConst.beta_0, vlmax);
    const vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vlmax);

    const int64_t step4 = static_cast<int64_t>(vlmax) * 4;
    int64_t rem = size;

    while (rem >= step4) {
        const size_t vl = vlmax;
        vfloat32m1_t x0 = __riscv_vle32_v_f32m1(in, vl);
        vfloat32m1_t x1 = __riscv_vle32_v_f32m1(in + vl, vl);
        vfloat32m1_t x2v = __riscv_vle32_v_f32m1(in + 2 * vl, vl);
        vfloat32m1_t x3 = __riscv_vle32_v_f32m1(in + 3 * vl, vl);

        x0  = __riscv_vfmax_vf_f32m1(x0,  kTanhConst.LowerRange, vl);
        x1  = __riscv_vfmax_vf_f32m1(x1,  kTanhConst.LowerRange, vl);
        x2v = __riscv_vfmax_vf_f32m1(x2v, kTanhConst.LowerRange, vl);
        x3  = __riscv_vfmax_vf_f32m1(x3,  kTanhConst.LowerRange, vl);

        x0  = __riscv_vfmin_vf_f32m1(x0,  kTanhConst.UpperRange, vl);
        x1  = __riscv_vfmin_vf_f32m1(x1,  kTanhConst.UpperRange, vl);
        x2v = __riscv_vfmin_vf_f32m1(x2v, kTanhConst.UpperRange, vl);
        x3  = __riscv_vfmin_vf_f32m1(x3,  kTanhConst.UpperRange, vl);

        vfloat32m1_t z0 = __riscv_vfmul_vv_f32m1(x0,  x0,  vl);
        vfloat32m1_t z1 = __riscv_vfmul_vv_f32m1(x1,  x1,  vl);
        vfloat32m1_t z2 = __riscv_vfmul_vv_f32m1(x2v, x2v, vl);
        vfloat32m1_t z3 = __riscv_vfmul_vv_f32m1(x3,  x3,  vl);

        // Compute Q(z) first and launch vfrec7(q) early while P(z) runs
        vfloat32m1_t q0 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z0, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);
        vfloat32m1_t q1 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z1, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);
        vfloat32m1_t q2 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z2, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);
        vfloat32m1_t q3 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z3, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);

        q0 = __riscv_vfmadd_vv_f32m1(q0, z0, vb2, vl);
        q1 = __riscv_vfmadd_vv_f32m1(q1, z1, vb2, vl);
        q2 = __riscv_vfmadd_vv_f32m1(q2, z2, vb2, vl);
        q3 = __riscv_vfmadd_vv_f32m1(q3, z3, vb2, vl);

        q0 = __riscv_vfmadd_vv_f32m1(q0, z0, vb0, vl);
        q1 = __riscv_vfmadd_vv_f32m1(q1, z1, vb0, vl);
        q2 = __riscv_vfmadd_vv_f32m1(q2, z2, vb0, vl);
        q3 = __riscv_vfmadd_vv_f32m1(q3, z3, vb0, vl);

        // Now P(z) (z0..z3 are dead right after va1)
        vfloat32m1_t p0 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z0, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);
        vfloat32m1_t p1 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z1, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);
        vfloat32m1_t p2 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z2, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);
        vfloat32m1_t p3 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z3, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);

        p0 = __riscv_vfmadd_vv_f32m1(p0, z0, va9, vl);
        p1 = __riscv_vfmadd_vv_f32m1(p1, z1, va9, vl);
        p2 = __riscv_vfmadd_vv_f32m1(p2, z2, va9, vl);
        p3 = __riscv_vfmadd_vv_f32m1(p3, z3, va9, vl);

        p0 = __riscv_vfmadd_vv_f32m1(p0, z0, va7, vl);
        p1 = __riscv_vfmadd_vv_f32m1(p1, z1, va7, vl);
        p2 = __riscv_vfmadd_vv_f32m1(p2, z2, va7, vl);
        p3 = __riscv_vfmadd_vv_f32m1(p3, z3, va7, vl);

        p0 = __riscv_vfmadd_vv_f32m1(p0, z0, va5, vl);
        p1 = __riscv_vfmadd_vv_f32m1(p1, z1, va5, vl);
        p2 = __riscv_vfmadd_vv_f32m1(p2, z2, va5, vl);
        p3 = __riscv_vfmadd_vv_f32m1(p3, z3, va5, vl);

        p0 = __riscv_vfmadd_vv_f32m1(p0, z0, va3, vl);
        p1 = __riscv_vfmadd_vv_f32m1(p1, z1, va3, vl);
        p2 = __riscv_vfmadd_vv_f32m1(p2, z2, va3, vl);
        p3 = __riscv_vfmadd_vv_f32m1(p3, z3, va3, vl);

        p0 = __riscv_vfmadd_vv_f32m1(p0, z0, va1, vl);
        p1 = __riscv_vfmadd_vv_f32m1(p1, z1, va1, vl);
        p2 = __riscv_vfmadd_vv_f32m1(p2, z2, va1, vl);
        p3 = __riscv_vfmadd_vv_f32m1(p3, z3, va1, vl);

        // z0..z3 dead; reuse their 4 regs for r0..r3; x0..x3 dead right after p*x!
        p0 = __riscv_vfmul_vv_f32m1(p0, x0,  vl);
        p1 = __riscv_vfmul_vv_f32m1(p1, x1,  vl);
        p2 = __riscv_vfmul_vv_f32m1(p2, x2v, vl);
        p3 = __riscv_vfmul_vv_f32m1(p3, x3,  vl);

        vfloat32m1_t r0 = __riscv_vfrec7_v_f32m1(q0, vl);
        vfloat32m1_t r1 = __riscv_vfrec7_v_f32m1(q1, vl);
        vfloat32m1_t r2 = __riscv_vfrec7_v_f32m1(q2, vl);
        vfloat32m1_t r3 = __riscv_vfrec7_v_f32m1(q3, vl);

        vfloat32m1_t e0 = __riscv_vfnmsac_vv_f32m1(vone, q0, r0, vl);
        vfloat32m1_t e1 = __riscv_vfnmsac_vv_f32m1(vone, q1, r1, vl);
        vfloat32m1_t e2 = __riscv_vfnmsac_vv_f32m1(vone, q2, r2, vl);
        vfloat32m1_t e3 = __riscv_vfnmsac_vv_f32m1(vone, q3, r3, vl);

        r0 = __riscv_vfmacc_vv_f32m1(r0, r0, e0, vl);
        r1 = __riscv_vfmacc_vv_f32m1(r1, r1, e1, vl);
        r2 = __riscv_vfmacc_vv_f32m1(r2, r2, e2, vl);
        r3 = __riscv_vfmacc_vv_f32m1(r3, r3, e3, vl);

        e0 = __riscv_vfnmsub_vv_f32m1(q0, r0, vone, vl);
        e1 = __riscv_vfnmsub_vv_f32m1(q1, r1, vone, vl);
        e2 = __riscv_vfnmsub_vv_f32m1(q2, r2, vone, vl);
        e3 = __riscv_vfnmsub_vv_f32m1(q3, r3, vone, vl);

        r0 = __riscv_vfmacc_vv_f32m1(r0, r0, e0, vl);
        r1 = __riscv_vfmacc_vv_f32m1(r1, r1, e1, vl);
        r2 = __riscv_vfmacc_vv_f32m1(r2, r2, e2, vl);
        r3 = __riscv_vfmacc_vv_f32m1(r3, r3, e3, vl);

        __riscv_vse32_v_f32m1(out,          __riscv_vfmul_vv_f32m1(p0, r0, vl), vl);
        __riscv_vse32_v_f32m1(out + vl,     __riscv_vfmul_vv_f32m1(p1, r1, vl), vl);
        __riscv_vse32_v_f32m1(out + 2 * vl, __riscv_vfmul_vv_f32m1(p2, r2, vl), vl);
        __riscv_vse32_v_f32m1(out + 3 * vl, __riscv_vfmul_vv_f32m1(p3, r3, vl), vl);

        in  += step4;
        out += step4;
        rem -= step4;
    }

    // Tail loop (0 < rem < 4*vlmax): reuses the exact same 8 hoisted constant regs!
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e32m1(static_cast<size_t>(rem));
        vfloat32m1_t x = __riscv_vle32_v_f32m1(in, vl);
        x = __riscv_vfmax_vf_f32m1(x, kTanhConst.LowerRange, vl);
        x = __riscv_vfmin_vf_f32m1(x, kTanhConst.UpperRange, vl);
        vfloat32m1_t z = __riscv_vfmul_vv_f32m1(x, x, vl);

        vfloat32m1_t p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);
        vfloat32m1_t q = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);
        p = __riscv_vfmadd_vv_f32m1(p, z, va9, vl);
        q = __riscv_vfmadd_vv_f32m1(q, z, vb2, vl);
        p = __riscv_vfmadd_vv_f32m1(p, z, va7, vl);
        q = __riscv_vfmadd_vv_f32m1(q, z, vb0, vl);

        vfloat32m1_t r = __riscv_vfrec7_v_f32m1(q, vl);
        p = __riscv_vfmadd_vv_f32m1(p, z, va5, vl);
        vfloat32m1_t e = __riscv_vfnmsac_vv_f32m1(vone, q, r, vl);
        p = __riscv_vfmadd_vv_f32m1(p, z, va3, vl);
        r = __riscv_vfmacc_vv_f32m1(r, r, e, vl);
        p = __riscv_vfmadd_vv_f32m1(p, z, va1, vl);
        e = __riscv_vfnmsub_vv_f32m1(q, r, vone, vl);
        p = __riscv_vfmul_vv_f32m1(p, x, vl);
        r = __riscv_vfmacc_vv_f32m1(r, r, e, vl);

        __riscv_vse32_v_f32m1(out, __riscv_vfmul_vv_f32m1(p, r, vl), vl);
        in  += vl;
        out += vl;
        rem -= static_cast<int64_t>(vl);
    }
}

// ============================================================================
// V4: 4-way unrolled e32m1 + Hoisted Constants (7 regs) + vfdiv.vv
// Isolates vfrec7+2NR vs vfdiv.vv under identical 4-way ILP.
// ============================================================================
__attribute__((noinline)) static void tanh_f32_v4_m1x4_div(const float* in, float* out, int64_t size) {
    if (size <= 0) return;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vfloat32m1_t va9 = __riscv_vfmv_v_f_f32m1(kTanhConst.alpha_9, vlmax);
    const vfloat32m1_t va7 = __riscv_vfmv_v_f_f32m1(kTanhConst.alpha_7, vlmax);
    const vfloat32m1_t va5 = __riscv_vfmv_v_f_f32m1(kTanhConst.alpha_5, vlmax);
    const vfloat32m1_t va3 = __riscv_vfmv_v_f_f32m1(kTanhConst.alpha_3, vlmax);
    const vfloat32m1_t va1 = __riscv_vfmv_v_f_f32m1(kTanhConst.alpha_1, vlmax);
    const vfloat32m1_t vb2 = __riscv_vfmv_v_f_f32m1(kTanhConst.beta_2, vlmax);
    const vfloat32m1_t vb0 = __riscv_vfmv_v_f_f32m1(kTanhConst.beta_0, vlmax);

    const int64_t step4 = static_cast<int64_t>(vlmax) * 4;
    int64_t rem = size;

    while (rem >= step4) {
        const size_t vl = vlmax;
        vfloat32m1_t x0  = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(__riscv_vle32_v_f32m1(in, vl), kTanhConst.LowerRange, vl), kTanhConst.UpperRange, vl);
        vfloat32m1_t x1  = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(__riscv_vle32_v_f32m1(in + vl, vl), kTanhConst.LowerRange, vl), kTanhConst.UpperRange, vl);
        vfloat32m1_t x2v = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(__riscv_vle32_v_f32m1(in + 2 * vl, vl), kTanhConst.LowerRange, vl), kTanhConst.UpperRange, vl);
        vfloat32m1_t x3  = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(__riscv_vle32_v_f32m1(in + 3 * vl, vl), kTanhConst.LowerRange, vl), kTanhConst.UpperRange, vl);

        vfloat32m1_t z0 = __riscv_vfmul_vv_f32m1(x0,  x0,  vl);
        vfloat32m1_t z1 = __riscv_vfmul_vv_f32m1(x1,  x1,  vl);
        vfloat32m1_t z2 = __riscv_vfmul_vv_f32m1(x2v, x2v, vl);
        vfloat32m1_t z3 = __riscv_vfmul_vv_f32m1(x3,  x3,  vl);

        vfloat32m1_t q0 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z0, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);
        vfloat32m1_t q1 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z1, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);
        vfloat32m1_t q2 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z2, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);
        vfloat32m1_t q3 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z3, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);

        q0 = __riscv_vfmadd_vv_f32m1(q0, z0, vb2, vl);
        q1 = __riscv_vfmadd_vv_f32m1(q1, z1, vb2, vl);
        q2 = __riscv_vfmadd_vv_f32m1(q2, z2, vb2, vl);
        q3 = __riscv_vfmadd_vv_f32m1(q3, z3, vb2, vl);

        q0 = __riscv_vfmadd_vv_f32m1(q0, z0, vb0, vl);
        q1 = __riscv_vfmadd_vv_f32m1(q1, z1, vb0, vl);
        q2 = __riscv_vfmadd_vv_f32m1(q2, z2, vb0, vl);
        q3 = __riscv_vfmadd_vv_f32m1(q3, z3, vb0, vl);

        vfloat32m1_t p0 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z0, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);
        vfloat32m1_t p1 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z1, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);
        vfloat32m1_t p2 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z2, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);
        vfloat32m1_t p3 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z3, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);

        p0 = __riscv_vfmadd_vv_f32m1(p0, z0, va9, vl);
        p1 = __riscv_vfmadd_vv_f32m1(p1, z1, va9, vl);
        p2 = __riscv_vfmadd_vv_f32m1(p2, z2, va9, vl);
        p3 = __riscv_vfmadd_vv_f32m1(p3, z3, va9, vl);

        p0 = __riscv_vfmadd_vv_f32m1(p0, z0, va7, vl);
        p1 = __riscv_vfmadd_vv_f32m1(p1, z1, va7, vl);
        p2 = __riscv_vfmadd_vv_f32m1(p2, z2, va7, vl);
        p3 = __riscv_vfmadd_vv_f32m1(p3, z3, va7, vl);

        p0 = __riscv_vfmadd_vv_f32m1(p0, z0, va5, vl);
        p1 = __riscv_vfmadd_vv_f32m1(p1, z1, va5, vl);
        p2 = __riscv_vfmadd_vv_f32m1(p2, z2, va5, vl);
        p3 = __riscv_vfmadd_vv_f32m1(p3, z3, va5, vl);

        p0 = __riscv_vfmadd_vv_f32m1(p0, z0, va3, vl);
        p1 = __riscv_vfmadd_vv_f32m1(p1, z1, va3, vl);
        p2 = __riscv_vfmadd_vv_f32m1(p2, z2, va3, vl);
        p3 = __riscv_vfmadd_vv_f32m1(p3, z3, va3, vl);

        p0 = __riscv_vfmadd_vv_f32m1(p0, z0, va1, vl);
        p1 = __riscv_vfmadd_vv_f32m1(p1, z1, va1, vl);
        p2 = __riscv_vfmadd_vv_f32m1(p2, z2, va1, vl);
        p3 = __riscv_vfmadd_vv_f32m1(p3, z3, va1, vl);

        p0 = __riscv_vfmul_vv_f32m1(p0, x0,  vl);
        p1 = __riscv_vfmul_vv_f32m1(p1, x1,  vl);
        p2 = __riscv_vfmul_vv_f32m1(p2, x2v, vl);
        p3 = __riscv_vfmul_vv_f32m1(p3, x3,  vl);

        __riscv_vse32_v_f32m1(out,          __riscv_vfdiv_vv_f32m1(p0, q0, vl), vl);
        __riscv_vse32_v_f32m1(out + vl,     __riscv_vfdiv_vv_f32m1(p1, q1, vl), vl);
        __riscv_vse32_v_f32m1(out + 2 * vl, __riscv_vfdiv_vv_f32m1(p2, q2, vl), vl);
        __riscv_vse32_v_f32m1(out + 3 * vl, __riscv_vfdiv_vv_f32m1(p3, q3, vl), vl);

        in  += step4;
        out += step4;
        rem -= step4;
    }

    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e32m1(static_cast<size_t>(rem));
        vfloat32m1_t x = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(__riscv_vle32_v_f32m1(in, vl), kTanhConst.LowerRange, vl), kTanhConst.UpperRange, vl);
        vfloat32m1_t z = __riscv_vfmul_vv_f32m1(x, x, vl);
        vfloat32m1_t p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);
        vfloat32m1_t q = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);
        p = __riscv_vfmadd_vv_f32m1(p, z, va9, vl);
        q = __riscv_vfmadd_vv_f32m1(q, z, vb2, vl);
        p = __riscv_vfmadd_vv_f32m1(p, z, va7, vl);
        q = __riscv_vfmadd_vv_f32m1(q, z, vb0, vl);
        p = __riscv_vfmadd_vv_f32m1(p, z, va5, vl);
        p = __riscv_vfmadd_vv_f32m1(p, z, va3, vl);
        p = __riscv_vfmadd_vv_f32m1(p, z, va1, vl);
        p = __riscv_vfmul_vv_f32m1(p, x, vl);
        __riscv_vse32_v_f32m1(out, __riscv_vfdiv_vv_f32m1(p, q, vl), vl);
        in  += vl;
        out += vl;
        rem -= static_cast<int64_t>(vl);
    }
}

// ============================================================================
// V5: e32m4 + ZERO hoisted poly constants (vfmul.vv + vfadd.vf) + vfrec7 + 2 NR
// Ablation: tests wide m4 with scalar-broadcast vfadd.vf vs m1x4/m2 hoisted vfmadd.vv.
// Register budget: 1*4 (vone) + 4*4 (working) = 20 / 32 vector regs
// ============================================================================
__attribute__((noinline)) static void tanh_f32_v5_m4_vfadd_nr2(const float* in, float* out, int64_t size) {
    if (size <= 0) return;
    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    const vfloat32m4_t vone = __riscv_vfmv_v_f_f32m4(1.0f, vlmax);

    int64_t rem = size;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(rem));
        vfloat32m4_t x = __riscv_vle32_v_f32m4(in, vl);
        x = __riscv_vfmax_vf_f32m4(x, kTanhConst.LowerRange, vl);
        x = __riscv_vfmin_vf_f32m4(x, kTanhConst.UpperRange, vl);
        vfloat32m4_t z = __riscv_vfmul_vv_f32m4(x, x, vl);

        vfloat32m4_t p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(z, kTanhConst.alpha_13, vl), kTanhConst.alpha_11, vl);
        vfloat32m4_t q = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(z, kTanhConst.beta_6, vl), kTanhConst.beta_4, vl);
        p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, z, vl), kTanhConst.alpha_9, vl);
        q = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(q, z, vl), kTanhConst.beta_2, vl);
        p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, z, vl), kTanhConst.alpha_7, vl);
        q = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(q, z, vl), kTanhConst.beta_0, vl);

        vfloat32m4_t r = __riscv_vfrec7_v_f32m4(q, vl);
        p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, z, vl), kTanhConst.alpha_5, vl);
        vfloat32m4_t e = __riscv_vfnmsac_vv_f32m4(vone, q, r, vl);
        p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, z, vl), kTanhConst.alpha_3, vl);
        r = __riscv_vfmacc_vv_f32m4(r, r, e, vl);
        p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, z, vl), kTanhConst.alpha_1, vl);
        e = __riscv_vfnmsub_vv_f32m4(q, r, vone, vl);
        p = __riscv_vfmul_vv_f32m4(p, x, vl);
        r = __riscv_vfmacc_vv_f32m4(r, r, e, vl);

        __riscv_vse32_v_f32m4(out, __riscv_vfmul_vv_f32m4(p, r, vl), vl);
        in  += vl;
        out += vl;
        rem -= static_cast<int64_t>(vl);
    }
}

}  // namespace tanh_proto
