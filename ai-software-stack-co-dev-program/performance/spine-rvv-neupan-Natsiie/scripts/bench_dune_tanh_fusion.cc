#include "spe_kernel_cxx.h"
#include "tanh_rvv_opt.h"

#include <riscv_vector.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef USE_SPERT
#include <sched.h>
#include <spert_abi.h>
#else
#include <sched.h>
#endif

namespace sk_rvv = mlir::speir::spekernel::rvv;

static inline void run_spine_ln_f32(const float* in, const float* gamma, const float* beta,
                                    float* out, int64_t n, int64_t c, double eps) {
    const int64_t rb = c * static_cast<int64_t>(sizeof(float));
    sk_rvv::spe_layernorm_nc<float>(const_cast<float*>(in), 0, rb, sizeof(float),
                                    const_cast<float*>(gamma), 0, const_cast<float*>(beta), 0,
                                    out, 0, rb, sizeof(float), n, c, static_cast<float>(eps), nullptr);
}

static inline void do_not_optimize(const float* p) {
    __asm__ volatile("" : : "r"(p) : "memory");
}

static inline double fast_sqrt_d(double x) {
    double r;
    __asm__("fsqrt.d %0, %1" : "=f"(r) : "f"(x));
    return r;
}

// ============================================================================
// Exact VLA 2-tier Tanh matching spine-kernel feat/unary-tanh-rvv
// ============================================================================
__attribute__((noinline)) static void tanh_rvv_vla_opt(const float* in, float* out, int64_t size) {
    if (__riscv_vsetvlmax_e32m1() >= 16) {
        tanh_proto::tanh_f32_v3_m1x4_nr2(in, out, size);
    } else {
        tanh_proto::tanh_f32_v2_m2_nr2(in, out, size);
    }
}

// ============================================================================
// Fused LayerNorm(NC) + Tanh (in-register, zero intermediate DRAM/L2 trip)
// Supports C <= VLMAX(e32m1) (A100 C<=32: 4-row e32m1, 27/32 regs, 0 spills)
// and C <= VLMAX(e32m4) (X100 C<=32: 2-row e32m4, 0 spills).
// ============================================================================
static inline vfloat32m4_t tanh_inline_m4(vfloat32m4_t x, size_t vl) {
    const auto& c = tanh_proto::kTanhConst;
    x = __riscv_vfmax_vf_f32m4(x, c.LowerRange, vl);
    x = __riscv_vfmin_vf_f32m4(x, c.UpperRange, vl);
    vfloat32m4_t z = __riscv_vfmul_vv_f32m4(x, x, vl);

    vfloat32m4_t p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(z, c.alpha_13, vl), c.alpha_11, vl);
    vfloat32m4_t q = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(z, c.beta_6, vl), c.beta_4, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, z, vl), c.alpha_9, vl);
    q = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(q, z, vl), c.beta_2, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, z, vl), c.alpha_7, vl);
    q = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(q, z, vl), c.beta_0, vl);

    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, z, vl), c.alpha_5, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, z, vl), c.alpha_3, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, z, vl), c.alpha_1, vl);
    p = __riscv_vfmul_vv_f32m4(p, x, vl);  // x and z are now dead -> frees 2 m4 groups!

    vfloat32m4_t r = __riscv_vfrec7_v_f32m4(q, vl);
    vfloat32m4_t e = __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(q, r, vl), 1.0f, vl);
    r = __riscv_vfmacc_vv_f32m4(r, r, e, vl);
    e = __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(q, r, vl), 1.0f, vl);
    r = __riscv_vfmacc_vv_f32m4(r, r, e, vl);

    return __riscv_vfmul_vv_f32m4(p, r, vl);
}

__attribute__((noinline)) static void layernorm_tanh_fused_f32(
    const float* in, const float* gamma, const float* beta, float* out,
    int64_t n, int64_t c, double eps) {
    const size_t vlmax_m1 = __riscv_vsetvlmax_e32m1();
    const size_t vlmax_m4 = __riscv_vsetvlmax_e32m4();
    const double inv_c    = 1.0 / static_cast<double>(c);
    const auto&  tc       = tanh_proto::kTanhConst;

    if (static_cast<size_t>(c) <= vlmax_m1) {
        // Tier 1 Fused (A100 C<=32): 4-row e32m1, 11 hoisted + 16 live = 27/32 regs
        const size_t vl        = __riscv_vsetvl_e32m1(static_cast<size_t>(c));
        const vfloat32m1_t vg  = __riscv_vle32_v_f32m1(gamma, vl);
        const vfloat32m1_t vb  = __riscv_vle32_v_f32m1(beta, vl);
        const vfloat32m1_t v0  = __riscv_vfmv_s_f_f32m1(0.0f, 1);

        const vfloat32m1_t va9  = __riscv_vfmv_v_f_f32m1(tc.alpha_9, vl);
        const vfloat32m1_t va7  = __riscv_vfmv_v_f_f32m1(tc.alpha_7, vl);
        const vfloat32m1_t va5  = __riscv_vfmv_v_f_f32m1(tc.alpha_5, vl);
        const vfloat32m1_t va3  = __riscv_vfmv_v_f_f32m1(tc.alpha_3, vl);
        const vfloat32m1_t va1  = __riscv_vfmv_v_f_f32m1(tc.alpha_1, vl);
        const vfloat32m1_t vb2  = __riscv_vfmv_v_f_f32m1(tc.beta_2, vl);
        const vfloat32m1_t vb0  = __riscv_vfmv_v_f_f32m1(tc.beta_0, vl);
        const vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);

        int64_t row = 0;
        for (; row + 3 < n; row += 4) {
            const float* r0 = in + row * c;
            const float* r1 = r0 + c;
            const float* r2 = r1 + c;
            const float* r3 = r2 + c;

            vfloat32m1_t x0 = __riscv_vle32_v_f32m1(r0, vl);
            vfloat32m1_t x1 = __riscv_vle32_v_f32m1(r1, vl);
            vfloat32m1_t x2 = __riscv_vle32_v_f32m1(r2, vl);
            vfloat32m1_t x3 = __riscv_vle32_v_f32m1(r3, vl);

            double m0 = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(x0, v0, vl))) * inv_c;
            double m1 = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(x1, v0, vl))) * inv_c;
            double m2 = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(x2, v0, vl))) * inv_c;
            double m3 = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(x3, v0, vl))) * inv_c;

            x0 = __riscv_vfsub_vf_f32m1(x0, static_cast<float>(m0), vl);
            x1 = __riscv_vfsub_vf_f32m1(x1, static_cast<float>(m1), vl);
            x2 = __riscv_vfsub_vf_f32m1(x2, static_cast<float>(m2), vl);
            x3 = __riscv_vfsub_vf_f32m1(x3, static_cast<float>(m3), vl);

            vfloat32m1_t s0 = __riscv_vfmul_vv_f32m1(x0, x0, vl);
            vfloat32m1_t s1 = __riscv_vfmul_vv_f32m1(x1, x1, vl);
            vfloat32m1_t s2 = __riscv_vfmul_vv_f32m1(x2, x2, vl);
            vfloat32m1_t s3 = __riscv_vfmul_vv_f32m1(x3, x3, vl);

            double sq0 = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(s0, v0, vl)));
            double sq1 = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(s1, v0, vl)));
            double sq2 = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(s2, v0, vl)));
            double sq3 = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(s3, v0, vl)));

            float inv0 = static_cast<float>(1.0 / fast_sqrt_d(sq0 * inv_c + eps));
            float inv1 = static_cast<float>(1.0 / fast_sqrt_d(sq1 * inv_c + eps));
            float inv2 = static_cast<float>(1.0 / fast_sqrt_d(sq2 * inv_c + eps));
            float inv3 = static_cast<float>(1.0 / fast_sqrt_d(sq3 * inv_c + eps));

            // Affine scale+shift in-register: y = (dx * inv) * gamma + beta
            x0 = __riscv_vfmadd_vv_f32m1(__riscv_vfmul_vf_f32m1(x0, inv0, vl), vg, vb, vl);
            x1 = __riscv_vfmadd_vv_f32m1(__riscv_vfmul_vf_f32m1(x1, inv1, vl), vg, vb, vl);
            x2 = __riscv_vfmadd_vv_f32m1(__riscv_vfmul_vf_f32m1(x2, inv2, vl), vg, vb, vl);
            x3 = __riscv_vfmadd_vv_f32m1(__riscv_vfmul_vf_f32m1(x3, inv3, vl), vg, vb, vl);

            // --- FUSED TANH IN REGISTERS (zero intermediate store/load!) ---
            x0 = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(x0, tc.LowerRange, vl), tc.UpperRange, vl);
            x1 = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(x1, tc.LowerRange, vl), tc.UpperRange, vl);
            x2 = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(x2, tc.LowerRange, vl), tc.UpperRange, vl);
            x3 = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(x3, tc.LowerRange, vl), tc.UpperRange, vl);

            vfloat32m1_t z0 = __riscv_vfmul_vv_f32m1(x0, x0, vl);
            vfloat32m1_t z1 = __riscv_vfmul_vv_f32m1(x1, x1, vl);
            vfloat32m1_t z2 = __riscv_vfmul_vv_f32m1(x2, x2, vl);
            vfloat32m1_t z3 = __riscv_vfmul_vv_f32m1(x3, x3, vl);

            vfloat32m1_t q0 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z0, tc.beta_6, vl), tc.beta_4, vl);
            vfloat32m1_t q1 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z1, tc.beta_6, vl), tc.beta_4, vl);
            vfloat32m1_t q2 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z2, tc.beta_6, vl), tc.beta_4, vl);
            vfloat32m1_t q3 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z3, tc.beta_6, vl), tc.beta_4, vl);

            q0 = __riscv_vfmadd_vv_f32m1(q0, z0, vb2, vl);
            q1 = __riscv_vfmadd_vv_f32m1(q1, z1, vb2, vl);
            q2 = __riscv_vfmadd_vv_f32m1(q2, z2, vb2, vl);
            q3 = __riscv_vfmadd_vv_f32m1(q3, z3, vb2, vl);

            q0 = __riscv_vfmadd_vv_f32m1(q0, z0, vb0, vl);
            q1 = __riscv_vfmadd_vv_f32m1(q1, z1, vb0, vl);
            q2 = __riscv_vfmadd_vv_f32m1(q2, z2, vb0, vl);
            q3 = __riscv_vfmadd_vv_f32m1(q3, z3, vb0, vl);

            vfloat32m1_t p0 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z0, tc.alpha_13, vl), tc.alpha_11, vl);
            vfloat32m1_t p1 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z1, tc.alpha_13, vl), tc.alpha_11, vl);
            vfloat32m1_t p2 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z2, tc.alpha_13, vl), tc.alpha_11, vl);
            vfloat32m1_t p3 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z3, tc.alpha_13, vl), tc.alpha_11, vl);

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

            p0 = __riscv_vfmul_vv_f32m1(p0, x0, vl);
            p1 = __riscv_vfmul_vv_f32m1(p1, x1, vl);
            p2 = __riscv_vfmul_vv_f32m1(p2, x2, vl);
            p3 = __riscv_vfmul_vv_f32m1(p3, x3, vl);

            vfloat32m1_t t0 = __riscv_vfrec7_v_f32m1(q0, vl);
            vfloat32m1_t t1 = __riscv_vfrec7_v_f32m1(q1, vl);
            vfloat32m1_t t2 = __riscv_vfrec7_v_f32m1(q2, vl);
            vfloat32m1_t t3 = __riscv_vfrec7_v_f32m1(q3, vl);

            vfloat32m1_t e0 = __riscv_vfnmsac_vv_f32m1(vone, q0, t0, vl);
            vfloat32m1_t e1 = __riscv_vfnmsac_vv_f32m1(vone, q1, t1, vl);
            vfloat32m1_t e2 = __riscv_vfnmsac_vv_f32m1(vone, q2, t2, vl);
            vfloat32m1_t e3 = __riscv_vfnmsac_vv_f32m1(vone, q3, t3, vl);

            t0 = __riscv_vfmacc_vv_f32m1(t0, t0, e0, vl);
            t1 = __riscv_vfmacc_vv_f32m1(t1, t1, e1, vl);
            t2 = __riscv_vfmacc_vv_f32m1(t2, t2, e2, vl);
            t3 = __riscv_vfmacc_vv_f32m1(t3, t3, e3, vl);

            e0 = __riscv_vfnmsub_vv_f32m1(q0, t0, vone, vl);
            e1 = __riscv_vfnmsub_vv_f32m1(q1, t1, vone, vl);
            e2 = __riscv_vfnmsub_vv_f32m1(q2, t2, vone, vl);
            e3 = __riscv_vfnmsub_vv_f32m1(q3, t3, vone, vl);

            t0 = __riscv_vfmacc_vv_f32m1(t0, t0, e0, vl);
            t1 = __riscv_vfmacc_vv_f32m1(t1, t1, e1, vl);
            t2 = __riscv_vfmacc_vv_f32m1(t2, t2, e2, vl);
            t3 = __riscv_vfmacc_vv_f32m1(t3, t3, e3, vl);

            float* o0 = out + row * c;
            __riscv_vse32_v_f32m1(o0,         __riscv_vfmul_vv_f32m1(p0, t0, vl), vl);
            __riscv_vse32_v_f32m1(o0 + c,     __riscv_vfmul_vv_f32m1(p1, t1, vl), vl);
            __riscv_vse32_v_f32m1(o0 + 2 * c, __riscv_vfmul_vv_f32m1(p2, t2, vl), vl);
            __riscv_vse32_v_f32m1(o0 + 3 * c, __riscv_vfmul_vv_f32m1(p3, t3, vl), vl);
        }
        for (; row < n; ++row) {
            vfloat32m1_t x = __riscv_vle32_v_f32m1(in + row * c, vl);
            double m = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(x, v0, vl))) * inv_c;
            x = __riscv_vfsub_vf_f32m1(x, static_cast<float>(m), vl);
            double sq = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x, x, vl), v0, vl)));
            float inv = static_cast<float>(1.0 / fast_sqrt_d(sq * inv_c + eps));
            x = __riscv_vfmadd_vv_f32m1(__riscv_vfmul_vf_f32m1(x, inv, vl), vg, vb, vl);

            x = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(x, tc.LowerRange, vl), tc.UpperRange, vl);
            vfloat32m1_t z = __riscv_vfmul_vv_f32m1(x, x, vl);
            vfloat32m1_t q = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z, tc.beta_6, vl), tc.beta_4, vl);
            q = __riscv_vfmadd_vv_f32m1(q, z, vb2, vl);
            q = __riscv_vfmadd_vv_f32m1(q, z, vb0, vl);
            vfloat32m1_t p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z, tc.alpha_13, vl), tc.alpha_11, vl);
            p = __riscv_vfmadd_vv_f32m1(p, z, va9, vl);
            p = __riscv_vfmadd_vv_f32m1(p, z, va7, vl);
            p = __riscv_vfmadd_vv_f32m1(p, z, va5, vl);
            p = __riscv_vfmadd_vv_f32m1(p, z, va3, vl);
            p = __riscv_vfmadd_vv_f32m1(p, z, va1, vl);
            p = __riscv_vfmul_vv_f32m1(p, x, vl);
            vfloat32m1_t r = __riscv_vfrec7_v_f32m1(q, vl);
            vfloat32m1_t e = __riscv_vfnmsac_vv_f32m1(vone, q, r, vl);
            r = __riscv_vfmacc_vv_f32m1(r, r, e, vl);
            e = __riscv_vfnmsub_vv_f32m1(q, r, vone, vl);
            r = __riscv_vfmacc_vv_f32m1(r, r, e, vl);
            __riscv_vse32_v_f32m1(out + row * c, __riscv_vfmul_vv_f32m1(p, r, vl), vl);
        }
    } else if (static_cast<size_t>(c) <= vlmax_m4) {
        // Tier 3 Fused (X100 C=32): 1-row e32m4 + in-register Tanh
        // Register budget: vg(1) + vb(1) + x/z/p/q/r(5) = 7/8 m4 groups -> 0 spills!
        const size_t vl       = __riscv_vsetvl_e32m4(static_cast<size_t>(c));
        const vfloat32m4_t vg = __riscv_vle32_v_f32m4(gamma, vl);
        const vfloat32m4_t vb = __riscv_vle32_v_f32m4(beta, vl);
        const vfloat32m1_t v0 = __riscv_vfmv_s_f_f32m1(0.0f, 1);

        for (int64_t row = 0; row < n; ++row) {
            vfloat32m4_t x = __riscv_vle32_v_f32m4(in + row * c, vl);
            double m = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(x, v0, vl))) * inv_c;
            x = __riscv_vfsub_vf_f32m4(x, static_cast<float>(m), vl);
            double sq = static_cast<double>(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(x, x, vl), v0, vl)));
            float inv = static_cast<float>(1.0 / fast_sqrt_d(sq * inv_c + eps));
            x = __riscv_vfmadd_vv_f32m4(__riscv_vfmul_vf_f32m4(x, inv, vl), vg, vb, vl);
            __riscv_vse32_v_f32m4(out + row * c, tanh_inline_m4(x, vl), vl);
        }
    } else {
        run_spine_ln_f32(in, gamma, beta, out, n, c, eps);
        tanh_rvv_vla_opt(out, out, n * c);
    }
}

// ============================================================================
// NeuPAN DUNE Network (exact 6-layer ObsPointNet from model_5000.pth)
// ============================================================================
struct DuneWeights {
    std::vector<float> w0, b0, ln1w, ln1b, w3, b3, w5, b5, ln6w, ln6b, w8, b8, w10, b10, ln11w, ln11b, w13, b13;
    std::vector<float> w0_t, w3_t, w5_t, w8_t, w10_t, w13_t;

    static std::vector<float> transpose(const std::vector<float>& w, int out_d, int in_d) {
        std::vector<float> wt(static_cast<size_t>(in_d * out_d));
        for (int o = 0; o < out_d; ++o)
            for (int i = 0; i < in_d; ++i)
                wt[static_cast<size_t>(i * out_d + o)] = w[static_cast<size_t>(o * in_d + i)];
        return wt;
    }

    bool load(const char* path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        auto read_vec = [&](std::vector<float>& v, uint32_t expected) -> bool {
            uint32_t sz = 0;
            f.read(reinterpret_cast<char*>(&sz), sizeof(sz));
            if (!f || sz != expected) return false;
            v.resize(sz);
            f.read(reinterpret_cast<char*>(v.data()), sz * sizeof(float));
            return static_cast<bool>(f);
        };
        bool ok = read_vec(w0, 32 * 2) && read_vec(b0, 32) &&
                  read_vec(ln1w, 32) && read_vec(ln1b, 32) &&
                  read_vec(w3, 32 * 32) && read_vec(b3, 32) &&
                  read_vec(w5, 32 * 32) && read_vec(b5, 32) &&
                  read_vec(ln6w, 32) && read_vec(ln6b, 32) &&
                  read_vec(w8, 32 * 32) && read_vec(b8, 32) &&
                  read_vec(w10, 32 * 32) && read_vec(b10, 32) &&
                  read_vec(ln11w, 32) && read_vec(ln11b, 32) &&
                  read_vec(w13, 4 * 32) && read_vec(b13, 4);
        if (!ok) return false;
        w0_t  = transpose(w0, 32, 2);
        w3_t  = transpose(w3, 32, 32);
        w5_t  = transpose(w5, 32, 32);
        w8_t  = transpose(w8, 32, 32);
        w10_t = transpose(w10, 32, 32);
        w13_t = transpose(w13, 4, 32);
        return true;
    }
};

static void linear_rvv(const float* x, const float* wt, const float* bias, float* y, int64_t n, int in_d, int out_d) {
    for (int64_t i = 0; i < n; ++i) {
        const float* xr = x + i * in_d;
        float* yr       = y + i * out_d;
        int o           = 0;
        while (o < out_d) {
            size_t vl       = __riscv_vsetvl_e32m1(static_cast<size_t>(out_d - o));
            vfloat32m1_t va = __riscv_vle32_v_f32m1(bias + o, vl);
            for (int k = 0; k < in_d; ++k) {
                vfloat32m1_t vw = __riscv_vle32_v_f32m1(wt + k * out_d + o, vl);
                va              = __riscv_vfmacc_vf_f32m1(va, xr[k], vw, vl);
            }
            __riscv_vse32_v_f32m1(yr + o, va, vl);
            o += static_cast<int>(vl);
        }
    }
}

static void relu_rvv(float* x, int64_t count) {
    int64_t i = 0;
    while (i < count) {
        size_t vl       = __riscv_vsetvl_e32m4(static_cast<size_t>(count - i));
        vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
        vx              = __riscv_vfmax_vf_f32m4(vx, 0.0f, vl);
        __riscv_vse32_v_f32m4(x + i, vx, vl);
        i += static_cast<int64_t>(vl);
    }
}

static void tanh_scalar(const float* in, float* out, int64_t count) {
    for (int64_t i = 0; i < count; ++i) out[i] = std::tanh(in[i]);
}

static void dune_ref_fp64(const float* in, const DuneWeights& w, float* out, int64_t n) {
    const double eps = 1e-5;
    auto lin = [](const std::vector<double>& x, const std::vector<float>& wt, const std::vector<float>& b,
                  int64_t n_rows, int in_d, int out_d) {
        std::vector<double> y(static_cast<size_t>(n_rows * out_d));
        for (int64_t i = 0; i < n_rows; ++i)
            for (int o = 0; o < out_d; ++o) {
                double s = static_cast<double>(b[static_cast<size_t>(o)]);
                for (int k = 0; k < in_d; ++k)
                    s += x[static_cast<size_t>(i * in_d + k)] * static_cast<double>(wt[static_cast<size_t>(k * out_d + o)]);
                y[static_cast<size_t>(i * out_d + o)] = s;
            }
        return y;
    };
    auto ln = [&](std::vector<double>& x, const std::vector<float>& g, const std::vector<float>& b, int64_t n_rows, int c) {
        for (int64_t i = 0; i < n_rows; ++i) {
            double s = 0.0;
            for (int j = 0; j < c; ++j) s += x[static_cast<size_t>(i * c + j)];
            double m = s / c, sq = 0.0;
            for (int j = 0; j < c; ++j) { double d = x[static_cast<size_t>(i * c + j)] - m; sq += d * d; }
            double inv = 1.0 / std::sqrt(sq / c + eps);
            for (int j = 0; j < c; ++j)
                x[static_cast<size_t>(i * c + j)] = (x[static_cast<size_t>(i * c + j)] - m) * inv * g[static_cast<size_t>(j)] + b[static_cast<size_t>(j)];
        }
    };
    std::vector<double> cur(static_cast<size_t>(n * 2));
    for (int64_t i = 0; i < n * 2; ++i) cur[static_cast<size_t>(i)] = static_cast<double>(in[i]);
    cur = lin(cur, w.w0_t, w.b0, n, 2, 32);  ln(cur, w.ln1w, w.ln1b, n, 32);  for (auto& v : cur) v = std::tanh(v);
    cur = lin(cur, w.w3_t, w.b3, n, 32, 32); for (auto& v : cur) v = v > 0.0 ? v : 0.0;
    cur = lin(cur, w.w5_t, w.b5, n, 32, 32); ln(cur, w.ln6w, w.ln6b, n, 32);  for (auto& v : cur) v = std::tanh(v);
    cur = lin(cur, w.w8_t, w.b8, n, 32, 32); for (auto& v : cur) v = v > 0.0 ? v : 0.0;
    cur = lin(cur, w.w10_t, w.b10, n, 32, 32); ln(cur, w.ln11w, w.ln11b, n, 32); for (auto& v : cur) v = std::tanh(v);
    cur = lin(cur, w.w13_t, w.b13, n, 32, 4);
    for (int64_t i = 0; i < n * 4; ++i) out[i] = static_cast<float>(cur[static_cast<size_t>(i)] > 0.0 ? cur[static_cast<size_t>(i)] : 0.0);
}

struct Breakdown {
    double linear_us  = 0.0;
    double ln_tanh_us = 0.0;
    double relu_us    = 0.0;
    double total_us   = 0.0;
};

// mode:
//   0 = Opt LN + Scalar std::tanh         (PR1 baseline)
//   1 = Opt LN + Base SpineKernel Tanh    (original m8+vfdiv)
//   2 = Opt LN + Opt VLA RVV Tanh         (PR2 standalone)
//   3 = Fused LN+Tanh in-register         (fusion)
static Breakdown dune_forward(const float* in, const DuneWeights& w,
                              float* buf_a, float* buf_b, float* out,
                              int64_t n, int mode) {
    constexpr double eps = 1e-5;
    Breakdown bd;
    auto run_ln_tanh = [&](const float* src, const float* g, const float* b, float* dst) {
        auto t0 = std::chrono::steady_clock::now();
        if (mode == 3) {
            layernorm_tanh_fused_f32(src, g, b, dst, n, 32, eps);
        } else {
            run_spine_ln_f32(src, g, b, dst, n, 32, eps);
            if (mode == 0) tanh_scalar(dst, dst, n * 32);
            else if (mode == 1) tanh_proto::tanh_f32_baseline(dst, dst, n * 32);
            else tanh_rvv_vla_opt(dst, dst, n * 32);
        }
        auto t1 = std::chrono::steady_clock::now();
        bd.ln_tanh_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    };
    auto run_lin = [&](const float* x, const std::vector<float>& wt, const std::vector<float>& b, float* y, int in_d, int out_d) {
        auto t0 = std::chrono::steady_clock::now();
        linear_rvv(x, wt.data(), b.data(), y, n, in_d, out_d);
        auto t1 = std::chrono::steady_clock::now();
        bd.linear_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    };
    auto run_relu = [&](float* x, int64_t cnt) {
        auto t0 = std::chrono::steady_clock::now();
        relu_rvv(x, cnt);
        auto t1 = std::chrono::steady_clock::now();
        bd.relu_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    auto tall0 = std::chrono::steady_clock::now();
    run_lin(in, w.w0_t, w.b0, buf_a, 2, 32);
    run_ln_tanh(buf_a, w.ln1w.data(), w.ln1b.data(), buf_b);

    run_lin(buf_b, w.w3_t, w.b3, buf_a, 32, 32);
    run_relu(buf_a, n * 32);

    run_lin(buf_a, w.w5_t, w.b5, buf_b, 32, 32);
    run_ln_tanh(buf_b, w.ln6w.data(), w.ln6b.data(), buf_a);

    run_lin(buf_a, w.w8_t, w.b8, buf_b, 32, 32);
    run_relu(buf_b, n * 32);

    run_lin(buf_b, w.w10_t, w.b10, buf_a, 32, 32);
    run_ln_tanh(buf_a, w.ln11w.data(), w.ln11b.data(), buf_b);

    run_lin(buf_b, w.w13_t, w.b13, out, 32, 4);
    run_relu(out, n * 4);
    auto tall1 = std::chrono::steady_clock::now();
    bd.total_us = std::chrono::duration<double, std::micro>(tall1 - tall0).count();
    do_not_optimize(out);
    return bd;
}

static double p50(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Args {
    const char* weights;
    const char* csv;
    int rounds;
};

static int run_bench(const Args& args) {
    DuneWeights w;
    if (!w.load(args.weights)) {
        std::printf("ERROR: failed to load %s\n", args.weights);
        return 1;
    }
    const size_t vlenb = __riscv_vlenb();
    const int cpu      = sched_getcpu();
    std::printf("=== NeuPAN DUNE End-to-End: Scalar Tanh -> Base RVV Tanh -> Opt RVV Tanh -> Fused LN+Tanh ===\n");
    std::printf("CPU=%d | VLEN=%zu bits | VLMAX(e32m1)=%zu | rounds=%d (AB/BA)\n\n",
                cpu, vlenb * 8, __riscv_vsetvlmax_e32m1(), args.rounds);

    std::ofstream csv;
    if (args.csv && args.csv[0]) {
        csv.open(args.csv);
        csv << "cpu,vlen_bits,N,round,order,m0_total,m0_lntanh,m1_total,m1_lntanh,m2_total,m2_lntanh,m3_total,m3_lntanh,lin_us\n";
    }

    const std::vector<int64_t> batches = {1100, 2200, 4400};
    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    std::printf("%-6s | %18s | %18s | %18s | %18s | MaxErr(m2/m3)\n",
                "N", "M0:ScalarTanh", "M1:BaseRVVTanh", "M2:OptRVVTanh", "M3:FusedLN+Tanh");
    std::printf("-------+--------------------+--------------------+--------------------+--------------------+--------------\n");

    for (int64_t n : batches) {
        std::vector<float> in(static_cast<size_t>(n * 2));
        for (auto& v : in) v = dist(rng);
        std::vector<float> buf_a(static_cast<size_t>(n * 32));
        std::vector<float> buf_b(static_cast<size_t>(n * 32));
        std::vector<float> out_ref(static_cast<size_t>(n * 4));
        std::vector<float> out_m[4];
        for (int m = 0; m < 4; ++m) out_m[m].resize(static_cast<size_t>(n * 4));

        dune_ref_fp64(in.data(), w, out_ref.data(), n);
        double errs[4] = {};
        for (int m = 0; m < 4; ++m) {
            dune_forward(in.data(), w, buf_a.data(), buf_b.data(), out_m[m].data(), n, m);
            for (size_t i = 0; i < out_ref.size(); ++i)
                errs[m] = std::max(errs[m], std::fabs(static_cast<double>(out_m[m][i]) - static_cast<double>(out_ref[i])));
        }

        // Warmup
        for (int r = 0; r < 3; ++r)
            for (int m = 0; m < 4; ++m) dune_forward(in.data(), w, buf_a.data(), buf_b.data(), out_m[m].data(), n, m);

        std::vector<double> tot[4], lnt[4], lin_v;
        for (int m = 0; m < 4; ++m) { tot[m].resize(args.rounds); lnt[m].resize(args.rounds); }
        lin_v.resize(args.rounds);

        for (int r = 0; r < args.rounds; ++r) {
            bool fwd = (r % 2 == 0);
            Breakdown bd[4];
            if (fwd) {
                for (int m = 0; m < 4; ++m) bd[m] = dune_forward(in.data(), w, buf_a.data(), buf_b.data(), out_m[m].data(), n, m);
            } else {
                for (int m = 3; m >= 0; --m) bd[m] = dune_forward(in.data(), w, buf_a.data(), buf_b.data(), out_m[m].data(), n, m);
            }
            for (int m = 0; m < 4; ++m) { tot[m][r] = bd[m].total_us; lnt[m][r] = bd[m].ln_tanh_us; }
            lin_v[r] = bd[3].linear_us;
            if (csv.is_open()) {
                csv << cpu << "," << (vlenb * 8) << "," << n << "," << r << "," << (fwd ? "FWD" : "REV")
                    << "," << bd[0].total_us << "," << bd[0].ln_tanh_us
                    << "," << bd[1].total_us << "," << bd[1].ln_tanh_us
                    << "," << bd[2].total_us << "," << bd[2].ln_tanh_us
                    << "," << bd[3].total_us << "," << bd[3].ln_tanh_us
                    << "," << bd[3].linear_us << "\n";
            }
        }

        std::printf("%-6ld | %7.1f (%6.1f) | %7.1f (%6.1f) | %7.1f (%6.1f) | %7.1f (%6.1f) | %.2e/%.2e\n",
                    (long)n,
                    p50(tot[0]), p50(lnt[0]),
                    p50(tot[1]), p50(lnt[1]),
                    p50(tot[2]), p50(lnt[2]),
                    p50(tot[3]), p50(lnt[3]),
                    errs[2], errs[3]);
        if (n == 1100) {
            std::printf("  [N=1100 Detail] Linear(6 layers) P50 = %.1f us | 3x(LN+Tanh): M0=%.1f -> M1=%.1f -> M2=%.1f -> M3=%.1f us\n",
                        p50(lin_v), p50(lnt[0]), p50(lnt[1]), p50(lnt[2]), p50(lnt[3]));
            std::printf("  [N=1100 Gain]   OptRVV vs BaseRVV 3x(LN+Tanh): %.2fx | Fused vs OptRVV 3x(LN+Tanh): %.2fx | End-to-end vs Scalar: %.2fx\n",
                        p50(lnt[1]) / p50(lnt[2]), p50(lnt[2]) / p50(lnt[3]), p50(tot[0]) / p50(tot[3]));
        }
    }
    return 0;
}

#ifdef USE_SPERT
struct WP { Args a; int rc; };
static void worker(int64_t, void* p) { auto* wp = static_cast<WP*>(p); wp->rc = run_bench(wp->a); }
#endif

int main(int argc, char** argv) {
    Args a{"./neupan_dune_weights.bin", "", 20};
    if (argc > 1) a.weights = argv[1];
    if (argc > 2) a.csv = argv[2];
    if (argc > 3) a.rounds = std::atoi(argv[3]);
#ifdef USE_SPERT
    WP wp{a, 1};
    int64_t core = 8;
    int64_t stream = spine_require_stream_with_config(1, &core);
    if (!stream) return 1;
    spine_parallel_dispatch_1d(stream, (void*)worker, &wp, 1);
    spine_release_stream(stream);
    return wp.rc;
#else
    return run_bench(a);
#endif
}
