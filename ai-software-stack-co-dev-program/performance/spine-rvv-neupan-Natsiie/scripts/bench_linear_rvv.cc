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

static inline void do_not_optimize(const float* p) {
    __asm__ volatile("" : : "r"(p) : "memory");
}

// ============================================================================
// L0: Baseline 1-row matvec (current DUNE linear_rvv)
// ============================================================================
__attribute__((noinline)) static void linear_l0_base_1row(
    const float* x, const float* wt, const float* bias, float* y,
    int64_t n, int in_d, int out_d) {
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

// ============================================================================
// L1: M_r = 4 rows x e32m1 (hoisted bias, weight row reused across 4 rows)
// Register budget: 1 (bias) + 4 (acc) + 1 (w) = 6 / 32 vec regs
// ============================================================================
__attribute__((noinline)) static void linear_l1_m1_mr4(
    const float* x, const float* wt, const float* bias, float* y,
    int64_t n, int in_d, int out_d) {
    for (int o = 0; o < out_d;) {
        const size_t vl       = __riscv_vsetvl_e32m1(static_cast<size_t>(out_d - o));
        const vfloat32m1_t vb = __riscv_vle32_v_f32m1(bias + o, vl);
        int64_t i             = 0;
        for (; i + 3 < n; i += 4) {
            const float* x0 = x + i * in_d;
            const float* x1 = x0 + in_d;
            const float* x2 = x1 + in_d;
            const float* x3 = x2 + in_d;

            vfloat32m1_t a0 = vb, a1 = vb, a2 = vb, a3 = vb;
            const float* wp = wt + o;
            for (int k = 0; k < in_d; ++k, wp += out_d) {
                vfloat32m1_t w = __riscv_vle32_v_f32m1(wp, vl);
                a0             = __riscv_vfmacc_vf_f32m1(a0, x0[k], w, vl);
                a1             = __riscv_vfmacc_vf_f32m1(a1, x1[k], w, vl);
                a2             = __riscv_vfmacc_vf_f32m1(a2, x2[k], w, vl);
                a3             = __riscv_vfmacc_vf_f32m1(a3, x3[k], w, vl);
            }
            float* yo = y + i * out_d + o;
            __riscv_vse32_v_f32m1(yo, a0, vl);
            __riscv_vse32_v_f32m1(yo + out_d, a1, vl);
            __riscv_vse32_v_f32m1(yo + 2 * out_d, a2, vl);
            __riscv_vse32_v_f32m1(yo + 3 * out_d, a3, vl);
        }
        for (; i < n; ++i) {
            const float* xi = x + i * in_d;
            vfloat32m1_t a0 = vb;
            const float* wp = wt + o;
            for (int k = 0; k < in_d; ++k, wp += out_d) {
                vfloat32m1_t w = __riscv_vle32_v_f32m1(wp, vl);
                a0             = __riscv_vfmacc_vf_f32m1(a0, xi[k], w, vl);
            }
            __riscv_vse32_v_f32m1(y + i * out_d + o, a0, vl);
        }
        o += static_cast<int>(vl);
    }
}

// ============================================================================
// L2: M_r = 8 rows x e32m1 + K-unroll x2 (double-buffered weight load)
// Register budget: 1 (bias) + 8 (acc) + 2 (w0,w1) = 11 / 32 vec regs (0 spills)
// ============================================================================
__attribute__((noinline)) static void linear_l2_m1_mr8(
    const float* x, const float* wt, const float* bias, float* y,
    int64_t n, int in_d, int out_d) {
    for (int o = 0; o < out_d;) {
        const size_t vl       = __riscv_vsetvl_e32m1(static_cast<size_t>(out_d - o));
        const vfloat32m1_t vb = __riscv_vle32_v_f32m1(bias + o, vl);
        int64_t i             = 0;
        for (; i + 7 < n; i += 8) {
            const float* x0 = x + i * in_d;
            const float* x1 = x0 + in_d;
            const float* x2 = x1 + in_d;
            const float* x3 = x2 + in_d;
            const float* x4 = x3 + in_d;
            const float* x5 = x4 + in_d;
            const float* x6 = x5 + in_d;
            const float* x7 = x6 + in_d;

            vfloat32m1_t a0 = vb, a1 = vb, a2 = vb, a3 = vb;
            vfloat32m1_t a4 = vb, a5 = vb, a6 = vb, a7 = vb;

            const float* wp = wt + o;
            int k           = 0;
            for (; k + 1 < in_d; k += 2, wp += 2 * out_d) {
                vfloat32m1_t w0 = __riscv_vle32_v_f32m1(wp, vl);
                vfloat32m1_t w1 = __riscv_vle32_v_f32m1(wp + out_d, vl);
                a0 = __riscv_vfmacc_vf_f32m1(a0, x0[k], w0, vl);
                a1 = __riscv_vfmacc_vf_f32m1(a1, x1[k], w0, vl);
                a2 = __riscv_vfmacc_vf_f32m1(a2, x2[k], w0, vl);
                a3 = __riscv_vfmacc_vf_f32m1(a3, x3[k], w0, vl);
                a4 = __riscv_vfmacc_vf_f32m1(a4, x4[k], w0, vl);
                a5 = __riscv_vfmacc_vf_f32m1(a5, x5[k], w0, vl);
                a6 = __riscv_vfmacc_vf_f32m1(a6, x6[k], w0, vl);
                a7 = __riscv_vfmacc_vf_f32m1(a7, x7[k], w0, vl);

                a0 = __riscv_vfmacc_vf_f32m1(a0, x0[k + 1], w1, vl);
                a1 = __riscv_vfmacc_vf_f32m1(a1, x1[k + 1], w1, vl);
                a2 = __riscv_vfmacc_vf_f32m1(a2, x2[k + 1], w1, vl);
                a3 = __riscv_vfmacc_vf_f32m1(a3, x3[k + 1], w1, vl);
                a4 = __riscv_vfmacc_vf_f32m1(a4, x4[k + 1], w1, vl);
                a5 = __riscv_vfmacc_vf_f32m1(a5, x5[k + 1], w1, vl);
                a6 = __riscv_vfmacc_vf_f32m1(a6, x6[k + 1], w1, vl);
                a7 = __riscv_vfmacc_vf_f32m1(a7, x7[k + 1], w1, vl);
            }
            for (; k < in_d; ++k, wp += out_d) {
                vfloat32m1_t w0 = __riscv_vle32_v_f32m1(wp, vl);
                a0 = __riscv_vfmacc_vf_f32m1(a0, x0[k], w0, vl);
                a1 = __riscv_vfmacc_vf_f32m1(a1, x1[k], w0, vl);
                a2 = __riscv_vfmacc_vf_f32m1(a2, x2[k], w0, vl);
                a3 = __riscv_vfmacc_vf_f32m1(a3, x3[k], w0, vl);
                a4 = __riscv_vfmacc_vf_f32m1(a4, x4[k], w0, vl);
                a5 = __riscv_vfmacc_vf_f32m1(a5, x5[k], w0, vl);
                a6 = __riscv_vfmacc_vf_f32m1(a6, x6[k], w0, vl);
                a7 = __riscv_vfmacc_vf_f32m1(a7, x7[k], w0, vl);
            }
            float* yo = y + i * out_d + o;
            __riscv_vse32_v_f32m1(yo, a0, vl);
            __riscv_vse32_v_f32m1(yo + out_d, a1, vl);
            __riscv_vse32_v_f32m1(yo + 2 * out_d, a2, vl);
            __riscv_vse32_v_f32m1(yo + 3 * out_d, a3, vl);
            __riscv_vse32_v_f32m1(yo + 4 * out_d, a4, vl);
            __riscv_vse32_v_f32m1(yo + 5 * out_d, a5, vl);
            __riscv_vse32_v_f32m1(yo + 6 * out_d, a6, vl);
            __riscv_vse32_v_f32m1(yo + 7 * out_d, a7, vl);
        }
        for (; i < n; ++i) {
            const float* xi = x + i * in_d;
            vfloat32m1_t a0 = vb;
            const float* wp = wt + o;
            for (int k = 0; k < in_d; ++k, wp += out_d) {
                vfloat32m1_t w0 = __riscv_vle32_v_f32m1(wp, vl);
                a0              = __riscv_vfmacc_vf_f32m1(a0, xi[k], w0, vl);
            }
            __riscv_vse32_v_f32m1(y + i * out_d + o, a0, vl);
        }
        o += static_cast<int>(vl);
    }
}

// ============================================================================
// L3: M_r = 12 rows x e32m1 + K-unroll x2
// Register budget: 1 (bias) + 12 (acc) + 2 (w) = 15 / 32 vec regs
// ============================================================================
__attribute__((noinline)) static void linear_l3_m1_mr12(
    const float* x, const float* wt, const float* bias, float* y,
    int64_t n, int in_d, int out_d) {
    for (int o = 0; o < out_d;) {
        const size_t vl       = __riscv_vsetvl_e32m1(static_cast<size_t>(out_d - o));
        const vfloat32m1_t vb = __riscv_vle32_v_f32m1(bias + o, vl);
        int64_t i             = 0;
        for (; i + 11 < n; i += 12) {
            const float* x0  = x + i * in_d;
            const float* x1  = x0 + in_d;
            const float* x2  = x1 + in_d;
            const float* x3  = x2 + in_d;
            const float* x4  = x3 + in_d;
            const float* x5  = x4 + in_d;
            const float* x6  = x5 + in_d;
            const float* x7  = x6 + in_d;
            const float* x8  = x7 + in_d;
            const float* x9  = x8 + in_d;
            const float* x10 = x9 + in_d;
            const float* x11 = x10 + in_d;

            vfloat32m1_t a0 = vb, a1 = vb, a2 = vb, a3 = vb;
            vfloat32m1_t a4 = vb, a5 = vb, a6 = vb, a7 = vb;
            vfloat32m1_t a8 = vb, a9 = vb, a10 = vb, a11 = vb;

            const float* wp = wt + o;
            for (int k = 0; k < in_d; ++k, wp += out_d) {
                vfloat32m1_t w0 = __riscv_vle32_v_f32m1(wp, vl);
                a0  = __riscv_vfmacc_vf_f32m1(a0,  x0[k],  w0, vl);
                a1  = __riscv_vfmacc_vf_f32m1(a1,  x1[k],  w0, vl);
                a2  = __riscv_vfmacc_vf_f32m1(a2,  x2[k],  w0, vl);
                a3  = __riscv_vfmacc_vf_f32m1(a3,  x3[k],  w0, vl);
                a4  = __riscv_vfmacc_vf_f32m1(a4,  x4[k],  w0, vl);
                a5  = __riscv_vfmacc_vf_f32m1(a5,  x5[k],  w0, vl);
                a6  = __riscv_vfmacc_vf_f32m1(a6,  x6[k],  w0, vl);
                a7  = __riscv_vfmacc_vf_f32m1(a7,  x7[k],  w0, vl);
                a8  = __riscv_vfmacc_vf_f32m1(a8,  x8[k],  w0, vl);
                a9  = __riscv_vfmacc_vf_f32m1(a9,  x9[k],  w0, vl);
                a10 = __riscv_vfmacc_vf_f32m1(a10, x10[k], w0, vl);
                a11 = __riscv_vfmacc_vf_f32m1(a11, x11[k], w0, vl);
            }
            float* yo = y + i * out_d + o;
            __riscv_vse32_v_f32m1(yo, a0, vl);
            __riscv_vse32_v_f32m1(yo + out_d, a1, vl);
            __riscv_vse32_v_f32m1(yo + 2 * out_d, a2, vl);
            __riscv_vse32_v_f32m1(yo + 3 * out_d, a3, vl);
            __riscv_vse32_v_f32m1(yo + 4 * out_d, a4, vl);
            __riscv_vse32_v_f32m1(yo + 5 * out_d, a5, vl);
            __riscv_vse32_v_f32m1(yo + 6 * out_d, a6, vl);
            __riscv_vse32_v_f32m1(yo + 7 * out_d, a7, vl);
            __riscv_vse32_v_f32m1(yo + 8 * out_d, a8, vl);
            __riscv_vse32_v_f32m1(yo + 9 * out_d, a9, vl);
            __riscv_vse32_v_f32m1(yo + 10 * out_d, a10, vl);
            __riscv_vse32_v_f32m1(yo + 11 * out_d, a11, vl);
        }
        for (; i < n; ++i) {
            const float* xi = x + i * in_d;
            vfloat32m1_t a0 = vb;
            const float* wp = wt + o;
            for (int k = 0; k < in_d; ++k, wp += out_d) {
                vfloat32m1_t w0 = __riscv_vle32_v_f32m1(wp, vl);
                a0              = __riscv_vfmacc_vf_f32m1(a0, xi[k], w0, vl);
            }
            __riscv_vse32_v_f32m1(y + i * out_d + o, a0, vl);
        }
        o += static_cast<int>(vl);
    }
}

// ============================================================================
// L4: M_r = 8 rows x e32m2 (N tiled by VLMAX(e32m2) = 16 on X100 / 64 on A100)
// Register budget: 1*2 (bias) + 8*2 (acc) + 2*2 (w0,w1) = 22 / 32 vec regs (0 spills)
// ============================================================================
__attribute__((noinline)) static void linear_l4_m2_mr8(
    const float* x, const float* wt, const float* bias, float* y,
    int64_t n, int in_d, int out_d) {
    for (int o = 0; o < out_d;) {
        const size_t vl       = __riscv_vsetvl_e32m2(static_cast<size_t>(out_d - o));
        const vfloat32m2_t vb = __riscv_vle32_v_f32m2(bias + o, vl);
        int64_t i             = 0;
        for (; i + 7 < n; i += 8) {
            const float* x0 = x + i * in_d;
            const float* x1 = x0 + in_d;
            const float* x2 = x1 + in_d;
            const float* x3 = x2 + in_d;
            const float* x4 = x3 + in_d;
            const float* x5 = x4 + in_d;
            const float* x6 = x5 + in_d;
            const float* x7 = x6 + in_d;

            vfloat32m2_t a0 = vb, a1 = vb, a2 = vb, a3 = vb;
            vfloat32m2_t a4 = vb, a5 = vb, a6 = vb, a7 = vb;

            const float* wp = wt + o;
            int k           = 0;
            for (; k + 1 < in_d; k += 2, wp += 2 * out_d) {
                vfloat32m2_t w0 = __riscv_vle32_v_f32m2(wp, vl);
                vfloat32m2_t w1 = __riscv_vle32_v_f32m2(wp + out_d, vl);
                a0 = __riscv_vfmacc_vf_f32m2(a0, x0[k], w0, vl);
                a1 = __riscv_vfmacc_vf_f32m2(a1, x1[k], w0, vl);
                a2 = __riscv_vfmacc_vf_f32m2(a2, x2[k], w0, vl);
                a3 = __riscv_vfmacc_vf_f32m2(a3, x3[k], w0, vl);
                a4 = __riscv_vfmacc_vf_f32m2(a4, x4[k], w0, vl);
                a5 = __riscv_vfmacc_vf_f32m2(a5, x5[k], w0, vl);
                a6 = __riscv_vfmacc_vf_f32m2(a6, x6[k], w0, vl);
                a7 = __riscv_vfmacc_vf_f32m2(a7, x7[k], w0, vl);

                a0 = __riscv_vfmacc_vf_f32m2(a0, x0[k + 1], w1, vl);
                a1 = __riscv_vfmacc_vf_f32m2(a1, x1[k + 1], w1, vl);
                a2 = __riscv_vfmacc_vf_f32m2(a2, x2[k + 1], w1, vl);
                a3 = __riscv_vfmacc_vf_f32m2(a3, x3[k + 1], w1, vl);
                a4 = __riscv_vfmacc_vf_f32m2(a4, x4[k + 1], w1, vl);
                a5 = __riscv_vfmacc_vf_f32m2(a5, x5[k + 1], w1, vl);
                a6 = __riscv_vfmacc_vf_f32m2(a6, x6[k + 1], w1, vl);
                a7 = __riscv_vfmacc_vf_f32m2(a7, x7[k + 1], w1, vl);
            }
            for (; k < in_d; ++k, wp += out_d) {
                vfloat32m2_t w0 = __riscv_vle32_v_f32m2(wp, vl);
                a0 = __riscv_vfmacc_vf_f32m2(a0, x0[k], w0, vl);
                a1 = __riscv_vfmacc_vf_f32m2(a1, x1[k], w0, vl);
                a2 = __riscv_vfmacc_vf_f32m2(a2, x2[k], w0, vl);
                a3 = __riscv_vfmacc_vf_f32m2(a3, x3[k], w0, vl);
                a4 = __riscv_vfmacc_vf_f32m2(a4, x4[k], w0, vl);
                a5 = __riscv_vfmacc_vf_f32m2(a5, x5[k], w0, vl);
                a6 = __riscv_vfmacc_vf_f32m2(a6, x6[k], w0, vl);
                a7 = __riscv_vfmacc_vf_f32m2(a7, x7[k], w0, vl);
            }
            float* yo = y + i * out_d + o;
            __riscv_vse32_v_f32m2(yo, a0, vl);
            __riscv_vse32_v_f32m2(yo + out_d, a1, vl);
            __riscv_vse32_v_f32m2(yo + 2 * out_d, a2, vl);
            __riscv_vse32_v_f32m2(yo + 3 * out_d, a3, vl);
            __riscv_vse32_v_f32m2(yo + 4 * out_d, a4, vl);
            __riscv_vse32_v_f32m2(yo + 5 * out_d, a5, vl);
            __riscv_vse32_v_f32m2(yo + 6 * out_d, a6, vl);
            __riscv_vse32_v_f32m2(yo + 7 * out_d, a7, vl);
        }
        for (; i < n; ++i) {
            const float* xi = x + i * in_d;
            vfloat32m2_t a0 = vb;
            const float* wp = wt + o;
            for (int k = 0; k < in_d; ++k, wp += out_d) {
                vfloat32m2_t w0 = __riscv_vle32_v_f32m2(wp, vl);
                a0              = __riscv_vfmacc_vf_f32m2(a0, xi[k], w0, vl);
            }
            __riscv_vse32_v_f32m2(y + i * out_d + o, a0, vl);
        }
        o += static_cast<int>(vl);
    }
}

// ============================================================================
// L5: M_r = 6 rows x e32m4 (1 pass over out_d=32 on X100! 6*4 + 4 = 28/32 regs)
// Bias loaded directly into a0..a5 each 6-row block so vb doesn't occupy a group.
// ============================================================================
__attribute__((noinline)) static void linear_l5_m4_mr6(
    const float* x, const float* wt, const float* bias, float* y,
    int64_t n, int in_d, int out_d) {
    for (int o = 0; o < out_d;) {
        const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(out_d - o));
        int64_t i       = 0;
        for (; i + 5 < n; i += 6) {
            const float* x0 = x + i * in_d;
            const float* x1 = x0 + in_d;
            const float* x2 = x1 + in_d;
            const float* x3 = x2 + in_d;
            const float* x4 = x3 + in_d;
            const float* x5 = x4 + in_d;

            vfloat32m4_t a0 = __riscv_vle32_v_f32m4(bias + o, vl);
            vfloat32m4_t a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;

            const float* wp = wt + o;
            for (int k = 0; k < in_d; ++k, wp += out_d) {
                vfloat32m4_t w0 = __riscv_vle32_v_f32m4(wp, vl);
                a0 = __riscv_vfmacc_vf_f32m4(a0, x0[k], w0, vl);
                a1 = __riscv_vfmacc_vf_f32m4(a1, x1[k], w0, vl);
                a2 = __riscv_vfmacc_vf_f32m4(a2, x2[k], w0, vl);
                a3 = __riscv_vfmacc_vf_f32m4(a3, x3[k], w0, vl);
                a4 = __riscv_vfmacc_vf_f32m4(a4, x4[k], w0, vl);
                a5 = __riscv_vfmacc_vf_f32m4(a5, x5[k], w0, vl);
            }
            float* yo = y + i * out_d + o;
            __riscv_vse32_v_f32m4(yo, a0, vl);
            __riscv_vse32_v_f32m4(yo + out_d, a1, vl);
            __riscv_vse32_v_f32m4(yo + 2 * out_d, a2, vl);
            __riscv_vse32_v_f32m4(yo + 3 * out_d, a3, vl);
            __riscv_vse32_v_f32m4(yo + 4 * out_d, a4, vl);
            __riscv_vse32_v_f32m4(yo + 5 * out_d, a5, vl);
        }
        for (; i < n; ++i) {
            const float* xi = x + i * in_d;
            vfloat32m4_t a0 = __riscv_vle32_v_f32m4(bias + o, vl);
            const float* wp = wt + o;
            for (int k = 0; k < in_d; ++k, wp += out_d) {
                vfloat32m4_t w0 = __riscv_vle32_v_f32m4(wp, vl);
                a0              = __riscv_vfmacc_vf_f32m4(a0, xi[k], w0, vl);
            }
            __riscv_vse32_v_f32m4(y + i * out_d + o, a0, vl);
        }
        o += static_cast<int>(vl);
    }
}

// ============================================================================
// L6: Tiny-output M-vectorized kernel for out_d == 4 (L13: [N, 32] -> [N, 4])
// Vectorizes along batch dimension N (vl = VLMAX(e32m1) = 32 rows at once on A100!)
// Uses strided load vlse32 on X and strided store vsse32 on Y.
// ============================================================================
__attribute__((noinline)) static void linear_l6_out4_mvec(
    const float* x, const float* wt, const float* bias, float* y,
    int64_t n, int in_d, int out_d) {
    if (out_d != 4) {
        linear_l2_m1_mr8(x, wt, bias, y, n, in_d, out_d);
        return;
    }
    const ptrdiff_t x_stride = static_cast<ptrdiff_t>(in_d) * static_cast<ptrdiff_t>(sizeof(float));
    const ptrdiff_t y_stride = 4 * static_cast<ptrdiff_t>(sizeof(float));
    int64_t i                = 0;
    while (i < n) {
        const size_t vl  = __riscv_vsetvl_e32m1(static_cast<size_t>(n - i));
        vfloat32m1_t a0  = __riscv_vfmv_v_f_f32m1(bias[0], vl);
        vfloat32m1_t a1  = __riscv_vfmv_v_f_f32m1(bias[1], vl);
        vfloat32m1_t a2  = __riscv_vfmv_v_f_f32m1(bias[2], vl);
        vfloat32m1_t a3  = __riscv_vfmv_v_f_f32m1(bias[3], vl);

        const float* x_base = x + i * in_d;
        for (int k = 0; k < in_d; ++k) {
            vfloat32m1_t vx = __riscv_vlse32_v_f32m1(x_base + k, x_stride, vl);
            const float* wk = wt + k * 4;
            a0 = __riscv_vfmacc_vf_f32m1(a0, wk[0], vx, vl);
            a1 = __riscv_vfmacc_vf_f32m1(a1, wk[1], vx, vl);
            a2 = __riscv_vfmacc_vf_f32m1(a2, wk[2], vx, vl);
            a3 = __riscv_vfmacc_vf_f32m1(a3, wk[3], vx, vl);
        }
        float* y_base = y + i * 4;
        __riscv_vsse32_v_f32m1(y_base + 0, y_stride, a0, vl);
        __riscv_vsse32_v_f32m1(y_base + 1, y_stride, a1, vl);
        __riscv_vsse32_v_f32m1(y_base + 2, y_stride, a2, vl);
        __riscv_vsse32_v_f32m1(y_base + 3, y_stride, a3, vl);
        i += static_cast<int64_t>(vl);
    }
}

using LinFn = void (*)(const float*, const float*, const float*, float*, int64_t, int, int);

struct Variant {
    const char* name;
    LinFn fn;
};

static const Variant kVars[] = {
    {"L0_base_1row", linear_l0_base_1row},
    {"L1_m1_mr4",    linear_l1_m1_mr4},
    {"L2_m1_mr8",    linear_l2_m1_mr8},
    {"L3_m1_mr12",   linear_l3_m1_mr12},
    {"L4_m2_mr8",    linear_l4_m2_mr8},
    {"L5_m4_mr6",    linear_l5_m4_mr6},
};
static constexpr int kNumVars = static_cast<int>(sizeof(kVars) / sizeof(kVars[0]));

static void linear_ref_fp64(const float* x, const float* wt, const float* bias, float* y,
                            int64_t n, int in_d, int out_d) {
    for (int64_t i = 0; i < n; ++i)
        for (int o = 0; o < out_d; ++o) {
            double s = static_cast<double>(bias[o]);
            for (int k = 0; k < in_d; ++k)
                s += static_cast<double>(x[i * in_d + k]) * static_cast<double>(wt[k * out_d + o]);
            y[i * out_d + o] = static_cast<float>(s);
        }
}

static double p50(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Args {
    const char* csv;
    int rounds;
    bool test_only;
};

static int run_all(const Args& args) {
    const size_t vlenb = __riscv_vlenb();
    const int cpu      = sched_getcpu();
    std::printf("=== P1 Narrow Linear Multi-Row Register-Tiled RVV Ablation ===\n");
    std::printf("CPU=%d | VLEN=%zu bits | VLMAX(m1)=%zu, VLMAX(m2)=%zu, VLMAX(m4)=%zu | rounds=%d\n\n",
                cpu, vlenb * 8, __riscv_vsetvlmax_e32m1(), __riscv_vsetvlmax_e32m2(), __riscv_vsetvlmax_e32m4(), args.rounds);

    // 1. Correctness across odd/tail sizes
    struct Shape { int64_t n; int in_d; int out_d; };
    const std::vector<Shape> test_shapes = {
        {1, 2, 32}, {7, 32, 32}, {8, 32, 32}, {13, 32, 32}, {17, 31, 33},
        {33, 32, 4}, {127, 32, 64}, {1100, 32, 32}, {1100, 32, 4}
    };
    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    for (int v = 0; v < kNumVars; ++v) {
        double max_err = 0.0;
        for (auto s : test_shapes) {
            std::vector<float> x(s.n * s.in_d), wt(s.in_d * s.out_d), b(s.out_d), y(s.n * s.out_d), ref(s.n * s.out_d);
            for (auto& e : x) e = dist(rng);
            for (auto& e : wt) e = dist(rng);
            for (auto& e : b) e = dist(rng);
            linear_ref_fp64(x.data(), wt.data(), b.data(), ref.data(), s.n, s.in_d, s.out_d);
            kVars[v].fn(x.data(), wt.data(), b.data(), y.data(), s.n, s.in_d, s.out_d);
            for (size_t i = 0; i < y.size(); ++i)
                max_err = std::max(max_err, std::fabs(static_cast<double>(y[i]) - static_cast<double>(ref[i])));
        }
        std::printf("  %-14s | max_abs_err = %.3e | %s\n", kVars[v].name, max_err, max_err < 1e-4 ? "PASS" : "FAIL");
        if (max_err >= 1e-4) return 1;
    }
    // Verify L6 out4_mvec too
    {
        double max_err = 0.0;
        for (int64_t n : {1, 7, 31, 32, 33, 1100}) {
            std::vector<float> x(n * 32), wt(32 * 4), b(4), y(n * 4), ref(n * 4);
            for (auto& e : x) e = dist(rng);
            for (auto& e : wt) e = dist(rng);
            for (auto& e : b) e = dist(rng);
            linear_ref_fp64(x.data(), wt.data(), b.data(), ref.data(), n, 32, 4);
            linear_l6_out4_mvec(x.data(), wt.data(), b.data(), y.data(), n, 32, 4);
            for (size_t i = 0; i < y.size(); ++i)
                max_err = std::max(max_err, std::fabs(static_cast<double>(y[i]) - static_cast<double>(ref[i])));
        }
        std::printf("  %-14s | max_abs_err = %.3e | %s\n", "L6_out4_mvec", max_err, max_err < 1e-4 ? "PASS" : "FAIL");
        if (max_err >= 1e-4) return 1;
    }

    if (args.test_only) return 0;

    // 2. Real-silicon AB/BA benchmarks on NeuPAN shapes + wider shapes
    const std::vector<Shape> bench_shapes = {
        {1100, 2,  32},   // DUNE L0
        {1100, 32, 32},   // DUNE L3, L5, L8, L10 (4 layers!)
        {1100, 32, 4},    // DUNE L13
        {2200, 32, 32},
        {4400, 32, 32},
        {1100, 64, 64},   // Wider narrow-MLP
    };

    std::ofstream csv;
    if (args.csv && args.csv[0]) {
        csv.open(args.csv);
        csv << "cpu,vlen_bits,N,K,Out,round,order,L0_us,L1_us,L2_us,L3_us,L4_us,L5_us,L6_us\n";
    }

    std::printf("\n%-14s | %8s %8s %8s %8s %8s %8s | Best Speedup (Winner) | GFLOP/s\n",
                "Shape (NxKxO)", "L0_1row", "L1_m1x4", "L2_m1x8", "L3_m1x12", "L4_m2x8", "L5_m4x6");
    std::printf("---------------+-------------------------------------------------------+-----------------------+--------\n");

    for (auto s : bench_shapes) {
        std::vector<float> x(s.n * s.in_d), wt(s.in_d * s.out_d), b(s.out_d), y(s.n * s.out_d);
        for (auto& e : x) e = dist(rng);
        for (auto& e : wt) e = dist(rng);
        for (auto& e : b) e = dist(rng);

        int inner = 1;
        {
            auto t0 = std::chrono::steady_clock::now();
            kVars[0].fn(x.data(), wt.data(), b.data(), y.data(), s.n, s.in_d, s.out_d);
            do_not_optimize(y.data());
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (us < 2000.0) inner = std::min(500, static_cast<int>(std::ceil(2000.0 / std::max(us, 1.0))));
        }

        auto run_one = [&](LinFn fn) -> double {
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < inner; ++it) {
                fn(x.data(), wt.data(), b.data(), y.data(), s.n, s.in_d, s.out_d);
                do_not_optimize(y.data());
            }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(inner);
        };

        for (int w = 0; w < 3; ++w)
            for (int v = 0; v < kNumVars; ++v) run_one(kVars[v].fn);

        std::vector<std::vector<double>> ts(kNumVars, std::vector<double>(args.rounds));
        std::vector<double> t_l6(args.rounds, 0.0);

        for (int r = 0; r < args.rounds; ++r) {
            bool fwd = (r % 2 == 0);
            if (fwd) {
                for (int v = 0; v < kNumVars; ++v) ts[v][r] = run_one(kVars[v].fn);
                if (s.out_d == 4) t_l6[r] = run_one(linear_l6_out4_mvec);
            } else {
                if (s.out_d == 4) t_l6[r] = run_one(linear_l6_out4_mvec);
                for (int v = kNumVars - 1; v >= 0; --v) ts[v][r] = run_one(kVars[v].fn);
            }
            if (csv.is_open()) {
                csv << cpu << "," << (vlenb * 8) << "," << s.n << "," << s.in_d << "," << s.out_d << ","
                    << r << "," << (fwd ? "FWD" : "REV");
                for (int v = 0; v < kNumVars; ++v) csv << "," << ts[v][r];
                csv << "," << t_l6[r] << "\n";
            }
        }

        double med[kNumVars];
        int best = 1;
        for (int v = 0; v < kNumVars; ++v) {
            med[v] = p50(ts[v]);
            if (v >= 1 && med[v] < med[best]) best = v;
        }
        double flops = 2.0 * static_cast<double>(s.n) * s.in_d * s.out_d;
        double best_us = med[best];
        const char* best_name = kVars[best].name;
        if (s.out_d == 4) {
            double l6_med = p50(t_l6);
            if (l6_med < best_us) { best_us = l6_med; best_name = "L6_out4_mvec"; }
            std::printf("%-14s | %7.1fu %7.1fu %7.1fu %7.1fu %7.1fu %7.1fu | %5.2fx (%-12s) | %5.1f  (L6=%.1fu)\n",
                        (std::to_string(s.n) + "x" + std::to_string(s.in_d) + "x" + std::to_string(s.out_d)).c_str(),
                        med[0], med[1], med[2], med[3], med[4], med[5],
                        med[0] / best_us, best_name, (flops / best_us) * 1e-3, l6_med);
        } else {
            std::printf("%-14s | %7.1fu %7.1fu %7.1fu %7.1fu %7.1fu %7.1fu | %5.2fx (%-12s) | %5.1f\n",
                        (std::to_string(s.n) + "x" + std::to_string(s.in_d) + "x" + std::to_string(s.out_d)).c_str(),
                        med[0], med[1], med[2], med[3], med[4], med[5],
                        med[0] / best_us, best_name, (flops / best_us) * 1e-3);
        }
    }
    return 0;
}

#ifdef USE_SPERT
struct WP { Args a; int rc; };
static void worker(int64_t, void* p) { auto* wp = static_cast<WP*>(p); wp->rc = run_all(wp->a); }
#endif

int main(int argc, char** argv) {
    Args a{"", 20, false};
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--test-only") a.test_only = true;
        else if (a.csv[0] == '\0') a.csv = argv[i];
        else a.rounds = std::atoi(argv[i]);
    }
#ifdef USE_SPERT
    WP wp{a, 1};
    int64_t core = 8;
    int64_t stream = spine_require_stream_with_config(1, &core);
    if (!stream) return 1;
    spine_parallel_dispatch_1d(stream, (void*)worker, &wp, 1);
    spine_release_stream(stream);
    return wp.rc;
#else
    return run_all(a);
#endif
}
