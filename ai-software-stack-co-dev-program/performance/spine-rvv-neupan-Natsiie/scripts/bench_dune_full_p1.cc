#include "spe_kernel_cxx.h"
#include "inner-kernel/spe_unary_inner_kernel.h"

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

// Exact upstream ca3f8b0 baseline vs PR #21 (f5495f4) LayerNorm symbols
extern "C" void spe_ln_base_f32(void* in, int64_t in_off, int64_t in_rs, int64_t in_cs,
                                void* gamma, int64_t g_off, void* beta, int64_t b_off,
                                void* out, int64_t out_off, int64_t out_rs, int64_t out_cs,
                                int64_t n, int64_t c, float eps);
extern "C" void spe_ln_opt_f32(void* in, int64_t in_off, int64_t in_rs, int64_t in_cs,
                               void* gamma, int64_t g_off, void* beta, int64_t b_off,
                               void* out, int64_t out_off, int64_t out_rs, int64_t out_cs,
                               int64_t n, int64_t c, float eps);

static inline void do_not_optimize(const float* p) {
    __asm__ volatile("" : : "r"(p) : "memory");
}

// ============================================================================
// Baseline PR0 helpers (Original SpineKernel ca3f8b0 LN + Scalar Tanh + 1-row Linear)
// ============================================================================
static inline void run_baseline_ln(const void* in, const void* gamma, const void* beta, void* out,
                                   int64_t n, int64_t c, double eps) {
    const int64_t rb = c * static_cast<int64_t>(sizeof(float));
    spe_ln_base_f32(const_cast<void*>(in), 0, rb, sizeof(float),
                    const_cast<void*>(gamma), 0, const_cast<void*>(beta), 0,
                    out, 0, rb, sizeof(float), n, c, static_cast<float>(eps));
}

static inline void run_pr21_opt_ln(const void* in, const void* gamma, const void* beta, void* out,
                                   int64_t n, int64_t c, double eps) {
    const int64_t rb = c * static_cast<int64_t>(sizeof(float));
    spe_ln_opt_f32(const_cast<void*>(in), 0, rb, sizeof(float),
                   const_cast<void*>(gamma), 0, const_cast<void*>(beta), 0,
                   out, 0, rb, sizeof(float), n, c, static_cast<float>(eps));
}

static void tanh_scalar(const float* in, float* out, int64_t count) {
    for (int64_t i = 0; i < count; ++i) out[i] = std::tanh(in[i]);
}

// Exact PR #22 (9ffbbcc) _spe_unary_f32f32_tanh
static inline void tanh_rvv_vla_opt(const float* in, float* out, int64_t size) {
    sk_rvv::pointwise_detail::_spe_unary_f32f32_tanh(in, out, size);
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

// ============================================================================
// Baseline 1-row Linear (M_r = 1)
// ============================================================================
static void linear_1row(const float* x, const float* wt, const float* bias, float* y,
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
// P1: Strictly VLA Multi-Row Register-Tiled Linear Micro-Kernels (0 spills)
// - Tiny output (out_d == 4, in_d <= VLMAX(e32m1)): hoisted W[4, in_d] dot-product
//   achieves 100% SIMD lane utilization on wide A100 (VLEN=1024).
// - Narrow output (out_d <= VLMAX(e32m1)): M_r = 8 x e32m1 (11/32 regs, 0 spills).
// - Medium/Wide output (out_d > VLMAX(e32m1)): M_r = 8 x e32m2 (22/32 regs, 0 spills).
// Optional Compile-Time Relu template keeps pure tiling & ReLU epilogue cleanly separable.
// ============================================================================
template <bool FuseRelu>
__attribute__((noinline)) static void linear_out4_hoisted_dot_m1(
    const float* x, const float* w_rowmajor, const float* bias, float* y,
    int64_t n, int in_d) {
    const size_t vl       = __riscv_vsetvl_e32m1(static_cast<size_t>(in_d));
    const vfloat32m1_t w0 = __riscv_vle32_v_f32m1(w_rowmajor + 0 * in_d, vl);
    const vfloat32m1_t w1 = __riscv_vle32_v_f32m1(w_rowmajor + 1 * in_d, vl);
    const vfloat32m1_t w2 = __riscv_vle32_v_f32m1(w_rowmajor + 2 * in_d, vl);
    const vfloat32m1_t w3 = __riscv_vle32_v_f32m1(w_rowmajor + 3 * in_d, vl);
    const vfloat32m1_t b0 = __riscv_vfmv_s_f_f32m1(bias[0], 1);
    const vfloat32m1_t b1 = __riscv_vfmv_s_f_f32m1(bias[1], 1);
    const vfloat32m1_t b2 = __riscv_vfmv_s_f_f32m1(bias[2], 1);
    const vfloat32m1_t b3 = __riscv_vfmv_s_f_f32m1(bias[3], 1);

    auto store_val = [](float v) -> float {
        if constexpr (FuseRelu) return v > 0.0f ? v : 0.0f;
        return v;
    };

    int64_t i = 0;
    for (; i + 1 < n; i += 2) {
        vfloat32m1_t x0 = __riscv_vle32_v_f32m1(x + i * in_d, vl);
        vfloat32m1_t x1 = __riscv_vle32_v_f32m1(x + (i + 1) * in_d, vl);

        float r00 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w0, vl), b0, vl));
        float r01 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w1, vl), b1, vl));
        float r02 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w2, vl), b2, vl));
        float r03 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w3, vl), b3, vl));

        float r10 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x1, w0, vl), b0, vl));
        float r11 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x1, w1, vl), b1, vl));
        float r12 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x1, w2, vl), b2, vl));
        float r13 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x1, w3, vl), b3, vl));

        float* yo = y + i * 4;
        yo[0] = store_val(r00); yo[1] = store_val(r01); yo[2] = store_val(r02); yo[3] = store_val(r03);
        yo[4] = store_val(r10); yo[5] = store_val(r11); yo[6] = store_val(r12); yo[7] = store_val(r13);
    }
    if (i < n) {
        vfloat32m1_t x0 = __riscv_vle32_v_f32m1(x + i * in_d, vl);
        float* yo = y + i * 4;
        yo[0] = store_val(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w0, vl), b0, vl)));
        yo[1] = store_val(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w1, vl), b1, vl)));
        yo[2] = store_val(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w2, vl), b2, vl)));
        yo[3] = store_val(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w3, vl), b3, vl)));
    }
}

template <bool FuseRelu>
__attribute__((noinline)) static void linear_tiled_m1_mr8(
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
            if constexpr (FuseRelu) {
                a0 = __riscv_vfmax_vf_f32m1(a0, 0.0f, vl);
                a1 = __riscv_vfmax_vf_f32m1(a1, 0.0f, vl);
                a2 = __riscv_vfmax_vf_f32m1(a2, 0.0f, vl);
                a3 = __riscv_vfmax_vf_f32m1(a3, 0.0f, vl);
                a4 = __riscv_vfmax_vf_f32m1(a4, 0.0f, vl);
                a5 = __riscv_vfmax_vf_f32m1(a5, 0.0f, vl);
                a6 = __riscv_vfmax_vf_f32m1(a6, 0.0f, vl);
                a7 = __riscv_vfmax_vf_f32m1(a7, 0.0f, vl);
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
                a0 = __riscv_vfmacc_vf_f32m1(a0, xi[k], __riscv_vle32_v_f32m1(wp, vl), vl);
            }
            if constexpr (FuseRelu) a0 = __riscv_vfmax_vf_f32m1(a0, 0.0f, vl);
            __riscv_vse32_v_f32m1(y + i * out_d + o, a0, vl);
        }
        o += static_cast<int>(vl);
    }
}

template <bool FuseRelu>
__attribute__((noinline)) static void linear_tiled_m2_mr8(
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
            if constexpr (FuseRelu) {
                a0 = __riscv_vfmax_vf_f32m2(a0, 0.0f, vl);
                a1 = __riscv_vfmax_vf_f32m2(a1, 0.0f, vl);
                a2 = __riscv_vfmax_vf_f32m2(a2, 0.0f, vl);
                a3 = __riscv_vfmax_vf_f32m2(a3, 0.0f, vl);
                a4 = __riscv_vfmax_vf_f32m2(a4, 0.0f, vl);
                a5 = __riscv_vfmax_vf_f32m2(a5, 0.0f, vl);
                a6 = __riscv_vfmax_vf_f32m2(a6, 0.0f, vl);
                a7 = __riscv_vfmax_vf_f32m2(a7, 0.0f, vl);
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
                a0 = __riscv_vfmacc_vf_f32m2(a0, xi[k], __riscv_vle32_v_f32m2(wp, vl), vl);
            }
            if constexpr (FuseRelu) a0 = __riscv_vfmax_vf_f32m2(a0, 0.0f, vl);
            __riscv_vse32_v_f32m2(y + i * out_d + o, a0, vl);
        }
        o += static_cast<int>(vl);
    }
}

template <bool FuseRelu>
static void linear_vla_tiled(const float* x, const float* w_orig, const float* wt, const float* bias,
                             float* y, int64_t n, int in_d, int out_d) {
    const size_t vlmax_m1 = __riscv_vsetvlmax_e32m1();
    if (out_d == 4 && static_cast<size_t>(in_d) <= vlmax_m1 && vlmax_m1 >= 16) {
        // Wide A100 (VLMAX=32): hoisted W[4,32] dot-product uses 100% of 32 lanes!
        linear_out4_hoisted_dot_m1<FuseRelu>(x, w_orig, bias, y, n, in_d);
    } else if (static_cast<size_t>(out_d) <= vlmax_m1) {
        linear_tiled_m1_mr8<FuseRelu>(x, wt, bias, y, n, in_d, out_d);
    } else {
        linear_tiled_m2_mr8<FuseRelu>(x, wt, bias, y, n, in_d, out_d);
    }
}

// ============================================================================
// NeuPAN DUNE Network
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
    cur = lin(cur, w.w0_t, w.b0, n, 2, 32);    ln(cur, w.ln1w, w.ln1b, n, 32);   for (auto& v : cur) v = std::tanh(v);
    cur = lin(cur, w.w3_t, w.b3, n, 32, 32);   for (auto& v : cur) v = v > 0.0 ? v : 0.0;
    cur = lin(cur, w.w5_t, w.b5, n, 32, 32);   ln(cur, w.ln6w, w.ln6b, n, 32);   for (auto& v : cur) v = std::tanh(v);
    cur = lin(cur, w.w8_t, w.b8, n, 32, 32);   for (auto& v : cur) v = v > 0.0 ? v : 0.0;
    cur = lin(cur, w.w10_t, w.b10, n, 32, 32); ln(cur, w.ln11w, w.ln11b, n, 32); for (auto& v : cur) v = std::tanh(v);
    cur = lin(cur, w.w13_t, w.b13, n, 32, 4);
    for (int64_t i = 0; i < n * 4; ++i) out[i] = static_cast<float>(cur[static_cast<size_t>(i)] > 0.0 ? cur[static_cast<size_t>(i)] : 0.0);
}

struct BD {
    double lin_us  = 0.0;
    double ln_us   = 0.0;
    double tanh_us = 0.0;
    double relu_us = 0.0;
    double tot_us  = 0.0;
};

// Stage 0: Base LN + Scalar Tanh + 1-row Linear (Original baseline)
// Stage 1: PR1 Opt LN + Scalar Tanh + 1-row Linear
// Stage 2: PR1 Opt LN + PR2 Opt VLA Tanh + 1-row Linear
// Stage 3: PR1 Opt LN + PR2 Opt VLA Tanh + P1 Pure Tiled Linear (unfused ReLU)
// Stage 4: PR1 Opt LN + PR2 Opt VLA Tanh + P1 Tiled Linear (with ReLU epilogue)
static BD run_stage(const float* in, const DuneWeights& w, float* a, float* b, float* out, int64_t n, int stage) {
    constexpr double eps = 1e-5;
    BD bd;
    auto do_lin = [&](const float* x, const std::vector<float>& w_orig, const std::vector<float>& wt,
                      const std::vector<float>& bias, float* y, int in_d, int out_d, bool has_relu) {
        auto t0 = std::chrono::steady_clock::now();
        if (stage <= 2) {
            linear_1row(x, wt.data(), bias.data(), y, n, in_d, out_d);
        } else if (stage == 3) {
            linear_vla_tiled<false>(x, w_orig.data(), wt.data(), bias.data(), y, n, in_d, out_d);
        } else {
            if (has_relu) linear_vla_tiled<true>(x, w_orig.data(), wt.data(), bias.data(), y, n, in_d, out_d);
            else          linear_vla_tiled<false>(x, w_orig.data(), wt.data(), bias.data(), y, n, in_d, out_d);
        }
        auto t1 = std::chrono::steady_clock::now();
        bd.lin_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (has_relu && stage <= 3) {
            auto r0 = std::chrono::steady_clock::now();
            relu_rvv(y, n * out_d);
            auto r1 = std::chrono::steady_clock::now();
            bd.relu_us += std::chrono::duration<double, std::micro>(r1 - r0).count();
        }
    };
    auto do_ln = [&](const float* x, const std::vector<float>& g, const std::vector<float>& bias, float* y) {
        auto t0 = std::chrono::steady_clock::now();
        if (stage == 0) run_baseline_ln(x, g.data(), bias.data(), y, n, 32, eps);
        else            run_pr21_opt_ln(x, g.data(), bias.data(), y, n, 32, eps);
        auto t1 = std::chrono::steady_clock::now();
        bd.ln_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    };
    auto do_tanh = [&](float* x) {
        auto t0 = std::chrono::steady_clock::now();
        if (stage <= 1) tanh_scalar(x, x, n * 32);
        else            tanh_rvv_vla_opt(x, x, n * 32);
        auto t1 = std::chrono::steady_clock::now();
        bd.tanh_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    auto tall0 = std::chrono::steady_clock::now();
    do_lin(in, w.w0, w.w0_t, w.b0, a, 2, 32, false);
    do_ln(a, w.ln1w, w.ln1b, b);
    do_tanh(b);

    do_lin(b, w.w3, w.w3_t, w.b3, a, 32, 32, true);

    do_lin(a, w.w5, w.w5_t, w.b5, b, 32, 32, false);
    do_ln(b, w.ln6w, w.ln6b, a);
    do_tanh(a);

    do_lin(a, w.w8, w.w8_t, w.b8, b, 32, 32, true);

    do_lin(b, w.w10, w.w10_t, w.b10, a, 32, 32, false);
    do_ln(a, w.ln11w, w.ln11b, b);
    do_tanh(b);

    do_lin(b, w.w13, w.w13_t, w.b13, out, 32, 4, true);
    auto tall1 = std::chrono::steady_clock::now();
    bd.tot_us = std::chrono::duration<double, std::micro>(tall1 - tall0).count();
    do_not_optimize(out);
    return bd;
}

static double p50(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static double p99(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(std::ceil(0.99 * v.size())) - 1;
    if (idx >= v.size()) idx = v.size() - 1;
    return v[idx];
}

struct Args { const char* wpath; const char* csv; int rounds; };

static int run_bench(const Args& args) {
    DuneWeights w;
    if (!w.load(args.wpath)) { std::printf("ERROR loading %s\n", args.wpath); return 1; }
    const int cpu = sched_getcpu();
    const size_t vlenb = __riscv_vlenb();
    std::printf("=== NeuPAN DUNE Full Optimization Ladder (PR0 -> PR1 LN -> PR2 Tanh -> P1 Linear) ===\n");
    std::printf("CPU=%d | VLEN=%zu bits | VLMAX(m1)=%zu | rounds=%d (AB/BA)\n\n",
                cpu, vlenb * 8, __riscv_vsetvlmax_e32m1(), args.rounds);

    // Quick isolated check of L13 (1100x32x4): m1_mr8 vs hoisted_dot_m1
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        std::vector<float> x(1100 * 32), y1(1100 * 4), y2(1100 * 4);
        for (auto& e : x) e = d(rng);
        for (int r = 0; r < 5; ++r) {
            linear_tiled_m1_mr8<false>(x.data(), w.w13_t.data(), w.b13.data(), y1.data(), 1100, 32, 4);
            linear_out4_hoisted_dot_m1<false>(x.data(), w.w13.data(), w.b13.data(), y2.data(), 1100, 32);
        }
        std::vector<double> t1(20), t2(20);
        for (int r = 0; r < 20; ++r) {
            auto a0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 20; ++it) { linear_tiled_m1_mr8<false>(x.data(), w.w13_t.data(), w.b13.data(), y1.data(), 1100, 32, 4); do_not_optimize(y1.data()); }
            auto a1 = std::chrono::steady_clock::now();
            for (int it = 0; it < 20; ++it) { linear_out4_hoisted_dot_m1<false>(x.data(), w.w13.data(), w.b13.data(), y2.data(), 1100, 32); do_not_optimize(y2.data()); }
            auto a2 = std::chrono::steady_clock::now();
            t1[r] = std::chrono::duration<double, std::micro>(a1 - a0).count() / 20.0;
            t2[r] = std::chrono::duration<double, std::micro>(a2 - a1).count() / 20.0;
        }
        double err13 = 0.0;
        for (size_t i = 0; i < y1.size(); ++i) err13 = std::max(err13, std::fabs(static_cast<double>(y1[i]) - static_cast<double>(y2[i])));
        std::printf("[L13 1100x32x4 Ablation] m1_mr8=%.1f us vs hoisted_dot_m1=%.1f us (%.2fx) | diff=%.2e\n\n",
                    p50(t1), p50(t2), p50(t1) / p50(t2), err13);
    }

    std::ofstream csv;
    if (args.csv && args.csv[0]) {
        csv.open(args.csv);
        csv << "cpu,vlen_bits,N,stage,round,tot_us,lin_us,ln_us,tanh_us,relu_us\n";
    }

    const char* sname[5] = {
        "S0: Original Baseline",
        "S1: +PR1 Opt LayerNorm",
        "S2: +PR2 Opt VLA Tanh",
        "S3: +P1 Pure Tiled Lin",
        "S4: +P1 Lin+ReLU Epil"
    };

    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    for (int64_t n : {1100, 2200, 4400}) {
        std::vector<float> in(n * 2), a(n * 32), b(n * 32), ref(n * 4);
        for (auto& e : in) e = dist(rng);
        dune_ref_fp64(in.data(), w, ref.data(), n);

        std::vector<float> out[5];
        double err[5] = {};
        for (int s = 0; s < 5; ++s) {
            out[s].resize(n * 4);
            run_stage(in.data(), w, a.data(), b.data(), out[s].data(), n, s);
            for (size_t i = 0; i < ref.size(); ++i)
                err[s] = std::max(err[s], std::fabs(static_cast<double>(out[s][i]) - static_cast<double>(ref[i])));
        }
        // Warmup
        for (int w0 = 0; w0 < 3; ++w0)
            for (int s = 0; s < 5; ++s) run_stage(in.data(), w, a.data(), b.data(), out[s].data(), n, s);

        std::vector<double> tot[5], lin[5], ln[5], th[5], rl[5];
        for (int s = 0; s < 5; ++s) {
            tot[s].resize(args.rounds); lin[s].resize(args.rounds);
            ln[s].resize(args.rounds); th[s].resize(args.rounds); rl[s].resize(args.rounds);
        }
        for (int r = 0; r < args.rounds; ++r) {
            bool fwd = (r % 2 == 0);
            for (int k = 0; k < 5; ++k) {
                int s = fwd ? k : (4 - k);
                BD bd = run_stage(in.data(), w, a.data(), b.data(), out[s].data(), n, s);
                tot[s][r] = bd.tot_us; lin[s][r] = bd.lin_us;
                ln[s][r] = bd.ln_us; th[s][r] = bd.tanh_us; rl[s][r] = bd.relu_us;
                if (csv.is_open()) {
                    csv << cpu << "," << (vlenb * 8) << "," << n << "," << s << "," << r << ","
                        << bd.tot_us << "," << bd.lin_us << "," << bd.ln_us << "," << bd.tanh_us << "," << bd.relu_us << "\n";
                }
            }
        }

        std::printf("--- Batch N = %ld ---\n", (long)n);
        std::printf("%-24s | %9s %9s | %7s %7s %7s %6s | StepGain | CumGain | MaxErr\n",
                    "Stage", "Tot P50", "Tot P99", "Linear", "3xLN", "3xTanh", "ReLU");
        double prev = p50(tot[0]);
        double s0_p50 = prev;
        for (int s = 0; s < 5; ++s) {
            double tp50 = p50(tot[s]);
            std::printf("%-24s | %7.1fus %7.1fus | %6.1fu %6.1fu %6.1fu %5.1fu | %7.2fx | %6.2fx | %.2e\n",
                        sname[s], tp50, p99(tot[s]),
                        p50(lin[s]), p50(ln[s]), p50(th[s]), p50(rl[s]),
                        prev / tp50, s0_p50 / tp50, err[s]);
            prev = tp50;
        }
        std::printf("\n");
    }
    return 0;
}

#ifdef USE_SPERT
struct WP { Args a; int rc; };
static void worker(int64_t, void* p) { auto* wp = static_cast<WP*>(p); wp->rc = run_bench(wp->a); }
#endif

int main(int argc, char** argv) {
    Args a{"./neupan_dune_weights.bin", "", 20};
    if (argc > 1) a.wpath = argv[1];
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
