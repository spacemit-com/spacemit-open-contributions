// Persistent stdin/stdout binary RPC worker executing the FULL 6-layer NeuPAN DUNE
// (ObsPointNet) forward pass LIVE on SpacemiT K3 A100 silicon (CPU 8 via SpeRT)
// using ALL THREE standalone RVV 1.0 operator optimizations (zero fusion):
//   1. PR #21: SpineKernel spe_layernorm_nc<float> (7f342c2)
//   2. PR #22: SpineKernel _spe_unary_f32f32_tanh (844355c)
//   3. P1:     VLA Multi-Row Register-Tiled Linear (m1_mr8 / m2_mr8 + hoisted dot-product out4)
//
// Binary protocol:
//   int32_t cmd:
//     0 = exit
//     1 = load_weights: int32_t in_d, hid_d, out_d, float eps, followed by:
//         w0[hid*in], b0[hid], ln1w[hid], ln1b[hid],
//         w3[hid*hid], b3[hid],
//         w5[hid*hid], b5[hid], ln6w[hid], ln6b[hid],
//         w8[hid*hid], b8[hid],
//         w10[hid*hid], b10[hid], ln11w[hid], ln11b[hid],
//         w13[out*hid], b13[out]
//         -> responds int32_t status (0 = ok)
//     2 = infer: int64_t n, float x[n * in_d]
//         -> responds double elapsed_us, float out[n * out_d]

#include "spe_kernel_cxx.h"
#include "inner-kernel/spe_unary_inner_kernel.h"

#include <riscv_vector.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef USE_SPERT
#include <spert_abi.h>
#endif

namespace sk_rvv = mlir::speir::spekernel::rvv;

static bool read_exact(void* dst, size_t bytes) {
    auto* p    = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < bytes) {
        size_t n = std::fread(p + got, 1, bytes - got, stdin);
        if (n == 0) return false;
        got += n;
    }
    return true;
}

static bool write_exact(const void* src, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t sent   = 0;
    while (sent < bytes) {
        size_t n = std::fwrite(p + sent, 1, bytes - sent, stdout);
        if (n == 0) return false;
        sent += n;
    }
    std::fflush(stdout);
    return true;
}

static std::vector<float> transpose_w(const std::vector<float>& w, int out_d, int in_d) {
    std::vector<float> wt(static_cast<size_t>(in_d * out_d));
    for (int o = 0; o < out_d; ++o)
        for (int i = 0; i < in_d; ++i)
            wt[static_cast<size_t>(i * out_d + o)] = w[static_cast<size_t>(o * in_d + i)];
    return wt;
}

// PR #21: SpineKernel spe_layernorm_nc<float> (7f342c2)
static inline void layernorm_pr21(const float* in, const float* gamma, const float* beta,
                                  float* out, int64_t n, int64_t c, double eps) {
    const int64_t rb = c * static_cast<int64_t>(sizeof(float));
    sk_rvv::spe_layernorm_nc<float>(const_cast<float*>(in), 0, rb, sizeof(float),
                                    const_cast<float*>(gamma), 0, const_cast<float*>(beta), 0,
                                    out, 0, rb, sizeof(float), n, c, static_cast<float>(eps), nullptr);
}

// PR #22: SpineKernel _spe_unary_f32f32_tanh (844355c)
static inline void tanh_rvv_vla(const float* in, float* out, int64_t size) {
    sk_rvv::pointwise_detail::_spe_unary_f32f32_tanh(in, out, size);
}

static inline void relu_rvv(float* x, int64_t count) {
    int64_t i = 0;
    while (i < count) {
        size_t vl       = __riscv_vsetvl_e32m4(static_cast<size_t>(count - i));
        vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
        vx              = __riscv_vfmax_vf_f32m4(vx, 0.0f, vl);
        __riscv_vse32_v_f32m4(x + i, vx, vl);
        i += static_cast<int64_t>(vl);
    }
}

// P1: Hoisted W[4, in_d] dot-product for tiny out_d==4 on wide vector engines
static void linear_out4_hoisted_dot_m1(const float* x, const float* w_rowmajor, const float* bias,
                                       float* y, int64_t n, int in_d) {
    const size_t vl       = __riscv_vsetvl_e32m1(static_cast<size_t>(in_d));
    const vfloat32m1_t w0 = __riscv_vle32_v_f32m1(w_rowmajor + 0 * in_d, vl);
    const vfloat32m1_t w1 = __riscv_vle32_v_f32m1(w_rowmajor + 1 * in_d, vl);
    const vfloat32m1_t w2 = __riscv_vle32_v_f32m1(w_rowmajor + 2 * in_d, vl);
    const vfloat32m1_t w3 = __riscv_vle32_v_f32m1(w_rowmajor + 3 * in_d, vl);
    const vfloat32m1_t b0 = __riscv_vfmv_s_f_f32m1(bias[0], 1);
    const vfloat32m1_t b1 = __riscv_vfmv_s_f_f32m1(bias[1], 1);
    const vfloat32m1_t b2 = __riscv_vfmv_s_f_f32m1(bias[2], 1);
    const vfloat32m1_t b3 = __riscv_vfmv_s_f_f32m1(bias[3], 1);

    int64_t i = 0;
    for (; i + 1 < n; i += 2) {
        vfloat32m1_t x0 = __riscv_vle32_v_f32m1(x + i * in_d, vl);
        vfloat32m1_t x1 = __riscv_vle32_v_f32m1(x + (i + 1) * in_d, vl);
        float* yo       = y + i * 4;
        yo[0] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w0, vl), b0, vl));
        yo[1] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w1, vl), b1, vl));
        yo[2] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w2, vl), b2, vl));
        yo[3] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w3, vl), b3, vl));
        yo[4] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x1, w0, vl), b0, vl));
        yo[5] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x1, w1, vl), b1, vl));
        yo[6] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x1, w2, vl), b2, vl));
        yo[7] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x1, w3, vl), b3, vl));
    }
    if (i < n) {
        vfloat32m1_t x0 = __riscv_vle32_v_f32m1(x + i * in_d, vl);
        float* yo       = y + i * 4;
        yo[0] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w0, vl), b0, vl));
        yo[1] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w1, vl), b1, vl));
        yo[2] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w2, vl), b2, vl));
        yo[3] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(__riscv_vfmul_vv_f32m1(x0, w3, vl), b3, vl));
    }
}

// P1: M_r = 8 x e32m1
static void linear_tiled_m1_mr8(const float* x, const float* wt, const float* bias,
                                float* y, int64_t n, int in_d, int out_d) {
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
            for (int k = 0; k < in_d; ++k, wp += out_d)
                a0 = __riscv_vfmacc_vf_f32m1(a0, xi[k], __riscv_vle32_v_f32m1(wp, vl), vl);
            __riscv_vse32_v_f32m1(y + i * out_d + o, a0, vl);
        }
        o += static_cast<int>(vl);
    }
}

// P1: M_r = 8 x e32m2
static void linear_tiled_m2_mr8(const float* x, const float* wt, const float* bias,
                                float* y, int64_t n, int in_d, int out_d) {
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
            for (int k = 0; k < in_d; ++k, wp += out_d) {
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
            for (int k = 0; k < in_d; ++k, wp += out_d)
                a0 = __riscv_vfmacc_vf_f32m2(a0, xi[k], __riscv_vle32_v_f32m2(wp, vl), vl);
            __riscv_vse32_v_f32m2(y + i * out_d + o, a0, vl);
        }
        o += static_cast<int>(vl);
    }
}

static inline void linear_vla(const float* x, const float* w_orig, const float* wt, const float* bias,
                              float* y, int64_t n, int in_d, int out_d) {
    const size_t vlmax_m1 = __riscv_vsetvlmax_e32m1();
    if (out_d == 4 && static_cast<size_t>(in_d) <= vlmax_m1 && vlmax_m1 >= 16) {
        linear_out4_hoisted_dot_m1(x, w_orig, bias, y, n, in_d);
    } else if (static_cast<size_t>(out_d) <= vlmax_m1) {
        linear_tiled_m1_mr8(x, wt, bias, y, n, in_d, out_d);
    } else {
        linear_tiled_m2_mr8(x, wt, bias, y, n, in_d, out_d);
    }
}

struct ModelWeights {
    int32_t in_d = 2, hid_d = 32, out_d = 4;
    double eps = 1e-5;
    std::vector<float> w0, b0, ln1w, ln1b, w3, b3, w5, b5, ln6w, ln6b, w8, b8, w10, b10, ln11w, ln11b, w13, b13;
    std::vector<float> w0_t, w3_t, w5_t, w8_t, w10_t, w13_t;
};

static void worker_loop(int64_t, void*) {
    ModelWeights w;
    std::vector<float> in_buf, buf_a, buf_b, out_buf;

    while (true) {
        int32_t cmd = 0;
        if (!read_exact(&cmd, sizeof(cmd))) break;
        if (cmd == 0) break;

        if (cmd == 1) {
            int32_t dims[3] = {0, 0, 0};
            float eps_f     = 1e-5f;
            if (!read_exact(dims, sizeof(dims)) || !read_exact(&eps_f, sizeof(eps_f))) break;
            w.in_d  = dims[0];
            w.hid_d = dims[1];
            w.out_d = dims[2];
            w.eps   = static_cast<double>(eps_f);

            auto rd = [](std::vector<float>& v, size_t cnt) -> bool {
                v.resize(cnt);
                return read_exact(v.data(), cnt * sizeof(float));
            };
            bool ok = rd(w.w0, w.hid_d * w.in_d) && rd(w.b0, w.hid_d) &&
                      rd(w.ln1w, w.hid_d) && rd(w.ln1b, w.hid_d) &&
                      rd(w.w3, w.hid_d * w.hid_d) && rd(w.b3, w.hid_d) &&
                      rd(w.w5, w.hid_d * w.hid_d) && rd(w.b5, w.hid_d) &&
                      rd(w.ln6w, w.hid_d) && rd(w.ln6b, w.hid_d) &&
                      rd(w.w8, w.hid_d * w.hid_d) && rd(w.b8, w.hid_d) &&
                      rd(w.w10, w.hid_d * w.hid_d) && rd(w.b10, w.hid_d) &&
                      rd(w.ln11w, w.hid_d) && rd(w.ln11b, w.hid_d) &&
                      rd(w.w13, w.out_d * w.hid_d) && rd(w.b13, w.out_d);
            if (!ok) break;
            w.w0_t  = transpose_w(w.w0, w.hid_d, w.in_d);
            w.w3_t  = transpose_w(w.w3, w.hid_d, w.hid_d);
            w.w5_t  = transpose_w(w.w5, w.hid_d, w.hid_d);
            w.w8_t  = transpose_w(w.w8, w.hid_d, w.hid_d);
            w.w10_t = transpose_w(w.w10, w.hid_d, w.hid_d);
            w.w13_t = transpose_w(w.w13, w.out_d, w.hid_d);

            int32_t st = 0;
            if (!write_exact(&st, sizeof(st))) break;
        } else if (cmd == 2) {
            int64_t n = 0;
            if (!read_exact(&n, sizeof(n))) break;
            if (n <= 0) break;

            in_buf.resize(static_cast<size_t>(n * w.in_d));
            buf_a.resize(static_cast<size_t>(n * w.hid_d));
            buf_b.resize(static_cast<size_t>(n * w.hid_d));
            out_buf.resize(static_cast<size_t>(n * w.out_d));
            if (!read_exact(in_buf.data(), in_buf.size() * sizeof(float))) break;

            auto t0 = std::chrono::steady_clock::now();
            // Layer 0: Linear(in->hid) -> LN -> Tanh
            linear_vla(in_buf.data(), w.w0.data(), w.w0_t.data(), w.b0.data(), buf_a.data(), n, w.in_d, w.hid_d);
            layernorm_pr21(buf_a.data(), w.ln1w.data(), w.ln1b.data(), buf_b.data(), n, w.hid_d, w.eps);
            tanh_rvv_vla(buf_b.data(), buf_b.data(), n * w.hid_d);

            // Layer 3: Linear(hid->hid) -> ReLU
            linear_vla(buf_b.data(), w.w3.data(), w.w3_t.data(), w.b3.data(), buf_a.data(), n, w.hid_d, w.hid_d);
            relu_rvv(buf_a.data(), n * w.hid_d);

            // Layer 5: Linear(hid->hid) -> LN -> Tanh
            linear_vla(buf_a.data(), w.w5.data(), w.w5_t.data(), w.b5.data(), buf_b.data(), n, w.hid_d, w.hid_d);
            layernorm_pr21(buf_b.data(), w.ln6w.data(), w.ln6b.data(), buf_a.data(), n, w.hid_d, w.eps);
            tanh_rvv_vla(buf_a.data(), buf_a.data(), n * w.hid_d);

            // Layer 8: Linear(hid->hid) -> ReLU
            linear_vla(buf_a.data(), w.w8.data(), w.w8_t.data(), w.b8.data(), buf_b.data(), n, w.hid_d, w.hid_d);
            relu_rvv(buf_b.data(), n * w.hid_d);

            // Layer 10: Linear(hid->hid) -> LN -> Tanh
            linear_vla(buf_b.data(), w.w10.data(), w.w10_t.data(), w.b10.data(), buf_a.data(), n, w.hid_d, w.hid_d);
            layernorm_pr21(buf_a.data(), w.ln11w.data(), w.ln11b.data(), buf_b.data(), n, w.hid_d, w.eps);
            tanh_rvv_vla(buf_b.data(), buf_b.data(), n * w.hid_d);

            // Layer 13: Linear(hid->out) -> ReLU
            linear_vla(buf_b.data(), w.w13.data(), w.w13_t.data(), w.b13.data(), out_buf.data(), n, w.hid_d, w.out_d);
            relu_rvv(out_buf.data(), n * w.out_d);
            auto t1 = std::chrono::steady_clock::now();

            double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (!write_exact(&us, sizeof(us))) break;
            if (!write_exact(out_buf.data(), out_buf.size() * sizeof(float))) break;
        }
    }
}

int main() {
#ifdef USE_SPERT
    int64_t core   = 8;
    int64_t stream = spine_require_stream_with_config(1, &core);
    if (!stream) return 1;
    spine_parallel_dispatch_1d(stream, (void*)worker_loop, nullptr, 1);
    spine_release_stream(stream);
#else
    worker_loop(0, nullptr);
#endif
    return 0;
}
