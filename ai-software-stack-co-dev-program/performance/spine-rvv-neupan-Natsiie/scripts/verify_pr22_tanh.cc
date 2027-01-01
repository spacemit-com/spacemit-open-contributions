#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <riscv_vector.h>
#include <string>
#include <vector>

#ifdef USE_SPERT
#include <sched.h>
#include <spert_abi.h>
#else
#include <sched.h>
#endif

namespace {

struct {
    float LowerRange;
    float UpperRange;
    float alpha_13;
    float alpha_11;
    float alpha_9;
    float alpha_7;
    float alpha_5;
    float alpha_3;
    float alpha_1;
    float beta_6;
    float beta_4;
    float beta_2;
    float beta_0;
} SpeTanhConstants_RVV = {
    -9.0f,
    9.0f,
    -2.76076847742355e-16f,
    2.00018790482477e-13f,
    -8.60467152213735e-11f,
    5.12229709037114e-08f,
    1.48572235717979e-05f,
    6.37261928875436e-04f,
    4.89352455891786e-03f,
    1.19825839466702e-06f,
    1.18534705686654e-04f,
    2.26843463243900e-03f,
    4.89352518554385e-03f,
};

// Exact ca3f8b0 baseline (_spe_unary_f32f32_tanh)
__attribute__((noinline)) void tanh_base_ca3f8b0(const void * in, void * out, int64_t size) {
    if (size <= 0) {
        return;
    }
    __asm__ volatile(
        "mv                     t3, %[LEN]                  \n\t"
        "mv                     s1, %[SRC]                  \n\t"
        "mv                     s2, %[DST]                  \n\t"
        ".align 4                                           \n\t"
        "_TANH_LEN_LPST%=:                                  \n\t"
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
        "bgtz                   t3, _TANH_LEN_LPST%=        \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [LEN] "r"(size), [LowerRange] "f"(SpeTanhConstants_RVV.LowerRange),
          [UpperRange] "f"(SpeTanhConstants_RVV.UpperRange), [alpha_13] "f"(SpeTanhConstants_RVV.alpha_13),
          [alpha_11] "f"(SpeTanhConstants_RVV.alpha_11), [alpha_9] "f"(SpeTanhConstants_RVV.alpha_9),
          [alpha_7] "f"(SpeTanhConstants_RVV.alpha_7), [alpha_5] "f"(SpeTanhConstants_RVV.alpha_5),
          [alpha_3] "f"(SpeTanhConstants_RVV.alpha_3), [alpha_1] "f"(SpeTanhConstants_RVV.alpha_1),
          [beta_6] "f"(SpeTanhConstants_RVV.beta_6), [beta_4] "f"(SpeTanhConstants_RVV.beta_4),
          [beta_2] "f"(SpeTanhConstants_RVV.beta_2), [beta_0] "f"(SpeTanhConstants_RVV.beta_0)
        : "memory", "cc", "s1", "s2", "t0", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31");
}

template <typename VecT>
__attribute__((always_inline)) inline VecT eval_tanh_vec(
    VecT x, VecT va9, VecT va7, VecT va5, VecT va3, VecT va1, VecT vb2, VecT vb0, VecT vone, size_t vl) {
    const auto & c = SpeTanhConstants_RVV;
    x              = __riscv_vfmax(x, c.LowerRange, vl);
    x              = __riscv_vfmin(x, c.UpperRange, vl);
    VecT z         = __riscv_vfmul(x, x, vl);

    VecT p = __riscv_vfadd(__riscv_vfmul(z, c.alpha_13, vl), c.alpha_11, vl);
    VecT q = __riscv_vfadd(__riscv_vfmul(z, c.beta_6, vl), c.beta_4, vl);
    p      = __riscv_vfmadd(p, z, va9, vl);
    q      = __riscv_vfmadd(q, z, vb2, vl);
    p      = __riscv_vfmadd(p, z, va7, vl);
    q      = __riscv_vfmadd(q, z, vb0, vl);

    VecT r = __riscv_vfrec7(q, vl);
    p      = __riscv_vfmadd(p, z, va5, vl);
    VecT e = __riscv_vfnmsac(vone, q, r, vl);
    p      = __riscv_vfmadd(p, z, va3, vl);
    r      = __riscv_vfmacc(r, r, e, vl);
    p      = __riscv_vfmadd(p, z, va1, vl);
    e      = __riscv_vfnmsub(q, r, vone, vl);
    p      = __riscv_vfmul(p, x, vl);
    r      = __riscv_vfmacc(r, r, e, vl);
    return __riscv_vfmul(p, r, vl);
}

template <bool UseM2MidShort>
__attribute__((noinline)) void tanh_head_impl(const void * in, void * out, int64_t size) {
    if (size <= 0) {
        return;
    }
    const auto * src      = static_cast<const float *>(in);
    auto *       dst      = static_cast<float *>(out);
    const auto & c        = SpeTanhConstants_RVV;
    const size_t vlmax_m1 = __riscv_vsetvlmax_e32m1();
    const int64_t step4   = static_cast<int64_t>(vlmax_m1) * 4;

    const bool use_wide_m1 = UseM2MidShort
        ? (vlmax_m1 >= 16 && (size >= step4 || size <= static_cast<int64_t>(vlmax_m1)))
        : (vlmax_m1 >= 16);

    if (use_wide_m1) {
        const vfloat32m1_t va9  = __riscv_vfmv_v_f_f32m1(c.alpha_9, vlmax_m1);
        const vfloat32m1_t va7  = __riscv_vfmv_v_f_f32m1(c.alpha_7, vlmax_m1);
        const vfloat32m1_t va5  = __riscv_vfmv_v_f_f32m1(c.alpha_5, vlmax_m1);
        const vfloat32m1_t va3  = __riscv_vfmv_v_f_f32m1(c.alpha_3, vlmax_m1);
        const vfloat32m1_t va1  = __riscv_vfmv_v_f_f32m1(c.alpha_1, vlmax_m1);
        const vfloat32m1_t vb2  = __riscv_vfmv_v_f_f32m1(c.beta_2, vlmax_m1);
        const vfloat32m1_t vb0  = __riscv_vfmv_v_f_f32m1(c.beta_0, vlmax_m1);
        const vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vlmax_m1);

        int64_t rem = size;
        while (rem >= step4) {
            const size_t vl  = vlmax_m1;
            vfloat32m1_t x0  = __riscv_vle32_v_f32m1(src, vl);
            vfloat32m1_t x1  = __riscv_vle32_v_f32m1(src + vl, vl);
            vfloat32m1_t x2v = __riscv_vle32_v_f32m1(src + 2 * vl, vl);
            vfloat32m1_t x3  = __riscv_vle32_v_f32m1(src + 3 * vl, vl);

            x0  = __riscv_vfmax_vf_f32m1(x0, c.LowerRange, vl);
            x1  = __riscv_vfmax_vf_f32m1(x1, c.LowerRange, vl);
            x2v = __riscv_vfmax_vf_f32m1(x2v, c.LowerRange, vl);
            x3  = __riscv_vfmax_vf_f32m1(x3, c.LowerRange, vl);

            x0  = __riscv_vfmin_vf_f32m1(x0, c.UpperRange, vl);
            x1  = __riscv_vfmin_vf_f32m1(x1, c.UpperRange, vl);
            x2v = __riscv_vfmin_vf_f32m1(x2v, c.UpperRange, vl);
            x3  = __riscv_vfmin_vf_f32m1(x3, c.UpperRange, vl);

            vfloat32m1_t z0 = __riscv_vfmul_vv_f32m1(x0, x0, vl);
            vfloat32m1_t z1 = __riscv_vfmul_vv_f32m1(x1, x1, vl);
            vfloat32m1_t z2 = __riscv_vfmul_vv_f32m1(x2v, x2v, vl);
            vfloat32m1_t z3 = __riscv_vfmul_vv_f32m1(x3, x3, vl);

            vfloat32m1_t q0 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z0, c.beta_6, vl), c.beta_4, vl);
            vfloat32m1_t q1 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z1, c.beta_6, vl), c.beta_4, vl);
            vfloat32m1_t q2 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z2, c.beta_6, vl), c.beta_4, vl);
            vfloat32m1_t q3 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z3, c.beta_6, vl), c.beta_4, vl);

            q0 = __riscv_vfmadd_vv_f32m1(q0, z0, vb2, vl);
            q1 = __riscv_vfmadd_vv_f32m1(q1, z1, vb2, vl);
            q2 = __riscv_vfmadd_vv_f32m1(q2, z2, vb2, vl);
            q3 = __riscv_vfmadd_vv_f32m1(q3, z3, vb2, vl);

            q0 = __riscv_vfmadd_vv_f32m1(q0, z0, vb0, vl);
            q1 = __riscv_vfmadd_vv_f32m1(q1, z1, vb0, vl);
            q2 = __riscv_vfmadd_vv_f32m1(q2, z2, vb0, vl);
            q3 = __riscv_vfmadd_vv_f32m1(q3, z3, vb0, vl);

            vfloat32m1_t p0 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z0, c.alpha_13, vl), c.alpha_11, vl);
            vfloat32m1_t p1 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z1, c.alpha_13, vl), c.alpha_11, vl);
            vfloat32m1_t p2 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z2, c.alpha_13, vl), c.alpha_11, vl);
            vfloat32m1_t p3 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(z3, c.alpha_13, vl), c.alpha_11, vl);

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
            p2 = __riscv_vfmul_vv_f32m1(p2, x2v, vl);
            p3 = __riscv_vfmul_vv_f32m1(p3, x3, vl);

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

            __riscv_vse32_v_f32m1(dst, __riscv_vfmul_vv_f32m1(p0, r0, vl), vl);
            __riscv_vse32_v_f32m1(dst + vl, __riscv_vfmul_vv_f32m1(p1, r1, vl), vl);
            __riscv_vse32_v_f32m1(dst + 2 * vl, __riscv_vfmul_vv_f32m1(p2, r2, vl), vl);
            __riscv_vse32_v_f32m1(dst + 3 * vl, __riscv_vfmul_vv_f32m1(p3, r3, vl), vl);

            src += step4;
            dst += step4;
            rem -= step4;
        }
        while (rem > 0) {
            const size_t vl = __riscv_vsetvl_e32m1(static_cast<size_t>(rem));
            vfloat32m1_t x  = __riscv_vle32_v_f32m1(src, vl);
            __riscv_vse32_v_f32m1(dst, eval_tanh_vec(x, va9, va7, va5, va3, va1, vb2, vb0, vone, vl), vl);
            src += vl;
            dst += vl;
            rem -= static_cast<int64_t>(vl);
        }
    } else {
        const size_t       vlmax_m2 = __riscv_vsetvlmax_e32m2();
        const vfloat32m2_t va9      = __riscv_vfmv_v_f_f32m2(c.alpha_9, vlmax_m2);
        const vfloat32m2_t va7      = __riscv_vfmv_v_f_f32m2(c.alpha_7, vlmax_m2);
        const vfloat32m2_t va5      = __riscv_vfmv_v_f_f32m2(c.alpha_5, vlmax_m2);
        const vfloat32m2_t va3      = __riscv_vfmv_v_f_f32m2(c.alpha_3, vlmax_m2);
        const vfloat32m2_t va1      = __riscv_vfmv_v_f_f32m2(c.alpha_1, vlmax_m2);
        const vfloat32m2_t vb2      = __riscv_vfmv_v_f_f32m2(c.beta_2, vlmax_m2);
        const vfloat32m2_t vb0      = __riscv_vfmv_v_f_f32m2(c.beta_0, vlmax_m2);
        const vfloat32m2_t vone     = __riscv_vfmv_v_f_f32m2(1.0f, vlmax_m2);
        int64_t rem = size;
        while (rem > 0) {
            const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(rem));
            vfloat32m2_t x  = __riscv_vle32_v_f32m2(src, vl);
            __riscv_vse32_v_f32m2(dst, eval_tanh_vec(x, va9, va7, va5, va3, va1, vb2, vb0, vone, vl), vl);
            src += vl;
            dst += vl;
            rem -= static_cast<int64_t>(vl);
        }
    }
}

uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

uint64_t ordered_bits(float f) {
    const uint64_t sign = uint64_t{1} << 31;
    const uint64_t b    = fbits(f);
    return (b & sign) ? sign - (b & (sign - 1)) : sign + b;
}

uint64_t ulp_dist(float a, float b) {
    const auto ka = ordered_bits(a), kb = ordered_bits(b);
    return ka > kb ? ka - kb : kb - ka;
}

void do_not_optimize(const float * p) {
    __asm__ volatile("" : : "r"(p) : "memory");
}

double p50(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int run_all(const char * csv_path) {
    const int    cpu      = sched_getcpu();
    const size_t vlenb    = __riscv_vlenb();
    const size_t vlmax_m1 = __riscv_vsetvlmax_e32m1();
    std::printf("=== PR #22 Tanh Accuracy, Special-Value & Short-Row Probe ===\n");
    std::printf("CPU=%d | VLEN=%zu bits | VLMAX(e32m1)=%zu\n\n", cpu, vlenb * 8, vlmax_m1);

    // 1. Special values comparison: base vs head
    struct SpecCase {
        const char * name;
        float        val;
    };
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float snan = std::numeric_limits<float>::signaling_NaN();
    const float inf  = std::numeric_limits<float>::infinity();
    const float dmin = std::numeric_limits<float>::denorm_min();
    const float fmin = std::numeric_limits<float>::min();
    const std::vector<SpecCase> specials = {
        {"+0.0", 0.0f},
        {"-0.0", -0.0f},
        {"+denorm_min", dmin},
        {"-denorm_min", -dmin},
        {"+min_normal", fmin},
        {"-min_normal", -fmin},
        {"+1e-6", 1e-6f},
        {"-1e-6", -1e-6f},
        {"+8.9999", 8.9999f},
        {"-8.9999", -8.9999f},
        {"+9.0", 9.0f},
        {"-9.0", -9.0f},
        {"+9.0001", 9.0001f},
        {"-9.0001", -9.0001f},
        {"+inf", inf},
        {"-inf", -inf},
        {"+qNaN", qnan},
        {"-qNaN", -qnan},
        {"+sNaN", snan},
    };
    std::vector<float> sp_in(specials.size()), sp_base(specials.size()), sp_head(specials.size());
    for (size_t i = 0; i < specials.size(); ++i) sp_in[i] = specials[i].val;
    tanh_base_ca3f8b0(sp_in.data(), sp_base.data(), static_cast<int64_t>(sp_in.size()));
    tanh_head_impl<false>(sp_in.data(), sp_head.data(), static_cast<int64_t>(sp_in.size()));
    std::printf("--- Special Values (base vs head) ---\n");
    std::printf("%-13s | %-24s | %-24s | %s\n", "Input", "Base (hex)", "Head (hex)", "ULP(head,base)");
    for (size_t i = 0; i < specials.size(); ++i) {
        const float b = sp_base[i], h = sp_head[i];
        std::printf("%-13s | %+.8e (0x%08x) | %+.8e (0x%08x) | %llu%s\n",
                    specials[i].name, b, fbits(b), h, fbits(h),
                    (unsigned long long)ulp_dist(h, b),
                    fbits(b) == fbits(h) ? " (EXACT)" : "");
    }

    // 2. Dense accuracy sweep: near 0, clamp limits, full [-12, 12]
    std::vector<float> grid;
    grid.reserve(300000);
    // [-12, 12] uniform 200k
    for (int i = -100000; i <= 100000; ++i) grid.push_back(i * (12.0f / 100000.0f));
    // near zero
    for (int i = -10000; i <= 10000; ++i) grid.push_back(i * 1e-7f);
    // near clamp +/- 9.0
    for (int i = -5000; i <= 5000; ++i) {
        grid.push_back(9.0f + i * 1e-5f);
        grid.push_back(-9.0f + i * 1e-5f);
    }
    // subnormals & tiny powers of 2
    for (int e = -149; e <= -20; ++e) {
        float v = std::ldexp(1.0f, e);
        grid.push_back(v);
        grid.push_back(-v);
    }

    std::vector<float> out_base(grid.size()), out_head(grid.size()), out_head2(grid.size());
    tanh_base_ca3f8b0(grid.data(), out_base.data(), static_cast<int64_t>(grid.size()));
    tanh_head_impl<false>(grid.data(), out_head.data(), static_cast<int64_t>(grid.size()));
    tanh_head_impl<true>(grid.data(), out_head2.data(), static_cast<int64_t>(grid.size()));

    double   base_max_abs = 0, head_max_abs = 0, diff_max_abs = 0;
    uint64_t base_max_ulp = 0, head_max_ulp = 0, diff_max_ulp = 0;
    float    base_worst_x = 0, head_worst_x = 0, diff_worst_x = 0;
    int      parity_mismatch = 0;
    for (size_t i = 0; i < grid.size(); ++i) {
        const double ref_d = std::tanh(static_cast<double>(grid[i]));
        const float  ref_f = static_cast<float>(ref_d);
        const double db    = std::fabs(static_cast<double>(out_base[i]) - ref_d);
        const double dh    = std::fabs(static_cast<double>(out_head[i]) - ref_d);
        const double dd    = std::fabs(static_cast<double>(out_head[i]) - static_cast<double>(out_base[i]));
        const auto   ub    = ulp_dist(out_base[i], ref_f);
        const auto   uh    = ulp_dist(out_head[i], ref_f);
        const auto   ud    = ulp_dist(out_head[i], out_base[i]);
        if (db > base_max_abs) base_max_abs = db;
        if (dh > head_max_abs) head_max_abs = dh;
        if (dd > diff_max_abs) diff_max_abs = dd;
        if (ub > base_max_ulp) { base_max_ulp = ub; base_worst_x = grid[i]; }
        if (uh > head_max_ulp) { head_max_ulp = uh; head_worst_x = grid[i]; }
        if (ud > diff_max_ulp) { diff_max_ulp = ud; diff_worst_x = grid[i]; }
        if (fbits(out_head[i]) != fbits(out_head2[i])) ++parity_mismatch;
    }
    std::printf("\n--- Dense Accuracy Sweep (%zu points) ---\n", grid.size());
    std::printf("base vs FP64: max_abs=%.3e, max_ulp=%llu (at x=%g)\n", base_max_abs, (unsigned long long)base_max_ulp, base_worst_x);
    std::printf("head vs FP64: max_abs=%.3e, max_ulp=%llu (at x=%g)\n", head_max_abs, (unsigned long long)head_max_ulp, head_worst_x);
    std::printf("head vs base: max_abs=%.3e, max_ulp=%llu (at x=%g)\n", diff_max_abs, (unsigned long long)diff_max_ulp, diff_worst_x);
    std::printf("m1-tail vs m2 parity mismatches: %d\n", parity_mismatch);

    // 3. Short-row & boundary AB/BA benchmark (20 rounds)
    const std::vector<int64_t> sizes = {
        1, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 256, 512, 1024, 35200, 131072, 1048576
    };
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-12.0f, 12.0f);

    std::ofstream csv;
    if (csv_path && csv_path[0] != '\0') {
        csv.open(csv_path);
        csv << "cpu,vlen_bits,size,round,order,base_m8_div_us,head_2tier_us,head_3tier_pr22_us\n";
    }

    std::printf("\n--- 20-round AB/BA P50 Benchmark (us) ---\n");
    std::printf("%-9s | %9s | %9s (%5s) | %9s (%5s)\n", "Size", "base_m8", "head_orig", "spdup", "head_m2md", "spdup");
    std::printf("----------+-----------+-------------------+------------------\n");
    for (int64_t sz : sizes) {
        std::vector<float> in(static_cast<size_t>(sz)), out(static_cast<size_t>(sz));
        for (auto & v : in) v = dist(rng);

        int inner = 1;
        {
            auto t0 = std::chrono::steady_clock::now();
            tanh_base_ca3f8b0(in.data(), out.data(), sz);
            do_not_optimize(out.data());
            auto t1 = std::chrono::steady_clock::now();
            double one = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (one < 1500.0) {
                inner = static_cast<int>(std::ceil(1500.0 / std::max(one, 0.05)));
                if (inner > 20000) inner = 20000;
            }
        }
        auto run_fn = [&](auto fn) -> double {
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < inner; ++it) {
                fn(in.data(), out.data(), sz);
                do_not_optimize(out.data());
            }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / inner;
        };
        for (int w = 0; w < 3; ++w) {
            run_fn(tanh_base_ca3f8b0);
            run_fn(tanh_head_impl<false>);
            run_fn(tanh_head_impl<true>);
        }
        std::vector<double> tb(20), th1(20), th2(20);
        for (int r = 0; r < 20; ++r) {
            const bool fwd = (r % 2 == 0);
            if (fwd) {
                tb[r]  = run_fn(tanh_base_ca3f8b0);
                th1[r] = run_fn(tanh_head_impl<false>);
                th2[r] = run_fn(tanh_head_impl<true>);
            } else {
                th2[r] = run_fn(tanh_head_impl<true>);
                th1[r] = run_fn(tanh_head_impl<false>);
                tb[r]  = run_fn(tanh_base_ca3f8b0);
            }
            if (csv.is_open()) {
                csv << cpu << "," << (vlenb * 8) << "," << sz << "," << r << "," << (fwd ? "FWD" : "REV") << ","
                    << tb[r] << "," << th1[r] << "," << th2[r] << "\n";
            }
        }
        double pb = p50(tb), ph1 = p50(th1), ph2 = p50(th2);
        std::printf("%-9ld | %8.3fu | %8.3fu (%4.2fx) | %8.3fu (%4.2fx)\n",
                    (long)sz, pb, ph1, pb / ph1, ph2, pb / ph2);
    }
    return 0;
}

}  // namespace

#ifdef USE_SPERT
struct SpertArgs {
    const char * csv_path;
    int          rc;
};
static void spert_worker(int64_t, void * p) {
    auto * a = static_cast<SpertArgs *>(p);
    a->rc    = run_all(a->csv_path);
}
#endif

int main(int argc, char ** argv) {
    const char * csv_path = (argc > 1) ? argv[1] : "";
#ifdef USE_SPERT
    SpertArgs a{ csv_path, 1 };
    int64_t   core   = 8;
    int64_t   stream = spine_require_stream_with_config(1, &core);
    if (!stream) return 1;
    spine_parallel_dispatch_1d(stream, (void *)spert_worker, &a, 1);
    spine_release_stream(stream);
    return a.rc;
#else
    return run_all(csv_path);
#endif
}
