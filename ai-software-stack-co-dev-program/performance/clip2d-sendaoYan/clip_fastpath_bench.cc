// Standalone correctness + timing harness for the RVV clip scalar fast path.
// Build (on riscv64-jdk):
//   clang++-19 -O2 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d \
//     -fno-vectorize -fno-slp-vectorize -std=c++17 clip_fastpath_bench.cc -o clip_fastpath_bench
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <riscv_vector.h>

using Clock = std::chrono::steady_clock;

// Original vector-only float clamp (e32m8), as in src/rvv/spe_clip_2d.cc.
static inline void clip_row_orig(const float *in, float *out, int64_t cols, float lo, float hi) {
    for (int64_t col = 0; col < cols;) {
        const size_t        vl       = __riscv_vsetvl_e32m8(cols - col);
        const vfloat32m8_t  original = __riscv_vle32_v_f32m8(in + col, vl);
        const vbool4_t      nan      = __riscv_vmfne_vv_f32m8_b4(original, original, vl);
        vfloat32m8_t        v        = __riscv_vfmax_vf_f32m8(original, lo, vl);
        v                            = __riscv_vfmin_vf_f32m8(v, hi, vl);
        v                            = __riscv_vmerge_vvm_f32m8(v, original, nan, vl);
        __riscv_vse32_v_f32m8(out + col, v, vl);
        col += static_cast<int64_t>(vl);
    }
}

// Modified: FP32 scalar fast path for tiny rows (cols <= 2). fmax/fmin + NaN
// restore keep the same signed-zero and NaN semantics as the vector path.
static inline void clip_row_opt(const float *in, float *out, int64_t cols, float lo, float hi) {
    if (cols <= 2) {
        for (int64_t col = 0; col < cols; ++col) {
            const float x = in[col];
            float       v = std::fmax(x, lo);
            v             = std::fmin(v, hi);
            if (std::isnan(x)) v = x;
            out[col]      = v;
        }
        return;
    }
    for (int64_t col = 0; col < cols;) {
        const size_t        vl       = __riscv_vsetvl_e32m8(cols - col);
        const vfloat32m8_t  original = __riscv_vle32_v_f32m8(in + col, vl);
        const vbool4_t      nan      = __riscv_vmfne_vv_f32m8_b4(original, original, vl);
        vfloat32m8_t        v        = __riscv_vfmax_vf_f32m8(original, lo, vl);
        v                            = __riscv_vfmin_vf_f32m8(v, hi, vl);
        v                            = __riscv_vmerge_vvm_f32m8(v, original, nan, vl);
        __riscv_vse32_v_f32m8(out + col, v, vl);
        col += static_cast<int64_t>(vl);
    }
}

// Scalar reference (matches src/scalar/spe_clip_2d.cc).
static inline void clip_row_scalar(const float *in, float *out, int64_t cols, float lo, float hi) {
    for (int64_t col = 0; col < cols; ++col) {
        const float x = in[col];
        float       v = x < lo ? lo : x;
        v             = v > hi ? hi : v;
        out[col]      = v;
    }
}

static bool same(float a, float b) { return a == b || (std::isnan(a) && std::isnan(b)); }

static double bench_us(const float *in, float *out, int64_t cols, void (*fn)(const float *, float *, int64_t, float, float)) {
    auto work = [&]() { fn(in, out, cols, -1.0f, 1.0f); };
    for (int i = 0; i < 5; ++i) work();
    int iters = 1;
    while (iters < (1 << 22)) {
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) work();
        auto t1 = Clock::now();
        if (std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() > 30000) break;
        iters *= 2;
    }
    double times[3];
    for (int r = 0; r < 3; ++r) {
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) work();
        auto t1 = Clock::now();
        times[r] = (double)std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / iters;
    }
    std::sort(times, times + 3);
    return times[1];
}

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    volatile double sink = 0;

    // correctness
    int checked = 0, bad = 0;
    for (int64_t cols : { 1, 2, 3, 4, 5, 8, 16, 31, 32, 33, 64, 65, 128 }) {
        std::vector<float> in(cols), a(cols), b(cols), s(cols);
        for (auto &x : in) x = dist(rng);
        if (cols >= 3) { in[0] = std::nanf(""); in[1] = -INFINITY; in[2] = INFINITY; }
        clip_row_orig(in.data(), a.data(), cols, -1.0f, 1.0f);
        clip_row_opt(in.data(), b.data(), cols, -1.0f, 1.0f);
        clip_row_scalar(in.data(), s.data(), cols, -1.0f, 1.0f);
        for (int64_t i = 0; i < cols; ++i) {
            if (!same(a[i], s[i]) || !same(b[i], s[i])) {
                if (bad < 20) printf("MISMATCH cols=%lld i=%lld orig=%g opt=%g scalar=%g\n", (long long)cols, (long long)i, a[i], b[i], s[i]);
                ++bad;
            }
        }
        sink += a[0] + b[0] + s[0];
        ++checked;
    }
    // Signed-zero: the FP32 fast path must match the vector path bit-for-bit.
    {
        const float lo = 0.0f, hi = 1.0f;  // +0.0 lower bound
        for (int64_t cols : { 1, 2, 3 }) {
            std::vector<float> in(cols, -0.0f), a(cols), b(cols);
            clip_row_orig(in.data(), a.data(), cols, lo, hi);
            clip_row_opt(in.data(), b.data(), cols, lo, hi);
            for (int64_t i = 0; i < cols; ++i) {
                if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                    if (bad < 20)
                        printf("SIGNED-ZERO MISMATCH cols=%lld i=%lld orig=%a opt=%a\n", (long long)cols, (long long)i, a[i], b[i]);
                    ++bad;
                }
            }
        }
        ++checked;
    }
    // Three clamp cases: below lower, inside range, above upper (cols 1/2/3).
    {
        for (int64_t cols : { 1, 2, 3 }) {
            std::vector<float> in(cols), a(cols), b(cols), s(cols);
            for (int64_t i = 0; i < cols; ++i) {
                in[i] = (i % 3 == 0) ? -2.0f : (i % 3 == 1) ? 0.5f : 2.0f;
            }
            clip_row_orig(in.data(), a.data(), cols, -1.0f, 1.0f);
            clip_row_opt(in.data(), b.data(), cols, -1.0f, 1.0f);
            clip_row_scalar(in.data(), s.data(), cols, -1.0f, 1.0f);
            for (int64_t i = 0; i < cols; ++i) {
                if (!same(a[i], b[i]) || !same(a[i], s[i])) {
                    if (bad < 20)
                        printf("CASE MISMATCH cols=%lld i=%lld orig=%g opt=%g scalar=%g\n", (long long)cols, (long long)i, a[i], b[i], s[i]);
                    ++bad;
                }
            }
        }
        ++checked;
    }
    printf("CORRECTNESS: checked %d shapes, %d mismatches\n", checked, bad);

    // timing: scalar vs orig (vector) vs opt (fast path)
    printf("\n%6s %12s %12s %12s %9s %9s\n", "cols", "scalar_us", "orig_us", "opt_us", "spd_orig", "spd_opt");
    for (int64_t cols : { 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 8192 }) {
        std::vector<float> in(cols), out(cols);
        for (auto &x : in) x = dist(rng);
        double us_scalar = bench_us(in.data(), out.data(), cols, clip_row_scalar);
        double us_orig   = bench_us(in.data(), out.data(), cols, clip_row_orig);
        double us_opt    = bench_us(in.data(), out.data(), cols, clip_row_opt);
        sink += out[0];
        printf("%6lld %12.3f %12.3f %12.3f %9.3f %9.3f\n", (long long)cols, us_scalar, us_orig, us_opt,
               us_scalar / us_orig, us_scalar / us_opt);
    }
    printf("\nsink=%g\n", (double)sink);
    return 0;
}
