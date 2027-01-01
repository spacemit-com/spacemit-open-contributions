// Standalone correctness + benchmark harness for spe_clip_2d (FP32 clip/clamp).
//
// Compiles the exact RVV FP32 inner loop from spine-kernel src/rvv/spe_clip_2d.cc
// (e32m8) and the exact scalar reference, so results are reproducible without
// building the whole monolithic library.
//
// Build (native riscv64, VLEN=256):
//   clang++-19 -O2 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d \
//       -fno-vectorize -fno-slp-vectorize -std=c++17 clip_bench.cc -o clip_bench
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <riscv_vector.h>

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// RVV FP32 clip (verbatim inner loop from spe_clip_2d.cc, e32m8)
// ---------------------------------------------------------------------------
static void clip_rvv(float *out, const float *in, int64_t cols, float minimum, float maximum) {
    for (int64_t col = 0; col < cols;) {
        const size_t        vl       = __riscv_vsetvl_e32m8(cols - col);
        const vfloat32m8_t  original = __riscv_vle32_v_f32m8(in + col, vl);
        const vbool4_t      nan      = __riscv_vmfne_vv_f32m8_b4(original, original, vl);
        vfloat32m8_t        v        = __riscv_vfmax_vf_f32m8(original, minimum, vl);
        v                             = __riscv_vfmin_vf_f32m8(v, maximum, vl);
        v                             = __riscv_vmerge_vvm_f32m8(v, original, nan, vl);
        __riscv_vse32_v_f32m8(out + col, v, vl);
        col += static_cast<int64_t>(vl);
    }
}

// Scalar reference (verbatim semantics from src/scalar/spe_clip_2d.cc, float).
static void clip_scalar(float *out, const float *in, int64_t cols, float minimum, float maximum) {
    for (int64_t col = 0; col < cols; ++col) {
        const float x   = in[col];
        float       val = x < minimum ? minimum : x;
        val             = val > maximum ? maximum : val;
        out[col]        = val;
    }
}

// ---------------------------------------------------------------------------
// Timing: warmup + 3 runs, median (microseconds per call)
// ---------------------------------------------------------------------------
template <typename F> static double bench_median_us(F work) {
    for (int i = 0; i < 5; ++i) work();
    int iters = 1;
    while (iters < (1 << 22)) {
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) work();
        auto t1 = Clock::now();
        if ((double)std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() > 30000.0) break;
        iters *= 2;
    }
    double times[3];
    for (int r = 0; r < 3; ++r) {
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) work();
        auto t1 = Clock::now();
        times[r] = (double)std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / (double)iters;
    }
    std::sort(times, times + 3);
    return times[1];
}

static bool bit_equal(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

int main() {
    volatile double sink = 0.0;
    const float     minimum = -1.0f, maximum = 1.0f;

    // --- correctness ------------------------------------------------------
    std::mt19937                    rng(12345);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    std::vector<int64_t> lengths = { 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                                     127, 128, 129, 255, 256, 257, 1024, 4096, 8192 };
    int checked = 0, failed = 0;
    for (int64_t L : lengths) {
        std::vector<float> in(L), out_rvv(L), out_scalar(L);
        for (auto &x : in) x = dist(rng);
        // sprinkle NaN and infinities to exercise fmax/fmin/NaN semantics
        if (L > 4) { in[0] = std::numeric_limits<float>::quiet_NaN(); in[1] = INFINITY; in[2] = -INFINITY; }
        clip_scalar(out_scalar.data(), in.data(), L, minimum, maximum);
        clip_rvv(out_rvv.data(), in.data(), L, minimum, maximum);
        for (int64_t i = 0; i < L; ++i) {
            if (!bit_equal(out_rvv[i], out_scalar[i])) {
                if (failed < 10) printf("MISMATCH L=%lld i=%lld rvv=%g scalar=%g\n", (long long)L, (long long)i, out_rvv[i], out_scalar[i]);
                ++failed;
            }
        }
        sink += out_rvv[0] + out_scalar[0];
        ++checked;
    }
    printf("CORRECTNESS: checked %d lengths, %d mismatches\n", checked, failed);

    // --- benchmark: flat length sweep (x0=1, x1=L) ------------------------
    printf("\n%9s %14s %14s %10s\n", "length", "scalar_us", "rvv_us", "speedup");
    printf("        (speedup = scalar/rvv, >1 means RVV faster)\n");
    std::vector<int64_t> sweep = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 };
    for (int64_t L : sweep) {
        std::vector<float> in(L), out(L);
        for (auto &x : in) x = dist(rng);

        auto w_scalar = [&] { clip_scalar(out.data(), in.data(), L, minimum, maximum); };
        auto w_rvv    = [&] { clip_rvv(out.data(), in.data(), L, minimum, maximum); };

        double us_scalar = bench_median_us(w_scalar);
        double us_rvv    = bench_median_us(w_rvv);
        sink += out[0];

        printf("%9lld %14.3f %14.3f %10.3f\n", (long long)L, us_scalar, us_rvv, us_scalar / us_rvv);
    }

    printf("\nsink=%g\n", (double)sink);
    return 0;
}
