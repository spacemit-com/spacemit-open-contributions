// Standalone correctness + benchmark harness for spe_reduce_max_nc (FP32 row max).
//
// This compiles the exact `_spe_reduce_f32_f32_max` inline asm from
// spine-kernel src/rvv/inner-kernel/spe_reduce_inner_kernel.h (original and the
// tail-handling-optimized variant) together with a scalar reference, so results
// are reproducible without building the whole monolithic library.
//
// Build:
//   clang++-19 -O2 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d \
//       -fno-vectorize -fno-slp-vectorize -std=c++17 reduce_max_bench.cc -o reduce_max_bench
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// RVV kernels (verbatim inline asm from the repo)
// ---------------------------------------------------------------------------

// Original (main): always reduces a full m8/e32 group (VLEN=256 -> 64 lanes).
static inline void rvv_row_max_orig(int64_t n, const float *in, float *out) {
    float out_val = -INFINITY;
    __asm__ volatile(
        //
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v16, %[out_val]                 \n\t"
        "vfmv.v.f             v8, %[out_val]                  \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e32, m8, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle32.v              v0, (%[SRC])                    \n\t"
        "sh2add               %[SRC], t0, %[SRC]              \n\t"
        "vfmax.vv             v8, v0, v8                      \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
        "vfredmax.vs          v16, v8, v16                    \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "fsw                  ft0, 0(%[DST])                  \n\t"
        : [n] "+r"(n), [SRC] "+r"(in)
        : [out_val] "f"(out_val), [DST] "r"(out)
        : "cc", "t0", "ft0");
}

// Optimized: initialize/reduce only min(n, VLMAX) lanes (tail-handling fix).
static inline void rvv_row_max_opt(int64_t n, const float *in, float *out) {
    float   out_val = -INFINITY;
    int64_t n0      = n;
    __asm__ volatile(
        //
        "vsetvli              t0, %[n], e32, m8, tu, mu       \n\t"
        "vfmv.v.f             v16, %[out_val]                 \n\t"
        "vfmv.v.f             v8, %[out_val]                  \n\t"
        "LOOP%=:                                              \n\t"
        "vsetvli              t0, %[n], e32, m8, tu, mu       \n\t"
        "sub                  %[n], %[n],  t0                 \n\t"
        "vle32.v              v0, (%[SRC])                    \n\t"
        "sh2add               %[SRC], t0, %[SRC]              \n\t"
        "vfmax.vv             v8, v0, v8                      \n\t"
        "bnez                 %[n], LOOP%=                    \n\t"
        "vsetvli              t0, %[n0], e32, m8, tu, mu      \n\t"
        "vfredmax.vs          v16, v8, v16                    \n\t"
        "vfmv.f.s             ft0, v16                        \n\t"
        "fsw                  ft0, 0(%[DST])                  \n\t"
        : [n] "+&r"(n), [SRC] "+&r"(in)
        : [n0] "r"(n0), [out_val] "f"(out_val), [DST] "r"(out)
        : "cc", "t0", "ft0");
}

// Scalar reference (matches spe_reduce_max_nc scalar backend: double accumulate,
// init = lowest() which is -FLT_MAX; equivalent to -INFINITY for finite data).
static inline void scalar_row_max(int64_t n, const float *in, float *out) {
    double acc = -std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < n; ++i) acc = std::max(acc, (double)in[i]);
    *out = (float)acc;
}

// ---------------------------------------------------------------------------
// NC-layout loops (mirror spe_reduce_max_nc: one row reduction per n)
// ---------------------------------------------------------------------------
using RowFn = void (*)(int64_t, const float *, float *);

static void reduce_max_nc(int64_t c, int64_t n, const float *in, float *out, RowFn row) {
    for (int64_t ni = 0; ni < n; ++ni) row(c, in + ni * c, out + ni);
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------
static double bench_median_us(int64_t c, int64_t n, const float *in, float *out, RowFn row) {
    auto work = [&]() { reduce_max_nc(c, n, in, out, row); };

    // warmup
    for (int i = 0; i < 5; ++i) work();

    // calibrate iterations to roughly 30ms..120ms
    int iters = 1;
    while (iters < (1 << 22)) {
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) work();
        auto t1 = Clock::now();
        double us = (double)std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
        if (us > 30000.0) break;
        iters *= 2;
    }

    // 3 timed runs, take median
    double times[3];
    for (int r = 0; r < 3; ++r) {
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) work();
        auto t1 = Clock::now();
        times[r] = (double)std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / (double)iters;
    }
    std::sort(times, times + 3);
    return times[1];  // median, microseconds per NC reduce
}

// ---------------------------------------------------------------------------
int main() {
    // keep results observable so neither the scalar loop nor the asm is elided
    volatile double sink = 0.0;

    // --- correctness ------------------------------------------------------
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-256.0f, 256.0f);

    std::vector<int64_t> Cs = {1, 2, 4, 8, 16, 17, 21, 32, 33, 53, 63, 64, 65, 128, 256, 1024};
    std::vector<int64_t> Ns = {1, 2, 4, 8, 9, 16, 17, 32, 33, 64, 128, 256, 1024, 2048};

    int checked = 0, failed = 0;
    for (int64_t c : Cs) {
        for (int64_t n : Ns) {
            std::vector<float> in(c * n), ref(n), rv0(n), rv1(n);
            for (auto &x : in) x = dist(rng);
            reduce_max_nc(c, n, in.data(), ref.data(), scalar_row_max);
            reduce_max_nc(c, n, in.data(), rv0.data(), rvv_row_max_orig);
            reduce_max_nc(c, n, in.data(), rv1.data(), rvv_row_max_opt);
            for (int64_t i = 0; i < n; ++i) {
                bool ok0 = (ref[i] == rv0[i]);
                bool ok1 = (ref[i] == rv1[i]);
                if (!ok0 || !ok1) {
                    if (failed < 10)
                        printf("MISMATCH c=%lld n=%lld i=%lld ref=%g orig=%g opt=%g\n",
                               (long long)c, (long long)n, (long long)i, ref[i], rv0[i], rv1[i]);
                    ++failed;
                }
            }
            sink += rv0[0] + rv1[0] + ref[0];
            ++checked;
        }
    }
    printf("CORRECTNESS: checked %d shapes, %d mismatches\n", checked, failed);
    printf("sink=%g\n", (double)sink);

    // --- benchmark sweep --------------------------------------------------
    struct Shape { int64_t c, n; };
    std::vector<Shape> sweep;
    // fix C=64, sweep N
    for (int64_t n : {8, 16, 32, 64, 128, 256}) sweep.push_back({64, n});
    // fix N=128, sweep C (include tiny C to locate the crossover)
    for (int64_t c : {1, 2, 4, 8, 16, 32, 64, 128}) sweep.push_back({c, 128});
    // fix C=8, sweep N (small-C behavior as N grows)
    for (int64_t n : {8, 16, 32, 64, 128, 256, 1024}) sweep.push_back({8, n});

    printf("\n%6s %6s %14s %14s %14s %10s %10s %10s\n",
           "c", "n", "scalar_us", "rvv_orig_us", "rvv_opt_us",
           "spd_orig", "spd_opt", "orig->opt");
    printf("       (speedup = scalar/rvv, >1 means RVV faster; orig->opt = rvv_orig/rvv_opt)\n");

    for (auto &s : sweep) {
        std::vector<float> in(s.c * s.n), out(s.n);
        for (auto &x : in) x = dist(rng);

        double us_scalar = bench_median_us(s.c, s.n, in.data(), out.data(), scalar_row_max);
        double us_orig   = bench_median_us(s.c, s.n, in.data(), out.data(), rvv_row_max_orig);
        double us_opt    = bench_median_us(s.c, s.n, in.data(), out.data(), rvv_row_max_opt);
        sink += out[0];

        printf("%6lld %6lld %14.3f %14.3f %14.3f %10.3f %10.3f %10.3f\n",
               (long long)s.c, (long long)s.n,
               us_scalar, us_orig, us_opt,
               us_scalar / us_orig, us_scalar / us_opt, us_orig / us_opt);
    }

    printf("\nsink=%g\n", (double)sink);
    return 0;
}
