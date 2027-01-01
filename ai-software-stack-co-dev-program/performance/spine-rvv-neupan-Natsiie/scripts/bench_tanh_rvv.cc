#include "tanh_rvv_opt.h"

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
#include <string>
#include <vector>

#ifdef USE_SPERT
#include <sched.h>
#include <spert_abi.h>
#else
#include <sched.h>
#endif

using TanhFn = void (*)(const float*, float*, int64_t);

struct Variant {
    const char* name;
    TanhFn fn;
};

static const Variant kVariants[] = {
    {"base_m8_div",   tanh_proto::tanh_f32_baseline},
    {"v1_m2_div",     tanh_proto::tanh_f32_v1_m2_div},
    {"v2_m2_nr2",     tanh_proto::tanh_f32_v2_m2_nr2},
    {"v3_m1x4_nr2",   tanh_proto::tanh_f32_v3_m1x4_nr2},
    {"v4_m1x4_div",   tanh_proto::tanh_f32_v4_m1x4_div},
    {"v5_m4_vf_nr2",  tanh_proto::tanh_f32_v5_m4_vfadd_nr2},
};
static constexpr int kNumVariants = static_cast<int>(sizeof(kVariants) / sizeof(kVariants[0]));

static inline void do_not_optimize(const float* p) {
    __asm__ volatile("" : : "r"(p) : "memory");
}

static uint64_t float_ulp(float a, float b) {
    uint32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, sizeof(ia));
    std::memcpy(&ib, &b, sizeof(ib));
    auto ord = [](uint32_t u) -> int64_t {
        return (u & 0x80000000u) ? -static_cast<int64_t>(u & 0x7fffffffu) : static_cast<int64_t>(u);
    };
    int64_t d = ord(ia) - ord(ib);
    return static_cast<uint64_t>(d < 0 ? -d : d);
}

static int run_correctness_tests() {
    std::printf("--- Correctness & Corner-Case Suite (vs FP64 std::tanh) ---\n");
    const std::vector<int64_t> sizes = {
        0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
        127, 128, 129, 255, 256, 257, 513, 1024, 35200
    };

    std::mt19937 rng(20270101);
    std::uniform_real_distribution<float> dist(-18.0f, 18.0f);

    // Special values grid
    std::vector<float> specials = {
        0.0f, -0.0f, 1e-7f, -1e-7f, 1e-4f, -1e-4f, 0.5f, -0.5f,
        1.0f, -1.0f, 3.0f, -3.0f, 8.9999f, -8.9999f, 9.0f, -9.0f,
        9.0001f, -9.0001f, 18.0f, -18.0f, 100.0f, -100.0f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::denorm_min(),
        -std::numeric_limits<float>::denorm_min(),
    };

    int failures = 0;
    for (int v = 0; v < kNumVariants; ++v) {
        double worst_abs = 0.0;
        uint64_t worst_ulp = 0;
        float worst_x = 0.0f;

        for (int64_t sz : sizes) {
            constexpr size_t guard = 32;
            const float sentinel = -13.25f;
            std::vector<float> in(static_cast<size_t>(sz) + 2 * guard, sentinel);
            std::vector<float> out(static_cast<size_t>(sz) + 2 * guard, sentinel);
            std::vector<float> ref(static_cast<size_t>(sz));

            for (int64_t i = 0; i < sz; ++i) {
                float x = (i < static_cast<int64_t>(specials.size())) ? specials[static_cast<size_t>(i)] : dist(rng);
                in[guard + static_cast<size_t>(i)] = x;
                ref[static_cast<size_t>(i)] = static_cast<float>(std::tanh(static_cast<double>(x)));
            }

            // Out-of-place
            kVariants[v].fn(in.data() + guard, out.data() + guard, sz);
            for (size_t g = 0; g < guard; ++g) {
                if (out[g] != sentinel || out[guard + static_cast<size_t>(sz) + g] != sentinel) {
                    std::printf("[FAIL] %s sz=%ld guard overwritten!\n", kVariants[v].name, (long)sz);
                    ++failures;
                    break;
                }
            }
            for (int64_t i = 0; i < sz; ++i) {
                float got = out[guard + static_cast<size_t>(i)];
                float exp_v = ref[static_cast<size_t>(i)];
                double d = std::fabs(static_cast<double>(got) - static_cast<double>(exp_v));
                uint64_t u = float_ulp(got, exp_v);
                if (d > worst_abs) {
                    worst_abs = d;
                    worst_x = in[guard + static_cast<size_t>(i)];
                }
                if (u > worst_ulp) worst_ulp = u;
                if (!std::isfinite(got) || d > 1e-5) {
                    std::printf("[FAIL] %s sz=%ld i=%ld x=%g got=%.8f ref=%.8f diff=%.3e\n",
                                kVariants[v].name, (long)sz, (long)i,
                                in[guard + static_cast<size_t>(i)], got, exp_v, d);
                    ++failures;
                    break;
                }
            }

            // In-place
            std::vector<float> inp = in;
            kVariants[v].fn(inp.data() + guard, inp.data() + guard, sz);
            for (int64_t i = 0; i < sz; ++i) {
                if (inp[guard + static_cast<size_t>(i)] != out[guard + static_cast<size_t>(i)]) {
                    std::printf("[FAIL] %s sz=%ld in-place mismatch at %ld\n", kVariants[v].name, (long)sz, (long)i);
                    ++failures;
                    break;
                }
            }
        }
        std::printf("  %-14s | max_abs_err = %.3e (at x=%g) | max_ulp = %llu | %s\n",
                    kVariants[v].name, worst_abs, worst_x, (unsigned long long)worst_ulp,
                    failures == 0 ? "PASS" : "FAIL");
    }
    return failures;
}

struct Stats {
    double mean_us = 0.0;
    double p50_us  = 0.0;
    double p95_us  = 0.0;
    double p99_us  = 0.0;
};

static Stats compute_stats(std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    Stats s;
    s.mean_us = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
    auto pct  = [&](double p) {
        size_t idx = static_cast<size_t>(std::ceil(p * static_cast<double>(vals.size()))) - 1;
        if (idx >= vals.size()) idx = vals.size() - 1;
        return vals[idx];
    };
    s.p50_us = pct(0.50);
    s.p95_us = pct(0.95);
    s.p99_us = pct(0.99);
    return s;
}

struct BenchArgs {
    const char* csv_path;
    int rounds;
    bool skip_bench;
};

static int run_all(const BenchArgs& args) {
    const size_t vlenb = __riscv_vlenb();
    const int cpu      = sched_getcpu();

    std::printf("=== SpineKernel _spe_unary_f32f32_tanh RVV Ablation & AB/BA Benchmark ===\n");
    std::printf("CPU=%d | VLEN=%zu bits (vlenb=%zu B) | VLMAX(e32m1)=%zu | rounds=%d\n\n",
                cpu, vlenb * 8, vlenb, __riscv_vsetvlmax_e32m1(), args.rounds);

    int fail = run_correctness_tests();
    if (fail != 0 || args.skip_bench) {
        return fail;
    }

    const std::vector<int64_t> shapes = {
        32, 64, 128, 256, 512, 1024, 4096,
        35200,   // NeuPAN DUNE N=1100 x C=32 (single layer)
        131072,  // 512 KB (L2/TCM boundary)
        1048576  // 4 MB (DRAM bandwidth-bound)
    };

    std::ofstream csv;
    if (args.csv_path && args.csv_path[0] != '\0') {
        csv.open(args.csv_path);
        csv << "cpu,vlen_bits,size,round,order";
        for (int v = 0; v < kNumVariants; ++v) csv << "," << kVariants[v].name << "_us";
        csv << "\n";
    }

    std::printf("\n%-9s | %9s %9s %9s %9s %9s %9s | Best Speedup (Winner)\n",
                "Size", "base_m8", "v1_m2div", "v2_m2nr2", "v3_m1x4nr", "v4_m1x4dv", "v5_m4vf");
    std::printf("----------+-----------------------------------------------------------------+----------------------\n");

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-12.0f, 12.0f);

    for (int64_t sz : shapes) {
        std::vector<float> in(static_cast<size_t>(sz));
        std::vector<float> out(static_cast<size_t>(sz));
        for (auto& v : in) v = dist(rng);

        // Adaptive inner reps so each timed window is ~2 ms
        int inner = 1;
        {
            auto t0 = std::chrono::steady_clock::now();
            kVariants[0].fn(in.data(), out.data(), sz);
            do_not_optimize(out.data());
            auto t1 = std::chrono::steady_clock::now();
            double one_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (one_us < 2000.0) {
                inner = static_cast<int>(std::ceil(2000.0 / std::max(one_us, 0.2)));
                if (inner > 5000) inner = 5000;
            }
        }

        auto bench_v = [&](int v) -> double {
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < inner; ++it) {
                kVariants[v].fn(in.data(), out.data(), sz);
                do_not_optimize(out.data());
            }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(inner);
        };

        // Warmup
        for (int w = 0; w < 3; ++w)
            for (int v = 0; v < kNumVariants; ++v) bench_v(v);

        // Mirror AB/BA rounds
        std::vector<std::vector<double>> times(kNumVariants, std::vector<double>(static_cast<size_t>(args.rounds)));
        for (int r = 0; r < args.rounds; ++r) {
            bool fwd = (r % 2 == 0);
            if (fwd) {
                for (int v = 0; v < kNumVariants; ++v) times[v][r] = bench_v(v);
            } else {
                for (int v = kNumVariants - 1; v >= 0; --v) times[v][r] = bench_v(v);
            }
            if (csv.is_open()) {
                csv << cpu << "," << (vlenb * 8) << "," << sz << "," << r << "," << (fwd ? "FWD" : "REV");
                for (int v = 0; v < kNumVariants; ++v) csv << "," << times[v][r];
                csv << "\n";
            }
        }

        double p50[kNumVariants];
        int best_v = 1;
        for (int v = 0; v < kNumVariants; ++v) {
            p50[v] = compute_stats(times[v]).p50_us;
            if (v >= 1 && p50[v] < p50[best_v]) best_v = v;
        }
        std::printf("%-9ld | %8.2fu %8.2fu %8.2fu %8.2fu %8.2fu %8.2fu | %5.2fx (%s)\n",
                    (long)sz, p50[0], p50[1], p50[2], p50[3], p50[4], p50[5],
                    p50[0] / p50[best_v], kVariants[best_v].name);
    }

    if (csv.is_open()) {
        std::printf("\nRaw AB/BA timings written to: %s\n", args.csv_path);
    }
    return 0;
}

#ifdef USE_SPERT
struct WorkerPayload {
    BenchArgs args;
    int rc;
};
static void spert_worker(int64_t, void* p) {
    auto* wp = static_cast<WorkerPayload*>(p);
    wp->rc   = run_all(wp->args);
}
#endif

int main(int argc, char** argv) {
    BenchArgs args{"", 20, false};
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--test-only") {
            args.skip_bench = true;
        } else if (args.csv_path[0] == '\0') {
            args.csv_path = argv[i];
        } else {
            args.rounds = std::atoi(argv[i]);
        }
    }

#ifdef USE_SPERT
    WorkerPayload wp{args, 1};
    int64_t core   = 8;
    int64_t stream = spine_require_stream_with_config(1, &core);
    if (!stream) {
        std::printf("ERROR: spine_require_stream_with_config failed\n");
        return 1;
    }
    spine_parallel_dispatch_1d(stream, (void*)spert_worker, &wp, 1);
    spine_release_stream(stream);
    return wp.rc;
#else
    return run_all(args);
#endif
}
