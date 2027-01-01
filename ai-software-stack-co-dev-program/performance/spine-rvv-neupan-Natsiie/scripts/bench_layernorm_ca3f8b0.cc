// Direct 20-round AB/BA benchmark comparing upstream origin/main (ca3f8b0)
// rvv::spe_layernorm_nc<float> vs our PR 1 (f5495f4) rvv::spe_layernorm_nc<float>
// on SpacemiT K3 A100 (CPU 8 via SpeRT) and X100 (CPU 0).

#include "spe_kernel_cxx.h"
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

// Compiled from two separate translation units with symbol renaming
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

static void ref_fp64(const float* in, const float* g, const float* b, float* out, int64_t n, int64_t c, float eps) {
    for (int64_t i = 0; i < n; ++i) {
        double s = 0.0, sq = 0.0;
        for (int64_t j = 0; j < c; ++j) {
            double v = static_cast<double>(in[i * c + j]);
            s += v;
            sq += v * v;
        }
        double m   = s / static_cast<double>(c);
        double inv = 1.0 / std::sqrt(sq / static_cast<double>(c) - m * m + static_cast<double>(eps));
        for (int64_t j = 0; j < c; ++j) {
            out[i * c + j] = static_cast<float>((static_cast<double>(in[i * c + j]) - m) * inv * g[j] + b[j]);
        }
    }
}

struct Stats { double mean_us, p50_us, p95_us, p99_us; };
static Stats calc_stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) {
        size_t idx = static_cast<size_t>(std::ceil(p * v.size())) - 1;
        return v[std::min(idx, v.size() - 1)];
    };
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    return {mean, pct(0.50), pct(0.95), pct(0.99)};
}

struct Args { const char* csv; int rounds; };

static int run_bench(const Args& args) {
    const int cpu = sched_getcpu();
    const size_t vlenb = __riscv_vlenb();
    std::printf("=== SpineKernel ca3f8b0 vs PR1 (f5495f4) spe_layernorm_nc<float> AB/BA ===\n");
    std::printf("CPU=%d | VLEN=%zu bits | VLMAX(m1)=%zu | rounds=%d (AB/BA)\n\n",
                cpu, vlenb * 8, __riscv_vsetvlmax_e32m1(), args.rounds);

    struct Shape { const char* tag; int64_t n; int64_t c; };
    const std::vector<Shape> shapes = {
        {"1100x16", 1100, 16},  {"1100x31", 1100, 31},  {"1100x32", 1100, 32},
        {"1100x33", 1100, 33},  {"1100x48", 1100, 48},  {"1100x63", 1100, 63},
        {"1100x64", 1100, 64},  {"1100x65", 1100, 65},  {"1100x128", 1100, 128},
        {"1100x256", 1100, 256},{"1100x768", 1100, 768},{"128x32", 128, 32},
        {"550x32", 550, 32},    {"2200x32", 2200, 32},  {"4400x32", 4400, 32},
        {"8800x32", 8800, 32},  {"128x64", 128, 64},    {"4400x64", 4400, 64},
    };

    std::ofstream csv;
    if (args.csv && args.csv[0]) {
        csv.open(args.csv);
        csv << "cpu,vlen_bits,shape,n,c,round,order,base_ca3f8b0_us,opt_pr21_f5495f4_us,err_base,err_opt\n";
    }

    std::printf("%-10s | %26s | %26s | Speedup | Err(base/opt)\n",
                "Shape", "Base ca3f8b0 Mean/P50/P99", "Opt f5495f4 Mean/P50/P99");
    std::printf("-----------+----------------------------+----------------------------+---------+--------------\n");

    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr float eps = 1e-5f;

    for (auto sh : shapes) {
        std::vector<float> in(sh.n * sh.c), g(sh.c), b(sh.c), out_b(sh.n * sh.c), out_o(sh.n * sh.c), ref(sh.n * sh.c);
        for (auto& e : in) e = dist(rng);
        for (auto& e : g) e = dist(rng);
        for (auto& e : b) e = dist(rng);
        ref_fp64(in.data(), g.data(), b.data(), ref.data(), sh.n, sh.c, eps);

        const int64_t rs = sh.c * 4;
        spe_ln_base_f32(in.data(), 0, rs, 4, g.data(), 0, b.data(), 0, out_b.data(), 0, rs, 4, sh.n, sh.c, eps);
        spe_ln_opt_f32(in.data(), 0, rs, 4, g.data(), 0, b.data(), 0, out_o.data(), 0, rs, 4, sh.n, sh.c, eps);

        double err_b = 0.0, err_o = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            err_b = std::max(err_b, std::fabs(double(out_b[i]) - double(ref[i])));
            err_o = std::max(err_o, std::fabs(double(out_o[i]) - double(ref[i])));
        }
        if (err_o > 1e-4) {
            std::printf("ERROR: %s err_o=%.3e\n", sh.tag, err_o);
            return 1;
        }

        int inner = 1;
        {
            auto t0 = std::chrono::steady_clock::now();
            spe_ln_base_f32(in.data(), 0, rs, 4, g.data(), 0, b.data(), 0, out_b.data(), 0, rs, 4, sh.n, sh.c, eps);
            do_not_optimize(out_b.data());
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (us < 2000.0) inner = std::min(500, static_cast<int>(std::ceil(2000.0 / std::max(us, 1.0))));
        }

        auto run_fn = [&](bool opt) -> double {
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < inner; ++it) {
                if (opt) spe_ln_opt_f32(in.data(), 0, rs, 4, g.data(), 0, b.data(), 0, out_o.data(), 0, rs, 4, sh.n, sh.c, eps);
                else     spe_ln_base_f32(in.data(), 0, rs, 4, g.data(), 0, b.data(), 0, out_b.data(), 0, rs, 4, sh.n, sh.c, eps);
                do_not_optimize(opt ? out_o.data() : out_b.data());
            }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(inner);
        };

        for (int w = 0; w < 3; ++w) { run_fn(false); run_fn(true); }

        std::vector<double> tb(args.rounds), to(args.rounds);
        for (int r = 0; r < args.rounds; ++r) {
            bool fwd = (r % 2 == 0);
            if (fwd) { tb[r] = run_fn(false); to[r] = run_fn(true); }
            else     { to[r] = run_fn(true);  tb[r] = run_fn(false); }
            if (csv.is_open()) {
                csv << cpu << "," << (vlenb * 8) << "," << sh.tag << "," << sh.n << "," << sh.c << ","
                    << r << "," << (fwd ? "AB" : "BA") << "," << tb[r] << "," << to[r] << ","
                    << err_b << "," << err_o << "\n";
            }
        }
        Stats sb = calc_stats(tb), so = calc_stats(to);
        std::printf("%-10s | %7.2f / %7.2f / %7.2f | %7.2f / %7.2f / %7.2f | %6.2fx | %.1e/%.1e\n",
                    sh.tag, sb.mean_us, sb.p50_us, sb.p99_us,
                    so.mean_us, so.p50_us, so.p99_us, sb.p50_us / so.p50_us, err_b, err_o);
    }
    return 0;
}

#ifdef USE_SPERT
struct WP { Args a; int rc; };
static void worker(int64_t, void* p) { auto* wp = static_cast<WP*>(p); wp->rc = run_bench(wp->a); }
#endif

int main(int argc, char** argv) {
    Args a{"", 20};
    if (argc > 1) a.csv = argv[1];
    if (argc > 2) a.rounds = std::atoi(argv[2]);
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
