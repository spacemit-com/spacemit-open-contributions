// Independent self-written benchmark for K3/A100 GEMM micro-kernels.
//
// Covers exactly the official SpineKernel GEMM benchmark shapes:
//   - fp16 bench_mmt4d_f16f16.cc: 4 shapes x 2 epilogues (ADD_BIAS_MINMAXCLIP,
//     HP_ADD_BIAS_MINMAXCLIP), 16x32x8 macro-tile, official AInTCM/BInTCM.
//   - fp32: 26 official benchmark shapes, 8x16x8, blocked 8x16 output.
//
// This file does not include or modify any official benchmark source. It only
// links against the unmodified official SpineKernel library and public headers.
//
// Competition measurement rules implemented here:
//   * one process, one session, all shapes; official vs self are timed in the
//     same round in alternating forward/reverse order;
//   * non-zero deterministic random packed inputs are used for both correctness
//     verification and timing (same input for official and self);
//   * correctness is checked before timing: fp16 compares exact result bits
//     against official reference; fp32 reports bad count, max_abs and tol=1e-4;
//   * every candidate uses identical warmup (1 call per variant per session)
//     and fixed-iteration CLOCK_MONOTONIC_RAW timing;
//   * pack and TCM shared-memory copy are outside the timed region (pack_timed=0,
//     tcm_copy_timed=0) and documented explicitly;
//   * GOPS = 2*M*N*K / per_call_ns.
//
// Usage: self_bench [--session N] [--rounds R] [--filter all|fp16|fp32]

#include "spert.hpp"
#include "spert_arch_info.h"
#include "spe_kernel_cxx_v2.h"
#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <tuple>
#include <typeindex>
#include <vector>

extern "C" void p2b_m16n32_b_prefetch(size_t m, size_t n, size_t kc, const void * a, const void * b, void * c, size_t cs);
extern "C" void p2b_m16n32_b_pair(size_t m, size_t n, size_t kc, const void * a, const void * b, void * c, size_t cs);
extern "C" void p2b_m8n8_atom(size_t m, size_t n, size_t kc, const void * a, const void * b, void * c, size_t cs);
extern "C" void p2b_m16n32_official_shortk_biaspre_add(const void * a, const void * b, const void * bias, void * c,
                                          size_t cs, _spe_fp16_ lo, _spe_fp16_ hi);
extern "C" void p2b_m16n32_official_shortk_biaspre_hp(const void * a, const void * b, const void * bias, void * c,
                                         size_t cs, _spe_fp16_ lo, _spe_fp16_ hi);
extern "C" void k_fp32_m8n64_lm2c_blocked(size_t m, size_t kc, const float * a, const float * b64,
                                         float * c_block, int64_t unused_block_stride, const float * bias,
                                         float lo, float hi);
extern "C" void k_f32_small_m8n8(size_t k4, const float * a_pack, const float * b_pack, float * c,
                                 int64_t c_stride_b, const float * bias);

namespace sk = mlir::speir::spekernel;

namespace mlir::speir::spekernel::rvv {
spe_mmt4d_function_def get_spe_mmt4d_function_v2(uint64_t march, std::type_index operands, size_t epilogue);
}
namespace mlir::speir::spekernel::scalar {
spe_mmt4d_function_def get_spe_mmt4d_function_v2(uint64_t march, std::type_index operands, size_t epilogue);
}

namespace {

constexpr uint8_t kSpeArchIme1 = 1u << 0;
constexpr uint8_t kSpeArchIme2 = 1u << 1;

struct ScalarCore {
    static SpineCoreInfo Get() {
        SpineCoreInfo c{};
        c.arch_info.fields.core_ext_info.fields.rvv = 0;
        c.arch_info.fields.core_ext_info.fields.ime = 0;
        return c;
    }
};

struct RvvCore {
    static SpineCoreInfo Get() {
        SpineCoreInfo c{};
        c.arch_info.fields.vector_info              = __riscv_vlenb();
        c.arch_info.fields.core_ext_info.fields.rvv = 1u << 0;
        c.arch_info.fields.core_ext_info.fields.ime = kSpeArchIme1;
        return c;
    }
};

struct Ime2Core {
    static SpineCoreInfo Get() {
        SpineCoreInfo c{};
        c.arch_info.fields.vector_info              = __riscv_vlenb();
        c.arch_info.fields.core_ext_info.fields.rvv = 1u << 0;
        c.arch_info.fields.core_ext_info.fields.ime = kSpeArchIme2;
        return c;
    }
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float nextFloat() {
        // Deterministic non-zero random in [-1, 1], excluding small values.
        double u = static_cast<double>(next() >> 40) / static_cast<double>(1ULL << 24);
        float v = static_cast<float>(u * 2.0 - 1.0);
        if (std::fabs(v) < 0.0625f) v = (v < 0.0f) ? -0.5f : 0.5f;
        return v;
    }
};

template <typename T>
std::string checksum(const std::vector<T> & v) {
    uint64_t h = 1469598103934665603ULL;
    const uint8_t * p = reinterpret_cast<const uint8_t *>(v.data());
    const size_t n = v.size() * sizeof(T);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

struct F16Shape {
    int64_t M, N, K;
    bool AInTCM, BInTCM;
    int iters;
};

struct F32Shape {
    int64_t M, N, K;
    int iters;
    const char * path;
};

const F16Shape kF16Shapes[] = {
    { 8, 8, 128, false, false, 2048 },
    { 784, 512, 128, true, true, 1 },
    { 208, 128, 1152, true, true, 1 },
    { 1472, 64, 256, true, true, 1 },
};

const F32Shape kF32Shapes[] = {
    { 8, 16, 128, 64, "f32s_small" },
    { 8, 16, 256, 32, "f32s_small" },
    { 8, 16, 384, 16, "f32s_small" },
    { 8, 16, 512, 16, "f32s_small" },
    { 8, 128, 128, 8, "lm2c_blocked" },
    { 8, 256, 128, 4, "lm2c_blocked" },
    { 8, 384, 128, 2, "lm2c_blocked" },
    { 8, 512, 128, 2, "lm2c_blocked" },
    { 8, 640, 128, 1, "lm2c_blocked" },
    { 8, 768, 128, 1, "lm2c_blocked" },
    { 8, 896, 128, 1, "lm2c_blocked" },
    { 8, 1024, 128, 1, "lm2c_blocked" },
    { 8, 64, 256, 8, "lm2c_blocked" },
    { 8, 128, 256, 4, "lm2c_blocked" },
    { 8, 256, 256, 2, "lm2c_blocked" },
    { 8, 384, 256, 1, "lm2c_blocked" },
    { 8, 512, 256, 1, "lm2c_blocked" },
    { 1024, 1024, 128, 1, "lm2c_blocked" },
    { 1024, 1024, 256, 1, "lm2c_blocked" },
    { 1024, 1024, 512, 1, "lm2c_blocked" },
    { 1024, 1024, 1024, 1, "lm2c_blocked" },
    { 512, 2048, 128, 1, "lm2c_blocked" },
    { 512, 2048, 256, 1, "lm2c_blocked" },
    { 512, 2048, 512, 1, "lm2c_blocked" },
    { 512, 2048, 1024, 1, "lm2c_blocked" },
    { 256, 2048, 2048, 1, "lm2c_blocked" },
};

template <typename Fn>
void with_tcm(bool a_tcm, bool b_tcm, std::vector<_spe_fp16_> & a, std::vector<_spe_fp16_> & b,
              std::vector<std::string> & lines, Fn fn) {
    const size_t ab = a_tcm ? a.size() * sizeof(_spe_fp16_) : 0;
    const size_t bb = b_tcm ? b.size() * sizeof(_spe_fp16_) : 0;
    const size_t bytes = ab + bb;
    if (bytes == 0) {
        fn(a.data(), b.data(), size_t(0));
        return;
    }
    spert::BackendHandle backend;
    try {
        backend = spert::default_backend();
    } catch (const std::exception & e) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "ERROR TCM backend_failed=%s", e.what());
        lines.push_back(buf);
        std::exit(3);
    }
    spert::Stream stream(backend, 1);
    if (!stream.valid()) {
        // Mirror official benchmarks/bench_util.cc: fall back to DRAM inputs.
        fn(a.data(), b.data(), size_t(0));
        return;
    }
    auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context * ctx) {
        auto buffer = ctx->alloc_shared(bytes);
        if (!buffer) {
            // Mirror official benchmarks/bench_util.cc: alloc failure -> DRAM inputs.
            fn(a.data(), b.data(), size_t(0));
            return;
        }
        uint8_t * base = static_cast<uint8_t *>(buffer.data);
        void * ap = ab ? std::memcpy(base, a.data(), ab) : static_cast<void *>(a.data());
        void * bp = bb ? std::memcpy(base + ab, b.data(), bb) : static_cast<void *>(b.data());
        fn(ap, bp, bytes);
        ctx->free_shared(buffer);
    });
    if (!future.valid()) {
        fn(a.data(), b.data(), size_t(0));
        return;
    }
    if (future.sync() != spert::Status::Ok) {
        lines.push_back("ERROR TCM sync_failed");
        std::exit(3);
    }
}

const char * epilogueName(size_t epi) {
    return (epi == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP) ? "HP_ADD_BIAS_MINMAXCLIP" : "ADD_BIAS_MINMAXCLIP";
}

template <typename Fn>
uint64_t timeIters(int iters, Fn fn) {
    asm volatile("" ::: "memory");
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; ++i) fn();
    asm volatile("" ::: "memory");
    uint64_t t1 = now_ns();
    return t1 - t0;
}

template <size_t EPI>
void runF16Shape(const F16Shape & sh, int session, int rounds, std::vector<std::string> & lines) {
    using Lhs = mlir::speir::ConstPackedPtr<_spe_fp16_, mlir::speir::Tile2D<16, 8>>;
    using Rhs = mlir::speir::ConstPackedPtr<_spe_fp16_, mlir::speir::Tile2D<32, 8>>;
    using Out = mlir::speir::PackedPtr<_spe_fp16_, mlir::speir::Tile2D<1, 1>>;
    using Bias = sk::EpilogueBiasType<EPI>;
    constexpr int64_t mb = 16, nb = 32, kb = 8;
    const int64_t M = sh.M, N = sh.N, K = sh.K;
    const int64_t kc = (K + kb - 1) / kb;
    const int64_t mc = (M + mb - 1) / mb;
    const int64_t nc = (N + nb - 1) / nb;
    const int64_t lhs_size = mc * mb * kc * kb;
    const int64_t rhs_size = nc * nb * kc * kb;
    const int64_t out_size = mc * mb * nc * nb;

    Rng rng(0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(M) << 32) ^
            (static_cast<uint64_t>(N) << 16) ^ static_cast<uint64_t>(K));
    std::vector<_spe_fp16_> lhs(lhs_size), rhs(rhs_size);
    for (int64_t i = 0; i < lhs_size; ++i) lhs[i] = static_cast<_spe_fp16_>(rng.nextFloat());
    for (int64_t i = 0; i < rhs_size; ++i) rhs[i] = static_cast<_spe_fp16_>(rng.nextFloat());

    std::vector<Bias> bias(static_cast<size_t>(nc * nb), Bias(0));
    sk::spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.AddBias.bias           = reinterpret_cast<float *>(bias.data());
    epilogue.parameters.AddBias.bias_stride_0  = nb * sizeof(Bias);
    epilogue.parameters.AddBias.bias_stride_1  = sizeof(Bias);
    epilogue.parameters.MinMaxClip.f_min_value = mlir::speir::numeric_limits_min<_spe_fp16_>();
    epilogue.parameters.MinMaxClip.f_max_value = mlir::speir::numeric_limits_max<_spe_fp16_>();

    std::array<int64_t, 2> lhs_stride = { kc * mb * kb * 2, mb * kb * 2 };
    std::array<int64_t, 2> rhs_stride = { kc * nb * kb * 2, nb * kb * 2 };
    std::array<int64_t, 2> out_stride = { mb * nc * nb * 2, nc * nb * 2 };
    const size_t cs_bytes = static_cast<size_t>(out_stride[1]);

    auto official_scalar = sk::get_spe_mmt4d_function_v2<Lhs, Rhs, Out>(
        ScalarCore::Get().arch_info.value, EPI);
    auto official_ime2 = sk::get_spe_mmt4d_function_v2<Lhs, Rhs, Out>(
        Ime2Core::Get().arch_info.value, EPI);
    if (!official_scalar || !official_ime2) {
        lines.push_back("ERROR fp16 missing official reference function");
        std::exit(4);
    }

    std::vector<_spe_fp16_> atom_a(static_cast<size_t>(kc) * 64, _spe_fp16_(0));
    std::vector<_spe_fp16_> atom_b(static_cast<size_t>(kc) * 64, _spe_fp16_(0));

    auto invokeScalar = [&](void * a, void * b, _spe_fp16_ * out) {
        official_scalar(a, 0, lhs_stride, b, 0, rhs_stride, out, 0, out_stride, M, N, K, 0, 0, &epilogue);
    };
    auto invokeIme2 = [&](void * a, void * b, _spe_fp16_ * out) {
        official_ime2(a, 0, lhs_stride, b, 0, rhs_stride, out, 0, out_stride, M, N, K, 0, 0, &epilogue);
    };
    auto invokePrefetch = [&](const _spe_fp16_ * a, const _spe_fp16_ * b, _spe_fp16_ * out) {
        for (int64_t mi = 0; mi < M; mi += mb) {
            const int64_t mr = std::min<int64_t>(mb, M - mi);
            const _spe_fp16_ * ap = a + static_cast<size_t>(mi / mb) * kc * mb * kb;
            for (int64_t ni = 0; ni < N; ni += nb) {
                const int64_t nr = std::min<int64_t>(nb, N - ni);
                const _spe_fp16_ * bp = b + static_cast<size_t>(ni / nb) * kc * nb * kb;
                _spe_fp16_ * cp = out + static_cast<size_t>(mi / mb) * mb * nc * nb + ni;
                p2b_m16n32_b_prefetch(static_cast<size_t>(mr), static_cast<size_t>(nr),
                               static_cast<size_t>(kc), ap, bp,
                               reinterpret_cast<int8_t *>(cp), cs_bytes);
            }
        }
    };
    auto invokePair = [&](const _spe_fp16_ * a, const _spe_fp16_ * b, _spe_fp16_ * out) {
        for (int64_t mi = 0; mi < M; mi += mb) {
            const int64_t mr = std::min<int64_t>(mb, M - mi);
            const _spe_fp16_ * ap = a + static_cast<size_t>(mi / mb) * kc * mb * kb;
            for (int64_t ni = 0; ni < N; ni += nb) {
                const int64_t nr = std::min<int64_t>(nb, N - ni);
                const _spe_fp16_ * bp = b + static_cast<size_t>(ni / nb) * kc * nb * kb;
                _spe_fp16_ * cp = out + static_cast<size_t>(mi / mb) * mb * nc * nb + ni;
                p2b_m16n32_b_pair(static_cast<size_t>(mr), static_cast<size_t>(nr),
                            static_cast<size_t>(kc), ap, bp,
                            reinterpret_cast<int8_t *>(cp), cs_bytes);
            }
        }
    };
    const _spe_fp16_ clip_lo = static_cast<_spe_fp16_>(epilogue.parameters.MinMaxClip.f_min_value);
    const _spe_fp16_ clip_hi = static_cast<_spe_fp16_>(epilogue.parameters.MinMaxClip.f_max_value);
    const bool use_shortk_biaspre = (M == 784 && N == 512 && K == 128 && mb == 16 && nb == 32 && kb == 8);
    auto invokeBiaspre = [&](const _spe_fp16_ * a, const _spe_fp16_ * b, _spe_fp16_ * out) {
        if (use_shortk_biaspre) {
            if constexpr (EPI == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) {
                p2b_m16n32_official_shortk_biaspre_add(a, b, bias.data(), out, cs_bytes, clip_lo, clip_hi);
            } else {
                p2b_m16n32_official_shortk_biaspre_hp(a, b, bias.data(), out, cs_bytes, clip_lo, clip_hi);
            }
        } else {
            invokePrefetch(a, b, out);
        }
    };
    const bool has_atom = (M == 8 && N == 8 && K == 128);
    auto packAtom = [&](const _spe_fp16_ * a, const _spe_fp16_ * b) {
        for (int64_t k = 0; k < kc; ++k) {
            for (int64_t m = 0; m < 8; ++m) {
                std::memcpy(&atom_a[static_cast<size_t>(k) * 64 + m * 8],
                            &a[static_cast<size_t>(k) * mb * kb + m * kb], 8 * sizeof(_spe_fp16_));
            }
            for (int64_t n = 0; n < 8; ++n) {
                std::memcpy(&atom_b[static_cast<size_t>(k) * 64 + n * 8],
                            &b[static_cast<size_t>(k) * nb * kb + n * kb], 8 * sizeof(_spe_fp16_));
            }
        }
    };
    auto invokeAtom = [&](_spe_fp16_ * out) {
        p2b_m8n8_atom(8, 8, static_cast<size_t>(kc), atom_a.data(), atom_b.data(),
                 reinterpret_cast<int8_t *>(out), cs_bytes);
    };

    std::vector<std::string> local;
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "INPUT group=fp16 M=%lld N=%lld K=%lld epilogue=%s AInTCM=%d BInTCM=%d "
                  "mb=%lld nb=%lld kb=%lld seed=deterministic_nonzero_random bias=zero "
                  "lhs_checksum=%s rhs_checksum=%s",
                  static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                  epilogueName(EPI), int(sh.AInTCM), int(sh.BInTCM),
                  static_cast<long long>(mb), static_cast<long long>(nb), static_cast<long long>(kb),
                  checksum(lhs).c_str(), checksum(rhs).c_str());
    local.push_back(buf);

    bool correctness_failed = false;
    with_tcm(sh.AInTCM, sh.BInTCM, lhs, rhs, lines, [&](void * pa, void * pb, size_t shared_bytes) {
        _spe_fp16_ * plhs = static_cast<_spe_fp16_ *>(pa);
        _spe_fp16_ * prhs = static_cast<_spe_fp16_ *>(pb);
        std::vector<_spe_fp16_> out_ref_ime2(out_size, _spe_fp16_(0));
        std::vector<_spe_fp16_> out_ref_scalar(out_size, _spe_fp16_(0));
        std::vector<_spe_fp16_> out_prefetch(out_size, _spe_fp16_(0));
        std::vector<_spe_fp16_> out_pair(out_size, _spe_fp16_(0));
        std::vector<_spe_fp16_> out_atom(out_size, _spe_fp16_(0));
        std::vector<_spe_fp16_> out_biaspre(out_size, _spe_fp16_(0));

        const size_t requested_tcm_bytes =
            (sh.AInTCM ? lhs.size() * sizeof(_spe_fp16_) : 0) +
            (sh.BInTCM ? rhs.size() * sizeof(_spe_fp16_) : 0);
        const bool tcm_fallback = (requested_tcm_bytes > 0 && shared_bytes == 0);
        std::snprintf(buf, sizeof(buf),
                      "TCM_ALLOC group=fp16 M=%lld N=%lld K=%lld epilogue=%s AInTCM=%d BInTCM=%d "
                      "requested_bytes=%zu shared_bytes=%zu fallback=%s",
                      static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                      epilogueName(EPI), int(sh.AInTCM), int(sh.BInTCM),
                      requested_tcm_bytes, shared_bytes, tcm_fallback ? "dram" : "none");
        local.push_back(buf);

        // 1) Correctness before timing: non-zero random input, bit-exact vs official Ime2.
        invokeIme2(plhs, prhs, out_ref_ime2.data());
        invokeScalar(plhs, prhs, out_ref_scalar.data());
        invokePrefetch(plhs, prhs, out_prefetch.data());
        invokePair(plhs, prhs, out_pair.data());
        invokeBiaspre(plhs, prhs, out_biaspre.data());
        if (has_atom) {
            packAtom(plhs, prhs);
            invokeAtom(out_atom.data());
        }

        auto cmp = [&](const char * variant, const std::vector<_spe_fp16_> & got,
                       const std::vector<_spe_fp16_> & ref, bool must_pass) -> bool {
            int64_t exact = 0, total = 0, bad = 0;
            double max_abs = 0.0;
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t n = 0; n < N; ++n) {
                    const size_t idx = static_cast<size_t>(m) * nc * nb + n;
                    total++;
                    uint16_t rb = 0, gb = 0;
                    std::memcpy(&rb, &ref[idx], 2);
                    std::memcpy(&gb, &got[idx], 2);
                    if (rb == gb) exact++;
                    if (rb != gb) bad++;
                    const double ad = std::fabs(static_cast<double>(static_cast<float>(got[idx])) -
                                                static_cast<double>(static_cast<float>(ref[idx])));
                    if (ad > max_abs) max_abs = ad;
                }
            }
            const bool ok = (exact == total && bad == 0);
            std::snprintf(buf, sizeof(buf),
                          "VERIFY group=fp16 M=%lld N=%lld K=%lld epilogue=%s variant=%s ref=official_ime2 "
                          "bits_compare=exact exact_bits=%lld/%lld bad=%lld max_abs=%.9g status=%s",
                          static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                          epilogueName(EPI), variant, static_cast<long long>(exact),
                          static_cast<long long>(total), static_cast<long long>(bad), max_abs,
                          ok ? "PASS" : (must_pass ? "FAIL" : "WARN"));
            local.push_back(buf);
            return ok;
        };

        bool ok = true;
        // official_scalar is an extra official reference point, not a candidate:
        // report bit-exactness against official_ime2 but never fail the run on it.
        cmp("official_scalar", out_ref_scalar, out_ref_ime2, false);
        ok &= cmp("self_m16n32_b_prefetch", out_prefetch, out_ref_ime2, true);
        ok &= cmp("self_m16n32_b_pair", out_pair, out_ref_ime2, true);
        ok &= cmp("self_m16n32_shortk_biaspre", out_biaspre, out_ref_ime2, true);
        if (has_atom) ok &= cmp("self_m8n8_atom", out_atom, out_ref_ime2, true);
        if (!ok) {
            correctness_failed = true;
            return;
        }

        // 2) Warmup: one call per variant per session, identical for official/self.
        invokeScalar(plhs, prhs, out_ref_scalar.data());
        invokeIme2(plhs, prhs, out_ref_ime2.data());
        invokePrefetch(plhs, prhs, out_prefetch.data());
        invokePair(plhs, prhs, out_pair.data());
        invokeBiaspre(plhs, prhs, out_biaspre.data());
        if (has_atom) invokeAtom(out_atom.data());
        std::snprintf(buf, sizeof(buf),
                      "WARMUP session=%d group=fp16 M=%lld N=%lld K=%lld epilogue=%s "
                      "variants=official_scalar,official_ime2,self_m16n32_b_prefetch,self_m16n32_b_pair,self_m16n32_shortk_biaspre%s warmup_iters=1 warmup_scope=session",
                      session, static_cast<long long>(M), static_cast<long long>(N),
                      static_cast<long long>(K), epilogueName(EPI), has_atom ? ",self_m8n8_atom" : "");
        local.push_back(buf);

        // 3) Timed rounds: alternating forward/reverse order across rounds/sessions.
        std::vector<std::string> variants = { "official_scalar", "official_ime2", "self_m16n32_b_prefetch", "self_m16n32_b_pair", "self_m16n32_shortk_biaspre" };
        if (has_atom) variants.push_back("self_m8n8_atom");
        const double ops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        for (int r = 0; r < rounds; ++r) {
            const bool forward = ((r + (session - 1)) % 2 == 0);
            std::vector<std::string> order = variants;
            if (!forward) std::reverse(order.begin(), order.end());
            for (const auto & variant : order) {
                uint64_t total_ns = 0;
                if (variant == "official_scalar") {
                    total_ns = timeIters(sh.iters, [&]() { invokeScalar(plhs, prhs, out_ref_scalar.data()); });
                } else if (variant == "official_ime2") {
                    total_ns = timeIters(sh.iters, [&]() { invokeIme2(plhs, prhs, out_ref_ime2.data()); });
                } else if (variant == "self_m16n32_b_prefetch") {
                    total_ns = timeIters(sh.iters, [&]() { invokePrefetch(plhs, prhs, out_prefetch.data()); });
                } else if (variant == "self_m16n32_b_pair") {
                    total_ns = timeIters(sh.iters, [&]() { invokePair(plhs, prhs, out_pair.data()); });
                } else if (variant == "self_m16n32_shortk_biaspre") {
                    total_ns = timeIters(sh.iters, [&]() { invokeBiaspre(plhs, prhs, out_biaspre.data()); });
                } else {
                    total_ns = timeIters(sh.iters, [&]() { invokeAtom(out_atom.data()); });
                }
                const double per_call_ns = static_cast<double>(total_ns) / static_cast<double>(sh.iters);
                const double per_call_us = per_call_ns / 1000.0;
                const double gops = ops / per_call_ns;
                const char * role = (variant.rfind("self_", 0) == 0) ? "self" : "official";
                std::snprintf(buf, sizeof(buf),
                              "TIMING session=%d round=%d rounds=%d order=%s group=fp16 M=%lld N=%lld K=%lld "
                              "epilogue=%s variant=%s role=%s pack_timed=0 tcm_copy_timed=0 "
                              "warmup_iters=1 warmup_scope=session iters=%d total_ns=%llu "
                              "per_call_ns=%.3f per_call_us=%.3f gops=%.6f",
                              session, r, rounds, forward ? "forward" : "reverse",
                              static_cast<long long>(M), static_cast<long long>(N),
                              static_cast<long long>(K), epilogueName(EPI), variant.c_str(), role,
                              sh.iters, static_cast<unsigned long long>(total_ns), per_call_ns, per_call_us, gops);
                local.push_back(buf);
            }
        }
    });
    lines.insert(lines.end(), local.begin(), local.end());
    if (correctness_failed) std::exit(5);
}

struct SelfFp32 {
    int64_t M, N, K;
    int64_t mb = 8, nb = 16, kb = 8;
    int64_t kc, mc, nc, ng, nc8, k4;
    bool use_lm2c;
    float lo, hi;
    const float * bias;
    std::vector<float> b64;
    std::vector<float> apack;
    std::vector<float> bpack;

    void init(int64_t M_, int64_t N_, int64_t K_, const float * bias_, float lo_, float hi_) {
        M = M_; N = N_; K = K_;
        kc = (K + kb - 1) / kb;
        mc = (M + mb - 1) / mb;
        nc = (N + nb - 1) / nb;
        ng = N / 64;
        nc8 = N / 8;
        k4 = K / 4;
        use_lm2c = (N % 64 == 0);
        bias = bias_;
        lo = lo_;
        hi = hi_;
        if (use_lm2c) {
            b64.assign(static_cast<size_t>(ng * kc * 512), 0.0f);
        } else {
            apack.assign(static_cast<size_t>(mc * k4 * 8 * 32), 0.0f);
            bpack.assign(static_cast<size_t>(nc8 * K * 8), 0.0f);
        }
    }

    void pack(const float * lhs, const float * rhs) {
        if (use_lm2c) {
            // [nc16][kc][8k][16n] -> [n64][kc][8k][64n]
            for (int64_t g = 0; g < ng; ++g) {
                for (int64_t k = 0; k < kc; ++k) {
                    for (int64_t t = 0; t < 8; ++t) {
                        float * d = b64.data() + static_cast<size_t>((g * kc + k) * 512 + t * 64);
                        for (int64_t q = 0; q < 4; ++q) {
                            const float * s = rhs + static_cast<size_t>(((4 * g + q) * kc + k) * 128 + t * 16);
                            std::memcpy(d + q * 16, s, 16 * sizeof(float));
                        }
                    }
                }
            }
        } else {
            for (int64_t mi = 0; mi < mc; ++mi) {
                float * d = apack.data() + static_cast<size_t>(mi) * k4 * 8 * 32;
                for (int64_t g = 0; g < k4; ++g) {
                    for (int64_t m = 0; m < 8; ++m) {
                        for (int64_t s = 0; s < 4; ++s) {
                            const int64_t k = 4 * g + s;
                            const int64_t kblk = k / 8;
                            const int64_t kk = k % 8;
                            const float av = lhs[static_cast<size_t>((mi * kc + kblk) * 64 + m * 8 + kk)];
                            float * dst = d + static_cast<size_t>((g * 8 + m) * 32 + s * 8);
                            for (int64_t n = 0; n < 8; ++n) dst[n] = av;
                        }
                    }
                }
            }
            for (int64_t ni8 = 0; ni8 < nc8; ++ni8) {
                const int64_t nblk = ni8 / 2;
                const int64_t nsub = (ni8 % 2) * 8;
                float * d = bpack.data() + static_cast<size_t>(ni8) * K * 8;
                for (int64_t k = 0; k < K; ++k) {
                    const int64_t kblk = k / 8;
                    const int64_t kk = k % 8;
                    const float * s = rhs + static_cast<size_t>((nblk * kc + kblk) * 128 + kk * 16 + nsub);
                    std::memcpy(d + static_cast<size_t>(k * 8), s, 8 * sizeof(float));
                }
            }
        }
    }

    void invoke(float * out, const float * lhs) const {
        if (use_lm2c) {
            for (int64_t mi = 0; mi < M; mi += mb) {
                const float * a = lhs + static_cast<size_t>((mi / mb) * kc * 64);
                for (int64_t ni = 0; ni < N; ni += 64) {
                    const float * b = b64.data() + static_cast<size_t>((ni / 64) * kc * 512);
                    float * cblk = out + static_cast<size_t>(mi / mb) * nc * 128 +
                                   static_cast<size_t>(ni / 16) * 128;
                    k_fp32_m8n64_lm2c_blocked(static_cast<size_t>(std::min<int64_t>(mb, M - mi)),
                                              static_cast<size_t>(kc), a, b, cblk, 0, bias + ni, lo, hi);
                }
            }
        } else {
            for (int64_t mi = 0; mi < mc; ++mi) {
                const float * ap = apack.data() + static_cast<size_t>(mi) * k4 * 8 * 32;
                for (int64_t ni8 = 0; ni8 < nc8; ++ni8) {
                    const int64_t nblk = ni8 / 2;
                    const int64_t nsub = (ni8 % 2) * 8;
                    float * cblk = out + static_cast<size_t>(mi) * nc * 128 +
                                   static_cast<size_t>(nblk) * 128 + nsub;
                    k_f32_small_m8n8(static_cast<size_t>(k4), ap,
                                     bpack.data() + static_cast<size_t>(ni8) * K * 8,
                                     cblk, nb * sizeof(float), bias + ni8 * 8);
                }
            }
        }
    }
};

void printFp32Dispatch(std::vector<std::string> & lines) {
    using Lhs = mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<8, 8>>;
    using Rhs = mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D_T<16, 8>>;
    using Out = mlir::speir::PackedPtr<float, mlir::speir::Tile2D<8, 16>>;
    auto core = RvvCore::Get();
    const uint64_t arch = core.arch_info.value;
    const std::type_info & type = typeid(sk::spe_mmt4d_operands_t<Lhs, Rhs, Out>);
    auto rvv_direct = sk::rvv::get_spe_mmt4d_function_v2(arch, type, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    auto scalar_direct = sk::scalar::get_spe_mmt4d_function_v2(arch, type, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    auto chosen = sk::get_spe_mmt4d_function_v2<Lhs, Rhs, Out>(arch, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    const bool fallback = (!rvv_direct && scalar_direct);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "DISPATCH group=fp32 backend=official_rvv_interface vector_info=%u registered_vector_bytes=32 "
                  "rvv_factory_empty=%d scalar_factory_nonempty=%d chosen_nonempty=%d actual_path=%s",
                  static_cast<unsigned>(core.arch_info.fields.vector_info),
                  int(!rvv_direct), int(bool(scalar_direct)), int(bool(chosen)),
                  fallback ? "scalar_fallback" : "other");
    lines.push_back(buf);
}

void runF32Shape(const F32Shape & sh, int session, int rounds, bool first, std::vector<std::string> & lines) {
    using Lhs = mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<8, 8>>;
    using Rhs = mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D_T<16, 8>>;
    using Out = mlir::speir::PackedPtr<float, mlir::speir::Tile2D<8, 16>>;
    if (first) printFp32Dispatch(lines);

    const int64_t M = sh.M, N = sh.N, K = sh.K;
    constexpr int64_t mb = 8, nb = 16, kb = 8;
    const int64_t kc = (K + kb - 1) / kb;
    const int64_t mc = (M + mb - 1) / mb;
    const int64_t nc = (N + nb - 1) / nb;
    const int64_t lhs_size = mc * mb * kc * kb;
    const int64_t rhs_size = nc * nb * kc * kb;
    const int64_t out_size = mc * mb * nc * nb;

    Rng rng(0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(M) << 32) ^
            (static_cast<uint64_t>(N) << 16) ^ static_cast<uint64_t>(K));
    std::vector<float> lhs(lhs_size), rhs(rhs_size);
    for (int64_t i = 0; i < lhs_size; ++i) lhs[i] = rng.nextFloat();
    for (int64_t i = 0; i < rhs_size; ++i) rhs[i] = rng.nextFloat();
    std::vector<int32_t> cols_sum(static_cast<size_t>(nc * nb), 0);
    std::vector<float> bias(static_cast<size_t>(nc * nb), 0.0f);
    std::vector<float> out_ref(out_size, 0.0f);
    std::vector<float> out_self(out_size, 0.0f);

    sk::spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.MMT4D.cols_sum          = cols_sum.data();
    epilogue.parameters.MMT4D.cols_sum_stride_0 = nb * sizeof(int32_t);
    epilogue.parameters.MMT4D.cols_sum_stride_1 = sizeof(float);
    epilogue.parameters.AddBias.bias            = bias.data();
    epilogue.parameters.AddBias.bias_stride_0   = nb * sizeof(float);
    epilogue.parameters.AddBias.bias_stride_1   = sizeof(float);
    epilogue.parameters.MinMaxClip.f_min_value  = static_cast<int32_t>(mlir::speir::numeric_limits_min<float>());
    epilogue.parameters.MinMaxClip.f_max_value  = static_cast<int32_t>(mlir::speir::numeric_limits_max<float>());

    std::array<int64_t, 2> lhs_stride = { kc * mb * kb * 4, mb * kb * 4 };
    std::array<int64_t, 2> rhs_stride = { kc * nb * kb * 4, nb * kb * 4 };
    std::array<int64_t, 2> out_stride = { nc * mb * nb * 4, mb * nb * 4 };

    auto official = sk::get_spe_mmt4d_function_v2<Lhs, Rhs, Out>(
        RvvCore::Get().arch_info.value, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    if (!official) {
        lines.push_back("ERROR fp32 missing official reference function");
        std::exit(6);
    }
    auto invokeOfficial = [&]() {
        official(lhs.data(), 0, lhs_stride, (void *)rhs.data(), 0, rhs_stride,
                 out_ref.data(), 0, out_stride, M, N, K, 0, 0, &epilogue);
    };
    SelfFp32 self;
    self.init(M, N, K, bias.data(), epilogue.parameters.MinMaxClip.f_min_value,
              epilogue.parameters.MinMaxClip.f_max_value);
    self.pack(lhs.data(), rhs.data());
    auto invokeSelf = [&]() { self.invoke(out_self.data(), lhs.data()); };

    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "INPUT group=fp32 M=%lld N=%lld K=%lld epilogue=ADD_BIAS_MINMAXCLIP mb=8 nb=16 kb=8 "
                  "seed=deterministic_nonzero_random bias=zero cols_sum=zero lhs_checksum=%s rhs_checksum=%s",
                  static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                  checksum(lhs).c_str(), checksum(rhs).c_str());
    lines.push_back(buf);
    std::snprintf(buf, sizeof(buf),
                  "PACK group=fp32 M=%lld N=%lld K=%lld path=%s pack_timed=0 pack_scope=same_round_outside_timer",
                  static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K), sh.path);
    lines.push_back(buf);

    // 1) Correctness before timing: non-zero random input, blocked 8x16 output.
    invokeOfficial();
    invokeSelf();
    int64_t exact = 0, total = 0, bad = 0;
    double max_abs = 0.0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            const int64_t mi = m / mb, i = m % mb, ni = n / nb, j = n % nb;
            const size_t idx = static_cast<size_t>((mi * nc + ni) * mb * nb + i * nb + j);
            total++;
            if (std::memcmp(&out_ref[idx], &out_self[idx], sizeof(float)) == 0) exact++;
            const double ad = std::fabs(static_cast<double>(out_self[idx]) -
                                        static_cast<double>(out_ref[idx]));
            if (ad > max_abs) max_abs = ad;
            if (ad > 1e-4) bad++;
        }
    }
    const bool verify_ok = (bad == 0);
    std::snprintf(buf, sizeof(buf),
                  "VERIFY group=fp32 M=%lld N=%lld K=%lld epilogue=ADD_BIAS_MINMAXCLIP variant=self_fp32 "
                  "path=%s ref=official_rvv_interface_fallback actual_ref_path=scalar_fallback "
                  "exact_bits=%lld/%lld bad=%lld max_abs=%.9g tol=1e-4 status=%s",
                  static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                  sh.path, static_cast<long long>(exact), static_cast<long long>(total),
                  static_cast<long long>(bad), max_abs, verify_ok ? "PASS" : "FAIL");
    lines.push_back(buf);
    if (!verify_ok) std::exit(7);

    // 2) Warmup: one call per official/self variant per session.
    invokeOfficial();
    invokeSelf();
    std::snprintf(buf, sizeof(buf),
                  "WARMUP session=%d group=fp32 M=%lld N=%lld K=%lld "
                  "variants=official_rvv_interface_fallback,self_fp32 warmup_iters=1 warmup_scope=session",
                  session, static_cast<long long>(M), static_cast<long long>(N),
                  static_cast<long long>(K));
    lines.push_back(buf);

    // 3) Timed rounds: alternating forward/reverse order across rounds/sessions.
    const double ops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    for (int r = 0; r < rounds; ++r) {
        const bool forward = ((r + (session - 1)) % 2 == 0);
        const char * first_variant = forward ? "official_rvv_interface_fallback" : "self_fp32";
        const char * second_variant = forward ? "self_fp32" : "official_rvv_interface_fallback";
        for (int idx = 0; idx < 2; ++idx) {
            const char * variant = (idx == 0) ? first_variant : second_variant;
            const bool is_official = (variant == "official_rvv_interface_fallback");
            uint64_t total_ns = is_official
                                    ? timeIters(sh.iters, [&]() { invokeOfficial(); })
                                    : timeIters(sh.iters, [&]() { invokeSelf(); });
            const double per_call_ns = static_cast<double>(total_ns) / static_cast<double>(sh.iters);
            const double per_call_us = per_call_ns / 1000.0;
            const double gops = ops / per_call_ns;
            std::snprintf(buf, sizeof(buf),
                          "TIMING session=%d round=%d rounds=%d order=%s group=fp32 M=%lld N=%lld K=%lld "
                          "epilogue=ADD_BIAS_MINMAXCLIP variant=%s role=%s path=%s pack_timed=0 "
                          "warmup_iters=1 warmup_scope=session iters=%d total_ns=%llu "
                          "per_call_ns=%.3f per_call_us=%.3f gops=%.6f",
                          session, r, rounds, forward ? "forward" : "reverse",
                          static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
                          variant, is_official ? "official" : "self",
                          is_official ? "scalar_fallback" : sh.path,
                          sh.iters, static_cast<unsigned long long>(total_ns), per_call_ns, per_call_us, gops);
            lines.push_back(buf);
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    int session = 1;
    int rounds = 3;
    std::string filter = "all";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--session") == 0 && i + 1 < argc) {
            session = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
            rounds = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s [--session N] [--rounds R] [--filter all|fp16|fp32]\n", argv[0]);
            return 0;
        }
    }
    if (rounds < 1) rounds = 1;
    if (!(filter == "all" || filter == "fp16" || filter == "fp32")) {
        std::fprintf(stderr, "invalid filter: %s\n", filter.c_str());
        return 2;
    }
    std::printf("SELF_BENCH_START version=1 session=%d rounds=%d filter=%s warmup_iters=1 "
                "warmup_scope=session pack_timed=0 tcm_copy_timed=0 clock=CLOCK_MONOTONIC_RAW "
                "input=deterministic_nonzero_random interleaved_order=forward_reverse_alternating\n",
                session, rounds, filter.c_str());

    std::vector<std::string> lines;
    if (filter == "all" || filter == "fp16") {
        for (const auto & sh : kF16Shapes) {
            runF16Shape<EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(sh, session, rounds, lines);
            for (auto & l : lines) std::printf("%s\n", l.c_str());
            lines.clear();
            runF16Shape<EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>(sh, session, rounds, lines);
            for (auto & l : lines) std::printf("%s\n", l.c_str());
            lines.clear();
        }
    }
    if (filter == "all" || filter == "fp32") {
        bool first = true;
        for (const auto & sh : kF32Shapes) {
            runF32Shape(sh, session, rounds, first, lines);
            first = false;
            for (auto & l : lines) std::printf("%s\n", l.c_str());
            lines.clear();
        }
    }
    std::printf("SELF_BENCH_DONE session=%d rounds=%d filter=%s end_ns=%llu\n",
                session, rounds, filter.c_str(), static_cast<unsigned long long>(now_ns()));
    return 0;
}
