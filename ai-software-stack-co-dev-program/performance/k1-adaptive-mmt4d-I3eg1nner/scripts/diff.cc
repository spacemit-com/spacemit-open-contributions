// SPDX-License-Identifier: MIT
//
// Differential test for the signed INT8 -> FP32 MMT4D dequant path
// (EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, Tile2D<8,8> x Tile2D<16,8>).
//
// Standalone, no gtest: compile like scripts/scan.cc and link against the same
// kernel objects. Three implementations are compared:
//   * the IME1 kernel selected through the public factory (arch march),
//   * the scalar kernel selected with march = 0,
//   * an independent reference computed here from the logical operands.
// The reference is bit exact against the IME1 assembly (vfcvt.f.x.v,
// vfmul.vv, vfadd.vv, vfmax.vf, vfmin.vf), so comparisons are done on bit
// patterns. Both implementations are checked strictly on the pinned toolchain.
//
// Coverage, all from one fixed seed:
//   * M = 1, 9, 17 and other tile edges (single-row tail blocks included),
//   * K remainders (k % 8 != 0, kc % 4 != 0) with zero padding,
//   * N remainders (n % 16 != 0),
//   * non-zero column correction (always) and non-zero row correction (on/off),
//   * bias on/off,
//   * output guard slots and input immutability,
//   * epilogue tile offsets (m_start/n_start) on/off,
//   * a dyadic regime where every fp32 step is exact and a rounded regime
//     where the product and the sum both round.
//
// Success prints "complete" as the last line. Any failure prints a diagnostic
// and returns a distinct non-zero code; it never prints "complete".

#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_common_inner.h"
#include <spe_kernel.h>
#include "spert_arch_info.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

using namespace mlir::speir;
using namespace mlir::speir::spekernel;

namespace {

using Lhs = ConstPackedPtr<int8_t, Tile2D<8, 8>>;
using Rhs = ConstPackedPtr<int8_t, Tile2D<16, 8>>;
using Out = PackedPtr<float, Tile2D<1, 1>>;

constexpr int64_t MB = 8, NB = 16, KB = 8;
constexpr size_t  kFlags = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;

constexpr uint64_t kSeed = 0x5EEDC0DE2026ULL; // fixed seed, no clock or env input

// Zero slack behind every packed tile. The assembly walks K blocks with a
// software pipeline, and the packing contract is that padding is zero, so a
// speculative read past kc must neither leave the buffer nor change a result.
constexpr int64_t kSlackA = 8 * MB * KB; // 512 B
constexpr int64_t kSlackB = 8 * NB * KB; // 1024 B

// Output sentinel: unreachable for any value this test can produce.
constexpr float kGuard = -1.0e30f;
// Unused metadata slots hold poison, so a stray lane that reaches the store
// shows up instead of silently matching a zero.
constexpr int32_t kPoisonI = 0x5A5A5A5A;
constexpr float   kPoisonF = -7.5e30f;

enum : int {
    kOk            = 0,
    kNoRvv         = 1, // VLEN is not 256
    kBadDispatch   = 2, // factory returned null or the wrong entry
    kPackSelfCheck = 3, // this file packed or padded an operand wrongly
    kNotExact      = 4, // dyadic regime precondition violated
    kNativeValue   = 5, // IME1 result differs from the reference
    kNativeGuard   = 6, // IME1 wrote outside the m x n region
    kScalarValue   = 7, // scalar result differs from the reference
    kScalarGuard   = 8, // scalar wrote outside the m x n region
    kInputMutated  = 9, // a packed operand buffer was modified
};

struct Shape {
    int64_t m, n, k;
};

// splitmix64: deterministic on every toolchain, unlike <random> distributions.
uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    // Inclusive range, |hi - lo| stays far below 2^63 here.
    int64_t range(int64_t lo, int64_t hi) {
        const uint64_t span = static_cast<uint64_t>(hi - lo) + 1;
        return lo + static_cast<int64_t>(next() % span);
    }
};

uint32_t bits_of(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

// corrected * scale then + bias, with the multiply rounded on its own. The
// volatile store keeps the compiler from fusing the pair, which is what the
// IME1 assembly does (vfmul.vv followed by vfadd.vv).
float dequant_value(int32_t corrected, float scale, float bias_value, bool bias, bool & exact_ok) {
    volatile float product = static_cast<float>(corrected) * scale;
    const float    value   = bias ? product + bias_value : product;
    if (exact_ok) {
        const double exact_product = static_cast<double>(corrected) * static_cast<double>(scale);
        const double exact_sum     = static_cast<double>(product) + static_cast<double>(bias_value);
        exact_ok                   = static_cast<double>(product) == exact_product &&
                                     static_cast<double>(value) == exact_sum;
    }
    return value;
}

// vfmax.vf with the lower bound, then vfmin.vf with the upper bound.
float clip_like_asm(float v, float lo, float hi) {
    const float raised = v > lo ? v : lo;
    return raised < hi ? raised : hi;
}

// Dyadic regime: |corrected| < 2^22 keeps corrected * 2^-23 and
// corrected * 2^-24 exact, and bias as a multiple of 2^-24 keeps the sum exact,
// so a fused multiply-add cannot change a single bit.
float exact_scale(Rng & r) {
    const float base = (r.next() & 1) ? 0x1p-24f : 0x1p-23f;
    return (r.next() & 1) ? base : -base;
}

float exact_bias(Rng & r) {
    return static_cast<float>(r.range(-8, 8)) * 0x1p-24f;
}

// Rounded regime: non-dyadic mantissas, so both the product and the sum round.
float rounded_scale(Rng & r) {
    const float mant = 1.f + static_cast<float>(r.range(0, 1999)) / 2000.f;
    const float base = mant * 0x1p-9f;
    return (r.next() & 1) ? base : -base;
}

float rounded_bias(Rng & r) {
    return static_cast<float>(r.range(-500, 500)) * 0x1.004p-8f;
}

void report(const char * who, const Shape & s, int cfg, const char * what, size_t slot, int64_t owner,
            float got, float want) {
    const int64_t i = owner >= 0 ? owner / s.n : -1;
    const int64_t j = owner >= 0 ? owner % s.n : -1;
    printf("diff: %s %s m=%ld n=%ld k=%ld cfg=%d slot=%zu i=%ld j=%ld got=%.9g (0x%08x) want=%.9g (0x%08x)\n",
           who, what, static_cast<long>(s.m), static_cast<long>(s.n), static_cast<long>(s.k), cfg,
           slot, static_cast<long>(i), static_cast<long>(j), static_cast<double>(got), bits_of(got),
           static_cast<double>(want), bits_of(want));
}

int run_diff() {
#if !defined(__riscv_vector)
    puts("diff: built without RVV, nothing to compare");
    return kNoRvv;
#else
    if (__riscv_vlenb() != 32) {
        puts("diff: requires VLEN=256");
        return kNoRvv;
    }
#endif

    SpineArchInfoDef arch{};
    arch.fields.vector_info              = 32;
    arch.fields.core_ext_info.fields.rvv = 1;
    arch.fields.core_ext_info.fields.ime = SPE_ARCH_IME1;

    auto native = get_spe_mmt4d_quantize_function_v2<Lhs, Rhs, Out>(arch.value, kFlags);
    auto scalar = get_spe_mmt4d_quantize_function_v2<Lhs, Rhs, Out>(0, kFlags);
    // Comparing addresses catches an IME lookup that silently falls back.
    auto expect_native = &spe_mmt4d_entry_v2<Lhs, Rhs, Out, ime1::spe_mmt4d_quantize_v2<Lhs, Rhs, Out, kFlags>>;
    auto expect_scalar = &spe_mmt4d_entry_v2<Lhs, Rhs, Out, scalar::spe_mmt4d_quantize_v2<Lhs, Rhs, Out, kFlags>>;
    if (!native || !scalar) {
        puts("diff: kernel factory returned null");
        return kBadDispatch;
    }
    const auto native_ptr = native.target<decltype(expect_native)>();
    const auto scalar_ptr = scalar.target<decltype(expect_scalar)>();
    if (!native_ptr || *native_ptr != expect_native) {
        puts("diff: arch lookup did not select the IME1 entry");
        return kBadDispatch;
    }
    if (!scalar_ptr || *scalar_ptr != expect_scalar) {
        puts("diff: march=0 lookup did not select the scalar entry");
        return kBadDispatch;
    }

    const int64_t ms[] = { 1, 2, 7, 8, 9, 15, 16, 17, 24, 32, 33 };
    const int64_t ns[] = { 1, 15, 16, 17, 31, 32, 33, 49, 64, 65 };
    const int64_t ks[] = { 1, 7, 8, 9, 15, 16, 17, 24, 25, 32, 33, 64, 65, 127, 128, 129 };

    std::vector<Shape> shapes;
    auto add = [&shapes](int64_t m, int64_t n, int64_t k) {
        for (const auto & s : shapes) {
            if (s.m == m && s.n == n && s.k == k) {
                return;
            }
        }
        shapes.push_back({ m, n, k });
    };
    // M sweep with both an N and a K remainder in play.
    for (int64_t m : ms) {
        add(m, 33, 25);
    }
    // N sweep, including n % 16 != 0, on the single-row and tail-row shapes.
    for (int64_t n : ns) {
        for (int64_t m : { int64_t{ 1 }, int64_t{ 9 }, int64_t{ 17 } }) {
            add(m, n, 25);
        }
    }
    // K sweep, including k % 8 != 0 and kc % 4 != 0.
    for (int64_t k : ks) {
        for (int64_t m : { int64_t{ 1 }, int64_t{ 9 }, int64_t{ 17 } }) {
            add(m, 33, k);
        }
    }
    add(1, 1, 1);
    add(9, 17, 9);
    add(17, 49, 127);
    add(33, 65, 129);
#ifdef MULTI_ROW
    for (int m : {2,3,4,5,10,11,12,13}) {
        for (int64_t k : ks) add(m, 33, k);
        for (int64_t n : ns) add(m, n, 72);
        add(m, 17, 1024);
    }
#endif

    constexpr int64_t elem = static_cast<int64_t>(sizeof(float));
    constexpr int     kConfigs = 32;
    int64_t           configs  = 0;

    for (size_t si = 0; si < shapes.size(); ++si) {
        const Shape   s = shapes[si];
        const int64_t m = s.m, n = s.n, k = s.k;
        const int64_t mc = (m + MB - 1) / MB, nc = (n + NB - 1) / NB, kc = (k + KB - 1) / KB;

        // Logical operands, fixed seed per shape.
        Rng                 data(mix64(kSeed + si));
        std::vector<int8_t> a_log(static_cast<size_t>(m * k)), b_log(static_cast<size_t>(n * k));
        for (auto & v : a_log) {
            v = static_cast<int8_t>(data.range(-128, 127));
        }
        for (auto & v : b_log) {
            v = static_cast<int8_t>(data.range(-128, 127));
        }

        // Packed operands: [tile][k block][row or col][k], padding left zero.
        const int64_t       ao = 16, bo = 32;
        const int64_t       sa = kc * MB * KB + kSlackA;
        const int64_t       sb = kc * NB * KB + kSlackB;
        std::vector<int8_t> a(static_cast<size_t>(ao + mc * sa + kSlackA));
        std::vector<int8_t> b(static_cast<size_t>(bo + nc * sb + kSlackB));
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t t = 0; t < k; ++t) {
                a[ao + (i / MB) * sa + (t / KB) * (MB * KB) + (i % MB) * KB + (t % KB)] = a_log[i * k + t];
            }
        }
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t t = 0; t < k; ++t) {
                b[bo + (j / NB) * sb + (t / KB) * (NB * KB) + (j % NB) * KB + (t % KB)] = b_log[j * k + t];
            }
        }

        // Self check: what the kernel addresses must be the logical value, and
        // every padded lane (t >= k, i >= m, j >= n) must be zero.
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t ki = 0; ki < kc; ++ki) {
                for (int64_t tt = 0; tt < KB; ++tt) {
                    const int64_t t    = ki * KB + tt;
                    const int8_t  want = t < k ? a_log[i * k + t] : static_cast<int8_t>(0);
                    const int8_t  got  = a[ao + (i / MB) * sa + ki * (MB * KB) + (i % MB) * KB + tt];
                    if (got != want) {
                        printf("diff: lhs pack m=%ld n=%ld k=%ld i=%ld t=%ld got=%d want=%d\n",
                               static_cast<long>(m), static_cast<long>(n), static_cast<long>(k),
                               static_cast<long>(i), static_cast<long>(t), static_cast<int>(got),
                               static_cast<int>(want));
                        return kPackSelfCheck;
                    }
                }
            }
        }
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t ki = 0; ki < kc; ++ki) {
                for (int64_t tt = 0; tt < KB; ++tt) {
                    const int64_t t    = ki * KB + tt;
                    const int8_t  want = t < k ? b_log[j * k + t] : static_cast<int8_t>(0);
                    const int8_t  got  = b[bo + (j / NB) * sb + ki * (NB * KB) + (j % NB) * KB + tt];
                    if (got != want) {
                        printf("diff: rhs pack m=%ld n=%ld k=%ld j=%ld t=%ld got=%d want=%d\n",
                               static_cast<long>(m), static_cast<long>(n), static_cast<long>(k),
                               static_cast<long>(j), static_cast<long>(t), static_cast<int>(got),
                               static_cast<int>(want));
                        return kPackSelfCheck;
                    }
                }
            }
        }

        // Integer dot products, computed once per shape.
        std::vector<int32_t> dot(static_cast<size_t>(m * n));
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                int32_t sum = 0;
                for (int64_t t = 0; t < k; ++t) {
                    sum += static_cast<int32_t>(a_log[i * k + t]) * static_cast<int32_t>(b_log[j * k + t]);
                }
                dot[i * n + j] = sum;
            }
        }

        // Output geometry: padded rows, padded tiles and a leading offset, so
        // both the byte offset and both byte strides matter.
        const int64_t op      = n + 7;        // row stride, elements
        const int64_t ob      = MB * op + 11; // M tile stride, elements
        const int64_t oo      = 5;            // leading offset, elements
        const size_t  out_len = static_cast<size_t>(oo + mc * ob + 16);

        const std::vector<int8_t> a_pristine = a, b_pristine = b;

        for (int cfg = 0; cfg < kConfigs; ++cfg) {
            const bool exact    = (cfg & 1) != 0;  // dyadic scale and bias
            const bool bias     = (cfg & 2) != 0;  // AddBias.bias present
            const bool rows     = (cfg & 4) != 0;  // MMT4D.rows_sum present
            const bool qclip    = (cfg & 8) != 0;  // bounds that actually bind
            const bool tile_off = (cfg & 16) != 0; // epilogue tile offsets

            const int64_t m_start = tile_off ? MB : 0;
            const int64_t n_start = tile_off ? NB : 0;
            // Metadata panels: the multi-row assembly reads 8 row sums and 16
            // column sums per panel regardless of the valid counts.
            const int64_t rs         = MB + 2;
            const int64_t cs         = NB + 4;
            const int64_t row_panels = m_start / MB + mc;
            const int64_t col_panels = n_start / NB + nc;

            Rng                  meta(mix64(kSeed + si * 64 + static_cast<uint64_t>(cfg)));
            std::vector<int32_t> rowsum(static_cast<size_t>(row_panels * rs), kPoisonI);
            std::vector<int32_t> colsum(static_cast<size_t>(col_panels * cs), kPoisonI);
            std::vector<float>   scale(static_cast<size_t>(col_panels * cs), kPoisonF);
            std::vector<float>   biasv(static_cast<size_t>(col_panels * cs), kPoisonF);

            for (int64_t i = 0; i < m; ++i) {
                const int32_t v = static_cast<int32_t>(meta.range(-3000, 3000));
                rowsum[(i / MB + m_start / MB) * rs + i % MB] = v != 0 ? v : 1; // non-zero row correction
            }
            for (int64_t j = 0; j < n; ++j) {
                const int64_t idx = (j / NB + n_start / NB) * cs + j % NB;
                const int32_t c   = static_cast<int32_t>(meta.range(-3000, 3000));
                colsum[idx]       = c != 0 ? c : 1; // non-zero column correction
                scale[idx]        = exact ? exact_scale(meta) : rounded_scale(meta);
                biasv[idx]        = exact ? exact_bias(meta) : rounded_bias(meta);
            }

            // Reference values before clipping.
            std::vector<float> value(static_cast<size_t>(m * n));
            bool               exact_ok = exact;
            for (int64_t i = 0; i < m; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    const int64_t cidx      = (j / NB + n_start / NB) * cs + j % NB;
                    const int64_t ridx      = (i / MB + m_start / MB) * rs + i % MB;
                    const int32_t corrected = dot[i * n + j] + colsum[cidx] + (rows ? rowsum[ridx] : 0);
                    value[i * n + j] =
                        dequant_value(corrected, scale[cidx], bias ? biasv[cidx] : 0.f, bias, exact_ok);
                }
            }
            if (exact && !exact_ok) {
                printf("diff: dyadic regime is not exact m=%ld n=%ld k=%ld cfg=%d\n", static_cast<long>(m),
                       static_cast<long>(n), static_cast<long>(k), cfg);
                return kNotExact;
            }

            float lo = -1.0e8f, hi = 1.0e8f;
            if (qclip) {
                // Median magnitude: roughly half of the tile gets clipped, so
                // both the clamp and the pass-through lanes are exercised.
                std::vector<float> mag(value);
                for (auto & v : mag) {
                    v = v < 0 ? -v : v;
                }
                std::sort(mag.begin(), mag.end());
                const float med = mag[mag.size() / 2];
                lo              = -med;
                hi              = med;
            }

            std::vector<float>   ref(out_len, kGuard);
            std::vector<int64_t> owner(out_len, -1);
            for (int64_t i = 0; i < m; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    const size_t slot = static_cast<size_t>(oo + (i / MB) * ob + (i % MB) * op + j);
                    ref[slot]         = clip_like_asm(value[i * n + j], lo, hi);
                    owner[slot]       = i * n + j;
                }
            }

            spe_epilogue_params_t<float> ep{};
            auto &                       p = ep.parameters;
            p.ReQuantAndDeQuant.scale          = scale.data();
            p.ReQuantAndDeQuant.scale_stride_0 = cs * static_cast<int64_t>(sizeof(float));
            p.AddBias.bias                     = bias ? biasv.data() : nullptr;
            p.AddBias.bias_stride_0            = cs * static_cast<int64_t>(sizeof(float));
            p.MMT4D.cols_sum                   = colsum.data();
            p.MMT4D.cols_sum_stride_0          = cs * static_cast<int64_t>(sizeof(int32_t));
            p.MMT4D.rows_sum                   = rows ? rowsum.data() : nullptr;
            p.MMT4D.rows_sum_stride_0          = rs * static_cast<int64_t>(sizeof(int32_t));
            p.MinMaxClip.f_min_value           = lo;
            p.MinMaxClip.f_max_value           = hi;

            const std::array<int64_t, 2> lhs_stride{ sa, MB * KB };
            const std::array<int64_t, 2> rhs_stride{ sb, NB * KB };
            const std::array<int64_t, 2> out_stride{ ob * elem, op * elem };

            std::vector<float> out(out_len, kGuard);
            native(a.data(), ao, lhs_stride, b.data(), bo, rhs_stride, out.data(), oo * elem, out_stride, m, n, k,
                   m_start, n_start, &ep);
            for (size_t slot = 0; slot < out_len; ++slot) {
                if (bits_of(out[slot]) == bits_of(ref[slot])) {
                    continue;
                }
                const bool logical = owner[slot] >= 0;
                report("ime1", s, cfg, logical ? "value" : "guard", slot, owner[slot], out[slot], ref[slot]);
                return logical ? kNativeValue : kNativeGuard;
            }
            if (std::memcmp(a.data(), a_pristine.data(), a.size()) != 0 ||
                std::memcmp(b.data(), b_pristine.data(), b.size()) != 0) {
                printf("diff: ime1 modified a packed operand m=%ld n=%ld k=%ld cfg=%d\n", static_cast<long>(m),
                       static_cast<long>(n), static_cast<long>(k), cfg);
                return kInputMutated;
            }

            std::fill(out.begin(), out.end(), kGuard);
            scalar(a.data(), ao, lhs_stride, b.data(), bo, rhs_stride, out.data(), oo * elem, out_stride, m, n, k,
                   m_start, n_start, &ep);
            for (size_t slot = 0; slot < out_len; ++slot) {
                const bool logical = owner[slot] >= 0;
                // With no bias the scalar kernel still adds 0.f, which turns a
                // negative zero into a positive one; the assembly skips the add.
                const float scalar_ref = logical && !bias ? ref[slot] + 0.f : ref[slot];
                const bool ok = bits_of(out[slot]) == bits_of(scalar_ref);
                if (ok) {
                    continue;
                }
                report("scalar", s, cfg, logical ? "value" : "guard", slot, owner[slot], out[slot], scalar_ref);
                return logical ? kScalarValue : kScalarGuard;
            }
            if (std::memcmp(a.data(), a_pristine.data(), a.size()) != 0 ||
                std::memcmp(b.data(), b_pristine.data(), b.size()) != 0) {
                printf("diff: scalar modified a packed operand m=%ld n=%ld k=%ld cfg=%d\n", static_cast<long>(m),
                       static_cast<long>(n), static_cast<long>(k), cfg);
                return kInputMutated;
            }
            ++configs;
        }
        printf("diff ok m=%ld n=%ld k=%ld cfgs=%d\n", static_cast<long>(m), static_cast<long>(n),
               static_cast<long>(k), kConfigs);
    }

    printf("diff seed=0x%llx shapes=%zu configs=%ld\n", static_cast<unsigned long long>(kSeed), shapes.size(),
           static_cast<long>(configs));
    puts("complete");
    return kOk;
}

} // namespace

int main() {
    return run_diff();
}
