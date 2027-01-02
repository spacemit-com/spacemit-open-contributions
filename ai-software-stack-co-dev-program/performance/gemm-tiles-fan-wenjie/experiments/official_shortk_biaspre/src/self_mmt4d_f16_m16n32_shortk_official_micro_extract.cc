#include "spe_kernel_cxx_v2.h"
// SPDX-License-Identifier: MIT
// Minimal outer wrapper around the standalone single-tile micro-kernels
// `p2b_official_micro_extract_add/hp`, whose instruction stream is extracted
// verbatim from the official src/ime2/spe_mmt4d_v2.cc compiled assembly
// (SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.).
// Only the outer 49x16 tile loop is specialized for M=784,N=512,K=128.

extern "C" void p2b_official_micro_extract_add(const void * a, const void * b, const void * bias,
                                                 void * c, size_t cs, _spe_fp16_ lo, _spe_fp16_ hi);
extern "C" void p2b_official_micro_extract_hp(const void * a, const void * b, const void * bias,
                                                void * c, size_t cs, _spe_fp16_ lo, _spe_fp16_ hi);

#define DEFINE_MICRO_EXTRACT(FNAME, MICRO, BIAS_STEP)                                                \
    extern "C" __attribute__((noinline)) void FNAME(const void * a, const void * b,                  \
                                                      const void * bias, void * c, size_t cs,        \
                                                      _spe_fp16_ lo, _spe_fp16_ hi) {                \
        const auto * a_bytes = static_cast<const int8_t *>(a);                                       \
        const auto * b_bytes = static_cast<const int8_t *>(b);                                       \
        const auto * bias_bytes = static_cast<const int8_t *>(bias);                                 \
        auto *       c_bytes = static_cast<int8_t *>(c);                                             \
        for (int mi = 0; mi < 49; ++mi) {                                                            \
            const int8_t * a_tile = a_bytes + static_cast<size_t>(mi) * 4096;                        \
            int8_t *       c_row = c_bytes + static_cast<size_t>(mi) * 16384;                        \
            for (int ni = 0; ni < 16; ++ni) {                                                        \
                MICRO(a_tile, b_bytes + static_cast<size_t>(ni) * 8192,                              \
                      bias_bytes + static_cast<size_t>(ni) * BIAS_STEP,                              \
                      c_row + static_cast<size_t>(ni) * 64, cs, lo, hi);                             \
            }                                                                                        \
        }                                                                                            \
    }

DEFINE_MICRO_EXTRACT(p2b_m16n32_shortk_official_micro_extract_add,
                     p2b_official_micro_extract_add, 128)
DEFINE_MICRO_EXTRACT(p2b_m16n32_shortk_official_micro_extract_hp,
                     p2b_official_micro_extract_hp, 64)
