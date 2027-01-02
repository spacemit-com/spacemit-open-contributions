// SPDX-License-Identifier: MIT
// Minimal derivation from the official Ime2 fp16 micro-kernels
// (`src/ime2/inner-kernel/spe_mmt4d_inner_kernel.h`, `src/ime2/micro-kernel/spe_mmt4d_asm.h`,
//  SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.).
//
// This file does NOT rewrite the arithmetic micro-kernel: every tile invokes the official
// `_spe_hpgemm_impl_m16n32k8_bias_minmax` / `_hp_bias_minmax` inline macro body verbatim
// with fixed full-tile constants (m=16, n=32, kc=16). Only the outer 49x16 tile loop is
// specialized for M=784, N=512, K=128 (packed A stride 4096 B, packed B stride 8192 B,
// output M-tile stride 16384 B, output N-tile stride 64 B, bias N-tile stride 128 B FP32 /
// 64 B FP16). All layouts, arithmetic order and epilogue semantics stay official.

#include "ime2/inner-kernel/spe_mmt4d_inner_kernel.h"

#define DEFINE_MOUTER_LOOP(FNAME, ATTR, MICRO, BIAS_STEP)                                           \
    extern "C" __attribute__((noinline, ATTR)) void FNAME(const void * a, const void * b,            \
                                                           const void * bias, void * c, size_t cs,   \
                                                           _spe_fp16_ lo, _spe_fp16_ hi) {           \
        const auto * a_bytes = static_cast<const int8_t *>(a);                                       \
        const auto * b_bytes = static_cast<const int8_t *>(b);                                       \
        const auto * bias_bytes = static_cast<const int8_t *>(bias);                                 \
        auto *       c_bytes = static_cast<int8_t *>(c);                                             \
        for (int mi = 0; mi < 49; ++mi) {                                                            \
            const int8_t * a_tile = a_bytes + static_cast<size_t>(mi) * 4096;                        \
            int8_t *       c_row = c_bytes + static_cast<size_t>(mi) * 16384;                        \
            for (int ni = 0; ni < 16; ++ni) {                                                        \
                mlir::speir::spekernel::ime2::MICRO(                                                 \
                    16, 32, 16, a_tile, b_bytes + static_cast<size_t>(ni) * 8192,                    \
                    bias_bytes + static_cast<size_t>(ni) * BIAS_STEP,                                \
                    c_row + static_cast<size_t>(ni) * 64, cs, lo, hi);                               \
            }                                                                                        \
        }                                                                                            \
    }

DEFINE_MOUTER_LOOP(p2b_m16n32_shortk_official_tile_loop_add, , _spe_hpgemm_impl_m16n32k8_bias_minmax, 128)
DEFINE_MOUTER_LOOP(p2b_m16n32_shortk_official_tile_loop_hp, , _spe_hpgemm_impl_m16n32k8_hp_bias_minmax, 64)
DEFINE_MOUTER_LOOP(p2b_m16n32_shortk_official_tile_loop_aligned64_add, aligned(64),
                   _spe_hpgemm_impl_m16n32k8_bias_minmax, 128)
DEFINE_MOUTER_LOOP(p2b_m16n32_shortk_official_tile_loop_aligned64_hp, aligned(64),
                   _spe_hpgemm_impl_m16n32k8_hp_bias_minmax, 64)

#define DEFINE_NOUTER_LOOP(FNAME, MICRO, BIAS_STEP)                                                  \
    extern "C" __attribute__((noinline)) void FNAME(const void * a, const void * b,                  \
                                                      const void * bias, void * c, size_t cs,        \
                                                      _spe_fp16_ lo, _spe_fp16_ hi) {                \
        const auto * a_bytes = static_cast<const int8_t *>(a);                                       \
        const auto * b_bytes = static_cast<const int8_t *>(b);                                       \
        const auto * bias_bytes = static_cast<const int8_t *>(bias);                                 \
        auto *       c_bytes = static_cast<int8_t *>(c);                                             \
        for (int ni = 0; ni < 16; ++ni) {                                                            \
            const int8_t * b_tile = b_bytes + static_cast<size_t>(ni) * 8192;                        \
            const int8_t * bias_tile = bias_bytes + static_cast<size_t>(ni) * BIAS_STEP;             \
            int8_t *       c_col = c_bytes + static_cast<size_t>(ni) * 64;                           \
            for (int mi = 0; mi < 49; ++mi) {                                                        \
                mlir::speir::spekernel::ime2::MICRO(                                                 \
                    16, 32, 16, a_bytes + static_cast<size_t>(mi) * 4096, b_tile, bias_tile,         \
                    c_col + static_cast<size_t>(mi) * 16384, cs, lo, hi);                            \
            }                                                                                        \
        }                                                                                            \
    }

DEFINE_NOUTER_LOOP(p2b_m16n32_shortk_official_tile_loop_nouter_add, _spe_hpgemm_impl_m16n32k8_bias_minmax, 128)
DEFINE_NOUTER_LOOP(p2b_m16n32_shortk_official_tile_loop_nouter_hp, _spe_hpgemm_impl_m16n32k8_hp_bias_minmax, 64)
