// SPDX-License-Identifier: MIT
// Short-K / full-tile 784x512x128 fp16 IME2 candidates derived directly from
// the official MMT4D_FP16_M16N32K8_* macros in
// src/ime2/micro-kernel/spe_mmt4d_asm.h.
//
// These kernels are only valid for M=784, N=512, K=128, mb=16, nb=32, kb=8
// (kc=16, 49x16 full tiles, out row stride 1024 bytes).

#include "ime2/spe_kernel_helper.h"
#include "ime2/micro-kernel/spe_mmt4d_asm.h"

// Official macros, unrolled for fixed kc=16 (no K-tail branch).
#define OFFGRID_COMPUTE_KC16 \
    MMT4D_FP16_PRELOAD_M16N32 \
    MMT4D_FP16_COMP_M16N32_M1 MMT4D_FP16_COMP_M16N32_M2 MMT4D_FP16_COMP_M16N32_M3 MMT4D_FP16_COMP_M16N32_M4 \
    MMT4D_FP16_COMP_M16N32_M1 MMT4D_FP16_COMP_M16N32_M2 MMT4D_FP16_COMP_M16N32_M3 MMT4D_FP16_COMP_M16N32_M4 \
    MMT4D_FP16_COMP_M16N32_M1 MMT4D_FP16_COMP_M16N32_M2 MMT4D_FP16_COMP_M16N32_M3 MMT4D_FP16_COMP_M16N32_M4 \
    MMT4D_FP16_COMP_M16N32_M1 MMT4D_FP16_COMP_M16N32_E2 MMT4D_FP16_COMP_M16N32_E3 MMT4D_FP16_COMP_M16N32_E4

#define OFFGRID_POST_ADD_V1 MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_MINMAX MMT4D_FP16_M16N32K8_STORE
#define OFFGRID_POST_HP_V1  MMT4D_FP16_M16N32K8_POSTPROCESS_HP_BIAS_MINMAX MMT4D_FP16_M16N32K8_STORE

// Same official unpack/convert/clip/store macro bodies, but drop redundant
// vsetvli (N=32 e32,m1 has the same VL as VLMAX e32,m1) and use the full
// M=16 store path directly.
#define OFFGRID_POST_ADD_V3 \
    "vsetvli t0, zero, e32, m1\n\t" \
    MMT4D_FP16_UNPACK_M16N32 \
    "beq %[bias], zero, OFFGRID_ADD_CLIP_%=\n\t" \
    "vle32.v v0, (%[bias])\n\t" \
    MMT4D_FP16_ADD_BIAS_M16N32_IMPL("%[bias]") \
    "OFFGRID_ADD_CLIP_%=:\n\t" \
    "vsetvli t0, %[n], e16, mf2\n\t" \
    "srli t2, %[m], 4\n\t" \
    MMT4D_FP16_CONVERT_M16N32 \
    MMT4D_FP16_MINMAX_M16N32_IMPL("%[min]", "%[max]") \
    MMT4D_FP16_SAVING_M16_IMPL("%[c]", "%[cs]")

#define OFFGRID_POST_HP_V3 \
    "vsetvli t0, zero, e32, m1\n\t" \
    MMT4D_FP16_UNPACK_M16N32 \
    "vsetvli t0, %[n], e16, mf2\n\t" \
    "srli t2, %[m], 4\n\t" \
    MMT4D_FP16_CONVERT_M16N32 \
    "beq %[bias], zero, OFFGRID_HP_CLIP_%=\n\t" \
    "vle16.v v0, (%[bias])\n\t" \
    MMT4D_FP16_ADD_BIAS_M16N32_IMPL("%[bias]") \
    "OFFGRID_HP_CLIP_%=:\n\t" \
    MMT4D_FP16_MINMAX_M16N32_IMPL("%[min]", "%[max]") \
    MMT4D_FP16_SAVING_M16_IMPL("%[c]", "%[cs]")

#define DEFINE_OFFGRID_KERNEL(FNAME, COMPUTE_BODY, POST_BODY, BIAS_STEP, BIAS_ROW) \
extern "C" __attribute__((noinline)) void FNAME(const void * a, const void * b, const void * bias, \
                                                  void * c, size_t cs, _spe_fp16_ lo, _spe_fp16_ hi) { \
    const void * a_cur = a; \
    const void * b_cur = b; \
    const void * bias_cur = bias; \
    int8_t * c_cur = reinterpret_cast<int8_t *>(c); \
    size_t m_cur = 16; \
    asm volatile( \
        "mv s5, %[a]\n\t" \
        "mv s6, %[b]\n\t" \
        "mv s9, %[b]\n\t" \
        "mv s7, %[bias]\n\t" \
        "mv s8, %[c]\n\t" \
        "li s10, 16\n\t" \
        "li s11, 49\n\t" \
        "OFFGRID_TILE_%=:\n\t" \
        "mv %[a], s5\n\t" \
        "mv %[b], s6\n\t" \
        "mv %[bias], s7\n\t" \
        "mv %[c], s8\n\t" \
        "li %[m], 16\n\t" \
        MMT4D_FP16_M16N32K8_INIT \
        COMPUTE_BODY \
        POST_BODY \
        "addi s8, s8, 64\n\t" \
        "li t1, 8192\n\t" \
        "add s6, s6, t1\n\t" \
        "addi s7, s7, " #BIAS_STEP "\n\t" \
        "addi s10, s10, -1\n\t" \
        "bnez s10, OFFGRID_TILE_%=\n\t" \
        "li t1, 15360\n\t" \
        "add s8, s8, t1\n\t" \
        "li t1, 4096\n\t" \
        "add s5, s5, t1\n\t" \
        "mv s6, s9\n\t" \
        "li t1, " #BIAS_ROW "\n\t" \
        "sub s7, s7, t1\n\t" \
        "li s10, 16\n\t" \
        "addi s11, s11, -1\n\t" \
        "bnez s11, OFFGRID_TILE_%=\n\t" \
        : [a] "+r"(a_cur), [b] "+r"(b_cur), [bias] "+r"(bias_cur), [c] "+r"(c_cur), [m] "+r"(m_cur) \
        : [n] "r"(size_t(32)), [kc] "r"(size_t(16)), [cs] "r"(cs), \
          [min] "f"(lo), [max] "f"(hi) \
        : "memory", "cc", "t0", "t1", "t2", "a1", "a2", \
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11"); \
    (void)a_cur; (void)b_cur; (void)bias_cur; (void)c_cur; (void)m_cur; \
}

// V1: official compute-loop macro + official postprocess/store macros, fused grid.
DEFINE_OFFGRID_KERNEL(p2b_m16n32_shortk_official_grid_add, MMT4D_FP16_M16N32K8_COMPUTE_LOOP, OFFGRID_POST_ADD_V1, 128, 2048)
DEFINE_OFFGRID_KERNEL(p2b_m16n32_shortk_official_grid_hp,  MMT4D_FP16_M16N32K8_COMPUTE_LOOP, OFFGRID_POST_HP_V1,   64, 1024)

// V2: V1 + fixed kc=16 unrolled official compute macros (no K branches).
DEFINE_OFFGRID_KERNEL(p2b_m16n32_shortk_official_grid_kc16_add, OFFGRID_COMPUTE_KC16, OFFGRID_POST_ADD_V1, 128, 2048)
DEFINE_OFFGRID_KERNEL(p2b_m16n32_shortk_official_grid_kc16_hp,  OFFGRID_COMPUTE_KC16, OFFGRID_POST_HP_V1,   64, 1024)

// V3: V2 + minimal epilogue vsetvli + direct full-M16 store.
DEFINE_OFFGRID_KERNEL(p2b_m16n32_shortk_official_grid_kc16_ep_add, OFFGRID_COMPUTE_KC16, OFFGRID_POST_ADD_V3, 128, 2048)
DEFINE_OFFGRID_KERNEL(p2b_m16n32_shortk_official_grid_kc16_ep_hp,  OFFGRID_COMPUTE_KC16, OFFGRID_POST_HP_V3,   64, 1024)
