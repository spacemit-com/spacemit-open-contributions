# SPDX-License-Identifier: MIT
# Derived from official src/ime2/spe_mmt4d_v2.cc compiled inline-asm (GCC 11.2 K3 flags).
# Official per-tile instruction sequence is preserved; outer 49x16 tile loop fused for
# fixed M=784,N=512,K=128,MB=16,NB=32,KB=8. Difference vs official per-tile stream:
# bias load is issued after pack frees v0 and before convert (non-null bias fast path);
# null bias tail-jumps at entry to the official-sequence fallback in
# self_mmt4d_f16_official_micro_fused_ep_unroll_ptrs_*.s (per-tile null check).
    .text
    .globl p2b_m16n32_official_shortk_biaspre_hp
    .type p2b_m16n32_official_shortk_biaspre_hp, @function
p2b_m16n32_official_shortk_biaspre_hp:
    beqz a2, p2b_m16n32_official_micro_fused_ep_unroll_ptrs_hp
    addi sp, sp, -128
    sd s0, 0(sp)
    sd s1, 8(sp)
    sd s2, 16(sp)
    sd s3, 24(sp)
    sd s4, 32(sp)
    sd s5, 40(sp)
    sd s6, 48(sp)
    sd s7, 56(sp)
    sd s8, 64(sp)
    sd s9, 72(sp)
    sd s10, 80(sp)
    sd s11, 88(sp)
    sd a1, 96(sp)
    sd a2, 104(sp)
    mv s0, a0
    mv s6, a3
    mv s8, a4
    li s11, 8192
    li t3, 15360
    li a5, 4096
    fmv.h fa4, fa1
    fmv.h fa5, fa0
    li a0, 32
    li a7, 16
    li t4, 16
    li s10, 49
p2b_m16n32_official_shortk_biaspre_hp_M_LOOP:
    ld s5, 96(sp)
    ld s7, 104(sp)
    li s9, 16
p2b_m16n32_official_shortk_biaspre_hp_N_LOOP:
    mv a3, s7
    mv t1, s6
    mv t5, s8
	vsetvli            t0, zero, e32, m8, tu, mu       
	vxor.vv            v16, v16, v16                           
	vxor.vv            v24, v24, v24                           
	vsetvli            t0, zero, e16, m1               
	addi               a1, s0, 0                        
	addi               a2, s0, 8*8*2                    
	addi               s1, s5, 0                        
	addi               s2, s5, 8*8*2                    
	addi               s3, s5, 8*8*4                    
	addi               s4, s5, 8*8*6                    
	vle16.v            v0, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v1, (a2)                            
	addi               a2, a2, 16*8*2                  
	vle16.v            v2, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v3, (a2)                            
	addi               a2, a2, 16*8*2                  
	vle16.v            v4, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v5, (a2)                            
	addi               a2, a2, 16*8*2                  
	vle16.v            v8, (s1)                            
	addi               s1, s1, 32*8*2                  
	vle16.v            v9, (s2)                            
	addi               s2, s2, 32*8*2                  
	vle16.v            v10, (s3)                           
	addi               s3, s3, 32*8*2                  
	vle16.v            v11, (s4)                           
	addi               s4, s4, 32*8*2                  
	vle16.v            v12, (s1)                           
	addi               s1, s1, 32*8*2                  
	vle16.v            v13, (s2)                           
	addi               s2, s2, 32*8*2                  
	vle16.v            v14, (s3)                           
	addi               s3, s3, 32*8*2                  
	vle16.v            v6, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v7, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v0, v8                             
	vle16.v            v15, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v1, v8                             
	smt.vfwmadot       v18, v0, v9                             
	vle16.v            v8, (s1)                            
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v1, v9                             
	smt.vfwmadot       v20, v0, v10                            
	vle16.v            v9, (s2)                            
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v1, v10                            
	smt.vfwmadot       v22, v0, v11                            
	vle16.v            v10, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v1, v11                            
	vle16.v            v0, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v1, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v2, v12                            
	vle16.v            v11, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v3, v12                            
	smt.vfwmadot       v18, v2, v13                            
	vle16.v            v12, (s1)                           
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v3, v13                            
	smt.vfwmadot       v20, v2, v14                            
	vle16.v            v13, (s2)                           
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v3, v14                            
	smt.vfwmadot       v22, v2, v15                            
	vle16.v            v14, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v3, v15                            
	vle16.v            v2, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v3, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v4, v8                             
	vle16.v            v15, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v5, v8                             
	smt.vfwmadot       v18, v4, v9                             
	vle16.v            v8, (s1)                            
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v5, v9                             
	smt.vfwmadot       v20, v4, v10                            
	vle16.v            v9, (s2)                            
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v5, v10                            
	smt.vfwmadot       v22, v4, v11                            
	vle16.v            v10, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v5, v11                            
	vle16.v            v4, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v5, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v6, v12                            
	vle16.v            v11, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v7, v12                            
	smt.vfwmadot       v18, v6, v13                            
	vle16.v            v12, (s1)                           
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v7, v13                            
	smt.vfwmadot       v20, v6, v14                            
	vle16.v            v13, (s2)                           
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v7, v14                            
	smt.vfwmadot       v22, v6, v15                            
	vle16.v            v14, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v7, v15                            
	vle16.v            v6, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v7, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v0, v8                             
	vle16.v            v15, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v1, v8                             
	smt.vfwmadot       v18, v0, v9                             
	vle16.v            v8, (s1)                            
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v1, v9                             
	smt.vfwmadot       v20, v0, v10                            
	vle16.v            v9, (s2)                            
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v1, v10                            
	smt.vfwmadot       v22, v0, v11                            
	vle16.v            v10, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v1, v11                            
	vle16.v            v0, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v1, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v2, v12                            
	vle16.v            v11, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v3, v12                            
	smt.vfwmadot       v18, v2, v13                            
	vle16.v            v12, (s1)                           
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v3, v13                            
	smt.vfwmadot       v20, v2, v14                            
	vle16.v            v13, (s2)                           
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v3, v14                            
	smt.vfwmadot       v22, v2, v15                            
	vle16.v            v14, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v3, v15                            
	vle16.v            v2, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v3, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v4, v8                             
	vle16.v            v15, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v5, v8                             
	smt.vfwmadot       v18, v4, v9                             
	vle16.v            v8, (s1)                            
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v5, v9                             
	smt.vfwmadot       v20, v4, v10                            
	vle16.v            v9, (s2)                            
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v5, v10                            
	smt.vfwmadot       v22, v4, v11                            
	vle16.v            v10, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v5, v11                            
	vle16.v            v4, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v5, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v6, v12                            
	vle16.v            v11, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v7, v12                            
	smt.vfwmadot       v18, v6, v13                            
	vle16.v            v12, (s1)                           
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v7, v13                            
	smt.vfwmadot       v20, v6, v14                            
	vle16.v            v13, (s2)                           
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v7, v14                            
	smt.vfwmadot       v22, v6, v15                            
	vle16.v            v14, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v7, v15                            
	vle16.v            v6, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v7, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v0, v8                             
	vle16.v            v15, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v1, v8                             
	smt.vfwmadot       v18, v0, v9                             
	vle16.v            v8, (s1)                            
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v1, v9                             
	smt.vfwmadot       v20, v0, v10                            
	vle16.v            v9, (s2)                            
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v1, v10                            
	smt.vfwmadot       v22, v0, v11                            
	vle16.v            v10, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v1, v11                            
	vle16.v            v0, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v1, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v2, v12                            
	vle16.v            v11, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v3, v12                            
	smt.vfwmadot       v18, v2, v13                            
	vle16.v            v12, (s1)                           
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v3, v13                            
	smt.vfwmadot       v20, v2, v14                            
	vle16.v            v13, (s2)                           
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v3, v14                            
	smt.vfwmadot       v22, v2, v15                            
	vle16.v            v14, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v3, v15                            
	vle16.v            v2, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v3, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v4, v8                             
	vle16.v            v15, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v5, v8                             
	smt.vfwmadot       v18, v4, v9                             
	vle16.v            v8, (s1)                            
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v5, v9                             
	smt.vfwmadot       v20, v4, v10                            
	vle16.v            v9, (s2)                            
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v5, v10                            
	smt.vfwmadot       v22, v4, v11                            
	vle16.v            v10, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v5, v11                            
	vle16.v            v4, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v5, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v6, v12                            
	vle16.v            v11, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v7, v12                            
	smt.vfwmadot       v18, v6, v13                            
	vle16.v            v12, (s1)                           
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v7, v13                            
	smt.vfwmadot       v20, v6, v14                            
	vle16.v            v13, (s2)                           
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v7, v14                            
	smt.vfwmadot       v22, v6, v15                            
	vle16.v            v14, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v7, v15                            
	vle16.v            v6, (a1)                            
	addi               a1, a1, 16*8*2                  
	vle16.v            v7, (a2)                            
	addi               a2, a2, 16*8*2                  
	smt.vfwmadot       v16, v0, v8                             
	vle16.v            v15, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v1, v8                             
	smt.vfwmadot       v18, v0, v9                             
	vle16.v            v8, (s1)                            
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v1, v9                             
	smt.vfwmadot       v20, v0, v10                            
	vle16.v            v9, (s2)                            
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v1, v10                            
	smt.vfwmadot       v22, v0, v11                            
	vle16.v            v10, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v1, v11                            
	smt.vfwmadot       v16, v2, v12                            
	vle16.v            v11, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v3, v12                            
	smt.vfwmadot       v18, v2, v13                            
	vle16.v            v12, (s1)                           
	addi               s1, s1, 32*8*2                  
	smt.vfwmadot       v26, v3, v13                            
	smt.vfwmadot       v20, v2, v14                            
	vle16.v            v13, (s2)                           
	addi               s2, s2, 32*8*2                  
	smt.vfwmadot       v28, v3, v14                            
	smt.vfwmadot       v22, v2, v15                            
	vle16.v            v14, (s3)                           
	addi               s3, s3, 32*8*2                  
	smt.vfwmadot       v30, v3, v15                            
	smt.vfwmadot       v16, v4, v8                             
	vle16.v            v15, (s4)                           
	addi               s4, s4, 32*8*2                  
	smt.vfwmadot       v24, v5, v8                             
	smt.vfwmadot       v18, v4, v9                             
	smt.vfwmadot       v26, v5, v9                             
	smt.vfwmadot       v20, v4, v10                            
	smt.vfwmadot       v28, v5, v10                            
	smt.vfwmadot       v22, v4, v11                            
	smt.vfwmadot       v30, v5, v11                            
	smt.vfwmadot       v16, v6, v12                            
	smt.vfwmadot       v24, v7, v12                            
	smt.vfwmadot       v18, v6, v13                            
	smt.vfwmadot       v26, v7, v13                            
	smt.vfwmadot       v20, v6, v14                            
	smt.vfwmadot       v28, v7, v14                            
	smt.vfwmadot       v22, v6, v15                            
	smt.vfwmadot       v30, v7, v15                            
	EXP_HP_POST_PROCESS1364:                                            
	vsetvli            t0, zero, e32, m1               
	smt.vpack.vv       v0, v16, v18, 2                         
	smt.vpack.vv       v2, v20, v22, 2                         
	smt.vpack.vv       v4, v17, v19, 2                         
	smt.vpack.vv       v6, v21, v23, 2                         
	smt.vpack.vv       v8, v24, v26, 2                         
	smt.vpack.vv       v10, v28, v30, 2                        
	smt.vpack.vv       v12, v25, v27, 2                        
	smt.vpack.vv       v14, v29, v31, 2                        
	smt.vpack.vv       v16, v0, v2, 3                          
	smt.vpack.vv       v18, v1, v3, 3                          
	smt.vpack.vv       v20, v4, v6, 3                          
	smt.vpack.vv       v22, v5, v7, 3                          
	smt.vpack.vv       v24, v8, v10, 3                         
	smt.vpack.vv       v26, v9, v11, 3                         
	smt.vpack.vv       v28, v12, v14, 3                        
	smt.vpack.vv       v30, v13, v15, 3                        
	vle16.v            v0, (a3)
	vsetvli            t0, a0, e16, mf2             
	vfncvt.f.f.w       v16, v16                                
	vfncvt.f.f.w       v17, v17                                
	vfncvt.f.f.w       v18, v18                                
	vfncvt.f.f.w       v19, v19                                
	vfncvt.f.f.w       v20, v20                                
	vfncvt.f.f.w       v21, v21                                
	vfncvt.f.f.w       v22, v22                                
	vfncvt.f.f.w       v23, v23                                
	vfncvt.f.f.w       v24, v24                                
	vfncvt.f.f.w       v25, v25                                
	vfncvt.f.f.w       v26, v26                                
	vfncvt.f.f.w       v27, v27                                
	vfncvt.f.f.w       v28, v28                                
	vfncvt.f.f.w       v29, v29                                
	vfncvt.f.f.w       v30, v30                                
	vfncvt.f.f.w       v31, v31                                
	beq                a3, zero, MINMAX1364                
	vfadd.vv           v16, v16, v0                            
	vfadd.vv           v17, v17, v0                            
	vfadd.vv           v18, v18, v0                            
	vfadd.vv           v19, v19, v0                            
	vfadd.vv           v20, v20, v0                            
	vfadd.vv           v21, v21, v0                            
	vfadd.vv           v22, v22, v0                            
	vfadd.vv           v23, v23, v0                            
	vfadd.vv           v24, v24, v0                            
	vfadd.vv           v25, v25, v0                            
	vfadd.vv           v26, v26, v0                            
	vfadd.vv           v27, v27, v0                            
	vfadd.vv           v28, v28, v0                            
	vfadd.vv           v29, v29, v0                            
	vfadd.vv           v30, v30, v0                            
	vfadd.vv           v31, v31, v0                            
	MINMAX1364:                                                  
	vfmin.vf           v16, v16, fa4                       
	vfmin.vf           v17, v17, fa4                       
	vfmin.vf           v18, v18, fa4                       
	vfmin.vf           v19, v19, fa4                       
	vfmin.vf           v20, v20, fa4                       
	vfmin.vf           v21, v21, fa4                       
	vfmin.vf           v22, v22, fa4                       
	vfmin.vf           v23, v23, fa4                       
	vfmin.vf           v24, v24, fa4                       
	vfmin.vf           v25, v25, fa4                       
	vfmin.vf           v26, v26, fa4                       
	vfmin.vf           v27, v27, fa4                       
	vfmin.vf           v28, v28, fa4                       
	vfmin.vf           v29, v29, fa4                       
	vfmin.vf           v30, v30, fa4                       
	vfmin.vf           v31, v31, fa4                       
	vfmax.vf           v16, v16, fa5                       
	vfmax.vf           v17, v17, fa5                       
	vfmax.vf           v18, v18, fa5                       
	vfmax.vf           v19, v19, fa5                       
	vfmax.vf           v20, v20, fa5                       
	vfmax.vf           v21, v21, fa5                       
	vfmax.vf           v22, v22, fa5                       
	vfmax.vf           v23, v23, fa5                       
	vfmax.vf           v24, v24, fa5                       
	vfmax.vf           v25, v25, fa5                       
	vfmax.vf           v26, v26, fa5                       
	vfmax.vf           v27, v27, fa5                       
	vfmax.vf           v28, v28, fa5                       
	vfmax.vf           v29, v29, fa5                       
	vfmax.vf           v30, v30, fa5                       
	vfmax.vf           v31, v31, fa5                       
	vse16.v            v16, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v17, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v18, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v19, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v20, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v21, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v22, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v23, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v24, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v25, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v26, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v27, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v28, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v29, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v30, (t1)                            
	add                t1, t1, t5                    
	vse16.v            v31, (t1)                            
    addi s6, s6, 64
    add s5, s5, s11
    addi s7, s7, 64
    addi s9, s9, -1
    bnez s9, p2b_m16n32_official_shortk_biaspre_hp_N_LOOP
    add s6, s6, t3
    add s0, s0, a5
    addi s10, s10, -1
    bnez s10, p2b_m16n32_official_shortk_biaspre_hp_M_LOOP
    ld s0, 0(sp)
    ld s1, 8(sp)
    ld s2, 16(sp)
    ld s3, 24(sp)
    ld s4, 32(sp)
    ld s5, 40(sp)
    ld s6, 48(sp)
    ld s7, 56(sp)
    ld s8, 64(sp)
    ld s9, 72(sp)
    ld s10, 80(sp)
    ld s11, 88(sp)
    addi sp, sp, 128
    ret
    .size p2b_m16n32_official_shortk_biaspre_hp, .-p2b_m16n32_official_shortk_biaspre_hp
