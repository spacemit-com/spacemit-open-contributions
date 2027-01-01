from pathlib import Path
import difflib
root=Path(__file__).resolve().parent
name='src/ime2/inner-kernel/spe_mmt4d_quantize_x8x8_inner_kernel.h'
old=(root.parent/'build/src-v72'/name).read_text()
i=old.index('    __asm__ volatile',old.index('void _spe_mmt4d_quantize_s8s8f32_m16n32k16_dq_col_row_sum_bias_clip'))
new=old[:i]+r'''    // Pack before dequantization so short tails only process live rows.
    if (mr <= 4) {
        __asm__ volatile(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_PREPROCESS
                         MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM
                         MMT4D_QUANTIZE_X8X8_POSTPACK_I32_LAYOUT_M16N32
                         "vsetvli t0, %[nr], e32, m1, ta, ma\n\t"
                         "vle32.v v0, (%[scale])\n\t"
                         "beqz %[bias], 1f\n\t"
                         "vle32.v v1, (%[bias])\n\t1:\n\t"
                         ".irp v, v16,v17,v18,v19\n\t"
                         "vfcvt.f.x.v \\v, \\v\n\t"
                         "vfmul.vv \\v, v0, \\v\n\t"
                         "beqz %[bias], 2f\n\t"
                         "vfadd.vv \\v, v1, \\v\n\t2:\n\t"
                         "vfmax.vf \\v, \\v, %[min_f]\n\t"
                         "vfmin.vf \\v, \\v, %[max_f]\n\t"
                         "vse32.v \\v, (%[out])\n\t"
                         "add %[out], %[out], %[os0]\n\t"
                         "addi %[mr], %[mr], -1\n\t"
                         "beqz %[mr], 3f\n\t"
                         ".endr\n\t3:\n\t"
                         : [mr] "+&r"(mr), [out] "+&r"(out)
                         : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [scale] "r"(scale), [os0] "r"(out_stride),
                           [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum), [min_f] "f"(min_f),
                           [max_f] "f"(max_f), [nr] "r"(nr)
                         : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
                           "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
                           "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
        return;
    }
'''+old[i:]
(root/'c2.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+name,'b/'+name)))
(root/Path(name).name).write_text(new)
