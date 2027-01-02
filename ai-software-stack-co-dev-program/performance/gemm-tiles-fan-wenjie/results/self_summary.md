# Self-written benchmark summary (auto-generated from raw logs)

- log files: session_1.log, session_2.log, session_3.log
- timing rows: 846, verify rows: 180
- verify status counts: {'PASS': 162, 'WARN': 18}
- fp16 shape x epilogue combos covered: 8/8
- fp32 shape combos covered: 26/26
- aggregate = median over all raw TIMING samples of the variant (3 sessions x 3 rounds = 9 samples; 8x8x128 fp16 variants with 2048 iters each sample).
- GOPS = 2*M*N*K / per_call_ns. Pack and TCM copy are outside the timer (pack_timed=0, tcm_copy_timed=0).

## fp32 dispatch

`DISPATCH group=fp32 backend=official_rvv_interface vector_info=128 registered_vector_bytes=32 rvv_factory_empty=1 scalar_factory_nonempty=1 chosen_nonempty=1 actual_path=scalar_fallback`

## fp16 (official macro-tile 16x32x8)

| M | N | K | epilogue | official_scalar ns | official_scalar GOPS | official_ime2 ns | official_ime2 GOPS | self_m16n32_b_prefetch ns | self_m16n32_b_prefetch GOPS | self_m16n32_b_pair ns | self_m16n32_b_pair GOPS | self_m8n8_atom ns | self_m8n8_atom GOPS | self_m16n32_shortk_tcm ns | self_m16n32_shortk_tcm GOPS | best self speedup vs ime2 |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | 24146.342 | 0.68 | 783.691 | 20.91 | 459.941 | 35.62 | 480.448 | 34.10 | 197.693 | 82.88 | 460.165 | 35.60 | 3.964 self_m8n8_atom |
| 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | 24198.995 | 0.68 | 1202.189 | 13.63 | 568.319 | 28.83 | 498.393 | 32.87 | 223.490 | 73.31 | 575.378 | 28.48 | 5.379 self_m8n8_atom |
| 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | 585342251 | 0.18 | 554458.000 | 185.33 | 539125.000 | 190.61 | 541333.000 | 189.83 |  |  | 553834.000 | 185.54 | 1.028 self_m16n32_b_prefetch |
| 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | 585711250 | 0.18 | 550125.000 | 186.79 | 546875.000 | 187.90 | 297917.000 | 344.93 |  |  | 283167.000 | 362.90 | 1.943 self_m16n32_shortk_tcm |
| 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | 192611750 | 0.32 | 399083.000 | 153.71 | 179000.000 | 342.69 | 153500.000 | 399.62 |  |  | 172917.000 | 354.75 | 2.600 self_m16n32_b_pair |
| 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | 191213125 | 0.32 | 402292.000 | 152.48 | 184708.000 | 332.10 | 146125.000 | 419.79 |  |  | 169917.000 | 361.01 | 2.753 self_m16n32_b_pair |
| 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | 138073125 | 0.35 | 453375.000 | 106.39 | 213375.000 | 226.06 | 185000.000 | 260.73 |  |  | 202833.000 | 237.80 | 2.451 self_m16n32_b_pair |
| 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | 141910500 | 0.34 | 468334.000 | 102.99 | 194584.000 | 247.89 | 199750.000 | 241.47 |  |  | 216125.000 | 223.18 | 2.407 self_m16n32_b_prefetch |

## fp32 (official macro-tile 8x16x8, official interface executes scalar/fallback path on K3)

| M | N | K | official interface (scalar/fallback) ns | official GOPS | self_fp32 path | self ns | self GOPS | self speedup vs official-fallback |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 8 | 16 | 128 | 122675.781 | 0.267111 | f32s_small | 1800.125 | 18.203180 | 68.148x |
| 8 | 16 | 256 | 243441.406 | 0.269206 | f32s_small | 3669.250 | 17.860871 | 66.346x |
| 8 | 16 | 384 | 446554.688 | 0.220139 | f32s_small | 5330.750 | 18.440932 | 83.770x |
| 8 | 16 | 512 | 561010.438 | 0.233636 | f32s_small | 7325.500 | 17.892567 | 76.583x |
| 8 | 128 | 128 | 981890.625 | 0.266979 | lm2c_blocked | 7375.000 | 35.544949 | 133.138x |
| 8 | 256 | 128 | 1965792 | 0.266706 | lm2c_blocked | 14739.500 | 35.570270 | 133.369x |
| 8 | 384 | 128 | 2943646 | 0.267163 | lm2c_blocked | 22333.500 | 35.213110 | 131.804x |
| 8 | 512 | 128 | 3934979 | 0.266476 | lm2c_blocked | 29896.000 | 35.074124 | 131.622x |
| 8 | 640 | 128 | 4914209 | 0.266720 | lm2c_blocked | 37625.000 | 34.836412 | 130.610x |
| 8 | 768 | 128 | 5899833 | 0.266595 | lm2c_blocked | 46750.000 | 33.644150 | 126.200x |
| 8 | 896 | 128 | 6888417 | 0.266390 | lm2c_blocked | 54125.000 | 33.903150 | 127.269x |
| 8 | 1024 | 128 | 7863083 | 0.266709 | lm2c_blocked | 62167.000 | 33.734168 | 126.483x |
| 8 | 64 | 256 | 980166.750 | 0.267448 | lm2c_blocked | 7140.625 | 36.711632 | 137.266x |
| 8 | 128 | 256 | 1958302 | 0.267726 | lm2c_blocked | 14041.750 | 37.337796 | 139.463x |
| 8 | 256 | 256 | 3918292 | 0.267611 | lm2c_blocked | 28208.000 | 37.173001 | 138.907x |
| 8 | 384 | 256 | 5882458 | 0.267382 | lm2c_blocked | 42916.000 | 36.649828 | 137.069x |
| 8 | 512 | 256 | 7852209 | 0.267078 | lm2c_blocked | 57500.000 | 36.472209 | 136.560x |
| 1024 | 1024 | 128 | 1006370584 | 0.266736 | lm2c_blocked | 8093834 | 33.165426 | 124.338x |
| 1024 | 1024 | 256 | 2008548917 | 0.267293 | lm2c_blocked | 15067708 | 35.630563 | 133.302x |
| 1024 | 1024 | 512 | 4704057544 | 0.228259 | lm2c_blocked | 28994792 | 37.032231 | 162.238x |
| 1024 | 1024 | 1024 | 8274013545 | 0.259546 | lm2c_blocked | 57865625 | 37.111561 | 142.987x |
| 512 | 2048 | 128 | 1006781917 | 0.266627 | lm2c_blocked | 7761166 | 34.587001 | 129.720x |
| 512 | 2048 | 256 | 2008628335 | 0.267282 | lm2c_blocked | 14762875 | 36.366284 | 136.059x |
| 512 | 2048 | 512 | 4703248544 | 0.228298 | lm2c_blocked | 28851458 | 37.216207 | 163.016x |
| 512 | 2048 | 1024 | 8617619546 | 0.249197 | lm2c_blocked | 57634500 | 37.260385 | 149.522x |
| 256 | 2048 | 2048 | 8281845504 | 0.259300 | lm2c_blocked | 58198917 | 36.899031 | 142.302x |

## Verification rows

| group | M | N | K | epilogue | variant | path | exact_bits | bad | max_abs | tol | status |
|---|---:|---:|---:|---|---|---|---|---:|---:|---:|---|
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m8n8_atom |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m8n8_atom |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 94208/94208 | 0 | 0 |  | PASS |
| fp32 | 8 | 16 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 9/128 | 0 | 3.81469727e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 16/128 | 0 | 5.7220459e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 384 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 6/128 | 0 | 9.53674316e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 13/128 | 0 | 2.0980835e-05 | 1e-4 | PASS |
| fp32 | 8 | 128 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 640 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 5120/5120 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 768 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 6144/6144 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 896 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 7168/7168 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 8192/8192 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 512/512 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 128 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 256 | 2048 | 2048 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 524288/524288 | 0 | 0 | 1e-4 | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m8n8_atom |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m8n8_atom |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 94208/94208 | 0 | 0 |  | PASS |
| fp32 | 8 | 16 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 9/128 | 0 | 3.81469727e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 16/128 | 0 | 5.7220459e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 384 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 6/128 | 0 | 9.53674316e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 13/128 | 0 | 2.0980835e-05 | 1e-4 | PASS |
| fp32 | 8 | 128 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 640 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 5120/5120 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 768 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 6144/6144 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 896 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 7168/7168 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 8192/8192 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 512/512 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 128 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 256 | 2048 | 2048 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 524288/524288 | 0 | 0 | 1e-4 | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | ADD_BIAS_MINMAXCLIP | self_m8n8_atom |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 8 | 8 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m8n8_atom |  | 64/64 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 401055/401408 | 353 | 0.0078125 |  | WARN |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 784 | 512 | 128 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 401408/401408 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 26532/26624 | 92 | 0.015625 |  | WARN |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 208 | 128 | 1152 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 26624/26624 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | official_scalar |  | 94112/94208 | 96 | 0.0078125 |  | WARN |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_prefetch |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_b_pair |  | 94208/94208 | 0 | 0 |  | PASS |
| fp16 | 1472 | 64 | 256 | HP_ADD_BIAS_MINMAXCLIP | self_m16n32_shortk_tcm |  | 94208/94208 | 0 | 0 |  | PASS |
| fp32 | 8 | 16 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 9/128 | 0 | 3.81469727e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 16/128 | 0 | 5.7220459e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 384 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 6/128 | 0 | 9.53674316e-06 | 1e-4 | PASS |
| fp32 | 8 | 16 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | f32s_small | 13/128 | 0 | 2.0980835e-05 | 1e-4 | PASS |
| fp32 | 8 | 128 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 640 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 5120/5120 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 768 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 6144/6144 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 896 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 7168/7168 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 8192/8192 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 64 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 512/512 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 128 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1024/1024 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 256 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 2048/2048 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 384 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 3072/3072 | 0 | 0 | 1e-4 | PASS |
| fp32 | 8 | 512 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 4096/4096 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 1024 | 1024 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 128 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 256 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 512 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 512 | 2048 | 1024 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 1048576/1048576 | 0 | 0 | 1e-4 | PASS |
| fp32 | 256 | 2048 | 2048 | ADD_BIAS_MINMAXCLIP | self_fp32 | lm2c_blocked | 524288/524288 | 0 | 0 | 1e-4 | PASS |
