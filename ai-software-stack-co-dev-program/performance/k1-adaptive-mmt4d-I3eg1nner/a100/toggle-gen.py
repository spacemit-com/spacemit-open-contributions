"""Generate the C2 kernel in a separate namespace so one binary holds both variants."""
import hashlib
from pathlib import Path
here = Path(__file__).resolve().parent
up = here.parent / 'build/src-v72/src/ime2/spe_mmt4d_quantize_v2.cc'
text = up.read_text()
cut = text.index('spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function_v2(')
kernel = text[:cut].rstrip() + '\n'
assert kernel.count('spekernel::ime2 {') == 1 and kernel.count('"spe_mmt4d_quantize_x8x8_inner_kernel.h"') == 1
kernel = kernel.replace('spekernel::ime2 {', 'spekernel::ime2c2 {')
kernel = kernel.replace('#include "spe_mmt4d_quantize_x8x8_inner_kernel.h"', '#include "spe_mmt4d_quantize_x8x8_inner_kernel_c2.h"')
kernel = '#pragma once\n' + kernel + '\n}  // namespace mlir::speir::spekernel::ime2c2\n'
inner = (here / 'spe_mmt4d_quantize_x8x8_inner_kernel.h').read_text()
assert inner.count('spekernel::ime2 {') == 1 and 'mr <= 4' in inner
inner = inner.replace('spekernel::ime2 {', 'spekernel::ime2c2 {')
(here / 'ime2c2_kernel.h').write_text(kernel)
(here / 'spe_mmt4d_quantize_x8x8_inner_kernel_c2.h').write_text(inner)
for p in (up, here / 'spe_mmt4d_quantize_x8x8_inner_kernel.h', here / 'ime2c2_kernel.h',
          here / 'spe_mmt4d_quantize_x8x8_inner_kernel_c2.h'):
    print(hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(here.parent))
