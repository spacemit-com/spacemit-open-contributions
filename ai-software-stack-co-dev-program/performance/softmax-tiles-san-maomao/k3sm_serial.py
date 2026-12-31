"""A second implementation: one program loops over up to R actual rows."""
import triton
import triton.language as tl
from k3sm_kernels import by_row


@triton.jit
def by_tile(X, Y, N, C, W: tl.constexpr, R: tl.constexpr):
    start = tl.program_id(0) * R
    stop = tl.minimum(start + R, N)
    j = tl.arange(0, W)
    valid = j < C
    for i in range(start, stop):
        offset = i * C + j
        x = tl.load(X + offset, mask=valid, other=-float("inf")).to(tl.float32)
        e = tl.exp(x - tl.max(x, axis=0))
        tl.store(Y + offset, e / tl.sum(e, axis=0), mask=valid)
