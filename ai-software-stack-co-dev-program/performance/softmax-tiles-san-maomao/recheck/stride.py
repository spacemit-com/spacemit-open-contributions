"""Single-launch FP32 softmax. Each program owns a residue class of rows."""
import triton
import triton.language as tl


@triton.jit
def cyclic(X, Y, N, C, W: tl.constexpr):
    p = tl.program_id(0)
    step = tl.num_programs(0)
    j = tl.arange(0, W)
    valid = j < C
    for i in range(p, N, step):
        offset = i * C + j
        v = tl.load(X + offset, mask=valid, other=-float("inf")).to(tl.float32)
        e = tl.exp(v - tl.max(v, axis=0))
        tl.store(Y + offset, e / tl.sum(e, axis=0), mask=valid)
