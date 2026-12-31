"""FP32 row-softmax implementations for SpacemiT's SpineTriton CPU backend.

All kernels receive compact row-major buffers, positive sizes and finite logits.
Shapes in this experiment fit a single tile along the column axis.
"""
import triton
import triton.language as tl


@triton.jit
def by_row(X, Y, N, C, W: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, W)
    valid = j < C
    offset = i * C + j
    logits = tl.load(X + offset, mask=valid, other=-float("inf")).to(tl.float32)
    expval = tl.exp(logits - tl.max(logits, axis=0))
    out = expval / tl.sum(expval, axis=0)
    tl.store(Y + offset, out, mask=valid)


@triton.jit
def by_tile(X, Y, N, C, W: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0) * R + tl.arange(0, R)
    j = tl.arange(0, W)
    offset = i[:, None] * C + j[None, :]
    # The final group can have 1 to R-1 live rows. For padded rows, insert
    # a finite dummy logit instead of computing -inf minus -inf.
    valid = (i[:, None] < N) & (j[None, :] < C)
    x = tl.load(X + offset, mask=valid, other=-float("inf")).to(tl.float32)
    logits = tl.where(i[:, None] < N, x, 0.0)
    top = tl.max(logits, axis=1)
    expval = tl.exp(logits - top[:, None])
    norm = tl.sum(expval, axis=1)
    tl.store(Y + offset, expval / norm[:, None], mask=valid)
