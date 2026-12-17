"""CUDA kernel that computes small three-center products from the projection tables of
one element pair.
"""

import torch
import triton
import triton.language as tl


# Share a kernel across element pairs with the same projection channels.
@triton.jit(do_not_specialize=["nright", "rows", "cols"])
def _contract(
    left,
    right,
    pairs,
    energy,
    out,
    nright,
    rows,
    cols,
    channels: tl.constexpr,
    width: tl.constexpr,
    neutral: tl.constexpr,
):
    p = tl.program_id(0)
    key = tl.load(pairs + p)
    orbital = tl.program_id(1) * 8 + tl.arange(0, 8)
    c = tl.arange(0, width)
    mask = (orbital[:, None] < rows * cols) & (c[None, :] < channels)
    a = tl.load(
        left
        + ((key // nright) * rows + orbital // cols)[:, None] * channels
        + c[None, :],
        mask,
        other=0.0,
    )
    b = tl.load(
        right
        + ((key % nright) * cols + orbital % cols)[:, None] * channels
        + c[None, :],
        mask,
        other=0.0,
    )
    e = tl.load(energy + c, c < channels, other=0.0)
    if neutral:
        product = (a * b).to(tl.float64) * e[None, :]
    else:
        product = (a * e[None, :]) * b
    tl.store(
        out + p * rows * cols + orbital, tl.sum(product, axis=1), orbital < rows * cols
    )


def products(left, right, pairs, energy, neutral):
    rows, cols = left.shape[1], right.shape[1]
    out = torch.empty((len(pairs), rows, cols), dtype=torch.float64, device=left.device)
    _contract[(len(pairs), triton.cdiv(rows * cols, 8))](
        left.contiguous(),
        right.contiguous(),
        pairs,
        energy,
        out,
        len(right),
        rows,
        cols,
        len(energy),
        triton.next_power_of_2(len(energy)),
        neutral,
        enable_fp_fusion=False,
    )
    return out
