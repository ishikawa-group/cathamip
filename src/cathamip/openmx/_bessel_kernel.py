"""Evaluate spherical Bessel functions for OpenMX two-center integrals in double
precision, batched over wavenumbers.
"""

from math import prod

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["n", "order"])
def _bessel(
    x_ptr,
    output,
    n,
    order,
    denominators: tl.constexpr,
    block: tl.constexpr,
):
    ix = tl.program_id(0) * block + tl.arange(0, block)
    x = tl.load(x_ptr + ix, ix < n, other=0.0)
    safe = tl.maximum(x, 1e-100)
    prev = tl.where(x == 0, 1.0, libdevice.sin(x) / safe)
    tl.store(output + ix, prev, ix < n)
    current = (prev - libdevice.cos(x)) / safe
    for ell in tl.static_range(1, len(denominators)):
        if ell > order:
            return
        t = tl.minimum(x, ell + 0.5)
        u = -(t * t)
        series = tl.full((block,), 1.0, tl.float64)
        for k in tl.static_range(22, 0, -1):
            series = 1.0 + u * series / (2 * k * (2 * ell + 2 * k + 1))
        current = tl.where(
            x < ell + 0.5,
            libdevice.pow(t, tl.full((block,), ell, tl.float64))
            / denominators[ell]
            * series,
            current,
        )
        tl.store(output + ell * n + ix, current, ix < n)
        prev, current = current, (2 * ell + 1) * current / safe - prev


def evaluate(x, order):
    # Use one unrolled kernel for the orders needed by s through f PAOs.
    # The largest neutral projection couples l = 3 to l = 3 + 6.
    highest = max(order, 12)
    values = x.new_empty((order + 1, *x.shape))
    if x.numel():
        _bessel[(triton.cdiv(x.numel(), 128),)](
            x.contiguous(),
            values,
            x.numel(),
            order,
            tuple(prod(range(1, 2 * ell + 2, 2)) for ell in range(highest + 1)),
            128,
            enable_fp_fusion=False,
        )
    return list(values.unbind())
