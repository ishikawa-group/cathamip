"""FP32 edge-wise radial scaling y[e,r,c] = x[e,r,c]*w[e,c]."""

import torch
import triton
import triton.language as tl


@triton.jit
def _radial(
    X,
    W,
    G,
    OUT,
    DW,
    E,
    XS: tl.constexpr,
    WS: tl.constexpr,
    GS: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One lane per (edge, channel); the two signs of m share one radial factor.
    ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    e = ids // K
    c = ids % K
    valid = e < E
    w = tl.load(W + e * WS[0] + c * WS[1], valid, 0)
    dw = tl.full((BLOCK,), 0, tl.float32)
    for r in tl.static_range(R):
        x = tl.load(X + e * XS[0] + r * XS[1] + c * XS[2], valid, 0)
        at = e * (R * K) + r * K + c
        if MODE == 0:
            tl.store(OUT + at, x * w, valid)
        else:
            g = tl.load(G + e * GS[0] + r * GS[1] + c * GS[2], valid, 0)
            tl.store(OUT + at, g * w, valid)
            dw += g * x
    if MODE > 0:
        tl.store(DW + ids, dw, valid)


def run_kernel(x, w, mode, g=None):
    e, r, k = x.shape
    assert x.is_cuda and x.dtype == w.dtype == torch.float32 and r in (1, 2)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    dw = torch.empty_like(w, memory_format=torch.contiguous_format) if mode else None
    if e:
        with torch.cuda.device(x.device):
            _radial[(triton.cdiv(e * k, 512),)](
                x,
                w,
                g,
                out,
                dw,
                e,
                x.stride(),
                w.stride(),
                g.stride() if g is not None else (0, 0, 0),
                r,
                k,
                mode,
                512,
                enable_fp_fusion=False,
            )
    return out, dw


class _Radial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return run_kernel(x, w, 0)[0]

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        # Record the derivative itself for force and stress losses.
        if torch.is_grad_enabled():
            return g * w.unsqueeze(1), (g * x).sum(dim=1)
        return run_kernel(x, w, 1, g)


def product(x, w):
    return _Radial.apply(x, w)
