"""Apply indexed sigmoid weights to angular rows without expanding them."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate(
    X,
    W,
    G,
    Y,
    DW,
    E,
    XS: tl.constexpr,
    WS: tl.constexpr,
    GS: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    e = ids // C
    c = ids % C
    ok = e < E
    for d in tl.static_range(D):
        w = tl.load(W + e * WS[0] + d * WS[1] + c * WS[2], ok, 0)
        acc = tl.full((BLOCK,), 0, tl.float32)
        for r in tl.static_range(N):
            if GROUP[r] == d:
                x = tl.load(X + e * XS[0] + r * XS[1] + c * XS[2], ok, 0)
                at = (e * N + r) * C + c
                if MODE == 0:
                    tl.store(Y + at, x * w, ok)
                else:
                    g = tl.load(G + e * GS[0] + r * GS[1] + c * GS[2], ok, 0)
                    tl.store(Y + at, g * w, ok)
                    acc += g * x
        if MODE > 0:
            tl.store(DW + (e * D + d) * C + c, acc, ok)


def launch(x, w, groups, mode, g=None):
    e, n, c = x.shape
    assert x.is_cuda and x.dtype == w.dtype == torch.float32 and n == len(groups)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    dw = torch.empty_like(w, memory_format=torch.contiguous_format) if mode else None
    zero = (0, 0, 0)
    if e:
        with torch.cuda.device(x.device):
            _gate[(triton.cdiv(e * c, 256),)](
                x,
                w,
                g,
                out,
                dw,
                e,
                x.stride(),
                w.stride(),
                g.stride() if g is not None else zero,
                groups,
                w.size(1),
                n,
                c,
                mode,
                256,
                enable_fp_fusion=False,
            )
    return out, dw


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, groups, index):
        ctx.groups = groups
        ctx.save_for_backward(x, w, index)
        return launch(x, w, groups, 0)[0]

    @staticmethod
    def backward(ctx, g):
        x, w, index = ctx.saved_tensors
        # Record the derivative itself for force and stress losses.
        if torch.is_grad_enabled():
            dx = g * w.index_select(1, index)
            dw = torch.zeros_like(w).index_add(1, index, g * x)
            return dx, dw, None, None
        dx, dw = launch(x, w, ctx.groups, 1, g)
        return dx, dw, None, None


def product(x, w, groups, index):
    return _Gate.apply(x, w, groups, index)
