"""Sum contributions from all translations in lexicographic order for each atom pair's
PAO tile.
"""

import numpy as np
import torch
import triton
import triton.language as tl

_TILE = 64


def pack_pairs(i, j, image, offset, widths, cols, starts, values):
    order = np.lexsort((image, j, i))
    first = np.r_[
        0, 1 + np.flatnonzero((np.diff(i[order]) != 0) | (np.diff(j[order]) != 0))
    ]
    edges = order[first]
    counts = (widths[edges] + _TILE - 1) // _TILE
    pair = np.repeat(np.arange(len(edges)), counts)
    tile_start = (
        np.arange(len(pair)) - np.repeat(counts.cumsum() - counts, counts)
    ) * _TILE
    edge = edges[pair]
    tiles = np.column_stack(
        (
            first[pair],
            np.r_[first[1:], len(order)][pair],
            offset[i[edge]] * offset[-1] + offset[j[edge]],
            cols[edge],
            widths[edge],
            tile_start,
        )
    )
    terms = np.column_stack((image[order], starts[order]))
    return (
        torch.as_tensor(tiles, device=values.device),
        torch.as_tensor(terms, device=values.device),
        values,
    )


@triton.jit(do_not_specialize=["n", "shifts", "entries", "channels", "tile_count"])
def _sum(
    phase,
    output,
    tiles,
    terms,
    values,
    n,
    shifts,
    entries,
    channels,
    tile_count,
    COMPLEX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Include k in the one-dimensional grid to stay within CUDA's y-axis limit even for large
    # explicit batches.
    pid = tl.program_id(0)
    tile = tiles + 6 * (pid % tile_count)
    matrix = pid // tile_count
    k, channel = matrix // channels, matrix % channels
    first, end = tl.load(tile), tl.load(tile + 1)
    base, cols, width = tl.load(tile + 2), tl.load(tile + 3), tl.load(tile + 4)
    lane = tl.load(tile + 5) + tl.arange(0, BLOCK)
    mask = lane < width
    re = tl.full((BLOCK,), 0, tl.float64)
    im = tl.full((BLOCK,), 0, tl.float64)
    for term in range(first, end):
        t = tl.load(terms + 2 * term)
        src = tl.load(terms + 2 * term + 1)
        v = tl.load(values + channel.to(tl.int64) * entries + src + lane, mask, other=0)
        p = k.to(tl.int64) * shifts + t
        if COMPLEX:
            re += tl.load(phase + 2 * p) * v
            im += tl.load(phase + 2 * p + 1) * v
        else:
            re += tl.load(phase + p) * v
    dst = (
        (k.to(tl.int64) * channels + channel) * n * n
        + base
        + (lane // cols) * n
        + lane % cols
    )
    if COMPLEX:
        tl.store(output + 2 * dst, re, mask)
        tl.store(output + 2 * dst + 1, im, mask)
    else:
        tl.store(output + dst, re, mask)


def sum_pairs(phase, h, n, tiles, terms, values):
    complex_phase = phase.is_complex()
    _sum[(len(tiles) * len(phase) * len(values),)](
        torch.view_as_real(phase.contiguous()) if complex_phase else phase.contiguous(),
        torch.view_as_real(h) if complex_phase else h,
        tiles,
        terms,
        values,
        n,
        phase.shape[1],
        values.shape[1],
        len(values),
        len(tiles),
        complex_phase,
        _TILE,
        enable_fp_fusion=False,
    )
