"""Check the truncated edge rotations against the full block-diagonal matrix."""

import pytest
import torch
from e3nn import o3

from cathamip.model.layers import EdgeFrame, m_major_layout


def dense_rotation(frame, vectors):
    rotated = torch.einsum("eij,kj->eki", frame.rotation(vectors), frame.points)
    size = (frame.lmax + 1) ** 2
    full = vectors.new_zeros(len(vectors), size, size)
    for degree in range(frame.lmax + 1):
        samples = o3.spherical_harmonics(
            degree, rotated, normalize=False, normalization="component"
        )
        span = slice(degree**2, (degree + 1) ** 2)
        full[:, span, span] = torch.einsum(
            "mk,ekn->enm", getattr(frame, f"pinv_{degree}"), samples
        )
    order, _ = m_major_layout(frame.lmax, frame.mmax)
    return full[:, order]


@pytest.mark.parametrize("lmax,mmax", [(2, 0), (3, 3), (6, 2), (6, 4)])
def test_edge_frame_values_and_derivatives(lmax, mmax):
    frame = EdgeFrame(lmax, mmax).double()
    vectors = torch.tensor(
        [[0, 1, 0], [0, -1, 0], [1, 0.3, 0], [-0.4, 0.8, 0.5], [0.2, 0.1, -0.5]],
        dtype=torch.float64,
        requires_grad=True,
    )
    w, wi = frame(vectors)
    expected = dense_rotation(frame, vectors)
    torch.testing.assert_close(w, expected, rtol=0, atol=1e-14)
    torch.testing.assert_close(wi, expected.mT, rtol=0, atol=1e-14)

    # A nonuniform projection exercises the derivatives of all retained rows.
    weights = torch.arange(w.numel(), dtype=w.dtype).cos().reshape_as(w)

    def derivatives(x):
        grad = torch.autograd.grad(x, vectors, weights, create_graph=True)[0]
        return grad, torch.autograd.grad(grad.sum(), vectors)[0]

    torch.testing.assert_close(
        derivatives(w), derivatives(expected), rtol=1e-12, atol=1e-11
    )
    empty, inverse = frame(vectors[:0])
    assert empty.shape == w[:0].shape
    assert inverse.shape == wi[:0].shape


def test_edge_frame_preserves_input_dtype_under_autocast():
    vectors = torch.tensor([[0.5, 0.1, -0.3]])
    frame = EdgeFrame(2, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        w, wi = frame(vectors)
    assert w.dtype == wi.dtype == vectors.dtype
