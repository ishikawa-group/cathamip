import sys

import numpy as np
import pytest
import torch


def test_vna_displacement_chunks_preserve_bits(monkeypatch):
    from cathamip.openmx import _two_center as tc

    rng = torch.Generator().manual_seed(7)
    weights = torch.randn(6, dtype=torch.float64, generator=rng)
    basis = {1: weights[:, None]}
    kernels = [torch.randn(3, 6, dtype=weights.dtype, generator=rng) for _ in range(3)]
    inverse = torch.tensor([2, 0, 1, 0, 2])
    angular = [
        torch.randn(len(inverse), 2 * l + 1, dtype=torch.complex128, generator=rng)
        for l in range(3)
    ]
    args = kernels, angular, inverse
    expected = tc.Integral(basis, basis, weights)(*args).float()
    project = tc.Integral(basis, basis, weights, vna_projection=True)
    for limit in (
        2**20,
        2 * 3 * 3 * 8,
        1,
    ):  # All displacements at once, in pairs with a remainder, or one at a time
        monkeypatch.setattr(tc, "_VNA_BLOCK_BYTES", limit)
        actual = project(*args)
        assert actual.dtype == torch.float32
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("neutral", [False, True])
def test_projection_without_triton(monkeypatch, neutral):
    from cathamip.openmx.assembly import accumulate

    # Exercise the CUDA branch with PyTorch CPU operations to check the projector sum without
    # Triton.
    dtype = torch.float32 if neutral else torch.float64
    left = torch.tensor([[[1, 2]], [[3, 4]]], dtype=dtype)
    right = torch.tensor([[[5, 6], [7, 8]]], dtype=dtype)
    weights = torch.tensor([0.5, -1], dtype=torch.float64)
    rows = torch.tensor([0, 1, 0])
    zeros = torch.zeros_like(rows)
    dest = torch.tensor([0, 0, 1])
    result = weights.new_ones(2, 1, 2)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setitem(sys.modules, "triton", None)
    accumulate(left, right, weights, rows, zeros, dest, result, neutral)
    torch.testing.assert_close(
        result, weights.new_tensor([[[-25, -33]], [[-8.5, -11.5]]]), rtol=0, atol=0
    )


def test_openmx_spherical_bessel_near_origin_and_turning_point():
    from scipy.special import spherical_jn

    from cathamip.openmx._two_center import bessel

    x = torch.tensor(np.r_[0.0, np.geomspace(1e-12, 1000, 250), np.arange(15) + 0.5])
    for ell, value in enumerate(bessel(x, 14)):
        np.testing.assert_allclose(
            value, spherical_jn(ell, x.numpy()), atol=4e-15, rtol=0
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shared_cuda_integral_kernels():
    from scipy.special import spherical_jn

    from cathamip.model.fast import triton_available

    if not triton_available("cuda"):
        pytest.skip("requires Triton")
    from cathamip.openmx._bessel_kernel import evaluate
    from cathamip.openmx._projection_kernel import products

    # Alternate orders and table shapes within the same compiled kernels.
    x = np.r_[0.0, np.geomspace(1e-12, 1000, 250), np.arange(15) + 0.5]
    for order in (2, 12, 0, 8, 14):
        values = evaluate(torch.as_tensor(x, device="cuda"), order)
        assert len(values) == order + 1
        for ell, value in enumerate(values):
            np.testing.assert_allclose(
                value.cpu(), spherical_jn(ell, x), atol=1e-14, rtol=0
            )

    energy = torch.arange(1, 12, dtype=torch.float64, device="cuda")
    for neutral in (False, True):
        dtype = torch.float32 if neutral else torch.float64
        for rows, cols, count in [(5, 19, 3), (14, 5, 1), (19, 14, 16)]:
            left = torch.arange(2 * rows * 11, device="cuda", dtype=dtype).view(
                2, rows, 11
            )
            right = torch.arange(count * cols * 11, device="cuda", dtype=dtype).view(
                count, cols, 11
            )
            keys = torch.tensor([0, count, 2 * count - 1], device="cuda")
            actual = products(left, right, keys, energy, neutral)
            expected = (left[keys // count] * energy) @ right[keys % count].double().mT
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_nonlocal_bessel_first_interval_and_short_tables():
    from cathamip.openmx._h0_radial import nonlocal_bessel

    points = torch.tensor([-0.25, 0, 0.25, 1, 3, 3.25], dtype=torch.float64)
    # NLRF_BesselF uses different interpolation points below the lower bound and in the first
    # interval.
    for grid, values, expected in (
        ([0, 1, 2, 3], [2, 7, 4, 9], [-0.5, -14, -3.875, 7, 9, 0]),
        ([0, 1, 1 + 2e-15, 3], [2, 7, 4, 9], [0.75, 7, 7, 7, 9, 0]),
        ([0, 1], [2, 6], [2, 2, 3, 6, 0, 0]),
        ([0], [2], [2, 2, 0, 0, 0, 0]),
    ):
        actual = nonlocal_bessel(
            points.new_tensor(grid), points, points.new_tensor(values)
        )
        torch.testing.assert_close(
            actual, points.new_tensor(expected), atol=1e-14, rtol=0
        )


def test_neighbors_skew_cell_at_cutoff_and_error_precedence():
    from itertools import product

    from cathamip.calculator import Geometry
    from cathamip.openmx.assembly import neighbors
    from cathamip.openmx.topology import BOHR

    # (2, -1, 0) also has length 2 bohr. Place the second atom outside the primary cell.
    cell = np.array([[2, 0, 0], [4, 2, 0], [0, 0, 12]])
    pos = np.array([[0, 0, 0], [4.5, 0, 0]])
    edges, delta = [], []
    for i, j in product(range(2), repeat=2):
        for shift in product(range(-5, 6), range(-2, 3), range(-1, 2)):
            d = pos[j] + shift @ cell - pos[i]
            if d @ d <= 4:
                edges.append((i, j, *shift))
                delta.append(d)
    requested = np.array(edges[::-1])
    record = Geometry(
        np.array([1, 1]),
        pos * BOHR,
        cell * BOHR,
        np.array([True, True, False]),
        requested[:, 0],
        requested[:, 1],
        requested[:, 2:],
    )
    z = torch.tensor(record.z)
    i, j, d, _, _, _, chosen = neighbors(record, z, [1.0, 1.0])
    np.testing.assert_array_equal(np.stack((i, j), axis=1), np.array(edges)[:, :2])
    np.testing.assert_array_equal(d, delta)
    np.testing.assert_array_equal(chosen, np.arange(len(edges))[::-1])

    record.shift[0] = [9, 0, 0]
    with pytest.raises(KeyError, match="missing from the OpenMX neighbor list"):
        neighbors(record, z, [1.0, 1.0])
    record.pbc[1] = False
    with pytest.raises(
        ValueError, match="overlap periodic images along a nonperiodic axis"
    ):
        neighbors(record, z, [1.0, 1.0])
    record.cell[2] = 0
    with pytest.raises(ValueError, match="cell volume must be at least 1e-12 bohr³"):
        neighbors(record, z, [1.0, 1.0])


def test_chunked_nonlocal_and_neutral_sums_keep_center_order(monkeypatch):
    from cathamip.openmx import assembly

    # The first edge alone exceeds the two-product limit. Reordering centers changes the
    # result after cancellation.
    energy = torch.ones(1, dtype=torch.float64)
    nl = energy.new_tensor([1e16, -1e16, 1.0]).view(3, 1, 1)
    vna = torch.tensor([2.0, 3.0, 4.0]).view(3, 1, 1)
    offsite = (vna, vna.new_ones(1, 1, 1), energy)
    li = torch.tensor([0, 1, 2, 2, 1, 0, 2])
    dest = torch.tensor([0, 0, 0, 0, 0, 1, 2])
    args = (nl, nl.new_ones(1, 1, 1), energy, li, torch.zeros_like(li), dest)
    full = energy.new_zeros(3, 1, 1)
    assembly.accumulate(*args, full, False, vna=offsite)
    monkeypatch.setattr(assembly, "_PRODUCT_BYTES", 16)
    chunked = torch.zeros_like(full)
    assembly.accumulate(*args, chunked, False, vna=offsite)
    torch.testing.assert_close(chunked, full, rtol=0, atol=0)


def test_neighbors_find_skew_image_beyond_empty_first_shell():
    from cathamip.calculator import Geometry
    from cathamip.openmx.assembly import neighbors
    from cathamip.openmx.topology import BASIS, BOHR, representative_pairs

    # Even without a neighbor image in the first shell, the images at ±(2, -1, 0) lie within twice
    # the PAO radius.
    radius = BASIS[1]["radius_bohr"]
    cell = np.array([[5, 0, 0], [10, 1.9, 0], [0, 0, 8]]) * radius * BOHR
    geom = np.array([1]), np.zeros((1, 3)), cell, np.array([True, True, False])
    record = Geometry(*geom, *representative_pairs(*geom))
    i, _, _, _, _, _, chosen = neighbors(record, torch.tensor([1]), [radius])
    assert len(i) == 3
    np.testing.assert_array_equal(chosen, [1, 0])


def test_three_center_terms_follow_requested_edges_with_all_centers():
    from dataclasses import replace

    from cathamip.calculator import Geometry
    from cathamip.openmx.assembly import neighbors

    z = torch.ones(3, dtype=torch.long)
    i, j = np.indices((3, 3)).reshape(2, -1)
    full = Geometry(
        z.numpy(),
        np.eye(3),
        np.eye(3) * 20,
        np.zeros(3, bool),
        i,
        j,
        np.zeros((9, 3), int),
    )
    *_, terms, _ = neighbors(full, z, [2] * 3)
    # Restore requested order and duplicates in the output. Unrequested reverse edges still
    # contribute to projections.
    take = [7, 0, 7]
    subset = replace(full, i=i[take], j=j[take], shift=full.shift[take])
    *_, selected, chosen = neighbors(subset, z, [2] * 3)
    assert chosen.tolist() == take
    assert selected.shape[1] == 6
    assert torch.equal(selected, terms[:, torch.isin(terms[0], chosen)])
