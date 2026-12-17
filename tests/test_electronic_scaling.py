"""Tests for k-point classification, recovery from failed accuracy checks, and
three-center product memory limits.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from cathamip.electronic import solver, structure
from cathamip.openmx import assembly
from cathamip.openmx.topology import BOHR, pairs, representative_pairs, reverse_edges


@pytest.mark.parametrize("pbc", [(True, True, True), (True, False, True), (False,) * 3])
def test_tree_representatives_in_openmx_order(pbc):
    # Include unwrapped atoms, self-images, and a pair right at the PAO cutoff.
    cell = np.array([[8, 0, 0], [1, 16, 0], [-1, 2, 14]], float)
    z = np.tile([1, 1, 56, 8], 16)
    pos = np.random.default_rng(42).uniform(-0.2, 1.2, (len(z), 3)) @ cell
    pos[:2] = [[0, 0, 0], [12 * BOHR, 0, 0]]
    i, j, t = pairs(z, pos, cell, pbc)
    keep = np.arange(len(i)) < reverse_edges(i, j, t)
    actual = representative_pairs(z, pos, cell, pbc)
    for array, expected in zip(actual, (i, j, t)):
        np.testing.assert_array_equal(array[len(z) :], expected[keep])


def test_exact_half_grid_and_order(calc, monkeypatch):
    atoms = Atoms("H", cell=[3, 5, 6], pbc=True)
    near = np.nextafter(0.5, 0)
    points = [[near, 0, 0], [0, 0, 0], [-near, 0, 0], [0.5, 0, 0]]
    dtypes = []
    solve = structure._solve

    def checked(h, s, *args, **kwargs):
        dtypes.append((h.dtype, len(s)))
        return solve(h, s, *args, **kwargs)

    monkeypatch.setattr(structure, "_solve", checked)
    state = calc.get_electronic_structure(atoms, kpts=points)
    assert dtypes == [(torch.complex128, 1), (torch.float64, 2)]
    levels = state.get_eigenvalues()
    np.testing.assert_array_equal(levels[:, 0], levels[:, 2])
    for h in state.get_hamiltonian(points[-1]):
        assert h.dtype == np.complex128
        np.testing.assert_array_equal(h.imag, 0)


def test_checked_eigh_checks_off_diagonal_between_chunks(monkeypatch):
    # Duplicating a column in a degenerate eigenspace leaves the residual at zero.
    # Only the orthogonality check across column chunks detects the duplicate.
    a = torch.eye(4, dtype=torch.float64)[None]
    u = a.clone()
    u[:, :, -1] = u[:, :, 0]
    monkeypatch.setattr(solver, "_check_width", lambda n: 2)
    monkeypatch.setattr(
        torch.linalg, "eigh", lambda h: (h.diagonal(dim1=-2, dim2=-1), u)
    )
    _, v, cpu, gpu = solver._checked_eigh(a)
    assert cpu.item() and not gpu.item()
    torch.testing.assert_close(v.mT @ v, a)


@pytest.mark.parametrize("neutral", [True, False])
def test_three_center_chunk_order(neutral, monkeypatch):
    rng = torch.Generator().manual_seed(13)
    dtype = torch.float32 if neutral else torch.float64
    left, right = [torch.randn((12, n, 7), generator=rng, dtype=dtype) for n in (4, 3)]
    energy = torch.randn(7, generator=rng, dtype=torch.float64)
    dest = torch.tensor([0, 0, 1, 1, 2, 2, 2, 2, 2, 2, 3])
    li, ri = [torch.randint(12, dest.shape, generator=rng) for _ in range(2)]
    initial = torch.randn((4, 4, 3), generator=rng, dtype=torch.float64)
    ref = initial.clone()
    assembly.accumulate(left, right, energy, li, ri, dest, ref, neutral)
    # Allow three products per batch. Split the edges across batches and carry over the
    # six-term edge.
    monkeypatch.setattr(assembly, "_PRODUCT_BYTES", 3 * 4 * 3 * 8)
    assembly.accumulate(left, right, energy, li, ri, dest, initial, neutral)
    np.testing.assert_array_equal(initial.numpy().view("u8"), ref.numpy().view("u8"))


def test_cuda_batch_budget_and_oom_retry_on_cpu(monkeypatch):
    sizes, finished = [], []

    def solve(ids):
        sizes.append(len(ids))
        if len(ids) > 4:
            raise torch.OutOfMemoryError()
        if len(ids) > 2:
            raise RuntimeError("CUSOLVER_STATUS_ALLOC_FAILED")
        finished.extend(ids)

    for name, result in {
        "reset_peak_memory_stats": None,
        "memory_allocated": 100,
        "max_memory_allocated": 110,
        "mem_get_info": (100, 200),
        "empty_cache": None,
    }.items():
        monkeypatch.setattr(torch.cuda, name, lambda *args, value=result: value)
    structure._solve_cuda_batches(np.arange(10), solve, "cuda", 2, limit=1024)
    assert sizes == [1, 8, 4, 2, 2, 2, 2, 1]
    assert finished == list(range(10))


def test_large_bloch_blocks_across_tile_boundary():
    from cathamip.calculator import Geometry

    # With 520 PAOs, different translations contribute to the same block for the first and
    # last atoms.
    ids = np.arange(20)
    rng = np.random.default_rng(42)
    values = rng.normal(size=(22, 26, 26))
    record = Geometry(
        np.full(20, 78),
        None,
        None,
        None,
        np.r_[ids, 0, 0],
        np.r_[ids, 19, 19],
        np.zeros((22, 3), int),
        overlap=values.ravel(),
    )
    record.shift[-1, 0] = 1
    blocks = solver.BlochBlocks(record, [values.ravel() * 2], "cpu")
    for k, real in [(0.5, True), (0.25, False)]:
        got = blocks.at(torch.tensor([[k, 0, 0]], dtype=torch.float64), real=real)[0]
        ref = np.zeros((520, 520), dtype=complex)
        for i in ids:
            sl = slice(i * 26, (i + 1) * 26)
            ref[sl, sl] = (values[i] + values[i].T) / 2
        ref[:26, -26:] = values[-2] + (-1 if real else 1j) * values[-1]
        ref[-26:, :26] = ref[:26, -26:].conj().T
        np.testing.assert_allclose(got.numpy(), [ref, 2 * ref], atol=2e-15, rtol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_bloch_sum_uses_translation_order_for_mixed_blocks(device):
    from cathamip.calculator import Geometry
    from cathamip.openmx.topology import orbital_counts

    z = np.array([1, 78])
    i, j = np.array([0, 1, 0, 0, 0]), np.array([0, 1, 1, 1, 1])
    shift = np.zeros((5, 3), dtype=int)
    shift[2:, 0] = [1, -1, 0]
    n, m = orbital_counts(z)
    entries = [np.zeros((n, n)), np.zeros((m, m))]
    # Translation order gives (1e16 - 1e16) + 1. In atom-pair input order, rounding loses the 1.
    entries.extend(np.full((n, m), v) for v in (1.0, 1e16, -1e16))
    values = np.concatenate([a.ravel() for a in entries])
    geom = Geometry(z, None, None, None, i, j, shift, overlap=values)
    blocks = solver.BlochBlocks(geom, [-values, values], device)
    for real, x in [(True, [0.0, 0.5]), (False, [0.17, -0.21])]:
        k = torch.zeros((2, 3), device=device, dtype=torch.float64)
        k[:, 0] = k.new_tensor(x)
        actual = blocks.at(k, real=real)
        angle = (2 * torch.pi * k) @ blocks.shifts.T
        phase = (
            1 - 2 * ((2 * k.remainder(1)) @ blocks.shifts.T).remainder(2)
            if real
            else torch.complex(angle.cos(), angle.sin())
        )
        expected = phase.new_zeros((2, 3, n + m, n + m))
        signs = k.new_tensor([1, -1, 1])
        for t, value in enumerate((1e16, -1e16, 1.0)):
            term = phase[:, t, None] * (signs * value)
            expected[:, :, :n, n:] += term[..., None, None]
        expected = expected + expected.mH
        assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))
