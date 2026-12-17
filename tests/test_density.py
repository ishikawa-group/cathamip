"""Charge conservation, PAO conventions, and grid integration on the CPU."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk, molecule
from ase.io.cube import read_cube_data

from cathamip.electronic import density, solver
from cathamip.openmx.topology import BOHR


def test_periodic_density_and_cube(calc, tmp_path, monkeypatch):
    atoms = bulk("Fe", "bcc", a=2.87)
    k = np.array([0.19, -0.31, 0.11])
    es = calc.get_electronic_structure(
        atoms,
        kpts=[[0, 0, 0], k, -k],
        kweights=[1, 2, 3],
        projection="lowdin",
        tau=0.05,
        electrons=15.5,
    )
    assert np.isnan(es.get_eigenvalues()).any()
    assert es.get_charges().sum() == pytest.approx(0.5, abs=1e-10)
    assert es._density_matrix is None
    rho = es.get_density()
    # Packed S has half-weight on site and one copy of each off-site pair.
    trace = 2 * (es._density_matrix @ es._blocks.packed[0])
    assert trace.sum().item() == pytest.approx(es.electrons, abs=1e-10)
    assert rho.mean() * atoms.get_volume() == pytest.approx(es.electrons, abs=5e-5)

    def redundant(*args, **kwargs):
        pytest.fail("A second grid evaluation should reuse the density matrix")

    monkeypatch.setattr(es, "_bands", redundant)
    up = es.get_density(spacing=1, shape=rho.shape, spin="up")
    path = tmp_path / "down.cube"
    es.write_cube(path, shape=rho.shape, spin="down")
    data, cube_atoms = read_cube_data(path)
    down, cell, positions = density.read_cube(path)
    np.testing.assert_allclose(data, down * BOHR**3)
    np.testing.assert_array_equal(cube_atoms.numbers, atoms.numbers)
    np.testing.assert_allclose(cell, atoms.cell, atol=1e-10)
    np.testing.assert_allclose(positions, atoms.positions)
    np.testing.assert_allclose(up + down, rho, atol=1e-8)
    np.testing.assert_allclose(
        np.array([up.mean(), down.mean()]) * atoms.get_volume(), trace, atol=5e-5
    )


def test_density_matrix_order_and_populations(calc):
    atoms = molecule("H2O")
    atoms.set_cell([12, 4, 12])
    atoms.pbc = (False, True, False)
    atoms.center()
    es = calc.get_electronic_structure(
        atoms, kpts=[[0, 0, 0], [0, 0.27, 0]], kweights=[1, 3]
    )
    dm = es.get_density_matrix()
    delta = calc.get_delta_h(atoms)
    assert dm["unit"] == "electrons"
    for key in ("i", "j", "cell_shift"):
        np.testing.assert_array_equal(dm[key], delta[key])
    overlap = calc._electronic_geometry.overlap
    pop = np.zeros(len(atoms))
    start = 0
    for i, j, t, p, h in zip(
        dm["i"], dm["j"], dm["cell_shift"], dm["blocks"], delta["blocks"], strict=True
    ):
        assert p.shape == h.shape and np.isrealobj(p)
        value = p.ravel() @ overlap[start : start + p.size]
        start += p.size
        pop[i] += value
        if i != j or t.any():
            pop[j] += value
    assert pop.sum() == pytest.approx(es.electrons, abs=1e-10)
    np.testing.assert_allclose([6, 1, 1] - pop, es.get_charges(), atol=1e-10)


def test_density_window(calc, tmp_path):
    atoms = molecule("H2")
    atoms.center(vacuum=3.5)
    es = calc.get_electronic_structure(atoms, reference="absolute")
    levels = es.get_eigenvalues("up")[0] - es.get_fermi_level()
    occupied = es.get_density(window=(levels[0], 0))
    assert es._density_matrix is None
    np.testing.assert_allclose(occupied, es.get_density(), atol=1e-12)
    assert occupied.mean() * atoms.get_volume() == pytest.approx(2, abs=1e-5)
    cached = es._density_matrix
    # Include the first empty level at the upper bound with full spin-up weight.
    path = tmp_path / "empty.cube"
    es.write_cube(path, window=(0, levels[1]), spin="up")
    assert es._density_matrix is cached
    rho, cell, _ = density.read_cube(path)
    assert rho.mean() * np.linalg.det(cell) == pytest.approx(1, abs=1e-5)


def test_batched_density_matrix_and_retry(calc, monkeypatch):
    # This mesh has both spin channels, real and complex points, and several
    # ranks after overlap reduction. Compare every packed element of P.
    atoms = bulk("Fe", "bcc", a=2.87)
    es = calc.get_electronic_structure(atoms, kpts=(3, 3, 3), tau=0.05)

    def matrix():
        result = torch.zeros_like(es._blocks.packed[1:])
        es._bands(es.kpoints, matrix=result)
        return result

    with monkeypatch.context() as single:
        single.setattr(es, "max_matrices", 1)
        single.setattr(es._blocks, "density_indices", lambda: None)
        reference = matrix()

    # Reject one batched eigenvector set. Only the LAPACK replacement should
    # enter the Fourier transform, even if the original result contained NaNs.
    errors = solver._errors
    rejected = False

    def reject_one(h, s, e, c, *args):
        nonlocal rejected
        r, p, o, w = errors(h, s, e, c, *args)
        if not rejected and c.ndim == 3 and len(c) > 1:
            rejected = True
            o[0] = 1
            c[0].fill_(float("nan"))
        return r, p, o, w

    monkeypatch.setattr(solver, "_errors", reject_one)
    torch.testing.assert_close(matrix(), reference, rtol=0, atol=1e-12)
    assert rejected


def test_pao_overlap(calc):
    # A generic direction exercises every p, d, and f component and their signs.
    atoms = Atoms("PtO", positions=[[0, 0, 0], [1.3, 0.6, 1.5]])
    displacement = torch.as_tensor(atoms.positions[1])
    es = calc.get_electronic_structure(atoms)
    overlap = es._blocks.block(2)[2][0]
    axis = torch.arange(-3.8, 3.8, 0.12, dtype=torch.float64)
    grid = torch.cartesian_prod(axis, axis, axis)
    integral = torch.zeros_like(overlap)
    pt, oxygen = (density._Orbitals(es._radial[z]) for z in atoms.numbers)
    for xyz in grid.split(32768):
        integral += pt(xyz / BOHR).T @ oxygen((xyz - displacement) / BOHR)
    torch.testing.assert_close(
        integral * (0.12 / BOHR) ** 3, overlap, atol=3e-5, rtol=0
    )


def test_water_charges(calc):
    es = calc.get_electronic_structure(molecule("H2O"))
    charges = es.get_charges()
    assert charges.sum() == pytest.approx(0, abs=1e-10)
    assert charges[0] < 0 < charges[1]
    assert charges[1] == pytest.approx(charges[2], abs=1e-5)
    bader = es.get_bader_charges(density.DEFAULT_SPACING, reference="valence")
    assert bader[0] < 0 < bader[1]
    assert bader[1] == pytest.approx(bader[2], abs=1e-5)
    rho = es.get_density()
    counts, volumes = density.bader_partition(rho, es._atoms.cell, es._atoms.positions)
    np.testing.assert_allclose(counts + bader, [6, 1, 1], atol=1e-10)
    assert volumes.sum() == pytest.approx(es._atoms.get_volume(), abs=1e-10)
    assert counts.sum() == pytest.approx(rho.mean() * es._atoms.get_volume(), abs=1e-10)
    assert counts.sum() == pytest.approx(es.electrons, abs=1e-5)


def test_water_hydrogen_grid_shift(calc):
    atoms = molecule("H2O")
    # On a 12 Å cell at 0.12 Å the half-step shift used to lose both H basins.
    atoms.set_cell([12] * 3)
    atoms.center()
    charges = []
    for shift in (0, 0.06):
        moved = atoms.copy()
        moved.translate([shift] * 3)
        es = calc.get_electronic_structure(moved)
        charges.extend(es.get_bader_charges(0.12)[1:])
    assert min(charges) > 0 and max(charges) < 1
    assert np.ptp(charges) < 0.02


def test_bader_reference():
    cell = np.diag([4, 1, 1])
    positions = [[0, 0, 0], [2, 0, 0]]
    rho = np.array([5.0, 2.0, 1.0, 2.0])[:, None, None]
    counts, volumes = density.bader_partition(rho, cell, positions, reference=None)
    np.testing.assert_array_equal(counts, [10, 0])
    np.testing.assert_array_equal(volumes, [4, 0])

    # The reference adds a second maximum. Each valley contributes 3/4 of
    # its two electrons to the first peak and 1/4 to the second.
    ref = np.array([4.0, 1.0, 2.0, 1.0])[:, None, None]
    counts, volumes = density.bader_partition(rho, cell, positions, reference=ref)
    np.testing.assert_allclose(counts, [8, 2])
    np.testing.assert_allclose(volumes, [2.5, 1.5])


def test_periodic_bader_weights():
    # Both valleys feed the two peaks in a 3:1 ratio, including across x=0.
    # The first maximum is closest to the periodic image of the first atom.
    rho = np.array([4.0, 1.0, 2.0, 1.0])[:, None, None]
    counts, volumes = density.bader_partition(
        rho, np.diag([4, 1, 1]), [[3.9, 0, 0], [2, 0, 0]]
    )
    np.testing.assert_allclose(counts, [5.5, 2.5])
    np.testing.assert_allclose(volumes, [2.5, 1.5])

    # On a hexagonal grid all six in-plane neighbors share equal face areas.
    step = np.array([[1, 0, 0], [0.5, np.sqrt(3) / 2, 0], [0, 0, 1]])
    shifts, factors = density._facets(step)
    in_plane = factors[shifts[:, 2] == 0]
    np.testing.assert_allclose(in_plane, np.full(6, 1 / np.sqrt(3)))
