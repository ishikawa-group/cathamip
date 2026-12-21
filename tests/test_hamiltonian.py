"""Real- and reciprocal-space electronic structure using the distributed weights and
bundled PAOs.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.units import Hartree
from scipy.integrate import trapezoid
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation


def projected_levels(h, overlap, tau):
    """Use double-precision LAPACK and canonical orthogonalization of S to obtain
    absolute energies in eV.
    """
    s, u = eigh(overlap)
    assert s[0] > 0
    x = u[:, s > tau] / np.sqrt(s[s > tau])
    return eigh(x.conj().T @ h @ x, eigvals_only=True) * Hartree


def test_bloch_matrices_and_time_reversal(calc):
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.positions[1] += [0.06, 0.03, -0.04]
    k = np.array([0.19, -0.31, 0.11])
    es = calc.get_electronic_structure(atoms, kpts=[k, -k], reference="absolute")
    hu, hd, overlap = es.get_hamiltonian(k)
    ru, rd, rev_overlap = es.get_hamiltonian(-k)
    assert np.max(np.abs(hu.imag)) > 1e-4
    for matrix, reverse in zip((hu, hd, overlap), (ru, rd, rev_overlap), strict=True):
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-12, rtol=0)
        np.testing.assert_allclose(matrix.conj(), reverse, atol=1e-12, rtol=0)
    for spin, (h, reverse) in enumerate(((hu, ru), (hd, rd))):
        eig = projected_levels(h, overlap, es.tau)
        rev = projected_levels(reverse, rev_overlap, es.tau)
        np.testing.assert_allclose(eig, rev, atol=1e-9, rtol=0)
        api = es.get_eigenvalues()[spin, 0]
        np.testing.assert_allclose(api[np.isfinite(api)], eig, atol=1e-9, rtol=0)


def test_molecular_levels_under_rigid_motion(calc):
    atoms = Atoms(
        "H2", positions=[[0.24, 0.31, 0.12], [0.56, 0.64, 0.76]], cell=[18] * 3
    )

    def spectrum(a):
        es = calc.get_electronic_structure(a, reference="absolute")
        up, down, _ = es.get_hamiltonian()
        np.testing.assert_array_equal(up, down)
        return es.get_eigenvalues()

    levels = spectrum(atoms)
    moved = atoms.copy()
    moved.translate([1.12, 0.27, -0.6])
    np.testing.assert_allclose(spectrum(moved), levels, atol=3e-4, rtol=0)
    moved.positions = (
        atoms.positions @ Rotation.from_rotvec([0.6, -0.2, 0.3]).as_matrix()
    )
    np.testing.assert_allclose(spectrum(moved), levels, atol=3e-4, rtol=0)


def test_real_space_transpose(calc):
    # Recompute H₀ and ΔH with the reverse pairs as representatives, including nonzero T.
    atoms = Atoms(
        "CO",
        positions=[[0.3, 0.4, 0.5], [1.46, 0.42, 0.53]],
        cell=[3.9, 16, 16],
        pbc=(True, False, False),
    )

    def blocks(a):
        calc.get_electronic_structure(a, kpts=(1, 1, 1))
        geom = calc._electronic_geometry
        pred = calc._predict_blocks(a, geom)
        from cathamip.openmx.topology import orbital_counts

        n = orbital_counts(geom.z)
        h = geom.h0 + pred.mean
        hs = np.stack((h + pred.diff, h - pred.diff, geom.overlap))
        result = {}
        start = 0
        for i, j, t in zip(geom.i, geom.j, geom.shift, strict=True):
            size = n[i] * n[j]
            if i != j:
                result[tuple(t)] = hs[:, start : start + size].reshape(3, n[i], n[j])
            start += size
        return result

    forward, reverse = blocks(atoms), blocks(atoms[[1, 0]])
    assert (0, 0, 0) in forward and len(forward) > 1
    for t, value in forward.items():
        np.testing.assert_allclose(
            value, reverse[tuple(-np.array(t))].swapaxes(-1, -2), atol=4e-6, rtol=0
        )


def test_supercell_gamma_band_folding(calc):
    primitive = bulk("Fe", "bcc", a=2.87)
    prim = calc.get_electronic_structure(
        primitive, kpts=[[0, 0, 0], [0.5, 0, 0]], reference="absolute"
    )
    doubled = calc.get_electronic_structure(
        primitive.repeat((2, 1, 1)), kpts=(1, 1, 1), reference="absolute"
    )
    # Check multiplicities as well as levels retained at the same τ. Fractional k=(1/2,0,0)
    # also folds to Γ.
    for small, large in zip(
        prim.get_eigenvalues(), doubled.get_eigenvalues(), strict=True
    ):
        np.testing.assert_allclose(
            np.sort(small[np.isfinite(small)]),
            np.sort(large[np.isfinite(large)]),
            atol=4e-4,
            rtol=0,
        )


def test_mulliken_charge_dos_and_d_center(calc):
    atoms = bulk("Pt", "fcc", a=3.98)
    es = calc.get_electronic_structure(atoms, kpts=(3, 3, 3))
    grid = np.linspace(-12, 5, 241)
    pdos = sum(es.get_pdos(orbitals=[ell], grid=grid)[1] for ell in "spdf")
    np.testing.assert_allclose(pdos, es.get_dos(grid)[1], atol=1e-11, rtol=0)
    energies, occupied_dos = es.get_dos(occupied=True)
    assert trapezoid(occupied_dos, energies) == pytest.approx(es.electrons, abs=1e-8)
    up = es.get_magnetic_moments(spin="up")
    down = -es.get_magnetic_moments(spin="down")
    valence = calc.openmx_species["Pt"]["valence"]
    assert (valence - up - down).sum() == pytest.approx(0, abs=1e-9)
    center = es.get_d_band_center()
    atoms.translate([0.27, -0.51, 0.33])
    shifted = calc.get_electronic_structure(atoms, kpts=(3, 3, 3))
    assert shifted.get_d_band_center() == pytest.approx(center, abs=5e-5)


def test_delta_h_orbital_order(calc):
    from cathamip.calculator import ase_inputs
    from cathamip.openmx.topology import BASIS

    atoms = Atoms("HNiO", positions=[[0, 0, 0], [1.6, 0, 0], [3.4, 0, 0]])
    graph, pairs, _ = ase_inputs(atoms, "cpu", with_h=True, with_efs_graph=False)
    dense = calc.spin_model.base(graph, ["delta_h"], pairs)["delta_h"].numpy()
    compact = calc.get_delta_h(atoms)
    for a, b, full, block in zip(
        compact["i"], compact["j"], dense, compact["blocks"], strict=True
    ):
        rows = BASIS[atoms.numbers[a]]["slots"]
        cols = BASIS[atoms.numbers[b]]["slots"]
        np.testing.assert_array_equal(block, full[np.ix_(rows, cols)])
