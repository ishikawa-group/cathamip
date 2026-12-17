"""CPU regression tests for projections, electron counts, units, and public API readouts
using bundled data.
"""

import hashlib

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk, molecule
from ase.calculators.calculator import PropertyNotImplementedError

import cathamip
from cathamip import CatHamIPCalculator
from cathamip.electronic import _cohp
from cathamip.electronic import structure as api
from cathamip.openmx.topology import HARTREE_EV, RESOURCES

requires_pretrained = pytest.mark.skipif(
    not (RESOURCES / "cathamip_pbe_v1_pretrained.pt").is_file(),
    reason="Pretrained model weights are unavailable",
)


@pytest.mark.parametrize(
    "model,spin_resolved",
    [
        ("cathamip_pbe_v1_ft", True),
        pytest.param("cathamip_pbe_v1_pretrained", False, marks=requires_pretrained),
    ],
)
def test_onsite_only_and_dissociated_hydrogen(model, spin_resolved):
    calc = CatHamIPCalculator(model=model)

    def onsite(atoms):
        delta = calc.get_delta_h(atoms)
        np.testing.assert_array_equal(delta["i"], np.arange(len(atoms)))
        np.testing.assert_array_equal(delta["j"], delta["i"])
        np.testing.assert_array_equal(delta["cell_shift"], 0)
        assert all(np.isfinite(block).all() for block in delta["blocks"])
        es = calc.get_electronic_structure(atoms, kpts=(1, 1, 1), reference="absolute")
        assert es.spin_resolved == spin_resolved
        matrices = es.get_hamiltonian()
        levels = es.get_eigenvalues()
        assert all(np.isfinite(m).all() for m in matrices)
        assert levels.shape[:2] == (2, 1) and np.isfinite(levels).all()
        return matrices, levels

    onsite(Atoms("He"))
    onsite(Atoms("Fe", cell=[20] * 3, pbc=True))
    hydrogen = Atoms("H", cell=[20] * 3, pbc=True)
    separated = Atoms("H2", positions=[[0, 0, 0], [8, 0, 0]], cell=[20] * 3, pbc=True)
    atomic_matrices, atomic_levels = onsite(hydrogen)
    matrices, levels = onsite(separated)

    # A distant H₂ molecule exercises the code path with edges while keeping the on-site term
    # of the isolated H atom unchanged.
    mixed = Atoms("H3", positions=[[0, 0, 0], [10, 0, 0], [10.74, 0, 0]])
    np.testing.assert_allclose(
        calc.get_delta_h(mixed)["blocks"][0],
        calc.get_delta_h(hydrogen)["blocks"][0],
        atol=5e-7,
        rtol=0,
    )

    # Beyond the interaction range, H↑, H↓, and S for H₂ each consist of two isolated-H blocks.
    for pair, single in zip(matrices, atomic_matrices, strict=True):
        n = len(single)
        np.testing.assert_allclose(pair[:n, :n], single, atol=5e-7, rtol=0)
        np.testing.assert_allclose(pair[n:, n:], single, atol=5e-7, rtol=0)
        np.testing.assert_array_equal(pair[:n, n:], 0)
        np.testing.assert_array_equal(pair[n:, :n], 0)
    np.testing.assert_allclose(
        levels, atomic_levels.repeat(2, axis=-1), atol=1e-5, rtol=0
    )
    assert calc.get_potential_energy(separated) == pytest.approx(
        2 * calc.get_potential_energy(hydrogen), abs=1e-6, rel=0
    )
    for atoms in (hydrogen, separated):
        np.testing.assert_array_equal(calc.get_forces(atoms), 0)
        np.testing.assert_array_equal(calc.get_stress(atoms), 0)


def test_model_names_and_weights():
    assert cathamip.CatHamIPCalculator is CatHamIPCalculator
    for name, model in cathamip.list_models().items():
        file = RESOURCES / model["file"]
        if name == "cathamip_pbe_v1_pretrained" and not file.is_file():
            continue
        assert file.stat().st_size == model["bytes"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == model["sha256"]
    with pytest.raises(ValueError, match="Unknown model"):
        CatHamIPCalculator(model="missing")


def test_unknown_calculator_keywords():
    # ASE silently accepts unknown keywords. Check that the calculator catches misspellings.
    with pytest.raises(TypeError, match="dispersoin"):
        CatHamIPCalculator(dispersoin=True)
    assert CatHamIPCalculator(mode="efs", label="water").label == "water"


def test_missing_pretrained_weights(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_bytes((RESOURCES / "manifest.json").read_bytes())
    monkeypatch.setattr("cathamip.calculator.RESOURCES", tmp_path)
    with pytest.raises(
        FileNotFoundError,
        match=r"pip distribution.*src/cathamip/resources/cathamip_pbe_v1_pretrained\.pt.*model=",
    ):
        CatHamIPCalculator(model="cathamip_pbe_v1_pretrained")


@requires_pretrained
def test_pretrained_h_and_spin_degeneracy(monkeypatch):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    calc = CatHamIPCalculator(model="cathamip_pbe_v1_pretrained", mode="h")
    assert calc.mode == "h"

    def efs_called(*args, **kwargs):
        pytest.fail("EFS readout was called in h mode")

    monkeypatch.setattr(calc.model.efs.energy, "forward", efs_called)
    assert calc.get_delta_h(atoms)["unit"] == "Ha"
    with pytest.raises(PropertyNotImplementedError):
        calc.get_potential_energy(atoms)
    es = calc.get_electronic_structure(atoms, reference="absolute", projection="lowdin")
    assert es.kmesh == (1, 1, 1) and not es.spin_resolved
    assert es.get_band_gap() > 0
    up, down, _ = es.get_hamiltonian()
    np.testing.assert_array_equal(up, down)
    np.testing.assert_array_equal(*es.get_eigenvalues())
    energies, vectors = es.get_eigenvectors()
    np.testing.assert_allclose(energies, es.get_eigenvalues()[:, 0])
    np.testing.assert_array_equal(*vectors)
    np.testing.assert_array_equal(es.get_magnetic_moments(), 0)
    grid = np.linspace(-15, 10, 101)
    np.testing.assert_allclose(
        es.get_dos(grid)[1], es.get_pdos(elements=["H"], grid=grid)[1], atol=1e-10
    )


def test_eigenvectors_and_basis(calc):
    es = calc.get_electronic_structure(molecule("H2"))
    assert es.get_basis() == [
        (i, "H", name) for i in range(2) for name in ("s1", "s2", "p1x", "p1y", "p1z")
    ]
    energies, vectors = es.get_eigenvectors()
    np.testing.assert_allclose(energies, es.get_eigenvalues()[:, 0], atol=1e-10)
    assert vectors.shape == (2, 10, 10) and vectors.dtype == np.complex128
    assert np.isnan(energies[:, -1]).all() and np.isnan(vectors[:, :, -1]).all()
    c = vectors[0, :, :-1]
    s = es.get_hamiltonian()[2]
    np.testing.assert_allclose(c.conj().T @ s @ c, np.eye(9), atol=1e-10)

    # Check the full residual at an off-mesh point with no basis reduction.
    atoms = bulk("Fe", "bcc", a=2.87)
    es = calc.get_electronic_structure(atoms, kpts=(1, 1, 1), tau=0)
    k = (0.19, -0.31, 0.11)
    _, h, s = es.get_hamiltonian(k)
    e, c = es.get_eigenvectors(k, spin="down")
    absolute = (e + es.get_fermi_level()) / HARTREE_EV
    np.testing.assert_allclose(h @ c, (s @ c) * absolute, atol=1e-10, rtol=0)
    np.testing.assert_allclose(c.conj().T @ s @ c, np.eye(len(e)), atol=1e-10)


def test_sampling_path_and_plots(calc, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    atoms = bulk("Pt", "fcc", a=3.98)
    atoms.pbc = (True, True, False)
    mesh, _, _ = api.sampling(atoms, None, 0.5, None)
    assert mesh[0] > 1 and mesh[2] == 1
    atoms.pbc = True
    with pytest.raises(ValueError, match=r"\[\[0\.5, 0, 0\]\]"):
        calc.get_electronic_structure(atoms, kpts=(0.5, 0, 0))
    with pytest.raises(ValueError, match=r"\(K, 3\)"):
        calc.get_electronic_structure(atoms, kpts=[[0, 0]])
    for kpts in (None, (1, 1, 1)):
        with pytest.raises(ValueError, match="kweights"):
            calc.get_electronic_structure(atoms, kpts=kpts, kweights=[1])
    es = calc.get_electronic_structure(atoms, kpts=(3, 3, 3))
    assert es.kmesh == (3, 3, 3) and es.kpoints.shape == (27, 3)
    bands = es.get_band_structure(atoms.cell.bandpath("GX", npoints=7))
    assert bands.energies.shape == (2, 7, 26)
    assert es.get_band_gap() == 0

    def redundant(*args, **kwargs):
        pytest.fail("Eigenpairs were recomputed while plotting")

    monkeypatch.setattr(api, "_solve", redundant)
    fig, axes = plt.subplots(1, 4)
    grid = np.linspace(-6, 4, 31)
    assert es.plot_dos(ax=axes[0], grid=grid) is axes[0]
    assert (
        es.plot_pdos([0], elements=["Pt"], orbitals=["d"], ax=axes[1], grid=grid)
        is axes[1]
    )
    assert es.plot_d_band_center([0], ax=axes[2], grid=grid) is axes[2]
    assert es.plot_band_structure(bands.path, ax=axes[3]) is axes[3]
    plt.close(fig)


def test_pdos_selection_per_element(calc):
    plt = pytest.importorskip("matplotlib.pyplot")
    atoms = Atoms("HOH", positions=[[0.96, 0, 0], [0, 0, 0], [-0.24, 0.93, 0]])
    es = calc.get_electronic_structure(atoms)
    grid = np.linspace(-10, 5, 31)
    fig, ax = plt.subplots()
    es.plot_pdos([0, 1], elements=["H", "O"], orbitals=["p"], grid=grid, ax=ax)
    assert [line.get_label() for line in ax.lines] == ["H", "O"]
    for i, line in enumerate(ax.lines):
        _, density = es.get_pdos([i], orbitals=["p"], grid=grid)
        np.testing.assert_array_equal(line.get_ydata(), density)
    plt.close(fig)


def test_reduced_basis_energy_shift(calc, monkeypatch):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.73]])
    es = calc.get_electronic_structure(atoms)
    assert np.isfinite(es.get_eigenvalues()[0, 0]).sum() == 9
    record = calc._electronic_geometry
    h0 = record.h0

    def observables(es, shift):
        return [
            es.get_fermi_level() - shift,
            es.get_icohp([(0, 1)], basis="pao")[0],
            es.get_icohp([(0, 1)])[0],
        ]

    reference = observables(es, 0)
    for shift in (10, 20):
        # Shift the full Hamiltonian by cS, including the on-site blocks.
        monkeypatch.setattr(record, "h0", h0 + shift * record.overlap / api.HARTREE_EV)
        shifted = calc.get_electronic_structure(atoms)
        result = observables(shifted, shift)
        np.testing.assert_allclose(result, reference, atol=1e-9, rtol=0)


def test_icohp_sum_rule(calc):
    atoms = bulk("Fe", "bcc", a=2.87)
    k = np.array([0.19, -0.31, 0.11])
    es = calc.get_electronic_structure(
        atoms,
        kpts=[[0, 0, 0], k, -k],
        kweights=[1, 2, 3],
        tau=0.05,
        reference="absolute",
    )
    geom = calc._electronic_geometry
    # The first block is the on-site term. Each remaining block represents one bond.
    onsite, *bonds = es.get_icohp(zip(geom.i, geom.j, geom.shift), basis="pao")
    levels = es.get_eigenvalues() - es.get_fermi_level()
    expected = np.nansum(es._occupation * es.kweights[:, None] * levels)
    assert onsite + sum(bonds) == pytest.approx(expected, abs=1e-9)


def test_cohp_pair_reversal(calc):
    atoms = Atoms(
        "CO",
        positions=[[0, 0, 0], [1.16, 0, 0]],
        cell=[3.9, 16, 16],
        pbc=(True, False, False),
    )
    es = calc.get_electronic_structure(atoms, kpts=(3, 1, 1), projection="lowdin")
    forward, reverse = [(0, 1, (-1, 0, 0))], [(1, 0, (1, 0, 0))]
    _, a = es.get_cohp(forward, basis="pao", orbitals=("s", "p"))
    _, b = es.get_cohp(reverse, basis="pao", orbitals=("p", "s"))
    assert a.any()
    np.testing.assert_array_equal(a, b)
    first, second = es.get_icohp(forward + reverse, basis="pao")
    assert first == second


def test_minimal_shells():
    counts = {z: _cohp._minimal_counts(z) for z in api.BASIS}
    assert all(counts.values())
    assert counts[1] == {0: 1}
    assert counts[8] == {0: 1, 1: 1}
    assert counts[28] == counts[40] == {0: 2, 1: 1, 2: 1}
    assert counts[56] == {0: 2, 1: 1, 2: 1}
    assert counts[78] == {0: 1, 1: 1, 2: 1}
    assert counts[4] == {0: 1, 1: 1} and counts[48] == {0: 1, 1: 1, 2: 1}
    assert counts[59] == {0: 2, 1: 1, 2: 1, 3: 1}


def _minimal_matrices(es, rows):
    """Independently solve in NumPy and form the projected H and density at each k."""
    for k, wk in zip(es.kpoints, es.kweights):
        up, down, s = es.get_hamiltonian(k)
        v, u = np.linalg.eigh(s)
        x = u[:, v > es.tau] / np.sqrt(v[v > es.tau])
        w, q = np.linalg.eigh(s[np.ix_(rows, rows)])
        project = (q / np.sqrt(w)) @ q.conj().T @ s[rows]
        for h in (up, down):
            e, y = np.linalg.eigh(x.conj().T @ h @ x)
            e = e * HARTREE_EV - es.get_fermi_level()
            b = project @ x @ y
            f = 1 / (1 + np.exp(np.clip(e / (api.KB * es.temperature), -700, 700)))
            yield k, wk, (b * e) @ b.conj().T, (b * f) @ b.conj().T


def test_minimal_hydrogen(calc):
    es = calc.get_electronic_structure(molecule("H2"), kpts=[[0, 0, 0]])
    pairs = [(0, 1), (0, 0, (0, 0, 0))]
    expected = np.zeros(2)
    for _, _, h, p in _minimal_matrices(es, [0, 5]):
        expected += np.real([2 * h[0, 1] * p[1, 0], h[0, 0] * p[0, 0]])
    np.testing.assert_allclose(es.get_icohp(pairs), expected, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(es.get_icohp(pairs, orbitals=("p", "s")), 0)


def test_minimal_periodic_bonds(calc, monkeypatch):
    # Exactly three stored C–O images span the three translation classes.
    atoms = Atoms(
        "CO",
        positions=[[0, 0, 0], [1.16, 0, 0]],
        cell=[3.9, 16, 16],
        pbc=(True, False, False),
    )
    es = calc.get_electronic_structure(
        atoms, kpts=(3, 1, 1), max_matrices=1, projection="lowdin"
    )
    pairs = [(0, 1, (t, 0, 0)) for t in (-1, 0, 1)]
    weights = es.get_icohp(pairs)
    expected = 0
    image = 0
    matrices = list(_minimal_matrices(es, [0, 2, 3, 4, 13, 15, 16, 17]))
    for spin in (0, 1):
        ht = pt = 0
        for k, wk, h, p in matrices[spin::2]:
            expected += wk * 2 * np.trace(h[:4, 4:] @ p[4:, :4]).real
            phase = np.exp(-2j * np.pi * k[0])  # T = (-1, 0, 0)
            ht += wk * (phase.conj() * h[:4, 4:]).real
            pt += wk * (phase * p[4:, :4]).real
        image += 2 * np.trace(ht @ pt)
    assert weights.sum() == pytest.approx(expected, abs=1e-9)
    assert weights[0] == pytest.approx(image, abs=1e-9)
    reverse = [(1, 0, (-t, 0, 0)) for t in (-1, 0, 1)]
    np.testing.assert_allclose(es.get_icohp(reverse), weights, atol=1e-10)
    np.testing.assert_allclose(
        es.get_icohp(reverse, orbitals=("s", "p")),
        es.get_icohp(pairs, orbitals=("p", "s")),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        es.get_icohp(pairs, spin="up") + es.get_icohp(pairs, spin="down"),
        weights,
        atol=1e-10,
    )
    parts = sum(es.get_icohp(pairs, orbitals=(a, b)) for a in "sp" for b in "sp")
    np.testing.assert_allclose(parts, weights, atol=1e-10)
    monkeypatch.setattr(es, "_dos", lambda mass, *args: mass)
    mass = es.get_cohp(pairs)
    np.testing.assert_allclose(
        (mass * es._occupation).sum((1, 2, 3)), weights, atol=1e-10
    )
    with pytest.raises(ValueError, match="finer"):
        calc.get_electronic_structure(atoms, kpts=(2, 1, 1)).get_icohp(reverse)
    with pytest.raises(ValueError, match="pao"):
        calc.get_electronic_structure(atoms, kpts=es.kpoints).get_cohp(pairs)


def test_minimal_cohp_reuses_only_matching_weights(calc, monkeypatch):
    es = calc.get_electronic_structure(molecule("CO"))
    calls = 0
    bands = es._bands

    def count(*args, **kwargs):
        nonlocal calls
        calls += 1
        return bands(*args, **kwargs)

    monkeypatch.setattr(es, "_bands", count)
    expected = es.get_icohp([(0, 1)], orbitals=("s", "p"))
    es.get_cohp([(1, 0)], orbitals=("p", "s"), grid=[0.0], spin="up")
    assert calls == 1
    es.get_icohp([(0, 1)], orbitals=("p", "s"))
    es.get_icohp([(0, 0)], orbitals=("p", "s"))
    np.testing.assert_array_equal(es.get_icohp([(0, 1)], orbitals=("s", "p")), expected)
    assert calls == 4


@pytest.mark.parametrize("magnetic", [False, True])
def test_cached_mesh_projections(calc, monkeypatch, magnetic):
    if magnetic:
        atoms = bulk("Fe", "bcc", a=2.87)
        options = {"kpts": (3, 3, 3), "tau": 0.05}
        bonds = [(0, 0, (0, 0, 0))]
    else:
        atoms = Atoms(
            "CO", positions=[[0, 0, 0], [1.16, 0, 0]], cell=[3.9, 16, 16], pbc=True
        )
        options = {"kpts": (3, 1, 1), "projection": "lowdin", "tau": 0}
        bonds = [(0, 1, (-1, 0, 0)), (0, 1)]

    def analyses(es):
        return (
            es.get_eigenvalues(),
            es.get_charges(),
            es.get_icohp(bonds, basis="pao", spin="down"),
            es.get_density(shape=(6, 6, 6), spin="up", window=(-2, 1)),
            es.get_density(shape=(6, 6, 6)),
        )

    ref = calc.get_electronic_structure(atoms, **options)
    cached = calc.get_electronic_structure(atoms, cache_eigenvectors=True, **options)
    expected = analyses(ref)
    if magnetic:
        assert np.isnan(expected[0]).any()
    else:
        minimal = ref.get_icohp(bonds)

    def redundant(*args, **kwargs):
        pytest.fail("A cached analysis should not solve the PAO eigenproblem again")

    monkeypatch.setattr(api, "_solve", redundant)
    cached.max_matrices = 1
    for result, target in zip(analyses(cached), expected):
        np.testing.assert_allclose(result, target, atol=1e-10, rtol=0)
    if not magnetic:
        np.testing.assert_allclose(cached.get_icohp(bonds), minimal, atol=1e-10, rtol=0)


def test_repeated_mesh_reuses_geometry_and_conjugate_points(monkeypatch):
    """Reuse H₀ and S only for identical coordinates and restore the levels and projections
    for inversion partners (k and −k) in the input k-point order.
    """
    from cathamip.openmx.assembly import BatchH0

    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 6, 8], pbc=True)
    calc = CatHamIPCalculator(mode="h")
    refs = 0
    compact = BatchH0.compact

    def count(*args):
        nonlocal refs
        refs += 1
        return compact(*args)

    monkeypatch.setattr(BatchH0, "compact", count)
    p = np.array([0.125, 0.25, 0.0])
    both = calc.get_electronic_structure(
        atoms, kpts=[p, -p, p], kweights=[1, 2, 3], reference="absolute"
    )
    assert both.kmesh is None
    np.testing.assert_array_equal(both.kpoints, [p, -p, p])
    np.testing.assert_array_equal(both.kweights, np.array([1, 2, 3]) / 6)
    single = calc.get_electronic_structure(atoms, kpts=[-p], reference="absolute")
    assert refs == 1
    up, down, _ = both.get_hamiltonian()
    assert not np.shares_memory(up, down)
    # At extremely small widths, even the 40σ upper bound rounds to the level itself.
    level = both.get_eigenvalues()[0, 0, 0]
    assert both.get_dos([level], sigma=abs(np.spacing(level)) / 1000)[1][0] > 0
    for k in range(3):
        np.testing.assert_allclose(
            both.get_eigenvalues()[:, k], single.get_eigenvalues()[:, 0], atol=1e-9
        )
    grid = np.linspace(-15, 15, 61)
    np.testing.assert_allclose(
        both.get_pdos(orbitals=["s"], grid=grid)[1],
        single.get_pdos(orbitals=["s"], grid=grid)[1],
        atol=1e-9,
    )
    atoms.positions[1, 2] += 0.04
    alt = calc.get_electronic_structure(atoms, kpts=[p], reference="absolute")
    assert refs == 2
    assert not np.allclose(
        alt.get_eigenvalues(), single.get_eigenvalues(), equal_nan=True
    )


def test_calculator_moment_gate_keeps_efs(monkeypatch):
    """At logit = 0 the hard gate closes and the sigmoid gate gives g/2. Both modes give the
    same EFS and spin-averaged ΔH.
    """

    atoms = bulk("Fe", "bcc", a=2.87)
    monkeypatch.setenv("CATHAMIP_MOMENT_GATE", "hard")
    sigmoid_calc = CatHamIPCalculator(mode="efsh", moment_gate="sigmoid")
    hard_calc = CatHamIPCalculator(mode="efsh", moment_gate="hard")
    with torch.no_grad():
        for calc in (sigmoid_calc, hard_calc):
            head = calc.spin_model.moment
            for layer in (head.net[-1], head.gate[-1]):
                layer.weight.zero_()
            head.net[-1].bias.fill_(2)
            head.gate[-1].bias.zero_()

    sigmoid = sigmoid_calc.get_electronic_structure(atoms, kpts=(1, 1, 1))
    hard = hard_calc.get_electronic_structure(atoms, kpts=(1, 1, 1))
    np.testing.assert_array_equal(sigmoid.get_magnetic_moments(source="model"), [1])
    np.testing.assert_array_equal(hard.get_magnetic_moments(source="model"), [0])
    hu, hd, _ = hard.get_hamiltonian()
    np.testing.assert_array_equal(hu, hd)
    su, sd, _ = sigmoid.get_hamiltonian()
    assert np.max(abs(su - sd)) > 1e-6
    np.testing.assert_allclose((su + sd) / 2, hu, atol=1e-13)
    assert sigmoid_calc.get_potential_energy(atoms) == hard_calc.get_potential_energy(
        atoms
    )
    with pytest.raises(ValueError, match="moment_gate"):
        CatHamIPCalculator(moment_gate="unknown")
