"""Energy (eV), forces (eV/Å), and tension-positive stress (eV/Å³) from the distributed
weights.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from scipy.spatial.transform import Rotation


def energy_forces(calc, atoms):
    calc.calculate(atoms, ["energy", "forces"])
    return calc.results["energy"], calc.results["forces"]


def test_energy_derivatives(calc):
    atoms = bulk("Fe", "bcc", a=2.90, cubic=True)
    atoms.positions[1] += [0.07, -0.03, 0.04]
    calc.calculate(atoms, ["forces", "stress"])
    force = calc.results["forces"][1, 0]
    stress = calc.results["stress"].copy()
    # ε32 ≈ 1.2e−7. Finite differences amplify atomic energy roundoff (a few µeV) by 1/h.
    # With a step of h = 0.002 Å (0.002 for the dimensionless strain), the force error is a few meV/Å.
    # For stress, divide by the volume as well.
    h = 0.002
    plus, minus = atoms.copy(), atoms.copy()
    plus.positions[1, 0] += h
    minus.positions[1, 0] -= h
    fd = (calc.get_potential_energy(minus) - calc.get_potential_energy(plus)) / (2 * h)
    assert abs(force) > 0.05
    assert force == pytest.approx(fd, abs=0.003)
    for voigt, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        strain = np.zeros((3, 3))
        strain[i, j] += h / 2
        strain[j, i] += h / 2
        for b, sign in ((plus, 1), (minus, -1)):
            b.positions = atoms.positions
            b.set_cell(atoms.cell, scale_atoms=False)
            b.set_cell(atoms.cell @ (np.eye(3) + sign * strain), scale_atoms=True)
        fd = (calc.get_potential_energy(plus) - calc.get_potential_energy(minus)) / (
            2 * h * atoms.get_volume()
        )
        assert stress[voigt] == pytest.approx(fd, abs=1.5e-4)


def test_rigid_motion_and_permutation(calc):
    atoms = Atoms("CO", positions=[[0.2, -0.3, 0.15], [0.51, 0.07, 1.19]])
    e, f = energy_forces(calc, atoms)
    rotation = Rotation.from_rotvec([0.48, 0.73, -0.31]).as_matrix()
    moved = atoms.copy()
    moved.translate([0.6, -1.2, 0.5])
    rotated = atoms.copy()
    rotated.positions = atoms.positions @ rotation.T
    for a, expected in (
        (moved, f),
        (rotated, f @ rotation.T),
        (atoms[[1, 0]], f[[1, 0]]),
    ):
        energy, forces = energy_forces(calc, a)
        assert energy == pytest.approx(e, abs=1e-5)
        np.testing.assert_allclose(forces, expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("skew", [False, True], ids=["cubic", "triclinic"])
def test_periodic_images_and_extensivity(calc, skew):
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    if skew:
        atoms.set_cell(
            [[2.87, 0.12, 0.05], [0.24, 2.94, 0.19], [0.18, -0.13, 2.8]],
            scale_atoms=True,
        )
    atoms.positions[1] += [0.08, 0.03, -0.04]
    # Cell edges are shorter than 5 Å, so several translated images of the same atom enter the
    # neighbor graph.
    e, f = energy_forces(calc, atoms)
    assert np.linalg.norm(f) > 0.05
    shifted = atoms.copy()
    shifted.positions[0] += atoms.cell[0] - atoms.cell[1]
    for other, copies in ((shifted, 1), (atoms.repeat((2, 2, 2)), 8)):
        energy, forces = energy_forces(calc, other)
        assert energy / copies == pytest.approx(e, abs=1e-5)
        np.testing.assert_allclose(forces, np.tile(f, (copies, 1)), atol=9e-5, rtol=0)


def test_isolated_molecule_in_large_box(calc):
    atoms = Atoms("H2", positions=[[2, 3, 4], [2.2, 3.2, 4.73]], cell=[16] * 3)
    energy, forces = energy_forces(calc, atoms)
    atoms.pbc = True
    periodic, periodic_forces = energy_forces(calc, atoms)
    assert periodic == pytest.approx(energy, abs=1e-6)
    np.testing.assert_allclose(periodic_forces, forces, atol=2e-6, rtol=0)


def test_periodic_graph_matches_ase_at_cutoff():
    from ase.neighborlist import primitive_neighbor_list

    from cathamip.openmx.topology import pairs

    # Include repeated images, atoms outside the primary cell, and a pair
    # exactly at the strict cutoff.
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((4, 2, 1))
    atoms.cell[1, 0] += 1.2
    atoms.positions[1] = [5.0, 0.0, 0.0]
    atoms.positions[2] += atoms.cell[2] - atoms.cell[1]
    cell, pos = atoms.cell.array, atoms.positions
    i, j, shifts = primitive_neighbor_list(
        "ijS", atoms.pbc, cell, pos, 5.0, self_interaction=False
    )
    order = np.lexsort((*shifts.T[::-1], shifts.any(axis=1), j, i))
    actual = pairs(atoms.numbers, pos, cell, atoms.pbc, 5.0)
    for result, reference in zip(actual, (i, j, shifts), strict=True):
        np.testing.assert_array_equal(result, reference[order])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stress_in_cuda_graph():
    from cathamip.calculator import CatHamIPCalculator, ase_inputs

    model = CatHamIPCalculator(mode="efs", device="cuda").model
    inputs, _, _ = ase_inputs(bulk("Si", "diamond", cubic=True), "cuda")
    properties = ["energy", "forces", "stress"]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model(inputs, properties)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = model(inputs, properties)
    inputs.pos[0, 0] += 0.02
    graph.replay()
    expected = model(inputs, properties)
    torch.testing.assert_close(result["stress"], expected["stress"], atol=1e-6, rtol=0)
