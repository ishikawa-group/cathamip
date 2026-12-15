"""PBE-D3 reference values and checks of energy, forces, and stress including periodic
images.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import molecule

from cathamip import CatHamIPCalculator
from cathamip.dftd3 import DFTD3


def inputs(*atoms):
    return (
        torch.from_numpy(np.concatenate([a.numbers for a in atoms])),
        torch.from_numpy(np.concatenate([a.positions for a in atoms])),
        torch.from_numpy(np.stack([a.cell.array for a in atoms])),
        torch.from_numpy(np.stack([a.pbc for a in atoms])),
        torch.from_numpy(np.repeat(np.arange(len(atoms)), [len(a) for a in atoms])),
    )


@pytest.mark.parametrize(
    "damping,atm,energy,force_z,stress_yy",
    [
        (
            "bj",
            False,
            -0.009781919990002766,
            9.572232496053266e-5,
            5.298814076720374e-9,
        ),
        (
            "zero",
            True,
            -0.00010570459904045311,
            5.953405620985231e-5,
            -6.942009633009397e-8,
        ),
    ],
)
def test_reference_water(damping, atm, energy, force_z, stress_yy):
    # Reference: torch-dftd 0.5.3, PBE, 14 Å, poly, float64. A vacuum cell makes stress
    # well-defined.
    water = molecule("H2O")
    water.center(vacuum=11)
    water.pbc = True
    out = DFTD3(damping=damping, three_body=atm)(*inputs(water))
    assert out["energy"].item() == pytest.approx(energy, abs=1e-13, rel=0)
    assert out["forces"][0, 2].item() == pytest.approx(force_z, abs=1e-13, rel=0)
    assert out["stress"][0, 1].item() == pytest.approx(stress_yy, abs=1e-15, rel=0)


def test_poly_switch_inside_custom_cutoff():
    # Without a vacuum cell, check smoothing of the pair term and coordination number 0.25 Å
    # inside the cutoff.
    co = Atoms("CO", positions=[[0, 0, 0], [2.75, 0, 0]])
    mod = DFTD3(cutoff=3.0)
    out = mod(*inputs(co), stress=False)
    assert mod.cnthr == 3.0
    assert out["energy"].item() == pytest.approx(-0.0048531409132733, abs=1e-13, rel=0)
    assert out["forces"][0, 0].item() == pytest.approx(
        0.040163832418816915, abs=1e-13, rel=0
    )
    co.positions[1, 0] = 3.01
    out = mod(*inputs(co), stress=False)
    assert out["energy"].item() == 0
    assert torch.count_nonzero(out["forces"]) == 0


def test_periodic_atm_batch_and_derivatives():
    skew = Atoms(
        "SiCO",
        scaled_positions=[[0.13, 0.22, 0.1], [0.34, 0.28, 0.31], [0.37, 0.43, 0.49]],
        cell=[[6.8, 0.2, 0.4], [1.3, 6.2, -0.1], [-0.7, 1.4, 7.1]],
        pbc=True,
    )
    slab = skew.copy()
    slab.pbc = [True, True, False]
    slab.positions[1] += 2 * slab.cell[1] - slab.cell[0]
    single_atom = Atoms("He", cell=[20, 20, 20])
    mod = DFTD3(three_body=True)
    structures = [skew, slab, single_atom]
    batch = mod(*inputs(*structures))
    individual = [mod(*inputs(a)) for a in structures]
    for key in batch:
        singles = torch.cat([out[key] for out in individual])
        torch.testing.assert_close(batch[key], singles, rtol=0, atol=1e-12)
    assert batch["energy"][0].item() == pytest.approx(
        -0.0740479798709303, abs=1e-12, rel=0
    )

    h = 1e-5
    energy = lambda a: mod(*inputs(a), forces=False, stress=False)["energy"].item()
    plus, minus = skew.copy(), skew.copy()
    plus.positions[2, 2] += h
    minus.positions[2, 2] -= h
    fd = (energy(minus) - energy(plus)) / (2 * h)
    assert batch["forces"][2, 2].item() == pytest.approx(fd, abs=1e-9, rel=0)
    shear = np.eye(3, k=2) * (h / 2)
    for a, sign in [(plus, 1), (minus, -1)]:
        a.positions = skew.positions
        a.set_cell(
            skew.cell.array @ (np.eye(3) + sign * (shear + shear.T)), scale_atoms=True
        )
    fd = (energy(plus) - energy(minus)) / (2 * h * skew.get_volume())
    assert batch["stress"][0, 4].item() == pytest.approx(fd, abs=1e-10, rel=0)


def test_calculator_adds_only_efs():
    a = molecule("H2O")
    a.center(vacuum=9)
    a.pbc = True
    base = CatHamIPCalculator(mode="efsh")
    off = CatHamIPCalculator(mode="efsh", dispersion=False)
    on = CatHamIPCalculator(
        mode="efsh", dispersion=True, d3_damping="zero", d3_three_body=True
    )
    for calc in (base, off, on):
        calc.calculate(a)
    assert base.d3 is off.d3 is None
    expected = DFTD3(damping="zero", three_body=True)(*inputs(a))
    for k in expected:
        np.testing.assert_array_equal(base.results[k], off.results[k])
        d3 = expected[k].numpy()
        np.testing.assert_allclose(
            on.results[k],
            off.results[k] + (d3 if k == "forces" else d3[0]),
            atol=1e-12,
            rtol=0,
        )
    for a_block, b_block in zip(
        on.results["delta_h"]["blocks"], base.results["delta_h"]["blocks"], strict=True
    ):
        np.testing.assert_array_equal(a_block, b_block)
