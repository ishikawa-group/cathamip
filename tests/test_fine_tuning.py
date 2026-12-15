from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from ase.units import GPa, Hartree

from cathamip import CatHamIPCalculator, finetune
from cathamip.fine_tuning import align_energies, parity_values
from cathamip.openmx.records import OpenMXRecord, check_atomic_data
from cathamip.openmx.topology import RESOURCES

DATA = Path(__file__).resolve().parents[1] / "tutorial/fine_tuning/data"


def test_align_energies(calc):
    water = OpenMXRecord.load(DATA / "water-01.npz")
    energy = water.energy
    dft = {"H": -13.5, "O": -438.0}
    hydrogen, oxygen = calc.model.e0[[1, 8]].tolist()
    (aligned,) = align_energies([water], dft)
    expected = energy + 2 * (hydrogen - dft["H"]) + (oxygen - dft["O"])
    assert aligned.energy == pytest.approx(expected, rel=0, abs=1e-12)
    assert water.energy == energy
    np.testing.assert_array_equal(aligned.h_up, water.h_up)


def test_finetune_and_reload(tmp_path, calc):
    train, val = (OpenMXRecord.load(DATA / f"water-{step:02d}.npz") for step in (1, 2))
    # Put these two energies on a common reference using the training frame alone.
    shift = calc.get_potential_energy(train.atoms) - train.energy
    train = replace(train, energy=train.energy + shift)
    val = replace(val, energy=val.energy + shift)

    def mse(model):
        return sum(
            np.square(y - x).mean() for x, y in parity_values(model, val).values()
        )

    before = mse(calc)
    output = tmp_path / "water.pt"
    history = finetune([train], [val], output, epochs=2, learning_rate=3e-5)
    tuned = CatHamIPCalculator(output)
    assert torch.load(output, weights_only=True)["format"] == "cathamip.v1"
    assert mse(tuned) == pytest.approx(min(row["val"] for row in history))
    assert mse(tuned) < before
    values = parity_values(tuned, val)
    assert values["energy"][1] == pytest.approx(
        tuned.get_potential_energy(val.atoms) / 3
    )
    np.testing.assert_allclose(
        values["forces"][1], tuned.get_forces(val.atoms), atol=1e-5
    )
    np.testing.assert_allclose(
        values["stress"][1], tuned.get_stress(val.atoms) / GPa, atol=1e-5
    )


def test_h_gauge_preserves_spin_splitting(calc):
    record = OpenMXRecord.load(DATA / "water-01.npz")

    def residual(up, down):
        ref, pred = parity_values(calc, replace(record, h_up=up, h_down=down))[
            "hamiltonian"
        ]
        return pred - ref

    base = residual(record.h_up, record.h_down)
    offset = 0.3 * record.overlap
    np.testing.assert_allclose(
        residual(record.h_up + offset, record.h_down + offset), base, atol=1e-12
    )
    np.testing.assert_allclose(
        residual(record.h_up + offset, record.h_down - offset) - base,
        np.stack((-offset, offset)) * Hartree,
        atol=1e-12,
    )


@pytest.mark.parametrize("property_name", ["forces", "stress"])
def test_derivative_loss_updates_energy_readout(tmp_path, calc, property_name):
    record = OpenMXRecord.load(DATA / "water-05.npz")
    output = tmp_path / "derivative.pt"
    ref, pred = parity_values(calc, record)[property_name]
    before = np.square(pred - ref).mean()
    history = finetune(
        [record],
        [record],
        output,
        epochs=1,
        learning_rate=1e-5,
        energy_weight=0,
        force_weight=int(property_name == "forces"),
        stress_weight=int(property_name == "stress"),
        h_weight=0,
    )
    assert history[0]["val"] < before


def test_atomic_data_mismatch(tmp_path):
    with pytest.raises(ValueError, match="PAO/VPS for H"):
        check_atomic_data({"H": ("H6.0-s1p1", "H_PBE19")}, tmp_path)
    with ZipFile(RESOURCES / "DFT_DATA19.zip") as archive:
        archive.extract("PAO/H6.0.pao", tmp_path)
        file = Path(archive.extract("VPS/H_PBE19.vps", tmp_path))
    species = {"H": ("H6.0-s2p1", "H_PBE19")}
    check_atomic_data(species, tmp_path)
    file.write_bytes(b"different pseudopotential")
    with pytest.raises(ValueError, match="VPS/H_PBE19.vps"):
        check_atomic_data(species, tmp_path)
