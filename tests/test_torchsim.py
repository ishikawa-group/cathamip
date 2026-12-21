"""CPU integration tests with the optional TorchSim dependency installed."""

import numpy as np
import pytest
import torch
from ase.build import bulk, molecule
from ase.stress import full_3x3_to_voigt_6_stress

ts = pytest.importorskip("torch_sim")
from cathamip.calculator import CatHamIPCalculator
from cathamip.torchsim import CatHamIPTorchSim


@pytest.mark.parametrize("dispersion", [False, True])
def test_batched_efs_matches_ase(dispersion):
    model = CatHamIPTorchSim(dispersion=dispersion)
    calc = CatHamIPCalculator(mode="efs", dispersion=dispersion)
    cells = [
        bulk("Mg", "hcp", a=3.21, c=5.21),
        bulk("Si", "diamond", a=5.43, cubic=True),
    ]
    cells[0].positions[0] += cells[0].cell[0] + [0.05, -0.03, 0.02]
    state = ts.io.atoms_to_state(cells, device=model.device, dtype=model.dtype)
    forwards = []
    batches = []
    if dispersion:
        model.d3.register_forward_hook(
            lambda _, args, out: batches.append(len(args[2]))
        )
    with (
        model.model.register_forward_hook(lambda *args: forwards.append(1)),
        torch.no_grad(),
    ):
        result = model(state)
    assert forwards == [1]
    assert batches == ([2] if dispersion else [])
    for i, a in enumerate(cells):
        calc.calculate(a, ["energy", "forces", "stress"])
        np.testing.assert_allclose(
            result["energy"][i], calc.results["energy"], atol=2e-5, rtol=0
        )
        np.testing.assert_allclose(
            result["forces"][state.system_idx == i],
            calc.results["forces"],
            atol=1e-5,
            rtol=0,
        )
        np.testing.assert_allclose(
            full_3x3_to_voigt_6_stress(result["stress"][i].numpy()),
            calc.results["stress"],
            atol=1e-6,
            rtol=0,
        )
    gas = ts.io.atoms_to_state(
        [molecule("H2O")], device=model.device, dtype=model.dtype
    )
    with pytest.raises(ValueError, match="all axes periodic"):
        model(gas)
    model.compute_stress = False
    assert set(model(gas)) == {"energy", "forces"}
    gas.atomic_numbers[0] = 0
    with pytest.raises(ValueError, match="elements unsupported by the model"):
        model(gas)


def test_stress_has_energy_derivative_sign_volume_and_shear():
    model = CatHamIPTorchSim(dtype=torch.float64)
    a = bulk("NaCl", "rocksalt", a=5.64)
    a.set_cell(
        a.cell @ np.array([[1.04, 0.06, -0.035], [0.01, 0.98, 0.04], [0, 0.02, 1.01]]),
        scale_atoms=True,
    )
    a.positions[0] += [0.05, -0.03, 0.02]

    def forward(cells):
        return model(
            ts.io.atoms_to_state(cells, device=model.device, dtype=model.dtype)
        )

    stress = full_3x3_to_voigt_6_stress(forward([a])["stress"][0].numpy())
    model.compute_stress = model.compute_forces = False
    strained = []
    h = 2.0e-5
    for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
        eps = np.zeros((3, 3))
        eps[i, j] += h / 2
        eps[j, i] += h / 2
        for sign in (1, -1):
            b = a.copy()
            b.set_cell(a.cell @ (np.eye(3) + sign * eps), scale_atoms=True)
            strained.append(b)
    energy = forward(strained)["energy"].numpy().reshape(6, 2)
    np.testing.assert_allclose(
        stress,
        (energy[:, 0] - energy[:, 1]) / (2 * h * a.get_volume()),
        atol=2e-7,
        rtol=0,
    )


def test_compiled_batches(monkeypatch):
    compile_module = torch.nn.Module.compile

    def trace(module, **kwargs):
        compile_module(module, backend="eager", **kwargs)

    monkeypatch.setattr(torch.nn.Module, "compile", trace)
    model = CatHamIPTorchSim(compile_model=True)
    eager = CatHamIPTorchSim()
    cell = bulk("Si", "diamond", a=5.43, cubic=True)
    cell.positions[0] += [0.07, -0.02, 0.03]
    for count in (1, 3, 1):
        state = ts.io.atoms_to_state(
            [cell.copy() for _ in range(count)], device=model.device, dtype=model.dtype
        )
        torch.testing.assert_close(model(state), eager(state), rtol=0, atol=1e-6)
