from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from ase.units import GPa, Hartree

from cathamip import CatHamIPCalculator, finetune
from cathamip.fine_tuning import _loss_term, align_energies, parity_values
from cathamip.openmx.records import OpenMXRecord, check_atomic_data
from cathamip.openmx.topology import RESOURCES

DATA = Path(__file__).resolve().parents[1] / "tutorial/fine_tuning/data"


def _expected_loss(values):
    total = 0.0
    for key, (ref, pred) in values.items():
        x = np.abs(pred - ref)
        if key == "hamiltonian":
            total += np.square(x).mean()
        else:
            weight = 0.1 if key == "stress" else 1.0
            total += weight * np.where(x <= 0.1, x**2, 0.2 * (x - 0.05)).mean()
    return total


@pytest.mark.parametrize("key", ["energy", "forces", "stress", "hamiltonian"])
def test_loss_term(key):
    # Cover both signs, the transition, and the linear tails.
    pred = torch.tensor([-0.3, -0.1, 0.05, 0.2], requires_grad=True)
    ref = torch.zeros_like(pred, dtype=torch.float64)
    loss = _loss_term(key, ref, pred)
    loss.backward()
    if key == "hamiltonian":
        expected = pred.detach().square().mean()
        gradient = 2 * pred.detach() / pred.numel()
    else:
        expected = (0.05 + 0.01 + 0.0025 + 0.03) / 4
        gradient = torch.tensor([-0.2, -0.2, 0.1, 0.2]) / 4
    assert loss.item() == pytest.approx(float(expected))
    torch.testing.assert_close(pred.grad, gradient)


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


def test_fit_energy_shift(tmp_path, calc):
    water = OpenMXRecord.load(DATA / "water-01.npz")
    energy = calc.get_potential_energy(water.atoms)
    train = replace(water, energy=energy + 0.6)
    val = replace(water, energy=energy - 2)
    output = tmp_path / "shift.pt"
    history = finetune(
        [train], [val], output, epochs=1, force_weight=0, stress_weight=0, h_weight=0
    )

    # For A = [2, 1], the unit ridge solution is A.T * 0.6 / (1 + 5).
    saved = torch.load(output, weights_only=True)
    assert saved["energy_shift_eV"] == pytest.approx({"H": 0.2, "O": 0.1})
    expected = calc.model.e0.clone()
    expected[1] += 0.2
    expected[8] += 0.1
    torch.testing.assert_close(
        CatHamIPCalculator(output).model.e0, expected, atol=1e-12, rtol=0
    )
    assert history[0]["train"] == pytest.approx(((0.6 - 0.5) / 3) ** 2)


@pytest.mark.parametrize("options", [{"fit_energy_shift": False}, {"energy_weight": 0}])
def test_skip_energy_shift(tmp_path, calc, options):
    water = OpenMXRecord.load(DATA / "water-01.npz")
    output = tmp_path / "no-shift.pt"
    finetune([water], [water], output, epochs=1, **options)
    assert "energy_shift_eV" not in torch.load(output, weights_only=True)
    assert torch.equal(CatHamIPCalculator(output).model.e0, calc.model.e0)


def test_finetune_and_reload(tmp_path, calc):
    train, val = (OpenMXRecord.load(DATA / f"water-{step:02d}.npz") for step in (1, 2))
    # Put these two energies on a common reference using the training frame alone.
    shift = calc.get_potential_energy(train.atoms) - train.energy
    train = replace(train, energy=train.energy + shift)
    val = replace(val, energy=val.energy + shift)

    before = _expected_loss(parity_values(calc, val))
    output = tmp_path / "water.pt"
    history = finetune([train], [val], output, epochs=2, learning_rate=3e-5)
    tuned = CatHamIPCalculator(output)
    assert torch.load(output, weights_only=True)["format"] == "cathamip.v1"
    values = parity_values(tuned, val)
    assert _expected_loss(values) == pytest.approx(min(row["val"] for row in history))
    assert _expected_loss(values) < before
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
    x = np.abs(pred - ref)
    before = np.where(x <= 0.1, x**2, 0.2 * (x - 0.05)).mean()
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


def test_partial_periodicity(tmp_path, calc):
    water = OpenMXRecord.load(DATA / "water-01.npz")
    assert water.atoms.pbc.all()
    water.atoms.pbc = [True, True, False]
    path = tmp_path / "slab.npz"
    water.save(path)
    slab = OpenMXRecord.load(path)
    np.testing.assert_array_equal(slab.atoms.pbc, water.atoms.pbc)
    values = parity_values(calc, slab)
    assert set(values) == {"energy", "forces", "hamiltonian"}
    with pytest.raises(ValueError, match="fully periodic"):
        finetune(
            [slab],
            [slab],
            tmp_path / "stress.pt",
            energy_weight=0,
            force_weight=0,
            h_weight=0,
        )


def test_finetune_arguments(tmp_path):
    record = OpenMXRecord.load(DATA / "water-01.npz")
    with pytest.raises(TypeError, match="fit_energy_shift"):
        finetune([record], [record], tmp_path / "out.pt", fit_energy_shift=1)
    with pytest.raises(ValueError, match="only one"):
        finetune([record], [record], tmp_path / "out.pt", lr=1e-4, learning_rate=1e-5)
    with pytest.raises(ValueError, match="positive learning rate"):
        finetune([record], [record], tmp_path / "out.pt", lr=0)
    with pytest.raises(ValueError, match="efsh"):
        parity_values(CatHamIPCalculator(mode="efs"), record)


@pytest.mark.skipif(
    not (RESOURCES / "cathamip_pbe_v1_pretrained.pt").is_file(),
    reason="requires pretrained weights",
)
def test_finetune_spin_degenerate_dataset(tmp_path):
    class Water(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            assert isinstance(index, int) and index == 0
            return OpenMXRecord.load(DATA / "water-01.npz")

    model = "cathamip_pbe_v1_pretrained"
    water = Water()
    output = tmp_path / "degenerate.pt"
    before = CatHamIPCalculator(model)
    ref, pred = parity_values(before, water[0])["hamiltonian"]
    history = finetune(
        water,
        water,
        output,
        model=model,
        device=torch.device("cpu"),
        epochs=1,
        lr=1e-5,
        energy_weight=0,
        force_weight=0,
        stress_weight=0,
    )
    after = CatHamIPCalculator(output)
    assert after.spin_model is None
    ref2, pred2 = parity_values(after, water[0])["hamiltonian"]
    np.testing.assert_array_equal(pred2[0], pred2[1])
    assert np.square(pred2 - ref2).mean() == pytest.approx(history[0]["val"])
    assert history[0]["val"] < np.square(pred - ref).mean()
    torch.testing.assert_close(
        before.model.efs.energy[0].weight, after.model.efs.energy[0].weight
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_finetune(tmp_path):
    from cathamip.fine_tuning import _values

    record = OpenMXRecord.load(DATA / "water-05.npz")
    (record,) = align_energies(
        [record], {"H": -13.554673319200774, "O": -437.9112150004064}
    )

    def losses_and_grads(device):
        calc = CatHamIPCalculator(device=device, moment_gate="hard")
        spin = calc.spin_model
        modules = (
            spin.base.efs.energy,
            spin.base.ham.onsite,
            spin.base.ham.offsite,
            spin.spin,
        )
        params = [
            p for module in modules for p in module.requires_grad_(True).parameters()
        ]
        values = _values(calc, record, training=True)
        for key, (ref, pred) in values.items():
            assert ref.device == pred.device == params[0].device
            loss = _loss_term(key, ref, pred)
            grads = torch.autograd.grad(
                loss, params, retain_graph=True, allow_unused=True
            )
            grad = torch.cat([g.flatten() for g in grads if g is not None]).cpu()
            assert grad.norm() > 0
            yield key, loss.detach().cpu(), grad

    cpu = losses_and_grads("cpu")
    cuda = losses_and_grads(torch.device("cuda"))
    for (name, ref, expected), (key, loss, grad) in zip(cpu, cuda, strict=True):
        assert key == name
        torch.testing.assert_close(loss, ref, rtol=2e-4, atol=1e-9)
        assert (grad - expected).norm() < 2e-4 * expected.norm(), name

    output = tmp_path / "cuda.pt"
    history = finetune([record], [record], output, device="cuda", epochs=1, lr=1e-5)
    tuned = CatHamIPCalculator(output, device="cuda", moment_gate="hard")
    error = _expected_loss(parity_values(tuned, record))
    assert error == pytest.approx(history[0]["val"], rel=2e-4)
    assert error < history[0]["train"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_triton_double_backward():
    from cathamip.model.fast import triton_available

    if not triton_available("cuda"):
        pytest.skip("requires Triton")
    from cathamip.model import _gate_kernel, _radial_kernel

    def derivatives(output, x, w, grad):
        dx, dw = torch.autograd.grad(output, (x, w), grad, create_graph=True)
        return torch.autograd.grad(dx.square().sum() + dw.square().sum(), (x, w, grad))

    groups = (0, 1, 0, 1)
    index = torch.tensor(groups, device="cuda")
    for rows in (1, 2, len(groups)):
        x = torch.randn(7, rows + 1, 64, device="cuda", requires_grad=True)[:, 1:]
        grad = torch.randn_like(x, requires_grad=True)
        if rows == len(groups):
            w = torch.randn(7, 2, 64, device="cuda", requires_grad=True)
            actual = _gate_kernel.product(x, w, groups, index)
            reference = x * w.index_select(1, index)
        else:
            w = torch.randn(7, 64, device="cuda", requires_grad=True)
            actual = _radial_kernel.product(x, w)
            reference = x * w.unsqueeze(1)
        torch.testing.assert_close(
            derivatives(actual, x, w, grad), derivatives(reference, x, w, grad)
        )
