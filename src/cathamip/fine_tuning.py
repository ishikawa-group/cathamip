"""CPU fine-tuning of the energy and spin-polarized Hamiltonian readouts."""

import math
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from ase.data import chemical_symbols
from ase.units import GPa, Hartree

from .calculator import CatHamIPCalculator, ase_inputs, list_models
from .openmx.topology import RESOURCES


def align_energies(records, isolated_atom_energies, model="cathamip_pbe_v1_ft"):
    """Return OpenMXRecord objects with DFT total energies on the model's energy scale (eV).

    isolated_atom_energies maps each element symbol to its isolated-atom DFT energy
    in eV. For each atom, add the reference energy from the selected weights minus
    the isolated-atom DFT energy. The input records are unchanged.
    """
    calc = CatHamIPCalculator(model=model, mode="efs")
    model_e0 = calc.model.e0.tolist()

    def atomic_shift(z):
        symbol = chemical_symbols[z]
        if z not in calc.supported_z:
            raise ValueError(
                f"The model weights contain no reference energy for {symbol}"
            )
        if symbol not in isolated_atom_energies:
            raise ValueError(f"Provide the isolated-atom DFT energy for {symbol}")
        energy = float(isolated_atom_energies[symbol])
        if not math.isfinite(energy):
            raise ValueError(
                f"The isolated-atom DFT energy for {symbol} must be a finite value in eV"
            )
        return model_e0[z] - energy

    aligned = []
    for record in records:
        shift = sum(atomic_shift(z) for z in record.atoms.numbers)
        aligned.append(replace(record, energy=record.energy + shift))
    return aligned


def _aligned_delta_h(mean, diff, record):
    """Remove a least-squares energy-origin shift shared by both spin channels."""
    overlap = torch.as_tensor(record.overlap, dtype=torch.float64)
    target = torch.as_tensor(
        np.stack((record.h_up - record.h0, record.h_down - record.h0))
    )
    mean, diff = mean.double(), diff.double()
    shift = torch.dot(mean - target.mean(dim=0), overlap) / overlap.square().sum()
    prediction = torch.stack((mean + diff, mean - diff)) - shift * overlap
    return target * Hartree, prediction * Hartree


@torch.enable_grad()
def _values(calc, record, *, training=False):
    atoms = record.atoms
    unknown = set(atoms.numbers) - calc.supported_z
    if unknown:
        raise ValueError(f"Unsupported atomic numbers: {sorted(unknown)}")
    graph, pairs, _ = ase_inputs(atoms, "cpu", with_h=True, cutoff=calc.model.cutoff)
    energy = calc.spin_model.base.efs(
        graph, ("energy", "forces", "stress"), create_graph=training
    )
    with torch.set_grad_enabled(training):
        mean, diff, _ = calc._compact_blocks(
            graph, pairs, atoms.numbers, record.overlap
        )
        return {
            "energy": (
                torch.as_tensor(record.energy / len(atoms), dtype=torch.float64),
                energy["energy"][0] / len(atoms),
            ),
            "forces": (torch.as_tensor(record.forces), energy["forces"]),
            "stress": (torch.as_tensor(record.stress) / GPa, energy["stress"][0] / GPa),
            "hamiltonian": _aligned_delta_h(mean, diff, record),
        }


def parity_values(calc, record):
    """Return (reference, prediction) arrays in eV/atom, eV/Å, GPa and eV."""
    if calc.spin_model is None or calc.device.type != "cpu":
        raise ValueError(
            "Parity values require a collinear spin-polarized calculator on the CPU in efsh mode"
        )
    return {
        key: tuple(x.detach().cpu().numpy() for x in pair)
        for key, pair in _values(calc, record).items()
    }


def finetune(
    train,
    val,
    output,
    *,
    model="cathamip_pbe_v1_ft",
    epochs=5,
    learning_rate=1e-4,
    energy_weight=1.0,
    force_weight=1.0,
    stress_weight=1.0,
    h_weight=1.0,
    seed=42,
):
    """Fine-tune a collinear cathamip.v1 checkpoint on the CPU.

    train and val contain OpenMXRecord objects. Supply energies on the desired
    reference scale. The loss is a weighted sum of per-structure mean squared
    errors in eV/atom (E), eV/Å (F), GPa (Voigt stress, positive in tension), and eV (ΔH).
    Both ΔH targets are H_s − H₀. For each structure, subtract c S from both
    predicted spin matrices, where c minimizes the sum of squared residuals
    over the two spins and all native entries of representative PAO blocks.
    This removes the arbitrary energy origin and preserves the spin splitting.

    Only the energy MLP, on-site and intersite orbital maps, and spin-splitting readout
    are updated. Force and stress errors reach them through derivatives of the energy.
    Save the weights with the lowest validation loss to output and return the loss history.
    """
    weights = {
        "energy": energy_weight,
        "forces": force_weight,
        "stress": stress_weight,
        "hamiltonian": h_weight,
    }
    if (
        not train
        or not val
        or epochs < 1
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError(
            "Provide training and validation records, a positive number of epochs, and a positive learning rate"
        )
    if not all(math.isfinite(w) and w >= 0 for w in weights.values()) or not any(
        weights.values()
    ):
        raise ValueError(
            "Loss weights must be finite and nonnegative, with at least one positive"
        )
    output = Path(output)
    if output.resolve() in {
        (RESOURCES / item["file"]).resolve() for item in list_models().values()
    }:
        raise ValueError("Choose a separate output file for the fine-tuned weights")
    calc = CatHamIPCalculator(model=model, device="cpu", moment_gate="hard")
    spin = calc.spin_model
    if spin is None:
        raise ValueError("Fine-tuning requires a collinear spin-polarized checkpoint")
    for module in (
        spin.base.efs.energy,
        spin.base.ham.onsite,
        spin.base.ham.offsite,
        spin.spin,
    ):
        module.requires_grad_(True)
    optimizer = torch.optim.Adam(
        (p for p in spin.parameters() if p.requires_grad), lr=learning_rate
    )

    def loss(record, training):
        values = _values(calc, record, training=training)
        result = sum(
            w * (values[key][1] - values[key][0]).square().mean()
            for key, w in weights.items()
            if w
        )
        if not torch.isfinite(result):
            raise ValueError("Non-finite EFSH loss")
        return result

    history = []
    rng = np.random.default_rng(seed)
    best = math.inf
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".pt", delete=False) as file:
        temp = Path(file.name)
    try:
        for epoch in range(1, epochs + 1):
            total = 0.0
            for idx in rng.permutation(len(train)):
                optimizer.zero_grad(set_to_none=True)
                error = loss(train[idx], True)
                error.backward()
                optimizer.step()
                total += error.detach().item()
            validation = sum(loss(record, False).item() for record in val) / len(val)
            history.append(
                {"epoch": epoch, "train": total / len(train), "val": validation}
            )
            if validation < best:
                best = validation
                torch.save(
                    {**calc._checkpoint_metadata, "state_dict": spin.state_dict()}, temp
                )
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return history
