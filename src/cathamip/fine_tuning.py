"""Fine-tuning of energy and Hamiltonian readouts on CPU or CUDA."""

import math
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from ase.data import chemical_symbols
from ase.units import GPa, Hartree
from torch.nn.functional import huber_loss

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


@torch.no_grad()
def _fit_energy_shift(calc, train, e0):
    """Fit per-element offsets to total energy residuals and update e0 in place."""
    counts = np.empty((len(train), len(e0)))
    residuals = np.empty(len(train))
    for i in range(len(train)):
        record = train[i]
        calc.calculate(record.atoms, ["energy"])
        counts[i] = np.bincount(record.atoms.numbers, minlength=len(e0))
        residuals[i] = record.energy - calc.results["energy"]

    # Unit ridge regularization leaves absent elements unchanged.
    shift = np.linalg.solve(counts.T @ counts + np.eye(len(e0)), counts.T @ residuals)
    e0.add_(e0.new_tensor(shift))
    return {
        chemical_symbols[z]: float(shift[z]) for z in np.flatnonzero(counts.any(axis=0))
    }


def _aligned_delta_h(mean, diff, record):
    """Remove a least-squares energy-origin shift shared by both spin channels."""
    overlap = torch.as_tensor(record.overlap, dtype=torch.float64, device=mean.device)
    target = torch.as_tensor(
        np.stack((record.h_up - record.h0, record.h_down - record.h0)),
        device=mean.device,
        dtype=torch.float64,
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
    device = calc.device
    graph, pairs, _ = ase_inputs(atoms, device, with_h=True, cutoff=calc.model.cutoff)
    properties = ["energy", "forces"]
    if atoms.pbc.all():
        properties.append("stress")
    efs = calc.model if calc.spin_model is not None else calc.model.efs
    # Both readouts use the same frozen features. EFS detaches them for ΔH.
    energy = efs(graph, properties, create_graph=training, return_node_features=True)
    with torch.set_grad_enabled(training):
        mean, diff, _ = calc._compact_blocks(
            graph,
            pairs,
            atoms.numbers,
            record.overlap,
            node_features=energy["node_features"],
        )
        values = {
            "energy": (
                torch.as_tensor(
                    record.energy / len(atoms), device=device, dtype=torch.float64
                ),
                energy["energy"][0] / len(atoms),
            ),
            "forces": (torch.as_tensor(record.forces, device=device), energy["forces"]),
        }
        if "stress" in energy:
            values["stress"] = (
                torch.as_tensor(record.stress, device=device) / GPa,
                energy["stress"][0] / GPa,
            )
        values["hamiltonian"] = _aligned_delta_h(mean, diff, record)
        return values


def parity_values(calc, record):
    """Return (reference, prediction) NumPy arrays using the calculator's device.

    Units are eV/atom, eV/Å, GPa and eV for energy, forces, stress and ΔH.
    Stress is included for fully periodic structures.
    """
    if calc.mode != "efsh":
        raise ValueError("Parity values require a calculator in efsh mode")
    return {
        key: tuple(x.detach().cpu().numpy() for x in pair)
        for key, pair in _values(calc, record).items()
    }


def _loss_term(key, ref, pred):
    error = pred - ref
    if key == "hamiltonian":
        return error.square().mean()
    return 2 * huber_loss(error, torch.zeros_like(error), delta=0.1)


def finetune(
    train,
    val,
    output,
    *,
    model="cathamip_pbe_v1_ft",
    device="cpu",
    epochs=5,
    lr=None,
    learning_rate=None,
    fit_energy_shift=True,
    energy_weight=1.0,
    force_weight=1.0,
    stress_weight=0.1,
    h_weight=1.0,
    seed=42,
):
    """Fine-tune a cathamip.v1 checkpoint on a CPU or CUDA device.

    device accepts a string or torch.device and defaults to "cpu".
    Pass lists or map-style datasets of OpenMXRecord objects as train and val.
    Adam updates the readouts once per structure. The learning rate lr defaults
    to 1e-4. The equivalent keyword learning_rate is also accepted.

    Supply energies on the desired reference scale. With fit_energy_shift=True
    (default) and a positive energy_weight, fit an offset per element before
    training. Regress the training total energy residuals (reference minus
    prediction, in eV) on atom counts with a unit ridge penalty. Add the offsets
    to e0 and save them by element symbol in energy_shift_eV in the checkpoint.
    Set fit_energy_shift=False to keep the starting reference energies.

    For each structure, use twice the mean Huber loss with delta=0.1 for
    energy per atom (eV/atom), force components (eV/Å), and Voigt stress
    components (GPa, positive in tension). Their default weights are 1, 1,
    and 0.1, respectively. Stress contributes only for fully periodic structures.
    Add the mean squared error of ΔH in eV with a default weight of 1.
    Both ΔH targets are H_s − H₀. For each structure, subtract c S from both
    predicted spin matrices, where c minimizes the sum of squared residuals
    over the two spins and all native entries of representative PAO blocks.
    This removes the arbitrary energy origin and preserves the spin splitting.

    Update the energy MLP and the on-site and intersite orbital maps. Collinear
    models also update the spin-splitting readout. Spin-degenerate models predict
    the same ΔH for both spins. Force and stress errors propagate through energy
    derivatives.
    Save the weights with the lowest validation loss to output and return the loss history.
    """
    if not isinstance(fit_energy_shift, bool):
        raise TypeError("fit_energy_shift must be True or False")
    if learning_rate is not None:
        if lr is not None:
            raise ValueError("Specify only one of lr and learning_rate")
        lr = learning_rate
    if lr is None:
        lr = 1e-4
    weights = {
        "energy": energy_weight,
        "forces": force_weight,
        "stress": stress_weight,
        "hamiltonian": h_weight,
    }
    if (
        len(train) == 0
        or len(val) == 0
        or epochs < 1
        or not math.isfinite(lr)
        or lr <= 0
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
    calc = CatHamIPCalculator(model=model, device=device, moment_gate="hard")
    spin = calc.spin_model
    joint = spin.base if spin is not None else calc.model
    network = spin if spin is not None else joint
    if fit_energy_shift and energy_weight > 0:
        calc._checkpoint_metadata["energy_shift_eV"] = _fit_energy_shift(
            calc, train, joint.efs.e0
        )
    for module in (joint.efs.energy, joint.ham.onsite, joint.ham.offsite):
        module.requires_grad_(True)
    if spin is not None:
        spin.spin.requires_grad_(True)
    optimizer = torch.optim.Adam(
        (p for p in network.parameters() if p.requires_grad), lr=lr
    )

    def loss(record, training):
        values = _values(calc, record, training=training)
        terms = [
            weights[key] * _loss_term(key, ref, pred)
            for key, (ref, pred) in values.items()
            if weights[key]
        ]
        if not terms:
            raise ValueError(
                "Stress-only fine-tuning requires fully periodic structures"
            )
        result = sum(terms)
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
            for idx in rng.permutation(len(train)).tolist():
                optimizer.zero_grad(set_to_none=True)
                error = loss(train[idx], True)
                error.backward()
                optimizer.step()
                total += error.detach().item()
            validation = sum(loss(val[i], False).item() for i in range(len(val)))
            validation /= len(val)
            history.append(
                {"epoch": epoch, "train": total / len(train), "val": validation}
            )
            if validation < best:
                best = validation
                torch.save(
                    {**calc._checkpoint_metadata, "state_dict": network.state_dict()},
                    temp,
                )
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return history
