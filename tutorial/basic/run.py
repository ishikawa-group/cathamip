"""H₂ single-point calculation and the spin-up and spin-down Hamiltonians and overlap
matrix in the PAO basis at Γ. Run from the repository root.
"""

import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from ase import Atoms
from ase.units import Bohr, Hartree
from matplotlib.figure import Figure
from scipy.linalg import eigh

from cathamip import CatHamIPCalculator
from cathamip.openmx._openmx_tables import section

HERE = Path(__file__).resolve().parent


def write_matrix_csv(path, matrix):
    labels = [f"H{i} {orb}" for i in range(2) for orb in ("s1", "s2", "px", "py", "pz")]
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["orbital", *labels])
        for label, row in zip(labels, matrix, strict=True):
            writer.writerow([label, *row])


def orbitals_on_axis(data_path, z, nuclei, coefficients):
    """Evaluate ψ(z) = Σ cᵢφᵢ(z) on the molecular axis. Coordinates are in Å and the PAO
    radial grid is in bohr.
    """
    data_path = Path(data_path)
    member = "PAO/H6.0.pao"
    if data_path.is_dir():
        pao = (data_path / member).read_text(encoding="utf-8")
    else:
        with ZipFile(data_path) as archive:
            pao = archive.read(member).decode(encoding="utf-8")
    s = np.loadtxt(section(pao, "pseudo.atomic.orbitals.L=0"), encoding="utf-8")
    p = np.loadtxt(section(pao, "pseudo.atomic.orbitals.L=1"), encoding="utf-8")

    basis = np.zeros((len(z), 10))
    for atom, center in enumerate(nuclei):
        dz = z - center
        r = abs(dz) / Bohr
        first = 5 * atom
        # Columns are log(r), r, R₁(r), R₂(r), etc. On the molecular axis, pₓ and pᵧ vanish.
        for j in (0, 1):
            basis[:, first + j] = np.interp(r, s[:, 1], s[:, 2 + j], right=0)
        basis[:, first + 4] = (
            np.sqrt(3) * np.sign(dz) * np.interp(r, p[:, 1], p[:, 2], left=0, right=0)
        )
    # Y₀₀ = 1/√(4π) and Y₁₀ = √(3/4π) cos θ. Choose the phase that makes the H0 s1 coefficient
    # positive.
    return (basis @ coefficients) * np.sign(coefficients[0]) / np.sqrt(4 * np.pi)


def plot_orbitals(path, onsite, levels, z, nuclei, psi):
    fig = Figure(figsize=(9, 3.8), layout="constrained")
    diagram, profiles = fig.subplots(1, 2)
    colors = ("#0072B2", "#C45100")
    labels = (r"$\sigma_g$", r"$\sigma_u^*$")
    for x in (-1, 1):
        diagram.hlines(onsite, x - 0.19, x + 0.19, color="0.30", linewidth=2.4)
        diagram.annotate(
            r"$s_1$", (x, onsite), (0, 5), textcoords="offset points", ha="center"
        )
        for level in levels:
            diagram.plot([0.81 * x, 0.25 * x], [onsite, level], ":", color="0.58")
    for level, color, label in zip(levels, colors, labels, strict=True):
        diagram.hlines(level, -0.25, 0.25, color=color, linewidth=3)
        diagram.annotate(
            label,
            (0, level),
            (0, -6),
            textcoords="offset points",
            ha="center",
            va="top",
            color=color,
            fontsize=13,
        )
    diagram.annotate(
        "↑↓",
        (0, levels[0]),
        (0, 2),
        textcoords="offset points",
        ha="center",
        fontsize=16,
    )
    diagram.set(
        xlim=(-1.3, 1.3), ylim=(levels[0] - 2.5, levels[1] + 2), ylabel=r"$E$ (eV)"
    )
    ticks = [levels[0], onsite, 0, levels[1]]
    diagram.set_yticks(ticks, [f"${e:+.3f}$" if e else "0" for e in ticks])
    diagram.set_xticks(
        [-1, 0, 1], [r"$\mathrm{H}_A$", r"$\mathrm{H}_2$", r"$\mathrm{H}_B$"]
    )
    diagram.tick_params(axis="x", length=0, labelsize=12)
    diagram.spines["bottom"].set_visible(False)

    profiles.axhline(0, color="0.50", linewidth=0.8)
    for atom, center in zip(("A", "B"), nuclei, strict=True):
        profiles.axvline(center, color="0.72", linestyle=":", linewidth=1)
        profiles.text(
            center,
            1.02,
            rf"$\mathrm{{H}}_{atom}$",
            transform=profiles.get_xaxis_transform(),
            ha="center",
        )
    for values, color, label, style in zip(
        psi.T, colors, labels, ("-", "--"), strict=True
    ):
        profiles.plot(z, values, color=color, label=label, ls=style, linewidth=2.2)
    profiles.set(
        xlim=(z[0], z[-1]), xlabel=r"$z$ (Å)", ylabel=r"$\psi(z)$ (bohr$^{-3/2}$)"
    )
    profiles.legend(frameon=False, loc="upper right")
    for ax in (diagram, profiles):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180)


def main(device="cpu"):
    torch.set_num_threads(2)
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[16] * 3, pbc=False)
    atoms.center()
    calc = CatHamIPCalculator(device=device)
    atoms.calc = calc
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    mean = calc.get_delta_h(atoms)

    es = calc.get_electronic_structure(atoms, reference="absolute")
    up, down, overlap = es.get_hamiltonian(k=(0, 0, 0))
    output = {"energy_eV": energy, "forces_eV_per_A": forces.tolist()}
    print(f"E = {energy:.8f} eV\nF (eV/Å) =\n{forces}")
    pairs = zip(mean["i"], mean["j"], mean["cell_shift"], mean["blocks"], strict=True)
    for i, j, shift, block in pairs:
        print(i, j, shift.tolist(), block.shape, mean["unit"])
    for name, matrix in (("S", overlap), ("H_up_Ha", up), ("H_down_Ha", down)):
        output[name] = matrix.real.tolist()
        print(name, matrix.shape, matrix.dtype, "row 0 =", matrix[0].real)

    levels = es.get_eigenvalues()[:, 0]
    output["levels_tau_0.01_eV"] = [spin[np.isfinite(spin)].tolist() for spin in levels]
    print("τ = 0.01: ↑/↓ (eV)", np.round(output["levels_tau_0.01_eV"], 5))

    # Compare full-basis molecular orbitals using the same H and S returned by the public API.
    s = overlap.real
    levels_up, c = eigh(up.real, s)
    output["levels_tau_0.0_eV"] = [
        (e * Hartree).tolist()
        for e in (levels_up, eigh(down.real, s, eigvals_only=True))
    ]
    output["overlap_eigenvalues"] = np.linalg.eigvalsh(s).tolist()
    for name, sign in (("sigma_g", 1), ("sigma_u", -1)):
        trial = np.zeros(10)
        trial[[0, 5]] = [1, sign]
        weights = abs(trial @ s @ c) ** 2 / (trial @ s @ trial)
        output[name + "_weights"] = weights.tolist()
        print(name, "squared overlap with each level", np.round(weights, 4))
    dest = HERE / "outputs"
    dest.mkdir(exist_ok=True)
    (dest / "matrices.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    h = up.real * Hartree
    write_matrix_csv(dest / "h2_H_up_eV.csv", h)
    write_matrix_csv(dest / "h2_S.csv", s)
    print(f"max |H↑ − H↓| = {np.max(abs(up - down)) * Hartree:g} eV")
    # Sum (bonding) and difference (antibonding) of the first s orbitals
    signs = np.array([1, -1])
    minimal = (h[0, 0] + signs * h[0, 5]) / (s[0, 0] + signs * s[0, 5])
    print("2 × 2 model using the first s orbital on each atom (eV)", minimal)

    indices = [np.argmax(output[name + "_weights"]) for name in ("sigma_g", "sigma_u")]
    nuclei = atoms.positions[:, 2] - atoms.positions[:, 2].mean()
    z = np.linspace(-2, 2, 801)
    psi = orbitals_on_axis(calc.data_path, z, nuclei, c[:, indices])
    plot_orbitals(
        dest / "h2_orbitals.png", h[0, 0], levels_up[indices] * Hartree, z, nuclei, psi
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    main(parser.parse_args().device)
