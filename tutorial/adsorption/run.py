"""Compute the adsorption energy of CO on Pt(111) and the d-band centers of surface Pt atoms."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from ase.build import add_adsorbate, fcc111, molecule
from ase.constraints import FixAtoms
from ase.optimize import FIRE
from ase.visualize.plot import plot_atoms

from cathamip import CatHamIPCalculator


def main(device="cpu"):
    torch.set_num_threads(2)
    plt.switch_backend("Agg")
    calc = CatHamIPCalculator(device=device)

    co = molecule("CO")
    pt_slab = fcc111("Pt", size=(2, 2, 3), vacuum=10.0)
    pt_slab.set_constraint(FixAtoms(mask=pt_slab.get_tags() == 3))  # Fix bottom layer

    co.calc = calc
    gas_opt = FIRE(co)
    gas_opt.run(fmax=0.05)
    pt_slab.calc = calc
    slab_opt = FIRE(pt_slab)
    slab_opt.run(fmax=0.05)

    pt_co = pt_slab.copy()
    add_adsorbate(pt_co, co.copy(), height=1.85, position="ontop", mol_index=1)
    pt_co.calc = calc
    ads_opt = FIRE(pt_co)
    ads_opt.run(fmax=0.05)

    e_ads = (
        pt_co.get_potential_energy()
        - pt_slab.get_potential_energy()
        - co.get_potential_energy()
    )

    # CO atom order is O, C. In this 2×2 cell, all other surface Pt atoms are neighbors of the
    # adsorption site.
    oxygen, carbon = len(pt_slab), len(pt_slab) + 1
    top = np.flatnonzero(pt_slab.get_tags() == 1)
    distances = pt_co.get_distances(carbon, top, mic=True)
    site = int(top[distances.argmin()])
    neighbor = int(top[top != site][0])

    es_slab = calc.get_electronic_structure(pt_slab)
    es_co = calc.get_electronic_structure(pt_co)
    site_slab = es_slab.get_d_band_center([site])
    site_co = es_co.get_d_band_center([site])
    neighbor_slab = es_slab.get_d_band_center([neighbor])
    neighbor_co = es_co.get_d_band_center([neighbor])

    ax = es_co.plot_pdos([site], orbitals=["d"])
    es_slab.plot_pdos([site], orbitals=["d"], ax=ax)
    ax.legend(["CO/Pt(111)", "Pt(111)"], frameon=False)
    ax.axvline(site_co, color="C0", ls="--")
    ax.axvline(site_slab, color="C1", ls="--")
    ax.axvline(0, color="0.4", ls=":")
    ax.set(
        xlim=(-10, 5), xlabel=r"$E-E_{\mathrm{F}}$ (eV)", ylabel="Pt d PDOS (states/eV)"
    )
    figures = Path(__file__).with_name("figures")
    figures.mkdir(exist_ok=True)
    ax.figure.savefig(figures / "pdos.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)

    fig, axes = plt.subplots(1, 2, figsize=(6, 3), layout="constrained")
    colors = ["#adb6be"] * len(pt_co)
    colors[site], colors[neighbor] = "#e8ae50", "#58a8ac"
    colors[carbon], colors[oxygen] = "#41464d", "#cc5347"
    for ax, rotation in zip(axes, ("0x", "-90x"), strict=True):
        plot_atoms(
            pt_co, ax=ax, rotation=rotation, colors=colors, radii=0.8, show_unit_cell=0
        )
        ax.axis("off")
    fig.savefig(figures / "structure.png", dpi=150)
    plt.close(fig)

    # Use a common energy grid for the CSV, relative to each system's Fermi level.
    outputs = Path(__file__).with_name("outputs")
    outputs.mkdir(exist_ok=True)
    grid = np.linspace(-10, 5, 601)
    _, d_slab = es_slab.get_pdos([site], orbitals=["d"], grid=grid)
    _, d_co = es_co.get_pdos([site], orbitals=["d"], grid=grid)
    np.savetxt(
        outputs / "pdos.csv",
        np.column_stack((grid, d_slab, d_co)),
        delimiter=",",
        fmt="%.8g",
        comments="",
        header="E_minus_EF_eV,clean_Pt_d,adsorbed_Pt_d",
    )
    states = {}
    for name, opt in (("CO", gas_opt), ("clean", slab_opt), ("adsorbed", ads_opt)):
        atoms = opt.atoms
        states[name] = {
            "steps": opt.nsteps,
            "max_force_eV_per_A": float(
                np.linalg.norm(atoms.get_forces(), axis=1).max()
            ),
            "energy_eV": atoms.get_potential_energy(),
        }
    summary = {
        "states": states,
        "adsorption_eV": e_ads,
        "Pt_C_A": pt_co.get_distance(site, carbon, mic=True),
        "C_O_A": pt_co.get_distance(carbon, oxygen),
        "d_centers_eV": {
            "site": {"index": site, "clean": site_slab, "adsorbed": site_co},
            "neighbor": {
                "index": neighbor,
                "clean": neighbor_slab,
                "adsorbed": neighbor_co,
            },
        },
        "fermi_eV": {
            "clean": es_slab.get_fermi_level(),
            "adsorbed": es_co.get_fermi_level(),
        },
        "kmesh": {"clean": es_slab.kmesh, "adsorbed": es_co.kmesh},
    }
    (outputs / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Adsorption energy {e_ads:.4f} eV/CO")
    print(f"d-band center of Pt {site} beneath CO: {site_slab:.4f} → {site_co:.4f} eV")
    print(
        f"d-band center of neighboring Pt {neighbor}: {neighbor_slab:.4f} → {neighbor_co:.4f} eV"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    main(parser.parse_args().device)
