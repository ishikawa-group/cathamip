"""Compute the DOS, d-projected DOS, band structure, and magnetic moments of fcc Pt and
bcc Fe.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ase.build import bulk

from cathamip import CatHamIPCalculator


def main(device="cpu"):
    torch.set_num_threads(2)
    calc = CatHamIPCalculator(device=device, mode="h")
    dest = Path(__file__).with_name("figures")
    dest.mkdir(exist_ok=True)
    for symbol, crystal, a in (("Pt", "fcc", 3.98), ("Fe", "bcc", 2.87)):
        atoms = bulk(symbol, crystal, a=a)
        es = calc.get_electronic_structure(atoms, kpts=(8, 8, 8))
        center, gap = es.get_d_band_center(), es.get_band_gap()
        print(
            f"{symbol}: EF = {es.get_fermi_level():.5f} eV, d-band center = {center:.5f} eV, "
            f"gap = {gap:.5f} eV, moment = {es.get_magnetic_moments()[0]:.5f} μB"
        )
        if gap != 0:
            raise ValueError(
                f"No band crossing the Fermi level was found on the 8×8×8 k-point mesh for {symbol}"
            )
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
        grid = np.linspace(-10, 5, 401)
        es.plot_dos(ax=ax, grid=grid, label="Total", color="0.4")
        for spin, color in (("up", "#16738b"), ("down", "#ac5132")):
            es.plot_pdos(
                orbitals=["d"],
                spin=spin,
                ax=ax,
                grid=grid,
                label=f"d ({spin})",
                color=color,
            )
        ax.axvline(center, color="0.25", ls="--", label="d-band center")
        ax.set(xlim=(-10, 5), ylabel="DOS (states/eV)", title=f"{symbol} ({crystal})")
        ax.legend(frameon=False, fontsize=8)
        bands = es.get_band_structure()
        es.plot_band_structure(
            bands, ax=bx, colors=["#16738b", "#ac5132"], linewidth=0.65
        )
        fig.savefig(dest / f"{symbol}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    main(parser.parse_args().device)
