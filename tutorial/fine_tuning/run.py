"""Fine-tune the collinear model and compare predictions with OpenMX for each split."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cathamip import CatHamIPCalculator, finetune
from cathamip.fine_tuning import align_energies, parity_values
from cathamip.openmx.records import OpenMXRecord

HERE = Path(__file__).resolve().parent
MODEL = "cathamip_pbe_v1_ft"
SEED = 42
LABELS = {
    "energy": ("E / atom", "eV/atom"),
    "forces": ("Force", "eV/Å"),
    "stress": ("Stress", "GPa"),
    "hamiltonian": ("ΔH (both spins)", "eV"),
}


def evaluate(calc, records):
    frames = [parity_values(calc, record) for record in records]
    return {
        key: tuple(
            np.concatenate([frame[key][side].ravel() for frame in frames])
            for side in range(2)
        )
        for key in LABELS
    }


def plot(split, before, after, dest):
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.4), layout="constrained")
    for ax, (key, (quantity, unit)) in zip(axes.flat, LABELS.items(), strict=True):
        for values, label, color, marker in (
            (before, "Before", "#bc5b19", "x"),
            (after, "After", "#236a99", "+"),
        ):
            ref, pred = values[key]
            ax.scatter(
                ref,
                pred,
                label=label,
                c=color,
                marker=marker,
                s=18,
                alpha=0.6,
                linewidths=0.8,
            )
        lo = min(before[key][0].min(), before[key][1].min(), after[key][1].min())
        hi = max(before[key][0].max(), before[key][1].max(), after[key][1].max())
        pad = max(0.05 * (hi - lo), 1e-8)
        limits = (lo - pad, hi + pad)
        ax.plot(limits, limits, color="0.45", lw=0.8, ls="--", zorder=0)
        ax.set(
            xlim=limits,
            ylim=limits,
            aspect="equal",
            title=quantity,
            xlabel=f"OpenMX ({unit})",
            ylabel=f"CatHamIP ({unit})",
        )
        ax.ticklabel_format(useOffset=False)
    axes[0, 0].legend()
    fig.suptitle(f"H₂O  ·  {split}")
    fig.savefig(dest / f"parity_{split}.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cpu", help="PyTorch device, e.g., cpu or cuda:0"
    )
    device = torch.device(parser.parse_args().device)
    torch.set_num_threads(2)
    steps = np.arange(1, 21)
    water = [
        OpenMXRecord.load(HERE / "data" / f"water-{step:02d}.npz") for step in steps
    ]
    isolated_atom_energies = {"H": -13.554673319200774, "O": -437.9112150004064}  # eV
    water = align_energies(water, isolated_atom_energies, model=MODEL)
    steps = np.random.default_rng(SEED).permutation(steps)
    split = dict(zip(("train", "val", "test"), np.split(steps, [16, 18]), strict=True))
    records = {key: [water[step - 1] for step in group] for key, group in split.items()}
    dest = HERE / "outputs"
    dest.mkdir(exist_ok=True)
    output = dest / "water.pt"
    start = perf_counter()
    history = finetune(
        records["train"],
        records["val"],
        output,
        model=MODEL,
        epochs=5,
        device=device,
        lr=1e-4,
        fit_energy_shift=True,
        seed=SEED,
    )
    print(f"Fine-tuning: {perf_counter() - start:.1f} s")
    original = CatHamIPCalculator(model=MODEL, device=device, moment_gate="hard")
    tuned = CatHamIPCalculator(model=output, device=device, moment_gate="hard")
    rows = []
    for name, group in records.items():
        before, after = evaluate(original, group), evaluate(tuned, group)
        plot(name, before, after, dest)
        for key, (_, unit) in LABELS.items():
            errors = [
                float(np.abs(pred - ref).mean())
                for ref, pred in (before[key], after[key])
            ]
            rows.append(
                {
                    "split": name,
                    "quantity": key,
                    "unit": unit,
                    "before": errors[0],
                    "after": errors[1],
                }
            )
    with (dest / "mae.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "starting_model": MODEL,
        "energy_shift_eV": torch.load(output, map_location="cpu", weights_only=True)[
            "energy_shift_eV"
        ],
        "seed": SEED,
        "steps": {key: v.tolist() for key, v in split.items()},
        "history": history,
        "selected_epoch": min(history, key=lambda row: row["val"])["epoch"],
        "mae": rows,
    }
    (dest / "mae.json").write_text(json.dumps(summary, indent=2) + "\n")
    print((dest / "mae.csv").read_text(), end="")


if __name__ == "__main__":
    main()
