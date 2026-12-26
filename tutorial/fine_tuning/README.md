# Fine-tuning on a short H₂O molecular dynamics trajectory

The example contains 20 water structures sampled at 0.5 fs intervals, with OpenMX total energies E, forces F, stress, and spin-polarized Hamiltonians H. Fine-tune the distributed `cathamip_pbe_v1_ft` model on a CPU or CUDA GPU and compare predictions before and after fine-tuning on the same structures. [Bundled data](data/) · [Script](run.py)

## Run with the bundled data

Run the command below from the repository root. The bundled NPZ records and model weights contain all the data needed for fine-tuning and plotting.

```sh
uv run --locked --extra plot python tutorial/fine_tuning/run.py
```

Append `--device cuda` or `--device cuda:0` to train and evaluate on a CUDA GPU. The default is `cpu`.

The script shuffles the MD step numbers with random seed 42 and splits them into 16 training, 2 validation, and 2 test structures. It trains for 5 epochs on the training structures and saves the weights from the epoch with the lowest validation loss. The test structures are used only for the final plots and statistics. Load the weights saved by the script with the following code.

```python
from cathamip import CatHamIPCalculator

calc = CatHamIPCalculator(model="tutorial/fine_tuning/outputs/water.pt")
```

## Walkthrough

The following excerpts show how `make_data.py` generates the data and how `run.py` fine-tunes the model and plots the results.

### 1. Run molecular dynamics for H₂O with the ASE OpenMX calculator

To regenerate the data, specify the OpenMX 4.0 command and the atomic data directory. This example extracts the H and O files from the bundled DFT_DATA19 archive, runs molecular dynamics (MD), and converts the results into the records described in step 2. Use fresh directories for the calculation and its output. [Data generation script](make_data.py)

```sh
export OPENMX_COMMAND=openmx
export OPENMX_DATA_PATH=DFT_DATA19
unzip -q src/cathamip/resources/DFT_DATA19.zip \
  PAO/H6.0.pao PAO/O6.0.pao VPS/H_PBE19.vps VPS/O_PBE19.vps -d "$OPENMX_DATA_PATH"
uv run --locked python tutorial/fine_tuning/make_data.py --work water-md --data water-data
```

ASE propagates the atoms and OpenMX performs a single-point calculation at each step. The cubic cell is large enough to prevent orbital overlap between periodic images and allows the cell stress to be calculated. `OpenMX4` in `make_data.py` uses ASE's OpenMX calculator. It reads energy, forces, and the stress requested with `scf.stress.tensor on` from the text output.

```python
import os
from pathlib import Path

import numpy as np
from ase import units
from ase.build import molecule
from ase.io import write
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from tutorial.fine_tuning.make_data import OpenMX4

work = Path("water-md").resolve()
species = {"H": ("H6.0-s2p1", "H_PBE19"), "O": ("O6.0-s2p2d1", "O_PBE19")}

atoms = molecule("H2O")
atoms.set_cell([10.0] * 3)  # Å
atoms.center()
atoms.pbc = True
MaxwellBoltzmannDistribution(atoms, temperature_K=1200, rng=np.random.default_rng(42))
Stationary(atoms)  # Remove center-of-mass motion

atoms.calc = OpenMX4(
    label=str(work / "step-00" / "water"),
    command=os.environ["OPENMX_COMMAND"],
    data_path=str(Path(os.environ["OPENMX_DATA_PATH"]).resolve()),
    dft_data_year=19,
    system_currentdirectory="./",
    xc="PBE",
    spinpol=True,  # Collinear spin polarization
    kpts=(1, 1, 1),  # Γ point
    eigensolver="Band",
    scf_energycutoff=400,  # Ry
    scf_electronictemperature=300,  # K
    scf_criterion=1e-6,  # Ha (hartree)
    maxiter=200,
    scf_mixing_type="Rmm-Diisv",
    definition_of_atomic_species=[[s, *v] for s, v in species.items()],
    md_type="nomd",  # ASE advances the atoms. OpenMX performs single-point calculations.
    hs_fileout=True,  # Write H and S to scfout
)

dynamics = VelocityVerlet(atoms, timestep=0.5 * units.fs)
forces = atoms.get_forces()  # Use the initial geometry only for the initial forces
for step in range(1, 21):
    folder = work / f"step-{step:02d}"
    atoms.calc.label = str(folder / "water")
    forces = dynamics.step(forces)
    write(folder / "water.traj", atoms)
```

The bundled data were calculated on a CPU with a version of OpenMX 4.0 based on openmx4.0_gpu v1.1.1. With one MPI rank and four threads, each saved structure converged in 12 to 14 SCF iterations. The initial spin-up and spin-down occupations were equal, and H↑ and H↓ coincide for every water structure in this trajectory.

### 2. Convert OpenMX results into training records

`OpenMXRecordReader` creates one record per structure from the ASE results (E, F, and stress) and the version 3 scfout file (H↑, H↓, and S). It checks the orbital counts, atom order and positions, atom pairs including lattice translations, input PAO/VPS names, DFT_DATA19 file hashes (SHA-256), and agreement between the stored S and the recalculated S. Each NPZ file stores atomic numbers, positions, the cell, E, F, stress, and the matrices H↑, H↓, H₀ (in Ha), and S in representative atom-pair order. Reusing the same reader also reuses the radial integral tables for H₀.

```python
from ase.io import read
from cathamip.openmx.records import OpenMXRecordReader

reader = OpenMXRecordReader(os.environ["OPENMX_DATA_PATH"])
data = Path("water-data")
data.mkdir(exist_ok=True)
for step in range(1, 21):
    folder = work / f"step-{step:02d}"
    record = reader.read(read(folder / "water.traj"), folder / "water.scfout")
    record.save(data / f"water-{step:02d}.npz")
```

To run MD and conversion in separate environments, run the step 1 command with `--md-only` in the MD environment, transfer the contents of the `--work` directory to the conversion environment, and run the command there with `--collect-only`. The conversion environment needs CatHamIP and the same DFT_DATA19 files.

### 3. Load the records and split them into training, validation, and test sets

Read the bundled NPZ files and use `align_energies` to place each structure's total energy on the energy scale of the starting model. The isolated-atom energies for H and O below (eV) were calculated with the same OpenMX settings as the water molecule. For your own data, supply an isolated-atom energy for each element calculated with your DFT settings.

```python
from pathlib import Path

import numpy as np
from cathamip.fine_tuning import align_energies
from cathamip.openmx.records import OpenMXRecord

model = "cathamip_pbe_v1_ft"
data = Path("tutorial/fine_tuning/data")
steps = np.arange(1, 21)
water = [OpenMXRecord.load(data / f"water-{step:02d}.npz") for step in steps]
isolated_atom_energies = {"H": -13.554673319200774, "O": -437.9112150004064}  # eV
water = align_energies(water, isolated_atom_energies, model=model)

steps = np.random.default_rng(42).permutation(steps)
split = dict(zip(("train", "val", "test"), np.split(steps, [16, 18]), strict=True))
records = {name: [water[step - 1] for step in group] for name, group in split.items()}
```

### 4. Fine-tune the model

The script updates the weights using the training structures and saves the weights from the epoch with the lowest validation loss. The test structures are used only for the final evaluation.

```python
import torch
from cathamip import CatHamIPCalculator, finetune
from cathamip.fine_tuning import parity_values

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
history = finetune(
    records["train"],
    records["val"],
    "water.pt",
    model=model,
    epochs=5,
    device=device,
    lr=1e-4,
    fit_energy_shift=True,
    energy_weight=1,
    force_weight=1,
    stress_weight=0.1,
    h_weight=1,
    seed=42,
)
offsets = torch.load("water.pt", map_location="cpu", weights_only=True)[
    "energy_shift_eV"
]
calc = CatHamIPCalculator(model="water.pt", device=device)
reference, prediction = parity_values(calc, records["test"][0])["forces"]
```

Pass a string or `torch.device` as `device`. The `lr` argument sets the Adam learning rate and defaults to `1e-4`. Existing calls using `learning_rate` also work. Both training and validation accept a list or a map-style PyTorch dataset. For example, to read records with energies already on the model scale one at a time, use the following dataset.

```python
class Structures(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return OpenMXRecord.load(self.paths[index])
```

Adam updates the weights once per structure. The shared graph neural network (GNN) weights stay fixed. Fine-tuning updates the atomic energy MLP, the linear maps for on-site and intersite orbital blocks, and the spin-splitting readout. Force and stress errors contribute to these updates through derivatives of the energy with respect to atomic positions and strain.

## Energy origins for E and H

The `energy` field in each NPZ file is the OpenMX total energy in eV. `align_energies` reads the per-element reference energies from the selected model weights. For each atom, it adds the model reference energy minus the corresponding OpenMX isolated-atom energy. It returns new records with the total energy shown below. Training and evaluation compare energies per atom.

```math
E_{\mathrm{target}} = E_{\mathrm{OpenMX}} + \sum_i
\left(E^0_{\mathrm{model},i}-E^0_{\mathrm{OpenMX},i}\right).
```

With `fit_energy_shift=True` (the default), `finetune` fits the remaining energy difference using only the training structures before the first optimizer step. For each structure $`i`$, let $`r_i`$ be the target total energy minus the starting model's prediction in eV. Let $`A_{iz}`$ count atoms of element $`z`$ in that structure. The fit uses ridge regression with a unit penalty.

```math
(A^{\mathsf T} A + I)\,\delta = A^{\mathsf T} r, \qquad
E^0_z \leftarrow E^0_z + \delta_z .
```

The offsets change the model's atomic reference energies (`e0`). Keep the aligned targets from step 3 for validation and testing. The checkpoint stores the offsets in eV by element symbol under `energy_shift_eV`. For this trajectory, the fit adds 0.06621 eV per H atom and 0.03310 eV per O atom, or 0.16551 eV per water molecule. The offset is constant for a fixed composition, so its derivatives with respect to positions and strain are zero. To keep the starting reference energies, pass `fit_energy_shift=False`. Setting `energy_weight=0` also skips the fit.

For each spin, the Hamiltonian target is the self-consistent Hamiltonian minus $`H_0`$ for the same atomic configuration. In a nonorthogonal PAO basis, shifting the energy origin changes H by a term proportional to the overlap matrix S. A single coefficient is therefore fitted for the two spin channels in each structure, and the corresponding component is subtracted from the prediction.

```math
D_s = \Delta H^{\mathrm{pred}}_s - (H^{\mathrm{OpenMX}}_s - H_0), \qquad
c = \frac{\sum_{s,p} D_{s,p} S_p}{2\sum_p S_p^2}, \qquad
D^{\mathrm{aligned}}_s = D_s - c S .
```

The index $`s`$ denotes spin and $`p`$ indexes the matrix elements of the representative PAO blocks. Only one of each pair of transposed intersite blocks is used. H₂O has six blocks and 374 elements per spin. For each structure, the loss is a weighted sum over E, F, stress, and ΔH. E per atom (eV/atom), the force components (eV/Å), and the six stress components (GPa) use twice the Huber loss with $`\delta = 0.1`$, averaged over the components. ΔH uses the mean squared error over both spins in eV. The default weights are 1 for E, F, and ΔH and 0.1 for stress.

```math
2h_{\delta}(x) =
\begin{cases}
x^2, & |x| \le \delta, \\
2\delta\,(|x| - \delta/2), & |x| > \delta.
\end{cases}
```

For records with nonperiodic directions, training and `parity_values` omit stress.

## Reading the plots

The horizontal axis gives OpenMX values and the vertical axis gives CatHamIP predictions. The dashed line marks exact agreement. Each plot shows the starting model before fitting the offsets (×) and the saved model after fine-tuning (+). Units are eV/atom for E, eV/Å for F, GPa for stress (positive in tension), and eV for ΔH after aligning the energy origin. Stress is normalized by the volume of the entire cell, including the vacuum. [Training](outputs/parity_train.png) · [Validation](outputs/parity_val.png) · [Test](outputs/parity_test.png)

![Energy, force, stress, and Hamiltonian parity plots for the two test structures](outputs/parity_test.png)

The mean absolute error (MAE) for each quantity is calculated over all components used in the plots. The JSON file also records the fitted offsets, the MD steps in each split, and the loss at each epoch. [MAEs (CSV)](outputs/mae.csv) · [Steps, losses, and MAEs (JSON)](outputs/mae.json)

In the bundled example, the validation loss was lowest at epoch 5. For the two test structures, fine-tuning reduced the energy MAE from 0.0599 to 0.000154 eV/atom, the force MAE from 0.121 to 0.0208 eV/Å, the stress MAE from 0.0158 to 0.00224 GPa, and the ΔH MAE over both spin channels from 47.9 to 14.8 meV.

This example demonstrates the fine-tuning procedure on 20 structures from a water trajectory.
