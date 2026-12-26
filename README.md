# CatHamIP

[![arXiv](https://img.shields.io/badge/arXiv-2612.21401-b31b1b.svg)](https://arxiv.org/abs/2612.21401)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗%20Hugging%20Face-Dataset-FFD21E)](https://huggingface.co/datasets/ishikawa-group/cathamip-data)

CatHamIP (**Cat**alysis **Ham**iltonian **I**nteratomic **P**otential) is a machine-learning model that combines an interatomic potential and an electronic Hamiltonian for heterogeneous catalysis.

From an atomic structure, CatHamIP predicts energy, forces, stress, and spin-polarized electronic Hamiltonians in a single calculation. The Hamiltonians can be used to calculate the density of states, d-band centers, band structures, magnetic moments, crystal orbital Hamilton populations (COHP) of atom pairs, atomic charges (Mulliken, Löwdin, and Bader), and valence electron densities. Eigenvectors and density matrices in the pseudoatomic orbital (PAO) basis are also available.

## Installation

CatHamIP requires Python 3.11 or later and PyTorch 2.5 or later. It runs on CPUs. For GPU calculations, install a CUDA build of PyTorch compatible with your driver.

CatHamIP was tested with Python 3.12.13, PyTorch 2.15.0, and ASE 3.29.0 on macOS with an arm64 CPU.

```sh
pip install git+https://github.com/ishikawa-group/cathamip
# From a local checkout
pip install -e .
# To plot the tutorial figures as well
pip install -e ".[plot]"
```

## ASE

```python
from ase.build import bulk
from cathamip import CatHamIPCalculator

atoms = bulk("Fe", "bcc", a=2.87)
calc = CatHamIPCalculator(device="cpu")  # Use "cuda" for a GPU
atoms.calc = calc
print(atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())

es = calc.get_electronic_structure(atoms, kpts=(8, 8, 8))
energy, dos = es.get_dos()
print(es.get_d_band_center(), es.get_magnetic_moments())
```

`kpts=(8, 8, 8)` specifies the dimensions of a Monkhorst–Pack mesh. If `kpts` is omitted, `kspacing` (default 0.22 Å⁻¹) sets the mesh density along periodic directions. To supply individual k points, pass their fractional coordinates, for example `kpts=[[0, 0, 0], [0.5, 0, 0]]`. Optionally pass their relative weights in `kweights`.

For several bond or density analyses of the same structure, pass `cache_eigenvectors=True` to `get_electronic_structure`. This lets `get_icohp`, `get_cohp`, `get_density_matrix`, and `get_density` reuse the PAO coefficients. The cache uses up to 16 N² bytes on the calculation device per independent k point and spin channel, where N is the number of PAOs. The default is `False`.

The pip distribution includes weights only for the default fine-tuned model, `cathamip_pbe_v1_ft`. To use the pretrained model after installing from a checkout with `pip install -e .`, set `model="cathamip_pbe_v1_pretrained"`. For other installations, obtain `src/cathamip/resources/cathamip_pbe_v1_pretrained.pt` from the repository and pass its path to `model=`.

The default is `mode="efsh"`. Choose `"efs"` to compute only energy, forces, and stress (EFS), or `"h"` to compute only the electronic structure.

## Fine-tuning

Use `finetune` with lists or map-style PyTorch datasets of `OpenMXRecord` objects. The [fine-tuning tutorial](tutorial/fine_tuning/) shows how to prepare the records and align energy references. Pass a PyTorch device or a device string to train on a GPU. The default is `"cpu"`.

```python
from cathamip import CatHamIPCalculator, finetune
from cathamip.fine_tuning import parity_values

history = finetune(train, val, "tuned.pt", device="cuda", lr=1e-4, epochs=5)
calc = CatHamIPCalculator("tuned.pt", device="cuda")
reference, prediction = parity_values(calc, val[0])["forces"]
```

By default, `finetune` first fits a reference energy offset for each element using only the training structures. It adds these offsets to the model's atomic reference energies and records them in the checkpoint under `energy_shift_eV`. Set `fit_energy_shift=False` to keep the starting reference energies. The fit is also skipped when `energy_weight=0`.

The loss applies twice the Huber loss with `delta=0.1` to energy per atom (eV/atom), forces (eV/Å), and stress (GPa), and the mean squared error to ΔH (eV). The default weights are `energy_weight=1`, `force_weight=1`, `stress_weight=0.1`, and `h_weight=1`.

## TorchSim

The TorchSim interface requires Python 3.12 or later and PyTorch 2.13 or later. Install it with `pip install -e ".[torchsim]"`. TorchSim 0.8.0 was tested with the configuration above.

```python
from ase.build import bulk
from torch_sim.io import atoms_to_state
from cathamip import CatHamIPTorchSim

model = CatHamIPTorchSim(device="cpu")
state = atoms_to_state(
    [bulk("Fe", "bcc", a=2.87)], device=model.device, dtype=model.dtype
)
result = model(state)
print(result["energy"], result["forces"], result["stress"])
```

## Compiled inference

For repeated calculations, pass `compile_model=True` to `CatHamIPCalculator` or `CatHamIPTorchSim`. Both default to `False`. For example, use `CatHamIPCalculator(device="cuda", mode="efs", compile_model=True)` for a relaxation.

PyTorch compiles the edge rotations and shared layers on first use. Reuse the same calculator or model across steps to amortize this cost. The number of atoms and edges can change between calls. A calculation that requires energy derivatives and a Hamiltonian-only calculation can trigger separate compilations.

## Data availability

The CatHamIP dataset is hosted on [Hugging Face](https://huggingface.co/datasets/ishikawa-group/cathamip-data).

## License

CatHamIP is licensed under GPL-3.0-or-later. It uses routines from a version of OpenMX 4.0 based on openmx4.0_gpu v1.1.1 to compute the reference Hamiltonian H₀ and overlap matrix S in the pseudoatomic orbital (PAO) basis. [License](LICENSE) · [Code and atomic data sources](THIRD_PARTY_NOTICES.md)

The model card describes both sets of weights and the distribution terms for the training data. [Model card](src/cathamip/resources/MODEL_CARD.md)

## Citation

If you use CatHamIP in your work, please cite:

T. Wakamiya and A. Ishikawa, "CatHamIP: A Unified Machine Learning Interatomic Potential and Electronic Hamiltonian Model for Heterogeneous Catalysis," arXiv:2612.21401 (2026). [arXiv](https://arxiv.org/abs/2612.21401)

```bibtex
@misc{wakamiya2026cathamipunifiedmachinelearning,
  title={CatHamIP: A Unified Machine Learning Interatomic Potential and Electronic Hamiltonian Model for Heterogeneous Catalysis},
  author={Taishiro Wakamiya and Atsushi Ishikawa},
  year={2026},
  eprint={2612.21401},
  archivePrefix={arXiv},
  primaryClass={physics.comp-ph},
  url={https://arxiv.org/abs/2612.21401},
}
```
