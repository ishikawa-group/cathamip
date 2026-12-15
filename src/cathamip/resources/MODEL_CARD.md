# CatHamIP PBE v1 model card

The inputs are atomic numbers, positions (Å), the cell, and periodic boundary conditions. Four eSEN message-passing layers with 64 feature channels use a 5 Å cutoff for interatomic edges. Atomic energies sum to the total energy in eV. Differentiating the energy with respect to positions and strain gives forces (eV/Å) and stress (eV/Å³), with tension positive. Stress is defined for a fully periodic three-dimensional cell.

The pip distribution includes weights only for the fine-tuned model, `cathamip_pbe_v1_ft`.

| Model | Energy, forces, and stress (EFS) | Hamiltonian correction |
|---|---|---|
| `cathamip_pbe_v1_pretrained` | MatPES-PBE 2025.2 VASP calculations with PBE | ΔH derived from the spin-independent Hamiltonians predicted by Uni-HamGNN 2.1 |
| `cathamip_pbe_v1_ft` (default) | Pretrained weights fine-tuned on collinear spin-polarized OpenMX 4.0 calculations with PBE for surface, bulk, and gas-phase structures | Spin-averaged component of ΔH and spin-difference component that depends on the predicted atomic magnetic moments and the overlap matrix |

The Hamiltonian output head uses the same eSEN features. The cutoff distance for each atom pair is the sum of the two pseudoatomic orbital (PAO) cutoff radii. The correction ΔH is in hartrees (Ha). Adding each spin's correction to the reference Hamiltonian H₀ gives H = H₀ + ΔH. Together with the overlap matrix S, this defines the generalized eigenvalue problem in the nonorthogonal PAO basis. The basis sets and their matching pseudopotentials come from the bundled OpenMX Database (2019). Spin–orbit coupling is not included. For model filenames, sizes, and SHA-256 hashes, see the [manifest](manifest.json).

## Distribution and attribution

The CatHamIP package lists GPL-3.0-or-later as its license. Both weight files contain trained CatHamIP weights and exclude Uni-HamGNN parameters.

- MatPES-PBE 2025.2 is licensed under BSD-3-Clause. Copyright (c) 2022, Materialyze.AI lab. The bundled THIRD_PARTY_NOTICES.md contains the formal copyright notice and full license terms. CatHamIP learned EFS from the dataset by A. D. Kaplan et al. [Data card](https://huggingface.co/datasets/materialyze/matpes) · [Original paper](https://doi.org/10.48550/arXiv.2503.04070) · [LICENSE](https://github.com/materialyzeai/matpes/blob/main/LICENSE)
- Yang Zhong released Uni-HamGNN 2.1 in 2025. CatHamIP learned ΔH from the teacher model's predictions. The Zenodo distribution record lists CC BY 4.0, and the README accompanying the code lists GPL version 3. Neither notice contains a noncommercial-use restriction. [Zenodo](https://zenodo.org/records/17239078) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Inference code and README](https://zenodo.org/records/17239078/files/Codes.zip)
- The fine-tuning data, the adsorption benchmarks, and the distilled ΔH used for pretraining are distributed as CatHamIP Data under CC BY 4.0. [Hugging Face](https://huggingface.co/datasets/ishikawa-group/cathamip-data)
