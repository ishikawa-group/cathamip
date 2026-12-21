# Changelog

## [0.0.7] - 2026-12-22

- Speed up energy, force, stress, and Hamiltonian predictions by evaluating spherical harmonics for all degrees together and placing the required rotation coefficients directly in the edge frame.
- Use ASE's neighbor tree for fully periodic structures with at least 32 atoms and reuse orbital indices when extracting Hamiltonian blocks.
- Add `compile_model` to `CatHamIPCalculator` and `CatHamIPTorchSim`. It defaults to `False`. Set it to `True` to compile the shared layers and edge rotations for repeated calculations.
- Select stress components with an index tensor stored on the model device, avoiding a host-to-device copy in each stress prediction.

## [0.0.6] - 2026-12-17

- Speed up `get_electronic_structure` for new structures by finding atom pairs with ASE's neighbor tree and by sharing compiled CUDA kernels for the OpenMX integrals across element pairs.
- Add `cache_eigenvectors` to `get_electronic_structure`. With `cache_eigenvectors=True`, `get_cohp`, `get_icohp`, `get_density_matrix`, and `get_density` reuse the PAO coefficients from the k-point mesh instead of solving the eigenproblems again.
- Reuse the minimal-basis COHP weights of the previous `get_cohp` or `get_icohp` call when the next call uses the same pairs and orbitals.
- Speed up the accuracy checks of large CUDA eigenproblems and the evaluation of densities on GPUs with free memory.

## [0.0.5] - 2026-12-17

- Add `get_eigenvectors`, `get_basis`, and `get_density_matrix` to `ElectronicStructure` for eigenvectors at one k point, the PAO order of matrix rows, and real-space density matrix blocks.
- Add `window` to `get_density` and `write_cube` for the density of levels in an energy range relative to the Fermi level.
- Add `basis="minimal"`, now the default, to `get_cohp`, `get_icohp`, and `plot_cohp`. It projects all eigenstates onto a symmetrically orthogonalized minimal PAO basis. Use `basis="pao"` for the previous method.
- Determine the Fermi level only from levels retained after basis reduction, so that a uniform shift of the energy origin shifts it by the same amount.

## [0.0.4] - 2026-12-17

- Speed up CUDA electronic structure calculations for small cells with many k points by diagonalizing up to 1024 matrices at once with any cuSOLVER version.

## [0.0.3] - 2026-12-17

- Add `get_charges`, `get_density`, `get_bader_charges`, and `write_cube` to `ElectronicStructure` for atomic charges, valence densities of each spin or both spins, and Gaussian cube export.
- Define Bader basins with a core-corrected reference by default and integrate the valence density. Use `reference="valence"` for valence-only basins.

## [0.0.2] - 2026-12-16

- Add `get_cohp`, `get_icohp`, and `plot_cohp` to `ElectronicStructure` for crystal orbital Hamilton population (COHP) analysis of atom pairs.
- Add a Google Colab notebook on the theory behind CatHamIP and molecular electronic structure (`tutorial/notebook/`).
- Update the TorchSim interface to TorchSim 0.8, which requires PyTorch 2.13 or later.

## [0.0.1] - 2026-12-15

- Initial release.
