# Changelog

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
