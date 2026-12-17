# Bulk electronic structure of Pt and Fe

Compare fcc Pt ($`a = 3.98\,\text{Å}`$) and bcc Fe ($`a = 2.87\,\text{Å}`$) using one atom per primitive cell. The default model, fine-tuned on OpenMX data calculated with PBE, gives the spin-polarized Hamiltonians H and the overlap matrix S at fixed lattice constants. Computing both structures and saving the figures takes about 3.5 seconds on a Mac CPU with two PyTorch threads after installing the dependencies. [Script](run.py)

```sh
uv run --locked --extra plot python tutorial/electronic/run.py
```

```python
from ase.build import bulk
from cathamip import CatHamIPCalculator

atoms = bulk("Fe", "bcc", a=2.87)
atoms.calc = CatHamIPCalculator(mode="h")
es = atoms.calc.get_electronic_structure(atoms, kpts=(8, 8, 8))
energy, dos = es.get_dos()
energy, d_up = es.get_pdos(elements=["Fe"], orbitals=["d"], spin="up")
energy, cohp = es.get_cohp([(0, 0, (1, 0, 0))])
icohp = es.get_icohp([(0, 0, (1, 0, 0))])
ax = es.plot_cohp([(0, 0, (1, 0, 0))])
center, gap = es.get_d_band_center(), es.get_band_gap()
moments = es.get_magnetic_moments()
charges = es.get_charges()  # e
bader_charges = es.get_bader_charges()  # e
density = es.get_density()  # Valence electrons per Å³
es.write_cube("Fe_up.cube", spin="up")
# Follow the standard k-point path using the Fermi level μ from the original mesh.
bands = es.get_band_structure()
ax = es.plot_band_structure(bands)
```

To reproduce the sampling of an SCF calculation, pass fractional coordinates in `kpts` and relative weights in the same order in `kweights`. For example, `kpts=[[0, 0, 0], [0.5, 0, 0]], kweights=[1, 3]` normalizes `es.kweights` to `[0.25, 0.75]`. Use double brackets even for one point, as in `kpts=[[0.5, 0, 0]]`.

`get_cohp`, `get_icohp`, and `plot_cohp` use `basis="minimal"` by default. All eigenstates are projected onto a symmetrically orthogonalized minimal PAO basis, and the Hamiltonian block of each bond is obtained by a Fourier transform over the Monkhorst–Pack mesh. Use `basis="pao"` for the full PAO basis, which also accepts individual k points.

| Crystal | Fermi level $`\mu`$ (eV) | d-band center relative to $`\mu`$ (eV) | Band gap (eV) | Mulliken magnetic moment ($`\mu_{\mathrm{B}}`$/atom) |
|---|---:|---:|---:|---:|
| Pt (fcc) | −1.58516 | −2.51238 | 0 | 0 |
| Fe (bcc) | −1.20402 | −0.76097 | 0 | 2.20059 |

In the left panels, gray shows the total density of states (DOS) summed over both spins. Blue and red show the d-projected density of states (PDOS) for the spin-up (↑) and spin-down (↓) channels, respectively. Both spin channels are plotted as positive densities. Dashed lines mark the d-band centers calculated from levels between −10 and +5 eV relative to μ. The band structures on the right use μ from the original 8 × 8 × 8 k-point mesh as the zero of energy. Only the eigenvalues are recalculated along the path. The spin-up and spin-down bands coincide in Pt. Fe shows exchange splitting of the d states and different spin occupations. Both metals have a gap of 0 eV because the number of occupied bands varies across k points.

![Total DOS, d-projected DOS, and band structure of Pt](figures/Pt.png)

![Total DOS, d-projected DOS, and band structure of Fe](figures/Fe.png)

## Atomic magnetic moments

With the default `moment_gate="hard"`, each atom's gate is either 0 (no moment) or 1 (moment present). To use a continuous gate, construct the calculator with `CatHamIPCalculator(mode="h", moment_gate="sigmoid")`. The setting applies to every structure processed by that calculator.

`es.get_magnetic_moments(source="model")` returns the atomic magnetic moments predicted by the model. Omitting the argument selects `source="population"`, the method used in the table. It gives the difference between spin-up and spin-down populations on each atom, obtained by Mulliken population analysis using the eigenvectors of H↑ and H↓ and the overlap matrix S.
