# Single-point calculation and Hamiltonian for H₂

At a fixed H₂ bond length of 0.74 Å, compute the total energy and the force on each atom, then find the molecular orbital energies from the spin-polarized Hamiltonians.

Run the command below from the repository root to generate the energy-level diagram and matrix CSV files. The JSON file contains the spin-up and spin-down Hamiltonians H↑ and H↓ in hartrees (Ha), the overlap matrix S, the energy levels for both spins (eV), and the orbital projections. [Script](run.py) · [Results](outputs/matrices.json)

```sh
uv run --locked --extra plot python tutorial/basic/run.py
```

## Energy and forces

```python
from ase import Atoms
from cathamip import CatHamIPCalculator

atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[16] * 3, pbc=False)
atoms.center()
calc = CatHamIPCalculator()
atoms.calc = calc
energy = atoms.get_potential_energy()  # Python float, eV
forces = atoms.get_forces()  # NumPy float32 array, shape (number of atoms, 3), eV/Å
mean = calc.get_delta_h(atoms)  # Spin-averaged correction, Ha
```

| Model output | Value |
|---|---:|
| Total energy of H₂ | −6.68615485 eV |
| Force on atom 0, $`\mathbf{F} = (F_x, F_y, F_z)`$ | (−0.00000041, +0.00000091, −0.34938884) eV/Å |
| Force on atom 1, $`\mathbf{F} = (F_x, F_y, F_z)`$ | (+0.00000041, −0.00000091, +0.34938884) eV/Å |

At this separation, the forces push the atoms apart along the molecular axis. The model's total energy E includes the reference energy for each element.

## Building a 10 × 10 matrix from five orbitals per atom

Hydrogen uses the OpenMX `H6.0-s2p1` basis, where 6.0 is the cutoff radius in bohr. Each atom has two s orbitals with different radial functions and three p orbitals pointing along the coordinate axes. The five orbitals of atom A (H0, smaller z) come first, followed by those of atom B (H1, larger z).

```python
es = calc.get_electronic_structure(atoms, reference="absolute")
up, down, overlap = es.get_hamiltonian(k=(0, 0, 0))
print(up.shape, down.shape, overlap.shape)  # Each has shape (10, 10)
levels = es.get_eigenvalues()  # (2, 1, 10), NaN for levels removed by basis reduction
```

For each spin, the H₂ Hamiltonian is a $`10 \times 10`$ matrix made up of four $`5 \times 5`$ atom-pair blocks. Superscripts such as $`(0,1)`$ identify the atoms associated with the rows and columns, respectively.

```math
H =
\begin{pmatrix}
H^{(0,0)} & H^{(0,1)} \\
H^{(1,0)} & H^{(1,1)}
\end{pmatrix}
```

The Hamiltonian for each spin is the reference Hamiltonian H₀ for the same atomic configuration plus the correction for that spin.

```math
H_{\uparrow} = H_0 + \Delta H_{\uparrow}, \qquad
H_{\downarrow} = H_0 + \Delta H_{\downarrow}
```

`calc.get_delta_h(atoms)` returns the spin-averaged real-space correction $`(\Delta H_{\uparrow} + \Delta H_{\downarrow})/2`$ for each atom pair. `es.get_hamiltonian(k)` returns H↑ and H↓ in hartrees and the dimensionless overlap matrix S at the specified k point. The conversion is $`1\,\mathrm{Ha} \approx 27.211386\,\mathrm{eV}`$. At Γ the imaginary parts vanish. For this nonmagnetic H₂ molecule, the maximum absolute difference between the two spin Hamiltonians across all 100 elements was **0 eV**.

The table gives $`H_{\uparrow}`$ at Γ in eV, rounded to three decimal places. The **bold** upper-left and lower-right blocks contain on-site elements. The upper-right and lower-left blocks couple different atoms and are transposes of each other. In the H0 s1 row, for example, the on-site element is −6.307 eV and the coupling to H1 s1 is −8.164 eV. [H↑ in eV (CSV)](outputs/h2_H_up_eV.csv)

| Row / column | H0 s1 | H0 s2 | H0 px | H0 py | H0 pz | H1 s1 | H1 s2 | H1 px | H1 py | H1 pz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 s1 | **-6.307** | **0.764** | **0.000** | **0.000** | **-2.805** | -8.164 | -4.693 | 0.000 | 0.000 | 1.698 |
| H0 s2 | **0.764** | **27.769** | **0.000** | **0.000** | **0.835** | -4.693 | 1.422 | 0.000 | 0.000 | 2.821 |
| H0 px | **0.000** | **0.000** | **7.288** | **0.000** | **0.000** | 0.000 | 0.000 | 4.994 | 0.000 | 0.000 |
| H0 py | **0.000** | **0.000** | **0.000** | **7.288** | **0.000** | 0.000 | 0.000 | 0.000 | 4.994 | 0.000 |
| H0 pz | **-2.805** | **0.835** | **0.000** | **0.000** | **4.875** | -1.698 | -2.821 | 0.000 | 0.000 | 2.121 |
| H1 s1 | -8.164 | -4.693 | 0.000 | 0.000 | -1.698 | **-6.307** | **0.764** | **0.000** | **0.000** | **2.805** |
| H1 s2 | -4.693 | 1.422 | 0.000 | 0.000 | -2.821 | **0.764** | **27.769** | **0.000** | **0.000** | **-0.835** |
| H1 px | 0.000 | 0.000 | 4.994 | 0.000 | 0.000 | **0.000** | **0.000** | **7.288** | **0.000** | **0.000** |
| H1 py | 0.000 | 0.000 | 0.000 | 4.994 | 0.000 | **0.000** | **0.000** | **0.000** | **7.288** | **0.000** |
| H1 pz | 1.698 | 2.821 | 0.000 | 0.000 | 2.121 | **2.805** | **-0.835** | **0.000** | **0.000** | **4.875** |

<details>
<summary>Overlap matrix S (10 × 10, dimensionless)</summary>

A normalized orbital has unit overlap with itself. The first s orbitals on different atoms also overlap, with $`S_{0,5} \approx 0.753629`$. [Overlap matrix (CSV)](outputs/h2_S.csv)

| Row / column | H0 s1 | H0 s2 | H0 px | H0 py | H0 pz | H1 s1 | H1 s2 | H1 px | H1 py | H1 pz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 s1 | **1.000** | **0.000** | **0.000** | **0.000** | **0.000** | 0.754 | -0.235 | 0.000 | 0.000 | -0.507 |
| H0 s2 | **0.000** | **1.000** | **0.000** | **0.000** | **0.000** | -0.235 | 0.363 | 0.000 | 0.000 | -0.062 |
| H0 px | **0.000** | **0.000** | **1.000** | **0.000** | **0.000** | 0.000 | 0.000 | 0.853 | 0.000 | 0.000 |
| H0 py | **0.000** | **0.000** | **0.000** | **1.000** | **0.000** | 0.000 | 0.000 | 0.000 | 0.853 | 0.000 |
| H0 pz | **0.000** | **0.000** | **0.000** | **0.000** | **1.000** | 0.507 | 0.062 | 0.000 | 0.000 | 0.593 |
| H1 s1 | 0.754 | -0.235 | 0.000 | 0.000 | 0.507 | **1.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| H1 s2 | -0.235 | 0.363 | 0.000 | 0.000 | 0.062 | **0.000** | **1.000** | **0.000** | **0.000** | **0.000** |
| H1 px | 0.000 | 0.000 | 0.853 | 0.000 | 0.000 | **0.000** | **0.000** | **1.000** | **0.000** | **0.000** |
| H1 py | 0.000 | 0.000 | 0.000 | 0.853 | 0.000 | **0.000** | **0.000** | **0.000** | **1.000** | **0.000** |
| H1 pz | -0.507 | -0.062 | 0.000 | 0.000 | 0.593 | **0.000** | **0.000** | **0.000** | **0.000** | **1.000** |

</details>

<details>
<summary>Mapping atom-pair corrections to the matrix at Γ</summary>

`calc.get_delta_h(atoms)` returns a dictionary. In each block, the rows are orbitals on atom `i` and the columns are orbitals on atom `j`. The integer lattice translation `cell_shift` identifies the periodic image of atom `j`. Iterate over pairs and translations in the same order as `blocks` to inspect each correction matrix's shape and its `unit`.

```python
pairs = zip(mean["i"], mean["j"], mean["cell_shift"], mean["blocks"], strict=True)
for i, j, shift, block in pairs:
    print(i, j, shift.tolist(), block.shape, mean["unit"])
# 0 0 [0, 0, 0] (5, 5) Ha
# 1 1 [0, 0, 0] (5, 5) Ha
# 0 1 [0, 0, 0] (5, 5) Ha
```

Each H atom has five orbitals, so every block is 5 × 5. The first two blocks are on-site corrections. The third couples atoms 0 and 1. For example, `mean["blocks"][2][0, 0]` is the correction between the first s orbitals on the two atoms (−0.163523 Ha), at row 0 and column 5 of the 10 × 10 matrix. The two spins have equal corrections in this nonmagnetic molecule. After adding H₀, both `up[0, 5]` and `down[0, 5]` are −0.300037 Ha.

`es.get_hamiltonian(k)` adds each spin's correction to H₀, computed from the bundled PAOs and pseudopotentials. For periodic systems, each block is multiplied by the phase factor $`\exp(2\pi i\,\mathbf{k}\cdot\mathbf{T})`$ for fractional wave vector k and lattice translation $`\mathbf{T}`$, then summed over periodic images. S uses the same phase factors. The reverse pair contributes the conjugate transpose. Each on-site block at zero translation is counted once. For nonperiodic H₂, all translations are zero and the lower-left block at Γ is the transpose of the upper-right block. [OpenMX atomic data](https://www.openmx-square.org/vps_pao2019/index.html)

</details>

## Identifying bonding and antibonding levels

![The left panel shows the on-site energy of the first s orbital of each H atom on either side of the H₂ levels. Two electrons occupy the lower σg level and the upper σu* level is empty. In the right panel, only the σu* wave function changes sign at the bond midpoint.](outputs/h2_orbitals.png)

The markers at the sides of the left panel represent the first s orbital on each H atom in H₂. Their height is the on-site matrix element $`H_{AA} = H_{BB} \approx -6.307\,\mathrm{eV}`$, placing them on the same energy scale as the molecular levels. The middle shows the H₂ levels obtained from all ten orbitals. The two electrons in neutral H₂ occupy the lower **bonding orbital** $`\sigma_g`$ (−8.757 eV) with opposite spins. The higher **antibonding orbital** $`\sigma_u^*`$ (+3.845 eV) is empty.

The right panel plots the wave function along the molecular axis, with the origin halfway between the nuclei. Dotted lines mark the nuclei at ±0.37 Å. The blue $`\sigma_g`$ orbital has the same sign on both sides and no node between the nuclei. The orange $`\sigma_u^*`$ orbital has opposite signs on the two sides and a node at the midpoint, where the contributions cancel.

To obtain the curves, solve the generalized eigenvalue problem in the full ten-orbital basis. At Γ the eigenvectors $`\mathbf{c}`$ can be chosen real and normalized using the overlap matrix:

```math
H_{\uparrow}\mathbf{c} = \varepsilon S\mathbf{c},
\qquad \mathbf{c}^{\mathsf{T}} S\mathbf{c} = 1
```

The basis functions come from `PAO/H6.0.pao` in the bundled DFT_DATA19 archive. To evaluate the wave function $`\psi(z) = \sum_i c_i \phi_i(z)`$ on the molecular axis, linearly interpolate the s1, s2, and p radial functions at the distance from each nucleus and multiply by the real spherical harmonics. On the axis, $`p_x`$ and $`p_y`$ vanish and the angular part of $`p_z`$ changes sign across each nucleus. The overall sign of an eigenvector is arbitrary. The figure uses a positive H0 s1 coefficient.

### A 2 × 2 model using the first s orbital on each atom

Extract the rows and columns for H0 s1 and H1 s1 (indices 0 and 5) from the table above. Atoms A and B are equivalent. In the normalized basis of their first s orbitals ($`S_{AA}=S_{BB}=1`$), the generalized eigenvalue problem takes the form

```math
\begin{pmatrix}
H_{AA} & H_{AB} \\
H_{AB} & H_{AA}
\end{pmatrix}
\begin{pmatrix} c_A \\ c_B \end{pmatrix}
= \varepsilon
\begin{pmatrix}
1 & S_{AB} \\
S_{AB} & 1
\end{pmatrix}
\begin{pmatrix} c_A \\ c_B \end{pmatrix}
```

The corresponding submatrices from the H₂ CSV files are

```math
\begin{aligned}
H_{\uparrow}^{(2)} &\approx
\begin{pmatrix}
{-6.307334} & {-8.164434} \\
{-8.164434} & {-6.307334}
\end{pmatrix}\,\mathrm{eV} \\[4pt]
S^{(2)} &\approx
\begin{pmatrix}
1 & 0.753629 \\
0.753629 & 1
\end{pmatrix}
\end{aligned}
```

The two molecular orbitals are the sum of the first s orbitals ($`c_A=c_B`$, in phase) and their difference ($`c_A=-c_B`$, out of phase). In the expression below, the upper sign corresponds to the sum and the lower sign to the difference. For this H₂ molecule, the sum gives the lower energy.

```math
\varepsilon_{\pm} = \frac{H_{AA} \pm H_{AB}}{1 \pm S_{AB}}
```

For the 2 × 2 model in the table, the calculation uses the integral $`S_{AA} \approx 0.999999925`$ in place of 1 in the denominator. The full basis also mixes in the second s orbitals and the p orbitals along the bond axis. This lowers the antibonding level in particular.

| Basis | Bonding $`\sigma_g`$ (eV) | Antibonding $`\sigma_u^*`$ (eV) | Higher levels (eV) |
|---|---:|---:|---|
| First s orbital on each atom (2 dimensions) | −8.252 | +7.538 | — |
| Full basis (10 dimensions, center of diagram) | −8.757 | +3.845 | 6.627, 6.627, 10.656, 13.529, 15.643, 15.643, 26.480, 65.701 |
| API default ($`\tau = 0.01`$, 9 dimensions) | −8.757 | +3.931 | 6.627, 6.627, 10.656, 13.529, 15.643, 15.643, 26.480, 40.459 |

The inner product defined by S identifies the full-basis eigenvectors corresponding to the sum and difference. The squared overlap with the normalized sum of the first s orbitals is largest for the lowest level (0.982). The squared overlap with the normalized difference is largest for the second level (0.836). The figure labels these levels $`\sigma_g`$ and $`\sigma_u^*`$, respectively.

### Why the default API retains nine dimensions

`es.get_eigenvalues()` first diagonalizes the overlap matrix as $`S = U\mathrm{diag}(s_1,\ldots,s_{10})U^\dagger`$. It retains the directions whose eigenvalues $`s_j`$ exceed the threshold $`\tau = 0.01`$ by default. The columns of $`X`$ are the corresponding eigenvectors $`\mathbf{u}_j`$ divided by $`\sqrt{s_j}`$. The Hamiltonian is diagonalized in this basis, and the resulting coefficients are transformed back to the original basis.

```math
X = \left( \frac{\mathbf{u}_j}{\sqrt{s_j}} \right)_{s_j > \tau},
\qquad
(X^\dagger H X)\mathbf{y} = \varepsilon\mathbf{y},
\qquad
\mathbf{c} = X\mathbf{y}
```

The two smallest eigenvalues of S for this H₂ molecule are 0.0099172 and 0.146621. Only the direction corresponding to the smallest eigenvalue is discarded, leaving nine dimensions. The differences from the full basis appear mainly in the antibonding and higher-energy levels.
