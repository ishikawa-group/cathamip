# CO adsorption energy and the Pt d-band center on Pt(111)

At a coverage of one CO molecule per four surface Pt atoms, the adsorption energy on Pt(111) is **−1.6682 eV/CO**. Relative to each system's Fermi level, the d-band center **falls by 1.0349 eV** on the Pt atom directly beneath CO and **rises by 0.0163 eV** on a neighboring Pt atom.

Run the command below from the repository root. Once the dependencies are installed, it takes about 29 seconds on an arm64 Mac CPU with two PyTorch threads. [Script](run.py) · [Results](outputs/summary.json) · [Projected density of states (CSV)](outputs/pdos.csv)

```sh
uv run --locked --extra plot python tutorial/adsorption/run.py
```

## Adsorption geometry and energy

Build a three-layer Pt(111) slab with the ASE default lattice constant (3.92 Å) and fix the bottom layer. First relax the nonperiodic gas-phase CO molecule and the clean surface separately with FIRE.

```python
import numpy as np
from ase.build import add_adsorbate, fcc111, molecule
from ase.constraints import FixAtoms
from ase.optimize import FIRE

from cathamip import CatHamIPCalculator

calc = CatHamIPCalculator()
co = molecule("CO")
pt_slab = fcc111("Pt", size=(2, 2, 3), vacuum=10.0)
pt_slab.set_constraint(FixAtoms(mask=pt_slab.get_tags() == 3))  # Fix bottom layer

co.calc = calc
gas_opt = FIRE(co)
gas_opt.run(fmax=0.05)
pt_slab.calc = calc
slab_opt = FIRE(pt_slab)
slab_opt.run(fmax=0.05)
```

Place CO on a copy of the relaxed clean surface. `molecule("CO")` lists the atoms in the order O, C, with C below O. Set `mol_index=1` to place C 1.85 Å directly above a surface Pt atom, then relax the adsorbate-covered surface.

```python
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
```

| Relaxed system | FIRE steps | Maximum force after relaxation (eV/Å) | Total energy (eV) |
|---|---:|---:|---:|
| Gas-phase CO | 7 | 0.01138 | −14.345862 |
| Clean surface | 8 | 0.04912 | −68.372164 |
| Adsorbate-covered surface | 52 | 0.04784 | −84.386238 |

After relaxation, the Pt–C distance is **1.8535 Å** and the C–O distance is **1.1775 Å**. In the top view (left) and side view (right), yellow marks the Pt atom beneath CO and teal marks its neighbor. Carbon is dark gray and oxygen is red.

![Relaxed CO on Pt(111). The side view shows Pt, C, and O from bottom to top.](figures/structure.png)

## d states of surface Pt atoms

Select the Pt atom in the top layer (tag 1) closest to C. In the 2 × 2 surface cell, the other three atoms in this layer are all neighbors of that Pt atom. Use the first of the three for comparison. On the clean surface, select the Pt atoms with the same zero-based indices.

```python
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
```

The automatically selected k-point mesh is 6 × 6 × 1 (36 points) for both systems. The Fermi levels are −1.89235 eV for the clean surface and −1.85956 eV for the adsorbate-covered surface. The table and figure set each system's Fermi level to 0 eV.

| Surface Pt atom (index) | Clean-surface d-band center (eV) | Adsorbate-covered surface d-band center (eV) | Change (eV) |
|---|---:|---:|---:|
| Directly beneath CO (8) | −2.1302 | −3.1651 | −1.0349 |
| Neighboring site without CO (9) | −2.1302 | −2.1139 | +0.0163 |

![Density of states projected onto the d orbitals of Pt directly beneath CO. Each dashed line marks the d-band center of the curve of the same color. The dotted line marks the Fermi level.](figures/pdos.png)

When CO adsorbs, a peak appears near −6.4 eV in the d states of the Pt atom beneath it, and the d-state density near the Fermi level decreases. The dashed lines mark the d-band centers of this Pt atom on the clean and CO-covered surfaces.

### Definitions of the PDOS and d-band center

The density of states projected onto a set of orbitals $`A`$ uses the Mulliken weight of each level $`j`$, obtained from its eigenvector $`\mathbf{c}_j`$ and the overlap matrix $`S`$:

```math
w_{A,j} = \sum_{i\in A} \mathrm{Re}\!\left[c_{ij}^{*}(S\mathbf{c}_j)_i\right]
```

To compute the PDOS, weight each level by its k-point weight $`q_j`$ and projection weight, broaden it with a Gaussian of standard deviation 0.10 eV, and sum over both spins. The d-band center is the mean energy of the levels in the window $`W`$ from −10 to +5 eV relative to the Fermi level, weighted by their k-point and d-orbital projection weights.

```math
\varepsilon_d =
\frac{\sum_{j\in W} q_j w_{d,j}(\varepsilon_j - E_{\mathrm{F}})}
     {\sum_{j\in W} q_j w_{d,j}}
```
