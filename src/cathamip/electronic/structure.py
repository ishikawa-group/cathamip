"""Electronic structure of ASE systems. Energies are in eV and fractional k points are
in reciprocal lattice units.
"""

from functools import partial

import numpy as np
import torch
from ase.dft.kpoints import BandPath, monkhorst_pack
from ase.spectrum.band_structure import BandStructure
from scipy.special import expit

from ..openmx.topology import BASIS, HARTREE_EV
from . import _cohp, density
from .solver import BlochBlocks, _bond_terms, _gap_mu, _solve

KB = 8.617333262145e-5  # eV/K

# OpenMX slots in radial shell order, with components as in density._angular.
# fmt: off
_ORBITALS = (
    "s1", "s2", "s3",
    "p1x", "p1y", "p1z", "p2x", "p2y", "p2z",
    "d1z2", "d1x2-y2", "d1xy", "d1xz", "d1yz",
    "d2z2", "d2x2-y2", "d2xy", "d2xz", "d2yz",
    "f1z3", "f1xz2", "f1yz2", "f1z(x2-y2)", "f1xyz", "f1x(x2-3y2)", "f1y(3x2-y2)",
)
# fmt: on


def _cuda_matrix_limit(n):
    # Raise the cap above 48 while a batch of complex128 matrices fits in 16 MiB.
    return max(48, min(1024, 2**20 // n**2))


def _solve_cuda_batches(ids, solve, device, channels, limit):
    """Estimate batch size from the additional memory for one k point and retry
    unprocessed points after an OOM.
    """
    if len(ids) == 1:
        solve(ids)
        return
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    solve(ids[:1])
    peak = max(1, torch.cuda.max_memory_allocated(device) - base)
    free, _ = torch.cuda.mem_get_info(device)
    step = max(1, min(limit // channels, int(0.8 * free) // peak))
    ids = ids[1:]
    while len(ids):
        size = min(step, len(ids))
        try:
            solve(ids[:size])
        except RuntimeError as exc:
            # CUDA library workspace allocation failures can surface as a generic RuntimeError.
            oom = isinstance(exc, torch.cuda.OutOfMemoryError) or any(
                code in str(exc)
                for code in (
                    "CUSOLVER_STATUS_ALLOC_FAILED",
                    "CUBLAS_STATUS_ALLOC_FAILED",
                )
            )
            if size == 1 or not oom:
                raise
        else:
            ids = ids[size:]
            continue
        # Retry the same k points after the traceback releases the work tensors.
        torch.cuda.empty_cache()
        step = size // 2


def sampling(atoms, kpts, kspacing, kweights):
    """Build k points and normalized weights from a Monkhorst–Pack mesh or fractional
    coordinates.
    """
    if not np.isfinite(kspacing) or kspacing <= 0:
        raise ValueError("kspacing must be a positive finite value in Å⁻¹")

    if kpts is None:
        lengths = 2 * np.pi * np.linalg.norm(atoms.cell.reciprocal(), axis=1)
        kpts = np.where(
            atoms.pbc, np.maximum(1, np.ceil(lengths / kspacing)), 1
        ).astype(int)
    kpts_error = (
        "Specify kpts as three positive integers or as a nonempty array of shape (K, 3) "
        "containing finite fractional coordinates."
    )
    try:
        values = np.asarray(kpts)
        if values.ndim == 2:
            values = np.array(kpts, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(kpts_error) from exc

    if values.shape == (3,):
        if values.dtype.kind not in "iu" or (values < 1).any():
            raise ValueError(
                "Specify the kpts mesh as three positive integers. "
                "Enclose a single point in double brackets, for example kpts=[[0.5, 0, 0]]."
            )
        if kweights is not None:
            raise ValueError(
                "To use kweights, specify fractional coordinates in kpts as an array of shape (K, 3)"
            )
        mesh = tuple(map(int, values))
        points = monkhorst_pack(mesh)
    elif (
        values.ndim == 2
        and values.shape[1] == 3
        and len(values)
        and np.isfinite(values).all()
    ):
        mesh, points = None, values
    else:
        raise ValueError(kpts_error)

    weights_error = "kweights must be a one-dimensional array with one positive finite weight per k point"
    try:
        weights = (
            np.ones(len(points))
            if kweights is None
            else np.asarray(kweights, dtype=float)
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(weights_error) from exc
    if (
        weights.shape != (len(points),)
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError(weights_error)
    return mesh, points, weights / weights.sum()


def _window(values):
    bounds = np.asarray(values, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError(
            "Specify window as (lower, upper) in eV relative to the Fermi level μ. "
            "Both bounds must be finite and the lower bound must be smaller than the upper bound."
        )
    return tuple(bounds)


def _axes(ax):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("For plotting, run pip install 'cathamip[plot]'") from exc
    return plt.subplots()[1] if ax is None else ax


class ElectronicStructure:
    """Eigenvalues by spin, k point, and level, with projection weights by atom and
    angular momentum.

    Create this object with CatHamIPCalculator.get_electronic_structure. If
    spin_resolved=False, H↑ = H↓. kmesh gives the mesh dimensions (None for explicit
    points), and kspacing is the requested spacing (Å⁻¹). kpoints contains the
    fractional coordinates used, with shape (K, 3), and kweights sums to 1.
    get_fermi_level() gives the Fermi level μ on the absolute energy scale.
    Eigenvectors are released after each batch unless cache_eigenvectors=True.
    """

    def __init__(
        self,
        atoms,
        prediction,
        device,
        *,
        radial,
        spin_resolved,
        kmesh,
        kspacing,
        kpoints,
        kweights,
        sigma,
        temperature,
        tau,
        window,
        reference,
        projection,
        electrons,
        max_matrices,
        cache_eigenvectors=False,
    ):
        if (
            not np.isfinite([sigma, temperature, tau, electrons]).all()
            or min(sigma, temperature, electrons) <= 0
            or tau < 0
        ):
            raise ValueError(
                "The electron count (electrons), Gaussian width (sigma), and electronic temperature "
                "(temperature) must be positive and finite. The basis reduction threshold tau must be finite and nonnegative."
            )
        if not (
            isinstance(max_matrices, str)
            and max_matrices == "auto"
            or isinstance(max_matrices, (int, np.integer))
            and max_matrices >= 1
        ):
            raise ValueError("max_matrices must be 'auto' or a positive integer")
        if projection not in ("mulliken", "lowdin"):
            raise ValueError("projection must be 'mulliken' or 'lowdin'")
        self.kmesh, self.kspacing = kmesh, kspacing
        self.kpoints, self.kweights = kpoints, kweights
        self.sigma, self.temperature, self.tau = sigma, temperature, tau
        self.electrons, self.window = electrons, _window(window)
        self.reference, self.projection = reference, projection
        self.spin_resolved, self.max_matrices = spin_resolved, max_matrices
        self._atoms = atoms.copy()
        self._radial = radial
        self._valence = np.array([radial[z].charge for z in atoms.numbers])
        self._density_matrix = None
        self._last_minimal = None
        self._coefficients = {} if cache_eigenvectors else None
        self._symbols = np.array(atoms.get_chemical_symbols())
        r = prediction.record
        self._model_moments = prediction.moments
        channels = (
            [
                r.h0 + prediction.mean + prediction.diff,
                r.h0 + prediction.mean - prediction.diff,
            ]
            if spin_resolved
            else [r.h0 + prediction.mean]
        )
        # If the spin splitting is exactly zero, diagonalize the common Hermitian matrix only once.
        identical_spins = spin_resolved and np.array_equal(channels[0], channels[1])
        self._blocks = BlochBlocks(
            r, channels[:1] if identical_spins else channels, device
        )
        # Assign each PAO using the same 26-slot basis table as the model.
        ell = np.array(["spdf".index(name[0]) for name in _ORBITALS])
        self._groups = np.concatenate(
            [4 * i + ell[BASIS[z]["slots"]] for i, z in enumerate(r.z)]
        )
        self._levels, self._weights = self._bands(kpoints, self._groups)
        valid = np.isfinite(self._levels)
        degeneracy = 1 if spin_resolved else 2
        if electrons >= degeneracy * np.einsum("skn,k->", valid, kweights):
            raise ValueError(
                "The reduced basis has too few states for the specified electron count"
            )
        self._mu = _gap_mu(
            np.where(valid, self._levels, 0),
            valid,
            kweights,
            electrons / degeneracy,
            KB * temperature,
        )
        if reference == "fermi":
            self._origin = self._mu
        elif reference == "absolute":
            self._origin = 0.0
        elif isinstance(reference, (float, int, np.number)) and np.isfinite(reference):
            self._origin = float(reference)
        else:
            raise ValueError(
                "reference must be 'fermi', 'absolute', or a finite energy in eV"
            )
        self._occupation = np.where(
            valid, expit((self._mu - self._levels) / (KB * temperature)), 0
        )
        self._path_levels = {
            tuple(k): self._levels[:, i] for i, k in enumerate(kpoints)
        }

    @torch.no_grad()
    def _bands(
        self,
        kpoints,
        groups=None,
        bonds=None,
        matrix=None,
        occupations=None,
        minimal=None,
    ):
        blocks = self._blocks
        device = blocks.device
        channels = blocks.channels
        # When the real-space matrices are real-valued, eigenpairs at −k are the complex
        # conjugates of those at k and have the same real projection weights. Use exact matches
        # and inversion partners to avoid rounding or merging nearby explicit points.
        unique = {}
        index = []
        for point in kpoints:
            key = tuple(point)
            reverse = tuple(-point)
            index.append(
                unique[reverse]
                if reverse in unique
                else unique.setdefault(key, len(unique))
            )
        points = np.asarray(list(unique))
        shape = (channels, len(points))
        if minimal is not None:
            projection = _cohp.MinimalProjection(self, minimal, points, index)
        elif matrix is None:
            levels = np.empty((*shape, blocks.n))
        weights = None
        grouped = None
        if groups is not None:
            count = 4 * len(self._atoms)
            grouped = (torch.as_tensor(groups, device=device), count)
            weights = np.empty((*shape, count, blocks.n))
        elif bonds is not None:
            weights = np.empty((*shape, len(bonds), blocks.n))

        if matrix is not None:
            indices = blocks.density_indices()
            scratch = torch.empty_like(matrix)
            if occupations is None:
                occupations = self._occupation
            # Inversion partners have the same real-space contribution even
            # when the input k points carry different weights.
            occupied = np.zeros((len(points), channels, blocks.n))
            np.add.at(
                occupied,
                index,
                occupations[:channels].transpose(1, 0, 2)
                * self.kweights[:, None, None],
            )

        # Cache only the original sampling mesh. Band paths have their own
        # level cache and can include points outside this mesh.
        cache_mesh = self._coefficients is not None and kpoints is self.kpoints
        save = cache_mesh and groups is self._groups
        reuse = cache_mesh and (
            minimal is not None or matrix is not None or bonds is not None
        )

        def solve(batch, real):
            part = slice(batch.start, batch.stop)
            ids = point_ids[part]
            phase = blocks.phase(coordinates[part], real=real)
            f = batch_weights[part] if matrix is not None else None
            if reuse:
                e, c = cached_levels[part], coefficients[part]
                if minimal is not None:
                    matrices = blocks.assemble(phase)
                    w = c
                elif matrix is not None:
                    w = (c.conj() * f[..., None, :]) @ c.mT
                else:
                    w = e.new_empty((len(ids), channels, len(bonds), blocks.n))
                    for ch in range(channels):
                        for p, term in enumerate(
                            _bond_terms(c[:, ch], bonds, ch, phase)
                        ):
                            w[:, ch, p] = term
            else:
                matrices = blocks.assemble(phase)
                e, w, *_ = _solve(
                    matrices[:, 1:],
                    matrices[:, 0],
                    self.tau,
                    groups=grouped,
                    lowdin=(weights is not None or matrix is not None)
                    and self.projection == "lowdin",
                    occupations=f,
                    bonds=bonds,
                    phase=phase,
                    vectors=minimal is not None,
                    coefficients=coefficients[part] if save else None,
                )
                if save:
                    cached_levels[part] = e
            if minimal is not None:
                projection.store(ids, matrices[:, 0], e, w)
                return
            if matrix is not None:
                blocks.accumulate_density(matrix, phase, w, indices, scratch)
                return
            levels[:, ids] = e.transpose(0, 1).cpu().numpy()
            if weights is not None:
                weights[:, ids] = w.transpose(0, 1).cpu().numpy()

        # Identify half-integer coordinates exactly. Measure real and complex workspaces
        # separately.
        real_points = (np.remainder(points, 0.5) == 0).all(axis=1)
        auto = self.max_matrices == "auto"
        limit = self.max_matrices
        if auto:
            if device.type == "cuda":
                limit = _cuda_matrix_limit(blocks.n)
            elif matrix is not None:
                # On the CPU, allow up to 4 MiB for small bases.
                limit = max(4, min(256, 2**18 // blocks.n**2))
            else:
                limit = 4
        for real in (bool(real_points[0]), not bool(real_points[0])):
            point_ids = np.flatnonzero(real_points == real)
            if not len(point_ids):
                continue
            # Keep each batch contiguous even when real and complex points
            # alternate in the input.
            ids = range(len(point_ids))
            coordinates = torch.as_tensor(
                points[point_ids], dtype=torch.float64, device=device
            )
            if save:
                size = (len(ids), channels, blocks.n)
                cached_levels = coordinates.new_empty(size)
                coefficients = torch.empty(
                    (*size, blocks.n),
                    dtype=torch.float64 if real else torch.complex128,
                    device=device,
                )
                self._coefficients[real] = cached_levels, coefficients
            elif reuse:
                cached_levels, coefficients = self._coefficients[real]
            if matrix is not None:
                batch_weights = torch.as_tensor(occupied[point_ids], device=device)
            if device.type == "cuda" and auto:
                _solve_cuda_batches(
                    ids, partial(solve, real=real), device, channels, limit
                )
            else:
                step = max(1, limit // channels)
                for start in range(0, len(ids), step):
                    solve(ids[start : start + step], real)
        if matrix is not None:
            return
        if minimal is not None:
            levels, weights = projection.result(self._mu)
        if len(points) < len(kpoints):
            levels = levels[:, index]
            if weights is not None:
                weights = weights[:, index]
        if self.spin_resolved and channels == 1:
            levels = np.repeat(levels, 2, axis=0)
            if weights is not None:
                weights = np.repeat(weights, 2, axis=0)
        return levels, weights

    def _matrices_at(self, k):
        k = np.asarray(k, dtype=float)
        if k.shape != (3,) or not np.isfinite(k).all():
            raise ValueError("Specify k as three finite fractional coordinates")
        ks = torch.as_tensor(k[None], device=self._blocks.device)
        real = bool((np.remainder(k, 0.5) == 0).all())
        return self._blocks.at(ks, real=real)

    def get_basis(self):
        """List (zero-based atom index, symbol, orbital) in PAO matrix order."""
        return [
            (i, symbol, _ORBITALS[slot])
            for i, symbol in enumerate(self._atoms.get_chemical_symbols())
            for slot in BASIS[self._atoms.numbers[i]]["slots"]
        ]

    def get_hamiltonian(self, k=(0.0, 0.0, 0.0)):
        """Return (H↑, H↓, S) at fractional k (default Γ), each a complex (N, N) matrix.

        H uses the absolute energy scale in hartrees (Ha). S is dimensionless.
        """
        matrices = (
            self._matrices_at(k)[0].cpu().numpy().astype(np.complex128, copy=False)
        )
        down = matrices[-1]
        if self.spin_resolved and len(matrices) == 2:
            down = down.copy()
        return matrices[1], down, matrices[0]

    def get_fermi_level(self):
        """Return the absolute Fermi level μ (eV) giving the specified electron count
        with Fermi–Dirac occupations.
        """
        return self._mu

    def _spin(self, spin):
        if spin in ("up", 0):
            return 0
        if spin in ("down", 1):
            return int(self.spin_resolved)
        raise ValueError("spin must be 'up', 'down', or None")

    def get_eigenvalues(self, spin=None):
        """Return eigenvalues (eV) relative to the chosen origin, shaped (2, K, N) or
        (K, N) for one spin.

        Levels discarded during basis reduction are NaN.
        """
        levels = self._levels - self._origin
        if spin is not None:
            return levels[self._spin(spin)]
        return levels if self.spin_resolved else np.repeat(levels, 2, axis=0)

    @torch.no_grad()
    def get_eigenvectors(self, k=(0.0, 0.0, 0.0), spin=None):
        """Solve at one fractional k (default Γ) and return (energies, vectors).

        Energies use the same origin and units (eV) as get_eigenvalues. Column
        n holds the complex128 coefficients of level n in the original PAO basis,
        with C†SC = I for retained levels. Discarded levels and columns are NaN.
        Shapes are (2, N) and (2, N, N), or (N,) and (N, N) for "up" or "down".
        """
        matrices = self._matrices_at(k)
        h = matrices[:, 1:]
        if spin is not None:
            channel = min(self._spin(spin), self._blocks.channels - 1)
            h = h[:, channel : channel + 1]
        e, c, *_ = _solve(
            h,
            matrices[:, 0],
            self.tau,
            lowdin=self.projection == "lowdin",
            vectors=True,
        )
        energies = e[0].cpu().numpy() - self._origin
        vectors = c[0].cpu().numpy().astype(np.complex128, copy=False)
        if spin is not None:
            return energies[0], vectors[0]
        if len(energies) == 1:
            return energies.repeat(2, axis=0), vectors.repeat(2, axis=0)
        return energies, vectors

    def _selection(self, indices, elements, orbitals):
        ids = np.arange(len(self._atoms)) if indices is None else np.atleast_1d(indices)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or (ids < 0).any()
            or (ids >= len(self._atoms)).any()
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("indices must be unique, zero-based atom indices")
        if elements is not None:
            names = np.atleast_1d(elements)
            if not set(names) <= set(self._symbols):
                raise ValueError(
                    "The selection includes an element absent from the structure"
                )
            ids = ids[np.isin(self._symbols[ids], names)]
        if not len(ids):
            raise ValueError("No atoms selected for projection")
        names = list("spdf") if orbitals is None else np.atleast_1d(orbitals)
        if not len(names) or not set(names) <= set("spdf"):
            raise ValueError(
                "orbitals must be a sequence drawn from 's', 'p', 'd', and 'f'"
            )
        angular = np.flatnonzero(np.isin(list("spdf"), names))
        return ids, (4 * ids[:, None] + angular).ravel()

    def _mass(self, groups, spin, occupied=False):
        mass = (
            np.isfinite(self._levels)
            if groups is None
            else self._weights[:, :, groups, :].sum(axis=2)
        )
        return self._weight_levels(mass, spin, occupied)

    def _weight_levels(self, mass, spin, occupied):
        mass = mass * self.kweights[:, None]
        if occupied:
            mass *= self._occupation
        if spin is None:
            return mass if self.spin_resolved else mass * 2, self._levels
        i = self._spin(spin)
        return mass[..., i, :, :], self._levels[i]

    def _dos(self, mass, levels, grid, sigma):
        sigma = self.sigma if sigma is None else sigma
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(
                "The Gaussian width (sigma) must be a positive finite value in eV"
            )
        valid = np.isfinite(levels)
        energies, mass = levels[valid] - self._origin, mass[..., valid]
        if grid is None:
            lo, hi = energies.min() - 8 * sigma, energies.max() + 8 * sigma
            grid = np.linspace(
                lo, hi, max(2, 1 + int(np.ceil((hi - lo) / (sigma / 4))))
            )
        grid = np.asarray(grid, dtype=float)
        if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all():
            raise ValueError(
                "grid must be a nonempty one-dimensional array of finite energies in eV"
            )
        density = np.empty((*mass.shape[:-1], len(grid)))
        # Beyond 40σ the Gaussian rounds to zero in float64. Skip exp for distant levels.
        order = np.argsort(energies)
        energies, mass = energies[order], mass[..., order]
        step = min(32, max(1, 2_000_000 // len(energies)))
        norm = sigma * np.sqrt(2 * np.pi)
        for i in range(0, len(grid), step):
            sl = slice(i, i + step)
            segment = grid[sl]
            lo = energies.searchsorted(segment.min() - 40 * sigma)
            hi = energies.searchsorted(segment.max() + 40 * sigma, side="right")
            gauss = np.exp(-0.5 * ((segment[:, None] - energies[lo:hi]) / sigma) ** 2)
            density[..., sl] = (
                np.einsum("ij,...j->...i", gauss, mass[..., lo:hi]) / norm
            )
        return grid, density

    def get_dos(self, grid=None, *, spin=None, sigma=None, occupied=False):
        """Return energy (eV) and DOS (states/eV) as 1D arrays. Default: all levels and
        both spins.

        Without grid, the energy grid extends 8σ below the lowest level and 8σ above
        the highest. With occupied=True, weight each level by its occupation before
        broadening so the integral gives the electron count.
        """
        mass, levels = self._mass(None, spin, occupied)
        return self._dos(mass, levels, grid, sigma)

    def get_pdos(
        self,
        indices=None,
        *,
        elements=None,
        orbitals=None,
        grid=None,
        spin=None,
        sigma=None,
        occupied=False,
    ):
        """Return energy (eV) and PDOS (states/eV) as one-dimensional arrays.

        Sum the PDOS of the selected orbital types ("s", "p", "d", "f") over atoms that
        match both indices (zero-based atom indices) and elements (symbols). Omitted filters include all values.
        """
        _, groups = self._selection(indices, elements, orbitals)
        mass, levels = self._mass(groups, spin, occupied)
        return self._dos(mass, levels, grid, sigma)

    def _bond(self, pair, images):
        if not isinstance(pair, (tuple, list, np.ndarray)) or len(pair) not in (2, 3):
            raise ValueError("Specify each pair as (i, j) or (i, j, (t1, t2, t3))")
        i, j = pair[:2]
        indices = np.asarray([i, j])
        if indices.shape != (2,) or indices.dtype.kind not in "iu":
            raise ValueError("Specify zero-based integer atom indices for each pair")
        choices = images.get((i, j), {})
        if len(pair) == 3:
            shift = np.asarray(pair[2])
            if shift.shape != (3,) or shift.dtype.kind not in "iu":
                raise ValueError("Specify the cell shift as three integers")
            if tuple(shift) not in choices:
                raise ValueError(f"No Hamiltonian block for pair {pair}")
            return choices[tuple(shift)]
        if not choices:
            raise ValueError(f"No Hamiltonian block between atoms {i} and {j}")
        atoms = self._atoms
        delta = atoms.positions[j] - atoms.positions[i]
        shifts = list(choices)
        distances = np.linalg.norm(delta + shifts @ atoms.cell.array, axis=1)
        nearest = np.isclose(distances, distances.min(), atol=1e-10, rtol=0)
        if nearest.sum() != 1:
            raise ValueError(
                f"Equally near images for pair {pair}. Specify the cell shift."
            )
        return choices[shifts[distances.argmin()]]

    def _bond_mass(self, pairs, basis, orbitals, spin, occupied):
        if basis not in ("minimal", "pao"):
            raise ValueError('basis must be "minimal" or "pao"')
        mesh = self.kmesh
        if basis == "minimal" and mesh is None:
            if len(self.kpoints) != 1 or self.kpoints.any():
                raise ValueError(
                    "Minimal COHP requires a Monkhorst–Pack mesh or Γ alone. "
                    'Use basis="pao" for other explicit k points.'
                )
            mesh = (1, 1, 1)
        angular = (None, None)
        if orbitals is not None:
            if (
                not isinstance(orbitals, tuple)
                or len(orbitals) != 2
                or not set(orbitals) <= set("spdf")
            ):
                raise ValueError(
                    "orbitals must be a tuple of two letters from 's', 'p', 'd', and 'f'"
                )
            angular = tuple("spdf".index(letter) for letter in orbitals)
        blocks = self._blocks
        images = {}
        for edge, (i, j, t) in enumerate(zip(blocks.i, blocks.j, blocks.shift)):
            images.setdefault((i, j), {})[tuple(t)] = (edge, False)
            if i != j or t.any():
                images.setdefault((j, i), {})[tuple(-t)] = (edge, True)

        bonds = []
        for pair in pairs:
            edge, reverse = self._bond(pair, images)
            a, b = angular[::-1] if reverse else angular
            if basis == "minimal":
                i, j, t = blocks.i[edge], blocks.j[edge], blocks.shift[edge]
                shifts = np.asarray(list(images[i, j]))
                if np.all((shifts - t) % mesh == 0, axis=1).sum() > 1:
                    raise ValueError(
                        f"The selected image for pair {pair} coincides with another "
                        "stored image on this mesh. Use a finer k-point mesh."
                    )
                bonds.append((edge, (a, b)))
                continue
            left, right, values = blocks.block(edge)
            block = values[1:] * HARTREE_EV - self._mu * values[0]
            if orbitals is not None:
                mask = (self._groups[left, None] % 4 == a) & (
                    self._groups[right] % 4 == b
                )
                block *= torch.as_tensor(mask, device=blocks.device)
            bonds.append((left, right, blocks.image[edge], block))
        if not bonds:
            raise ValueError("Specify at least one pair")
        if basis == "minimal":
            # COHP and ICOHP share the unbroadened weights, including across
            # spin selections. Keep at most one small result on the host.
            key = (tuple(bonds), self.kpoints.tobytes(), self.kweights.tobytes())
            if self._last_minimal is not None and self._last_minimal[0] == key:
                weights = self._last_minimal[1]
            else:
                _, weights = self._bands(self.kpoints, minimal=bonds)
                self._last_minimal = (
                    (key, weights) if weights.nbytes <= 16 * 2**20 else None
                )
        else:
            _, weights = self._bands(self.kpoints, bonds=bonds)
        return self._weight_levels(np.moveaxis(weights, 2, 0), spin, occupied)

    def get_cohp(
        self, pairs, *, basis="minimal", orbitals=None, grid=None, spin=None, sigma=None
    ):
        """Return energy (eV) and crystal orbital Hamilton populations (COHP, eV/eV)
        with shapes (G,) and (P, G). Each level contributes its bond energy in eV
        times the Gaussian density in states/eV. The grid and reference follow get_pdos.

        Specify each pair as (i, j) or (i, j, (t1, t2, t3)) with zero-based atom
        indices and an integer cell shift for j. Without a shift, use the nearest
        stored image. A tie or a missing block raises ValueError. Each bond includes
        both directions. The on-site term (i, i, (0, 0, 0)) is counted once.
        Use orbitals=("d", "p") to select d on i and p on j, or omit orbitals for
        all orbitals. Both spins are summed unless spin is "up" or "down".

        With basis="minimal", count the occupied neutral-atom shells in the
        pseudopotential for each angular momentum, adding the lowest empty p
        shell of Li, Be, and Cd and the lowest empty d shell of Pr–Ho as in the
        LOBSTER standard basis, and the empty 5d shell of Ba. L selects that
        many leading radial PAOs with all magnetic components. At each k and
        spin, project
        every retained PAO eigenvector c and symmetrically orthogonalize within
        this basis using b = (L† S L)^(-1/2) L† S c. Form the Hamiltonian
        H̃(k) = Σ_n (ε_n − μ) b_n b_n† with the absolute Fermi level μ.
        On a Monkhorst–Pack mesh or at Γ alone, the block for image T is
        H̃_AB(T) = Σ_k w_k Re[exp(−2πik·T) H̃_AB(k)]. Each bond contributes
        2 Re[exp(2πik·T) b_An† H̃_AB(T) b_Bn] per level, with factor 1 on site.

        With basis="pao", use the original nonorthogonal coefficients c and
        the real-space blocks of H − μS. Both choices are independent of the
        projection used for the PDOS.
        """
        mass, levels = self._bond_mass(pairs, basis, orbitals, spin, occupied=False)
        return self._dos(mass, levels, grid, sigma)

    def get_icohp(self, pairs, *, basis="minimal", orbitals=None, spin=None):
        """Return integrated COHP (eV per bond) as an array of shape (P,).

        Use the same pairs, basis, orbitals, and spins as get_cohp. Sum the
        discrete levels with k-point weights and Fermi–Dirac occupations before
        any broadening.
        """
        mass, _ = self._bond_mass(pairs, basis, orbitals, spin, occupied=True)
        return mass.reshape(len(mass), -1).sum(axis=1)

    def _d_moments(self, indices, elements, spin, window):
        _, groups = self._selection(indices, elements, ["d"])
        mass, levels = self._mass(groups, spin)
        lo, hi = self.window if window is None else _window(window)
        rel = levels - self._mu
        keep = (lo <= rel) & (rel <= hi)
        w, x = mass[keep], rel[keep]
        if w.sum() <= 0:
            raise ValueError(
                "The total d-orbital projection weight in the specified energy window must be positive"
            )
        center = np.average(x, weights=w)
        return center + (self._mu - self._origin), np.average(
            (x - center) ** 2, weights=w
        )

    def get_d_band_center(self, indices=None, *, elements=None, spin=None, window=None):
        """Return the d-band center (eV). The window is relative to the Fermi level μ.
        By default, average the discrete levels of both spins in [−10, +5] eV using their
        d-orbital projection weights. If both indices (zero-based atom indices) and elements
        (symbols) are specified, use their intersection.
        """
        return float(self._d_moments(indices, elements, spin, window)[0])

    def get_d_band_width(self, indices=None, *, elements=None, spin=None, window=None):
        """Return the standard deviation of levels (eV) in the window, weighted by their
        d-orbital projections.

        Window bounds are relative to the Fermi level μ. Select atoms matching both
        indices (zero-based atom indices) and elements (symbols).
        """
        var = self._d_moments(indices, elements, spin, window)[1]
        if var < -1e-12:
            raise ValueError("The d-projected variance is negative")
        return float(np.sqrt(max(0, var)))

    def get_d_band_filling(self, indices=None, *, elements=None, spin=None):
        """Return the d-electron count per selected atom, using Fermi–Dirac occupations
        of all retained levels.

        Select atoms matching both indices (zero-based atom indices) and elements
        (symbols).
        """
        ids, groups = self._selection(indices, elements, ["d"])
        return float(self._mass(groups, spin, occupied=True)[0].sum() / len(ids))

    def get_magnetic_moments(self, *, source="population", spin=None):
        """Return atomic magnetic moments (μB) as an array of shape (A,).

        The default source="population" gives the spin population difference n↑−n↓,
        or +n↑ or −n↓ for a single spin. source="model" gives the predicted atomic
        magnetic moments used for collinear spin splitting. These are zero for every
        atom in a spin-degenerate model.
        """
        if source == "model" and spin is None:
            return (
                self._model_moments.copy()
                if self.spin_resolved
                else np.zeros(len(self._atoms))
            )
        if source != "population":
            raise ValueError(
                'source must be "population" or "model". '
                'Omit spin when using source="model".'
            )
        pop = self._populations()
        if spin is not None:
            return pop[self._spin(spin)] * (1 if spin in ("up", 0) else -1)
        return pop[0] - pop[-1]

    def _populations(self):
        pop = np.einsum(
            "skgn,skn,k->sg", self._weights, self._occupation, self.kweights
        )
        return pop.reshape(len(pop), -1, 4).sum(-1)

    def get_charges(self):
        """Return net atomic charges (e) as an array of shape (A,).

        Subtract the spin-summed Mulliken or Löwdin population, according to
        projection, from each neutral valence count. Positive means electron loss.
        """
        pop = self._populations()
        return self._valence - (pop[0] + pop[-1])

    @torch.no_grad()
    def _packed_density(self, spin, window=None):
        channel = None if spin is None else self._spin(spin)
        blocks = self._blocks
        p = self._density_matrix
        if window is not None:
            lo, hi = _window(window)
            rel = self._levels - self._mu
            keep = (lo <= rel) & (rel <= hi)
            p = torch.zeros_like(blocks.packed[1:])
            self._bands(self.kpoints, matrix=p, occupations=keep)
        elif p is None:
            p = torch.zeros_like(blocks.packed[1:])
            self._bands(self.kpoints, matrix=p)
            # Packed S has half-weight on site and one copy of each bond.
            trace = 2 * (p @ blocks.packed[0])
            if not np.isclose((trace[0] + trace[-1]).item(), self.electrons, rtol=1e-8):
                raise ValueError(
                    "The density matrix trace Tr[PS] differs from the electron count"
                )
            self._density_matrix = p
        # A single solved channel represents both spins.
        up, down = p[0], p[-1]
        return up + down if channel is None else (up, down)[channel]

    def get_density_matrix(self, spin=None):
        """Return real PAO density blocks P (electrons) in get_delta_h order.

        For PAOs a on i and b on j, P_ab(T) is the sum over k and n of
        w_k f_kn Re[C_an(k)* C_bn(k) exp(2πi k·T)]. Select "up" or "down"
        for one OpenMX .scfout DM channel, or sum both spins by default.
        With φ_aR in cell R, ρ(r) = Σ_{abRT} P_ab(T) φ_aR(r) φ_b,R+T(r)
        and N = Σ_{abT} P_ab(T) S_ab(T) per cell.

        The dict stores i, j, cell_shift T for j, blocks, and unit. Both sums
        include the reverse P_ji(−T) = P_ij(T).T for each stored pair except
        the on-site block (i, i, 0), which is counted once.
        """
        blocks = self._blocks
        # Only packed H and S have half-weight on site. P already has full weight.
        p = self._packed_density(spin).cpu().numpy()
        counts = np.diff(blocks.offset)
        values = [
            p[start : start + nr * nc].reshape(nr, nc).copy()
            for start, nr, nc in zip(blocks.starts, counts[blocks.i], counts[blocks.j])
        ]
        return {
            "i": blocks.i.copy(),
            "j": blocks.j.copy(),
            "cell_shift": blocks.shift.copy(),
            "blocks": values,
            "unit": "electrons",
        }

    @torch.no_grad()
    def _density(self, spacing, shape, spin, window=None):
        shape = density.grid_shape(self._atoms.cell, spacing, shape)
        matrix = self._packed_density(spin, window)
        return density.evaluate(self._atoms, self._radial, self._blocks, matrix, shape)

    def get_density(
        self, spacing=density.DEFAULT_SPACING, *, shape=None, spin=None, window=None
    ):
        """Return the valence electron density (e/Å³) on the cell grid.

        The cell includes any added vacuum. Grid point (i, j, k) of shape
        (n1, n2, n3) is at fractional coordinates (i/n1, j/n2, k/n3).
        An explicit shape overrides the maximum spacing (Å) along each cell
        vector. Sum both spins by default or select "up" or "down".

        By default, use Fermi–Dirac occupations. With window=(lower, upper)
        in eV relative to μ, count each level in the inclusive interval at
        full weight regardless of occupation. The integral gives the
        k-weighted number of selected states.
        """
        return self._density(spacing, shape, spin, window).cpu().numpy()

    def get_bader_charges(
        self, spacing=density.BADER_SPACING, *, shape=None, reference="core"
    ):
        """Return net Bader charges (e) as an array of shape (A,).

        Both modes integrate the total valence density and use the neutral
        valence counts of get_charges. Positive means electron loss. Define
        basins with the core correction by default, or use reference="valence"
        to define them with the valence density alone. The default spacing
        (Å) is finer than that of get_density. An explicit grid shape
        overrides spacing.
        """
        if reference not in ("core", "valence"):
            raise ValueError('reference must be "core" or "valence"')
        rho = self._density(spacing, shape, None)
        field = None
        if reference == "core":
            field = density.core_density(self._atoms, self._radial, rho.shape).add_(rho)
        counts = density.bader_partition(
            rho, self._atoms.cell, self._atoms.positions, reference=field, volumes=False
        )
        return self._valence - counts

    def write_cube(
        self,
        path,
        *,
        spacing=density.DEFAULT_SPACING,
        shape=None,
        spin=None,
        window=None,
    ):
        """Write get_density to a Gaussian cube in e/bohr³ with origin (0, 0, 0).

        An optional window selects full-weight levels in eV relative to μ.
        """
        rho = self.get_density(spacing, shape=shape, spin=spin, window=window)
        density.write_cube(path, self._atoms, rho, self._valence)

    def get_band_gap(self):
        """Return the band gap (eV) on the k-point mesh: the conduction band minimum minus
        the valence band maximum.

        Return zero if any level lies at the Fermi level μ or if the number of occupied
        bands varies across k points.
        """
        rel = self._levels - self._mu
        counts = (rel < 0).sum(axis=2)
        if np.any(np.ptp(counts, axis=1)) or np.any(np.abs(rel) < 1e-10):
            return 0.0
        v, c = rel[rel < 0], rel[rel > 0]
        if not len(v) or not len(c):
            raise ValueError(
                "The levels on the k-point mesh must include states both below and above the Fermi level"
            )
        return float(c.min() - v.max())

    def get_band_structure(self, path=None, *, npoints=100):
        """Compute bands along an ASE BandPath or path string, reusing eigenvalues at
        previously sampled k points. BandStructure.energies has shape (2, Kpath, N)
        and gives energies in eV relative to the chosen origin. The Fermi level μ
        comes from the original k-point mesh.
        """
        if not isinstance(path, BandPath):
            path = self._atoms.cell.bandpath(
                path=path, npoints=npoints, pbc=self._atoms.pbc
            )
        # ASE zeros nonperiodic cell vectors and may rotate the standard cell.
        expected = self._atoms.cell.uncomplete(self._atoms.pbc)
        candidate = path.cell.uncomplete(self._atoms.pbc)
        if not np.allclose(candidate @ candidate.T, expected @ expected.T, atol=1e-6):
            raise ValueError("The BandPath cell differs from the structure's cell")
        keys = list(map(tuple, path.kpts))
        missing = list(dict.fromkeys(k for k in keys if k not in self._path_levels))
        if missing:
            levels, _ = self._bands(np.asarray(missing))
            self._path_levels.update((k, levels[:, i]) for i, k in enumerate(missing))
        energy = np.stack([self._path_levels[k] for k in keys], axis=1) - self._origin
        if not self.spin_resolved:
            energy = np.repeat(energy, 2, axis=0)
        return BandStructure(path, energy, reference=self._mu - self._origin)

    @property
    def _energy_label(self):
        return r"$E-E_\mathrm{F}$ (eV)" if self.reference == "fermi" else "Energy (eV)"

    def plot_dos(
        self, *, ax=None, grid=None, spin=None, sigma=None, occupied=False, **style
    ):
        """Plot DOS on the given Axes and return it. Axis units are eV and states/eV."""
        ax = _axes(ax)
        ax.plot(*self.get_dos(grid, spin=spin, sigma=sigma, occupied=occupied), **style)
        ax.set(xlabel=self._energy_label, ylabel="DOS (states/eV)")
        return ax

    def plot_pdos(
        self,
        indices=None,
        *,
        elements=None,
        orbitals=None,
        ax=None,
        grid=None,
        spin=None,
        sigma=None,
        occupied=False,
        **style,
    ):
        """Plot PDOS (states/eV) by element, or sum over the selected atoms if elements
        is omitted.

        Sum the PDOS of the selected orbital types ("s", "p", "d", "f") over atoms that
        match both indices (zero-based atom indices) and elements (symbols).
        """
        ax = _axes(ax)
        for element in [None] if elements is None else np.atleast_1d(elements):
            line = self.get_pdos(
                indices,
                elements=element,
                orbitals=orbitals,
                grid=grid,
                spin=spin,
                sigma=sigma,
                occupied=occupied,
            )
            ax.plot(*line, **({"label": element} | style))
        ax.set(xlabel=self._energy_label, ylabel="PDOS (states/eV)")
        if elements is not None:
            ax.legend()
        return ax

    def plot_cohp(
        self,
        pairs,
        *,
        basis="minimal",
        orbitals=None,
        ax=None,
        grid=None,
        spin=None,
        sigma=None,
        **style,
    ):
        """Plot −COHP (eV/eV) for each pair and return the Axes. See get_cohp."""
        ax = _axes(ax)
        pairs = list(pairs)
        energy, cohp = self.get_cohp(
            pairs, basis=basis, orbitals=orbitals, grid=grid, spin=spin, sigma=sigma
        )
        for pair, line in zip(pairs, cohp):
            ax.plot(energy, -line, **({"label": str(pair)} | style))
        ax.set(xlabel=self._energy_label, ylabel="−COHP (eV/eV)")
        ax.legend()
        return ax

    def plot_d_band_center(
        self,
        indices=None,
        *,
        elements=None,
        spin=None,
        window=None,
        ax=None,
        grid=None,
        **style,
    ):
        """Plot the d-orbital PDOS and d-band center (eV) in the same color and return the Axes.

        Compute the d-band center from levels in the specified energy window. Use atoms matching
        both indices (zero-based atom indices) and elements (symbols).
        """
        center = self.get_d_band_center(
            indices, elements=elements, spin=spin, window=window
        )
        ax = _axes(ax)
        (line,) = ax.plot(
            *self.get_pdos(
                indices, elements=elements, orbitals=["d"], grid=grid, spin=spin
            ),
            **style,
        )
        ax.axvline(center, color=line.get_color(), ls="--")
        ax.set(xlabel=self._energy_label, ylabel="d PDOS (states/eV)")
        return ax

    def plot_band_structure(self, path=None, *, npoints=100, ax=None, **style):
        """Plot bands (eV) along an ASE path, optionally using an existing BandStructure."""
        ax = _axes(ax)
        bands = (
            path
            if isinstance(path, BandStructure)
            else self.get_band_structure(path, npoints=npoints)
        )
        return bands.plot(ax=ax, ylabel=self._energy_label, **style)
