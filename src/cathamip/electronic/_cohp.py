"""Symmetric orthogonalization and real-space COHP in the minimal PAO basis."""

import json
import re
from functools import cache
from zipfile import ZipFile

import numpy as np
import torch
from ase.data import chemical_symbols

from ..openmx._openmx_tables import section
from ..openmx.topology import BASIS, RESOURCES
from .solver import _checked_eigh


@cache
def _minimal_counts(z):
    """Count minimal radial shells by angular momentum in the bundled VPS.

    Use the shells occupied in the neutral pseudo-atom, including semicore
    shells. Add the lowest valence p shell when no p shell is occupied beyond
    He (Li, Be, Cd), and the lowest d shell when f is occupied without d
    (Pr–Ho). These additions give the same angular momenta as the LOBSTER
    standard basis for these elements. Ba also includes its empty 5d shell,
    which mixes with O 2p states in Ba oxides.
    """
    symbol = chemical_symbols[z]
    data = json.loads((RESOURCES / "manifest.json").read_text())["atomic_data"]
    species = data["species"][symbol]
    if species["pao"] != BASIS[z]["pao"]:
        raise ValueError(f"Inconsistent PAO specification for {symbol}")
    with ZipFile(RESOURCES / data["file"]) as archive:
        vps = archive.read(f"VPS/{species['vps']}.vps").decode()
    # Some VPS files use the spelling "ocupied.electrons".
    vps = vps.replace("ocupied.electrons", "occupied.electrons")
    occupied = set()
    for line in section(vps, "occupied.electrons"):
        n, *values = line.split("#")[0].split()
        for ell, value in enumerate(values):
            if float(value) > 0:
                occupied.add((int(n), ell))

    shells = set()
    for line in section(vps, "pseudo.NandL"):
        n, ell = map(int, line.split()[1:3])
        shells.add((n, ell))
    radial = {
        "spdf".index(key): int(size)
        for key, size in re.findall(r"([spdf])(\d+)", species["pao"].split("-")[1])
    }
    counts = {}
    empty = set()
    for n, ell in sorted(shells):
        if (n, ell) not in occupied:
            empty.add(ell)
            continue
        if ell in empty:
            raise ValueError(
                f"Occupied shells must start at the lowest n for {symbol}, l={ell}"
            )
        counts[ell] = counts.get(ell, 0) + 1
        if counts[ell] > radial.get(ell, 0):
            raise ValueError(f"Too few radial PAOs for {symbol}, l={ell}")
    # Empty valence shells that take part in bonding.
    added = []
    if z > 2 and 1 not in counts:
        added.append(1)
    if (3 in counts or z == 56) and 2 not in counts:
        added.append(2)
    for ell in added:
        if not any(e == ell for _, e in shells) or radial.get(ell, 0) < 1:
            raise ValueError(f"No valence PAO for {symbol}, l={ell}")
        counts[ell] = 1
    return counts


def _minimal_rows(numbers, groups):
    """Select all magnetic components of each leading radial shell in PAO order."""
    starts = np.searchsorted(groups, np.arange(4 * len(numbers)))
    rows = []
    for i, z in enumerate(numbers):
        for ell, count in sorted(_minimal_counts(int(z)).items()):
            start = starts[4 * i + ell]
            rows.extend(range(start, start + count * (2 * ell + 1)))
    return np.asarray(rows)


def _project(s, c, columns, rows):
    """Apply selected rows of S_m^(-1/2) L† S to the PAO coefficients."""
    ls = s.index_select(-2, columns)
    values, q, *_ = _checked_eigh(ls.index_select(-1, columns))
    if (values <= 0).any():
        raise ValueError("The minimal overlap matrix must be positive definite")
    # Select rows only after diagonalizing the full minimal overlap.
    root = (q.index_select(-2, rows) / values.sqrt()[:, None]) @ q.mH
    return (root @ ls)[:, None] @ c


class MinimalProjection:
    """Store only the projected rows needed for the requested bonds across k batches."""

    def __init__(self, es, bonds, points, index):
        blocks = es._blocks
        device = blocks.device
        columns = _minimal_rows(es._atoms.numbers, es._groups)
        groups = es._groups[columns]
        atoms = {atom for edge, _ in bonds for atom in (blocks.i[edge], blocks.j[edge])}
        rows = np.flatnonzero(np.isin(groups // 4, list(atoms)))
        self.columns = torch.as_tensor(columns, device=device)
        self.rows = torch.as_tensor(rows, device=device)
        offsets = np.searchsorted(groups[rows], np.arange(4 * len(es._atoms) + 1))

        def selection(atom, ell):
            start = 4 * atom
            if ell is None:
                return slice(offsets[start], offsets[start + 4])
            return slice(offsets[start + ell], offsets[start + ell + 1])

        self.bonds = []
        for edge, (a, b) in bonds:
            i, j = blocks.i[edge], blocks.j[edge]
            scale = 1 if i == j and not blocks.shift[edge].any() else 2
            self.bonds.append(
                (selection(i, a), selection(j, b), blocks.image[edge], scale)
            )

        # Inversion partners contribute equally to both real parts in the Fourier sum.
        self.phase = blocks.phase(torch.as_tensor(points, device=device))
        self.wk = torch.as_tensor(np.bincount(index, es.kweights), device=device)
        self.levels = self.phase.real.new_empty(
            (len(points), blocks.channels, blocks.n)
        )
        self.b = self.phase.new_empty(
            (len(points), blocks.channels, len(rows), blocks.n)
        )

    def store(self, ids, s, e, c):
        b = _project(s, c, self.columns, self.rows)
        # Discarded states have NaN coefficients and energies.
        self.b[ids] = b.masked_fill_(e.isnan().unsqueeze(-2), 0).to(self.b.dtype)
        self.levels[ids] = e

    def result(self, mu):
        """Inverse transform each Hamiltonian block, then resolve it by level."""
        energy = (self.levels - mu).nan_to_num(nan=0)
        weights = energy.new_empty(
            (*energy.shape[:2], len(self.bonds), energy.shape[-1])
        )
        for p, (left, right, t, scale) in enumerate(self.bonds):
            a, b = self.b[..., left, :], self.b[..., right, :]
            phase = self.phase[:, t]
            hk = (a * energy.unsqueeze(-2)) @ b.mH
            ht = ((self.wk * phase.conj())[:, None, None, None] * hk).real.sum(0)
            term = (a.conj() * (ht.to(b.dtype) @ b)).sum(-2)
            weights[:, :, p] = scale * (phase[:, None, None] * term).real
        return (
            self.levels.transpose(0, 1).cpu().numpy(),
            weights.transpose(0, 1).cpu().numpy(),
        )
