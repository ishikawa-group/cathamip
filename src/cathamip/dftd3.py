"""Grimme D3 dispersion correction for PBE. Coordinates and cell vectors are in Å,
energies in eV.
"""

import math
from pathlib import Path

import numpy as np
import torch
from ase.units import Bohr
from torch import nn
from torch.utils.checkpoint import checkpoint

# Use the original D3 length and energy conversions. Only torch-dftd cutoffs use ASE's Bohr.
_D3_BOHR = 0.52917726
_HARTREE = 27.21138505
_CHUNK = 65536


def _shift_vectors(index, cell):
    return (index.unsqueeze(-1) * cell).sum(-2)


def _half(i, j, shifts):
    """Select one orientation of each atom pair by a lexicographic rule, including periodic images."""
    x, y, z = shifts.unbind(1)
    positive = (x > 0) | ((x == 0) & ((y > 0) | ((y == 0) & (z > 0))))
    return (i < j) | ((i == j) & positive)


@torch.no_grad()
def _neighbors(pos, cell, pbc, system, cutoff):
    """Bin images on a Cartesian grid with bin width cutoff and check the 27 surrounding
    bins (including the central bin) in batches.
    """
    device = pos.device
    # Build the dual basis from periodic axes alone. This also handles molecules in
    # vacuum and slabs with a zero third cell vector.
    lattice = cell * pbc[:, :, None]
    gram = lattice @ lattice.mT + torch.diag_embed((~pbc).to(pos.dtype))
    dual = torch.linalg.solve(gram, lattice)
    wrap = (dual[system] * pos[:, None]).sum(-1).floor().long()
    wrapped = pos - _shift_vectors(wrap, cell[system])
    repeat = (cutoff * dual.norm(dim=-1)).ceil().long()
    widths = 2 * repeat + 1
    count = widths.prod(-1)[system]
    atoms = torch.arange(len(pos), device=device)
    image_atom = atoms.repeat_interleave(count)
    start = count.cumsum(0) - count
    image = torch.arange(len(image_atom), device=device) - start[image_atom]
    owner = system[image_atom]
    _, ny, nz = widths[owner].unbind(1)
    shifts = torch.stack((image // (ny * nz), image // nz % ny, image % nz), 1)
    shifts -= repeat[owner]
    image_pos = wrapped[image_atom] + _shift_vectors(shifts, cell[owner])

    bins = (image_pos / cutoff).floor().long()
    origin = bins.amin(0) - 1
    size = bins.amax(0) - origin + 2

    def key(b, s):
        x, y, z = (b - origin).unbind(-1)
        return ((s * size[0] + x) * size[1] + y) * size[2] + z

    keys, order = key(bins, owner).sort()
    axis = torch.arange(-1, 2, device=device)
    nearby = (wrapped / cutoff).floor().long()[:, None] + torch.cartesian_prod(
        axis, axis, axis
    )
    query = key(nearby, system[:, None]).flatten()
    lo = torch.searchsorted(keys, query)
    counts = torch.searchsorted(keys, query, right=True) - lo
    ends = counts.cumsum(0)
    edges, translations = [], []
    starts = ends - counts
    total = int(ends[-1])
    for begin in range(0, total, _CHUNK):
        ids = torch.arange(begin, min(begin + _CHUNK, total), device=device)
        q = torch.searchsorted(ends, ids, right=True)
        img = order[lo[q] + ids - starts[q]]
        i, j = q // 27, image_atom[img]
        keep = _half(i, j, shifts[img]) & (
            (image_pos[img] - wrapped[i]).square().sum(1) < cutoff**2
        )
        i, j, img = i[keep], j[keep], img[keep]
        edges.append(torch.stack((i, j)))
        translations.append(shifts[img] + wrap[i] - wrap[j])
    return torch.cat(edges, dim=1), torch.cat(translations)


def _switch(r, limit):
    """Switch smoothly over the last bohr with a quintic polynomial. Both r and limit
    are in bohr.
    """
    x = (limit - r).clamp(0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def _interpolate(table, z, cn, first, second):
    """Periodic images of a pair share coordination numbers and thus the same
    interpolated C6.
    """
    parts = []
    for i, j in zip(first.split(_CHUNK), second.split(_CHUNK)):
        c6, ci, cj = table[z[i], z[j]].reshape(-1, 25, 3).unbind(-1)
        delta = (ci - cn[i, None]).square() + (cj - cn[j, None]).square()
        weight = (-4 * delta).masked_fill(c6 <= 0, -torch.inf).softmax(-1)
        parts.append((weight * c6).sum(-1))
    return torch.cat(parts)


def _atm(z, system, i, j, vec, r, limit, keys, inverse, c6, r0, energy):
    """Choose two edges from the lowest-index vertex. All three sides of the triangle must
    be within cnthr. The ATM term is not smoothed.
    """
    n_systems = len(energy)
    inside = torch.where(r <= limit)[0]
    order = inside[i[inside].argsort()]
    count = torch.bincount(i[order], minlength=len(z))
    end = count.cumsum(0)
    # Enumerate edges after edge a that share its central atom.
    following = end[i[order]] - 1 - torch.arange(len(order), device=z.device)
    stops = following.cumsum(0)
    starts = stops - following
    total = int(following.sum())

    def chunk_energy(begin, vec, r, c6):
        ids = torch.arange(begin, min(begin + _CHUNK, total), device=z.device)
        a = torch.searchsorted(stops, ids, right=True)
        b = order[a + 1 + ids - starts[a]]
        a = order[a]
        with torch.no_grad():
            keep = (vec[a] - vec[b]).square().sum(1) <= limit**2
        a, b = a[keep], b[keep]
        center, left, right = i[a], j[a], j[b]
        third_key = torch.minimum(left, right) * len(z) + torch.maximum(left, right)
        # Use the same atom-pair C6 even when the third edge connects a different image.
        bc = torch.searchsorted(keys, third_key).clamp_max(len(keys) - 1)
        # Exclude a third edge exactly at the cutoff if it is absent from the pair list.
        valid = keys[bc] == third_key
        a, b, bc = a[valid], b[valid], bc[valid]
        center, left, right = center[valid], left[valid], right[valid]
        c9 = (c6[inverse[a]] * c6[inverse[b]] * c6[bc]).sqrt()
        u, v = r[a], r[b]
        w = ((vec[a] - vec[b]).square().sum(1) + 1e-20).sqrt()
        product = u * v * w
        zi, zj, zk = z[center], z[left], z[right]
        radii = r0[zi, zj] * r0[zi, zk] * r0[zj, zk]
        damp = 1 / (1 + 6 * ((4 / 3) * (radii / product).pow(1 / 3)).pow(16))
        u2, v2, w2 = u.square(), v.square(), w.square()
        cosines = (u2 + v2 - w2) * (u2 + w2 - v2) * (v2 + w2 - u2)
        angular = 1 + 0.375 * cosines / product.square()
        return vec.new_zeros(n_systems).index_add(
            0, system[center], damp * c9 * angular / product**3
        )

    for begin in range(0, total, _CHUNK):
        # For large triangle counts, recompute intermediates during backpropagation to save memory.
        if total > _CHUNK and torch.is_grad_enabled():
            part = checkpoint(
                chunk_energy,
                begin,
                vec,
                r,
                c6,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            part = chunk_energy(begin, vec, r, c6)
        energy = energy + part
    return energy


class DFTD3(nn.Module):
    """PBE-D3 with BJ or zero damping and an optional ATM term. cutoff is in Å.

    The coordination number and ATM cutoffs are min(cutoff, 40 bohr in ASE units), or 14 Å
    by default. This preserves the reference coordination-number cutoff while using
    the energy neighbor list for all terms. Use double precision to avoid accumulating
    single-precision rounding errors in sums over images and three-body terms.
    """

    def __init__(self, *, damping="bj", three_body=False, cutoff=14.0):
        super().__init__()
        if damping not in ("bj", "zero"):
            raise ValueError("D3 damping must be 'bj' or 'zero'")
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("D3 cutoff must be a positive finite distance in Å")
        self.damping = damping
        self.three_body = three_body
        self.cutoff = cutoff
        self.cnthr = min(cutoff, 40 * Bohr)
        path = Path(__file__).with_name("resources") / "dftd3_params.npz"
        with np.load(path) as data:
            for name in ("c6ab", "r0ab", "rcov", "r2r4"):
                self.register_buffer(
                    name, torch.from_numpy(data[name]), persistent=False
                )

    def forward(
        self, z, pos, cell, pbc, system, *, forces=True, stress=True, neighbors=None
    ):
        """Use row-vector cells (B, 3, 3), periodic axes (B, 3), and structure indices (N,).

        Energies (B,) are in eV and forces (N, 3) in eV/Å. Stress (B, 6) is in
        ASE Voigt order and eV/Å³, with tension positive. Set stress=False for molecules
        without a cell volume. Optionally pass bidirectional edges and integer lattice
        shifts in neighbors.
        """
        if ((z < 1) | (z >= len(self.rcov))).any():
            raise ValueError(
                "D3 reference parameters cover atomic numbers 1 through 94"
            )
        pos = pos.detach().to(self.rcov.dtype)
        cell = cell.detach().to(self.rcov.dtype)
        if stress:
            volume = torch.linalg.det(cell).abs()
            if (volume == 0).any():
                raise ValueError("D3 stress requires a cell with positive volume")
        if z.numel() == 0:
            result = {"energy": pos.new_zeros(len(cell))}
            if forces:
                result["forces"] = torch.zeros_like(pos)
            if stress:
                result["stress"] = pos.new_zeros((len(cell), 6))
            return result
        if neighbors is None:
            (i, j), shifts = _neighbors(pos, cell, pbc, system, self.cutoff)
        else:
            (i, j), shifts = neighbors
            keep = _half(i, j, shifts)
            i, j, shifts = i[keep], j[keep], shifts[keep]

        with torch.set_grad_enabled(forces or stress):
            pos = pos.requires_grad_(forces)
            owner = system[i]
            vec = pos[j] - pos[i] + _shift_vectors(shifts, cell[owner])
            strain = torch.zeros_like(cell, requires_grad=stress)
            if stress:
                vec = vec + _shift_vectors(vec, strain[owner])
            vec = vec / _D3_BOHR
            r = (vec.square().sum(1) + 1e-20).sqrt()
            zi, zj = z[i], z[j]
            cn_limit = self.cnthr / Bohr
            switch = _switch(r, self.cutoff / Bohr)
            contact = (16 * ((self.rcov[zi] + self.rcov[zj]) / r - 1)).sigmoid()
            contact = contact * _switch(r, cn_limit)
            cn = pos.new_zeros(len(z)).index_add(0, i, contact).index_add(0, j, contact)
            keys, inverse = (i * len(z) + j).unique(return_inverse=True)
            c6 = _interpolate(self.c6ab, z, cn, keys // len(z), keys % len(z))
            ratio = 3 * self.r2r4[zi] * self.r2r4[zj]  # C8/C6 (bohr²)
            if self.damping == "bj":
                radius = 0.4289 * ratio.sqrt() + 4.4407
                pair = 1 / (r**6 + radius**6) + 0.7875 * ratio / (r**8 + radius**8)
            else:
                radius = self.r0ab[zi, zj] / r
                pair = 1 / ((1 + 6 * (1.217 * radius) ** 14) * r**6)
                pair = pair + 0.722 * ratio / ((1 + 6 * radius**16) * r**8)
            energy = pos.new_zeros(len(cell)).index_add(
                0, owner, -switch * c6[inverse] * pair
            )
            if self.three_body:
                energy = _atm(
                    z,
                    system,
                    i,
                    j,
                    vec,
                    r,
                    cn_limit,
                    keys,
                    inverse,
                    c6,
                    self.r0ab,
                    energy,
                )
            energy = energy * _HARTREE
            result = {"energy": energy.detach()}
            variables = [v for v in (pos, strain) if v.requires_grad]
            if variables:
                grads = torch.autograd.grad(energy.sum(), variables)
                if forces:
                    result["forces"] = -grads[0]
                if stress:
                    tensor = (grads[-1] + grads[-1].mT) / (2 * volume[:, None, None])
                    result["stress"] = tensor[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        return result
