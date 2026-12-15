"""Assemble OpenMX H₀ (Ha) and S on the same device, batching by element pair.

For CatHamIP, the neighbor selection and projector sums from OpenMX 4.0
(openmx4.0_gpu, GPL-3.0-or-later) were ported to Python and PyTorch and modified
to process element pairs in batches.

Created 2026-11-25. Last modified 2026-12-07.
"""

from bisect import bisect_right
from collections import defaultdict
from importlib.util import find_spec
from itertools import product

import numpy as np
import torch

from ._h0_radial import Atom, neutral_tables, quadrature, trapezoid
from ._two_center import Integral, bessel, distance, harmonics
from .topology import BASIS, BOHR


def edge_key(i, j, shift, n, width):
    key = i * n + j
    for t in shift.unbind(1):
        key = key * (2 * width + 1) + t + width
    return key


def neighbors(record, z, radii):
    device = z.device
    # Each column norm of the inverse cell is the reciprocal interplanar spacing.
    # Extend the fractional coordinate span by the maximum cutoff along the plane normal
    # to include atoms outside the cell and images along nonperiodic directions.
    cell_bohr = np.asarray(record.cell, dtype=np.float64) / BOHR
    pos_bohr = np.asarray(record.pos, dtype=np.float64) / BOHR
    if not (
        len(pos_bohr)
        and np.isfinite(pos_bohr).all()
        and np.isfinite(cell_bohr).all()
        and abs(np.linalg.det(cell_bohr)) >= 1e-12
    ):
        raise ValueError(
            "Provide finite coordinates for at least one atom and finite three-dimensional cell vectors. "
            "The cell volume must be at least 1e-12 bohr³."
        )
    reciprocal = np.linalg.inv(cell_bohr)
    span = np.ptp((pos_bohr - pos_bohr[0]) @ reciprocal, axis=0)
    max_radius = float(radii.max()) if isinstance(radii, torch.Tensor) else max(radii)
    bound = span + 2 * max_radius * np.linalg.norm(reciprocal, axis=0)
    # Keep images exactly at the cutoff despite roundoff.
    widths = np.floor(bound + 1e-12 * (1 + bound)).astype(int)
    width = int(max(widths))
    bohr = torch.tensor(BOHR, device=device, dtype=torch.float64)
    cell = torch.as_tensor(record.cell, device=device, dtype=torch.float64) / bohr
    pos = torch.as_tensor(record.pos, device=device, dtype=torch.float64) / bohr
    radii = torch.as_tensor(radii, dtype=torch.float64, device=device)
    n = len(z)
    cutoff = radii[:, None] + radii
    grid = torch.cartesian_prod(
        *(torch.arange(-w, w + 1, device=device) for w in widths)
    )
    translations = grid.double() @ cell
    # Match the cutoff test in truncation.c. The integral displacements below use a different
    # order of operations.
    diff = (pos[:, None] - pos)[..., None, :] - translations
    i, j, t = (distance(diff, squared=True) <= cutoff.square()[:, :, None]).nonzero(
        as_tuple=True
    )
    shift = grid[t]
    delta = pos[j] + translations[t] - pos[i]
    key = edge_key(i, j, shift, n, width)  # Lexicographic order from nonzero
    onsite = (i == j) & (shift == 0).all(1)

    def lookup(a, b, image):
        wanted = edge_key(a, b, image, n, width)
        ix = torch.searchsorted(key, wanted).clamp_max(len(key) - 1)
        return ix, (key[ix] == wanted) & (image.abs() <= width).all(1)

    ii, jj, image = (
        torch.as_tensor(t, device=device, dtype=torch.long)
        for t in (record.i, record.j, record.shift)
    )
    chosen, ok = lookup(ii, jj, image)
    # Restrict only the output of the three-center sums. The projector neighbor list also
    # needs reverse edges.
    requested = torch.zeros_like(onsite)
    requested[chosen] = True
    starts = torch.searchsorted(i, torch.arange(n + 1, device=device))
    degree = starts.diff()[i].masked_fill_(~requested, 0)
    ends = degree.cumsum(0)
    nonperiodic = np.flatnonzero((widths > 0) & ~np.asarray(record.pbc, dtype=bool))
    invalid_pbc = (
        (shift[:, nonperiodic.tolist()] != 0).any()
        if len(nonperiodic)
        else ok.new_zeros(())
    )
    invalid_pbc, missing, total = torch.stack(
        (invalid_pbc, ~ok.all(), ends[-1])
    ).tolist()
    if invalid_pbc:
        raise ValueError(
            "PAOs overlap periodic images along a nonperiodic axis. Increase the vacuum spacing."
        )
    if missing:
        raise KeyError(
            "An atom pair required by the specified PAO pairs is missing from the OpenMX neighbor list"
        )
    term = torch.arange(total, device=device)
    h = torch.searchsorted(ends, term, right=True)
    left = starts[i[h]] + term - (ends - degree)[h]
    right, match = lookup(j[h], j[left], shift[left] - shift[h])
    terms = torch.stack((h, left, right))[:, match]
    return i, j, delta, onsite, cutoff[i, j], terms, chosen


# Size limit for the float64 table of three-center products. Two-center projection tables and
# the final H₀ are separate.
_PRODUCT_BYTES = 64 * 1024**2


def _products(left, right, energy, pairs, neutral):
    if left.is_cuda and find_spec("triton") is not None:
        from ._projection_kernel import products

        return products(left, right, pairs, energy, neutral)
    rows, cols = left.shape[1], right.shape[1]
    # VNA uses single-precision products and a double-precision copy simultaneously.
    work_elements = 1_000_000 if neutral else 2_000_000
    size = max(1, work_elements // (rows * cols * len(energy)))
    li, ri = pairs // len(right), pairs % len(right)
    values = energy.new_empty((len(pairs), rows, cols))
    if neutral:
        # Reuse the same workspace across the many small VNA chunks.
        single = left.new_empty((min(size, len(pairs)), rows, cols, len(energy)))
        double = energy.new_empty(single.shape)
    for start in range(0, len(pairs), size):
        sl = slice(start, start + size)
        a, b = left[li[sl]], right[ri[sl]]
        if neutral:
            # Match Set_ProExpn_VNA: multiply in single precision, and apply weights and sum
            # in double precision.
            n = len(a)
            torch.mul(a[:, :, None], b[:, None], out=single[:n])
            double[:n].copy_(single[:n])
            torch.mv(double[:n].view(-1, len(energy)), energy, out=values[sl].view(-1))
        else:
            torch.bmm(a * energy, b.mT, out=values[sl])
    return values


def accumulate(left, right, energy, li, ri, dest, result, neutral, *, vna=None):
    keys = li * len(right) + ri
    tables = [(left, right, energy, neutral)]
    if vna is not None:
        tables.append((*vna, True))
    ids, counts = torch.unique_consecutive(dest, return_counts=True)
    starts = counts.cumsum(0) - counts
    limit = max(1, _PRODUCT_BYTES // (8 * result.shape[1] * result.shape[2]))

    def add(groups, pair_keys, indices, offsets):
        for a, b, weight, is_neutral in tables:
            values = _products(a, b, weight, pair_keys, is_neutral)
            sums = torch.nn.functional.embedding_bag(
                indices, values.flatten(1), offsets, mode="sum"
            )
            result[groups] += sums.view(-1, *result.shape[1:])
            del values

    pairs, inverse = torch.unique(keys, return_inverse=True)
    if max(len(pairs), len(ids)) <= limit:
        add(ids, pairs, inverse, starts)
        return

    # Keep contributions to each output edge together and pass them to embedding_bag in the
    # original center order.
    del pairs, inverse
    bounds = starts.tolist() + [len(keys)]
    i = 0
    while i < len(ids):
        j = bisect_right(bounds, bounds[i] + limit) - 1
        if j > i:
            part = keys[bounds[i] : bounds[j]]
            pair_keys, indices = torch.unique(part, return_inverse=True)
            add(ids[i:j], pair_keys, indices, starts[i:j] - bounds[i])
        else:
            # If one edge exceeds the limit, resume its running sum to preserve the addition
            # order across chunks.
            j = i + 1
            totals = [torch.zeros_like(result[0]) for _ in tables]
            for part in keys[bounds[i] : bounds[j]].split(limit):
                pair_keys, indices = torch.unique(part, return_inverse=True)
                for total, (a, b, weight, is_neutral) in zip(totals, tables):
                    values = _products(a, b, weight, pair_keys, is_neutral)
                    for index in indices.unbind():
                        total.add_(values.index_select(0, index.view(1))[0])
                    del values
            for total in totals:
                result[ids[i : i + 1]] += total
        i = j


class BatchH0:
    """Share radial tables within a session by atomic species and VNA expansion order."""

    def __init__(self, species, data_path, device):
        from ase.data import atomic_numbers

        self.species = {atomic_numbers[s]: v for s, v in species.items()}
        self.data_path = data_path
        self.device = torch.device(device)
        self.atoms = {}
        self.tables = {}
        self.integrals = {}
        self.k, self.dk = trapezoid(1e-6, 60, self.device)
        self.kg, self.wg = quadrature(1e-6, 60, self.device)

    def _integrate(self, delta, za, zb, ell):
        a, b = self.atoms[za], self.atoms[zb]
        neutral, _, crude, _ = self.tables[zb, ell]
        radius = distance(delta)
        dist, inv = torch.unique(radius.clamp_min(1e-10), return_inverse=True)
        la, lb = max(a.basis), max(b.basis)
        order = max(la + lb, la + max(b.projectors))
        order_q = max(la + ell, 2 * la)
        angular = harmonics(delta, radius, max(order, order_q))
        j = bessel(dist[:, None] * self.k, order)
        jq = bessel(dist[:, None] * self.kg, order_q)
        w, wq = self.dk * self.k**2, self.wg * self.kg**2
        key = za, zb, ell
        if key not in self.integrals:
            self.integrals[key] = (
                Integral(a.basis, b.basis, w),
                Integral(a.basis, b.basis, 0.5 * self.dk * self.k**4),
                Integral(a.basis, b.projectors, w),
                Integral(a.basis_q, neutral, wq, vna_projection=True),
                Integral(a.basis, a.basis, wq * crude, self.tables[za, ell][3]),
            )
        overlap, kinetic, project, neutral_project, onsite = self.integrals[key]
        s, kin, nl = (op(j, angular, inv) for op in (overlap, kinetic, project))
        vna = neutral_project(jq, angular, inv)
        direct = onsite(jq, angular, inv)
        return s, kin, nl, vna, direct

    def compact(self, records):
        """Return H₀ (Ha) and S flattened in representative PAO-pair order."""
        if not records:
            return []
        dev = self.device
        from ase.data import chemical_symbols

        ids, delta, sites, cut = [], [], [], []
        terms, wanted = [], []
        groups = defaultdict(list)
        species_sets = defaultdict(list)
        offset = atom_offset = 0
        for r in records:
            elements, species = np.unique(r.z, return_inverse=True)
            elements = elements.tolist()
            for z in elements:
                if z not in self.atoms:
                    spec = self.species[z]
                    if spec["pao"] != BASIS[z]["pao"]:
                        raise ValueError(
                            f"The PAO basis for {chemical_symbols[z]} does not match the model"
                        )
                    self.atoms[z] = Atom(
                        self.data_path,
                        spec["pao"],
                        spec["vps"],
                        dev,
                    )
            ell = max(max(self.atoms[z].orbitals) for z in elements) + 6
            for z in elements:
                if (z, ell) not in self.tables:
                    self.tables[z, ell] = neutral_tables(self.atoms[z], ell)
            species = torch.as_tensor(species, device=dev)
            radii = [self.atoms[int(a)].cutoff for a in r.z]
            i, j, d, site, limit, triples, chosen = neighbors(r, species, radii)
            size = len(elements)
            if size == 1:
                groups[elements[0], elements[0], ell].append(
                    torch.arange(offset, offset + len(i), device=dev)
                )
            else:
                codes, order = (species[i] * size + species[j]).sort(stable=True)
                breaks = torch.searchsorted(
                    codes, torch.arange(1, size**2, device=dev)
                ).tolist()
                edges = torch.tensor_split(order + offset, breaks)
                for (a, b), idx in zip(product(elements, repeat=2), edges):
                    groups[a, b, ell].append(idx)
            members = set(elements)
            if members not in species_sets[ell]:
                species_sets[ell].append(members)
            ids.append(i + atom_offset)
            delta.append(d)
            sites.append(site)
            cut.append(limit)
            terms.append(triples + offset)
            wanted.append(chosen + offset)
            offset += len(i)
            atom_offset += len(r.z)

        ids, delta, site = torch.cat(ids), torch.cat(delta), torch.cat(sites)
        target, left, right = torch.cat(terms, 1)
        d = (torch.cat(cut) - distance(delta)).clamp(0, 1)
        damping = d**3 * (10 - 15 * d + 6 * d * d)
        indices = {k: torch.cat(v) for k, v in groups.items()}
        indices = {k: i for k, i in indices.items() if len(i)}
        kind, local, radial = (torch.empty_like(ids) for _ in range(3))
        overlap, kinetic, projections, vna = {}, {}, {}, {}
        direct = {}
        for group, (key, idx) in enumerate(indices.items()):
            a, b, ell = key
            unique, inv = torch.unique(delta[idx], dim=0, return_inverse=True)
            s, kin, nl, neutral, onsite = self._integrate(unique, a, b, ell)
            kind[idx], local[idx], radial[idx] = (
                group,
                torch.arange(len(idx), device=dev),
                inv,
            )
            overlap[key], kinetic[key] = s[inv], kin[inv]
            projections[key], vna[key] = nl, neutral
            if a not in direct:
                direct[a] = onsite.new_zeros((atom_offset, *onsite.shape[1:]))
            direct[a].index_add_(0, ids[idx], onsite[inv])

        group_keys = list(indices)
        if len(group_keys) > 1:
            codes = kind[left] * len(indices) + kind[right]
            codes, order = codes.sort(stable=True)
            codes, counts = torch.unique_consecutive(codes, return_counts=True)
            ends = counts.cumsum(0)
            target, left, right = target[order], left[order], right[order]
        dest = local[target]
        li, ri = radial[left], radial[right]
        off = (~site[target]).nonzero().flatten()
        if len(group_keys) == 1:
            bounds = [(0, len(target), len(off))] if len(target) else []
        else:
            off_ends = torch.searchsorted(off, ends)
            bounds = torch.stack((codes, ends, off_ends), dim=1).tolist()
        by_triple = {}
        start = off_start = 0
        for code, end, off_end in bounds:
            x, y = divmod(code, len(indices))
            a, center, ell = group_keys[x]
            b = group_keys[y][0]
            by_triple[a, b, center, ell] = slice(start, end), slice(off_start, off_end)
            start, off_start = end, off_end

        def triple_order(key):
            # Preserve the original ordering, which allocated slots for the possible
            # triples of each record in lexicographic order.
            a, b, center, ell = key
            first = next(
                i for i, zs in enumerate(species_sets[ell]) if {a, b, center} <= zs
            )
            return first, a, b, center

        for key in sorted(by_triple, key=triple_order):
            a, b, center, ell = key
            x, y = (a, center, ell), (b, center, ell)
            h = kinetic[a, b, ell]
            accum = torch.zeros_like(h)
            sl, off_sl = by_triple[key]
            nl = (projections[x], projections[y], self.atoms[center].energy)
            neutral = (vna[x], vna[y], self.tables[center, ell][1])
            # When every term is intersite, both tables can share product and destination indices.
            # For mixed terms, keep the original table size and ordering for each integral.
            all_off = off_sl.stop - off_sl.start == sl.stop - sl.start
            accumulate(
                *nl,
                li[sl],
                ri[sl],
                dest[sl],
                accum,
                False,
                vna=neutral if all_off else None,
            )
            if not all_off and off_sl.start < off_sl.stop:
                take = off[off_sl]
                accumulate(*neutral, li[take], ri[take], dest[take], accum, True)
            h += damping[indices[a, b, ell], None, None] * accum

        widths, starts = torch.empty_like(ids), torch.empty_like(ids)
        hflat, sflat = [], []
        start = 0
        for key, idx in indices.items():
            h = kinetic[key]
            if key[0] == key[1]:
                on = site[idx]
                h[on] += direct[key[0]][ids[idx[on]]]
            w = h.shape[1] * h.shape[2]
            widths[idx], starts[idx] = w, start + local[idx] * w
            start += h.numel()
            hflat.append(h.flatten())
            sflat.append(overlap[key].flatten())
        chosen = torch.cat(wanted)
        lengths = widths[chosen]
        offsets = lengths.cumsum(0) - lengths
        owners = torch.arange(len(chosen), device=dev).repeat_interleave(lengths)
        take = (
            starts[chosen][owners]
            + torch.arange(len(owners), device=dev)
            - offsets[owners]
        )
        # Gather in the original PAO-pair order before transferring to the CPU.
        hs = torch.stack((torch.cat(hflat)[take], torch.cat(sflat)[take])).cpu().numpy()
        result = []
        cursor = 0
        counts = torch.stack([widths[index].sum() for index in wanted]).tolist()
        for length in counts:
            result.append(tuple(row[cursor : cursor + length] for row in hs))
            cursor += length
        return result
