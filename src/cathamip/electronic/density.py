"""Valence densities and atomic basins on periodic grids starting at the cell origin."""

from itertools import product
from math import pi, sqrt

import numpy as np
import torch
from ase.geometry import minkowski_reduce
from scipy.spatial import Voronoi, cKDTree

from ..openmx._h0_radial import density_interpolator, normalized_density
from ..openmx.topology import BOHR

DEFAULT_SPACING = 0.1
# Bader charges of hydrogen vary by about 0.01 e between grids at 0.06 Å and finer,
# and by up to 0.03 e at 0.10 Å, so the partition uses a finer default grid.
BADER_SPACING = 0.05


def grid_shape(cell, spacing, shape):
    if shape is None:
        if (
            not isinstance(spacing, (int, float, np.integer, np.floating))
            or not np.isfinite(spacing)
            or spacing <= 0
        ):
            raise ValueError("spacing must be positive and finite in Å")
        shape = np.ceil(cell.lengths() / spacing).astype(int)
    shape = np.asarray(shape)
    if shape.shape != (3,) or shape.dtype.kind not in "iu" or (shape < 1).any():
        raise ValueError("shape must contain three positive integers")
    return tuple(map(int, shape))


def _angular(delta, radius, order):
    """Cartesian forms of OpenMX harmonics[ell].conj() @ real_basis(ell).T."""
    x, y, z = (delta / radius[:, None]).unbind(1)
    yield torch.full_like(x[:, None], 1 / sqrt(4 * pi))
    if order >= 1:
        yield torch.stack((x, y, z), 1) * sqrt(3 / (4 * pi))
    if order >= 2:
        xx, yy, zz, xy = x.square(), y.square(), z.square(), x * y
        rr = xx + yy + zz
        yield torch.stack(
            ((3 * zz - rr) / sqrt(12), (xx - yy) / 2, xy, x * z, y * z), 1
        ) * sqrt(15 / (4 * pi))
    if order >= 3:
        yield torch.stack(
            (
                z * (5 * zz - 3 * rr) * sqrt(7 / (16 * pi)),
                x * (5 * zz - rr) * sqrt(21 / (32 * pi)),
                y * (5 * zz - rr) * sqrt(21 / (32 * pi)),
                z * (xx - yy) * sqrt(105 / (16 * pi)),
                z * xy * sqrt(105 / (4 * pi)),
                x * (xx - 3 * yy) * sqrt(35 / (32 * pi)),
                y * (3 * xx - yy) * sqrt(35 / (32 * pi)),
            ),
            1,
        )


class _Orbitals:
    """Evaluate an OpenMX Atom at many displacements in bohr."""

    def __init__(self, atom):
        self.r = atom.r.contiguous()
        self.cutoff = atom.cutoff
        self.shells = [table.shape[1] for table in atom.orbitals.values()]
        table = torch.cat(list(atom.orbitals.values()), dim=1)
        # Precompute the cubic Hermite polynomials of _h0_radial.Interpolation
        # once per species. On this nonuniform mesh the three-point derivatives
        # are the slopes at the two ends of each interval.
        (slope,) = torch.gradient(table, spacing=(self.r,), dim=0)
        dr = self.r.diff()[:, None]
        left, right = dr * slope[:-1], dr * slope[1:]
        change = table.diff(dim=0)
        self.coefficients = torch.stack(
            (
                table[:-1],
                left,
                3 * change - 2 * left - right,
                left + right - 2 * change,
            ),
            1,
        )

    def __call__(self, delta):
        r = torch.linalg.vector_norm(delta, dim=1)
        radius = r.clamp_min(self.r[0])
        # OpenMX extrapolates from the second interval at the inner endpoint.
        i = torch.searchsorted(self.r, radius).clamp_(2, len(self.r) - 1) - 1
        t = ((radius - self.r[i]) / (self.r[i + 1] - self.r[i]))[:, None]
        a, b, c, d = self.coefficients[i].unbind(1)
        radial = a + t * (b + t * (c + t * d))
        radial.masked_fill_(r[:, None] > self.cutoff, 0)
        # Homogeneous polynomials in delta/radius continue the regular r^l
        # behavior below the first radius. Each radial shell precedes its m index.
        angular = _angular(delta, radius, len(self.shells) - 1)
        return torch.cat(
            [
                (shell[:, :, None] * y[:, None, :]).flatten(1)
                for shell, y in zip(radial.split(self.shells, 1), angular, strict=True)
            ],
            1,
        )


def _images(atoms, radii):
    """Enumerate all images whose PAO supports can intersect the unit cell."""
    cell = atoms.cell.array
    inv = np.linalg.inv(cell)
    bounds = radii[:, None] * np.linalg.norm(inv, axis=0)
    frac = atoms.positions @ inv
    lo = np.ceil(-bounds - frac).astype(int)
    hi = np.floor(1 + bounds - frac).astype(int)
    shifts = [
        np.array(list(product(*(range(a, b + 1) for a, b in zip(low, high)))))
        for low, high in zip(lo, hi)
    ]
    ids = np.repeat(np.arange(len(atoms)), list(map(len, shifts)))
    shifts = np.concatenate(shifts)
    return ids, shifts, atoms.positions[ids] + shifts @ cell


def _pair_table(blocks, matrix, width, ids, shifts):
    """Index the packed P blocks in both directions between overlapping images."""
    counts = np.diff(blocks.offset)
    rows, cols = counts[blocks.i], counts[blocks.j]
    # Index zero denotes an absent pair. Pad each atom to the largest PAO count.
    pairs = matrix.new_zeros((len(rows) + 1, width, width))
    for nr, nc in np.unique(np.column_stack((rows, cols)), axis=0):
        edges = np.flatnonzero((rows == nr) & (cols == nc))
        src = blocks.starts[edges, None] + np.arange(nr * nc)
        pairs[edges + 1, :nr, :nc] = matrix[src].view(-1, int(nr), int(nc))
    pairs = torch.cat((pairs, pairs.mT))
    lookup = {(i, *t): a for a, (i, t) in enumerate(zip(ids, shifts))}
    by_atom = [[] for _ in counts]
    for a, i in enumerate(ids):
        by_atom[i].append(a)
    links = {}
    for edge, (i, j, t) in enumerate(zip(blocks.i, blocks.j, blocks.shift), start=1):
        for a in by_atom[i]:
            b = lookup.get((j, *(shifts[a] + t)))
            if b is not None:
                links[a * len(ids) + b] = edge
                if a != b:
                    links[b * len(ids) + a] = edge + len(rows) + 1
    keys = np.array(sorted(links))
    values = np.array([links[k] for k in keys])
    return pairs, keys, values


class _Grid:
    """Grid tiles and the periodic images whose radial supports reach each tile."""

    def __init__(self, atoms, shape, radii, like):
        step = atoms.cell.array / np.array(shape)[:, None]
        side = 8 if like.is_cuda else 6
        tile = np.minimum(
            shape, np.clip(1 + 0.8 / np.linalg.norm(step, axis=1), 1, side).astype(int)
        )
        tiles = (np.array(shape) + tile - 1) // tile
        origins = np.indices(tiles).reshape(3, -1).T * tile
        local = np.indices(tile).reshape(3, -1).T
        centers = (origins + (tile - 1) / 2) @ step
        margin = np.linalg.norm((local - (tile - 1) / 2) @ step, axis=1).max()
        self.ids, self.shifts, self.positions = _images(atoms, radii)
        # A circumscribed sphere bounds each tile even for skew cells.
        self.neighbors = cKDTree(centers).query_ball_point(
            self.positions, radii[self.ids] + margin
        )
        self.shape, self.tiles, self.tile = shape, tiles, tile
        self.origins, self.step = origins, step
        self.offsets = like.new_tensor(local @ step / BOHR)
        self.values = like.new_zeros((len(origins), len(local)))

    def unpack(self):
        grid = (
            self.values.view(*self.tiles, *self.tile)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(tuple(self.tiles * self.tile))
        )
        return grid[tuple(slice(n) for n in self.shape)].contiguous() / BOHR**3


def evaluate(atoms, radial, blocks, matrix, shape):
    """Contract local PAOs with P on batches of grid tiles, returning e/Å³."""
    radii = np.array([radial[z].cutoff * BOHR for z in atoms.numbers])
    grid = _Grid(atoms, shape, radii, matrix)
    ids, shifts, positions = grid.ids, grid.shifts, grid.positions
    offsets, rho = grid.offsets, grid.values
    groups = [[] for _ in grid.origins]
    for a, hits in enumerate(grid.neighbors):
        for hit in hits:
            groups[hit].append(a)
    sizes = np.array(list(map(len, groups)))
    width = int(np.diff(blocks.offset).max())
    pairs, keys, values = _pair_table(blocks, matrix, width, ids, shifts)
    species = atoms.numbers[ids]
    orbitals = {z: _Orbitals(atom) for z, atom in radial.items()}
    limit = 1_000_000
    if matrix.is_cuda:
        # Amortize per-species interpolation and launch overhead across more
        # tiles when there is room for the local matrices and their products.
        free, _ = torch.cuda.mem_get_info(matrix.device)
        limit = 16_000_000 if free >= 4 * 2**30 else 4_000_000
    # Group tiles with the same number of images for batched matrix products.
    for size in np.unique(sizes[sizes > 0]):
        selected = np.flatnonzero(sizes == size)
        # Bound both the local P matrices and the point-by-orbital workspace.
        n = int(size * width)
        batch = max(1, limit // (n * max(n, len(offsets))))
        for start in range(0, len(selected), batch):
            indices = selected[start : start + batch]
            images = np.array([groups[i] for i in indices])
            key = images[:, :, None] * len(ids) + images[:, None, :]
            ix = keys.searchsorted(key).clip(max=len(keys) - 1)
            edge = np.where(keys[ix] == key, values[ix], 0)
            # Interleave image and orbital indices on each side of P.
            p = pairs[edge].transpose(2, 3).reshape(len(indices), n, n)
            delta = (grid.origins[indices, None] @ grid.step - positions[images]) / BOHR
            delta = matrix.new_tensor(delta.reshape(-1, 3))
            phi = matrix.new_zeros((len(delta), width, len(offsets)))
            z = species[images.ravel()]
            for element in np.unique(z):
                take = np.flatnonzero(z == element)
                d = delta[take, None] + offsets
                basis = orbitals[element](d.reshape(-1, 3)).view(
                    len(take), len(offsets), -1
                )
                phi[take, : basis.shape[-1]] = basis.mT
            phi = phi.view(len(indices), n, len(offsets))
            rho[indices] = ((p @ phi) * phi).sum(1)
    return grid.unpack()


def _correction(z, atom):
    if atom.pcc is not None:
        x, r, rho = atom.pcc.T
        interpolate = density_interpolator(x, r, rho)
        cutoff = atom.pcc_cutoff

        def correction(radius):
            return interpolate(radius.log()).masked_fill_(radius > cutoff, 0)
    elif z in (1, 2, 3):
        # H has an exact 1s density. He and Li use screened Slater orbitals.
        exponent = {1: 1.0, 2: 1.7, 3: 2.7}[z]
        outer = 0.65 if z == 3 else exponent
        # The slowest exponential decays to exp(-36) at the cutoff.
        cutoff = 18 / outer
        pseudo = density_interpolator(atom.x, atom.r, normalized_density(atom))

        def correction(radius):
            ae = (min(z, 2) * exponent**3 / pi) * (-2 * exponent * radius).exp()
            if z == 3:
                ae += (
                    (outer**5 / (3 * pi))
                    * radius.square()
                    * (-2 * outer * radius).exp()
                )
            return (ae - pseudo(radius.log())).masked_fill_(radius > cutoff, 0)
    else:
        raise ValueError(f"No density.PCC table for atomic number {z}")

    return cutoff * BOHR, correction


@torch.no_grad()
def core_density(atoms, radial, shape):
    """Return the periodic reference correction in e/Å³ as a PyTorch tensor.

    Use the radial tables from es._radial on the calculator's device.
    For a cube, measure the atomic positions from its grid origin and use
    the cube cell. Add this correction to the valence density only when
    defining basins.

    OpenMX VPS partial-core densities are spin-summed volume densities in
    e/bohr³. Their radial integral is 4π∫ρ(r)r² dr, with no rescaling to a
    core electron count. For H, He, and Li subtract the normalized PAO
    free-atom density from a normalized atomic model. H uses exp(−2r)/π.
    He and Li use doubly occupied 1s Slater orbitals with exponents 1.7 and
    2.7 bohr⁻¹, respectively. Li adds one 2s electron with exponent 0.65 bohr⁻¹.

    For a valence cube with atoms in the same order as es:

        rho, cell, positions = read_cube(path)
        atoms = Atoms(es._atoms.numbers, positions, cell=cell, pbc=True)
        core = core_density(atoms, es._radial, rho.shape).cpu().numpy()
        counts, volumes = bader_partition(rho, cell, positions, reference=rho + core)
    """
    shape = grid_shape(atoms.cell, None, shape)
    functions = {z: _correction(z, radial[z]) for z in np.unique(atoms.numbers)}
    radii = np.array([functions[z][0] for z in atoms.numbers])
    grid = _Grid(atoms, shape, radii, radial[atoms.numbers[0]].r)
    origins = grid.origins @ grid.step
    chunk = max(1, 262_144 // len(grid.offsets))
    for z, (_, correction) in functions.items():
        images = np.flatnonzero(atoms.numbers[grid.ids] == z)
        hits = grid.neighbors[images]
        tiles = np.concatenate(hits).astype(np.int64, copy=False)
        centers = np.repeat(images, list(map(len, hits)))
        for start in range(0, len(tiles), chunk):
            sl = slice(start, start + chunk)
            delta = (origins[tiles[sl]] - grid.positions[centers[sl]]) / BOHR
            delta = grid.values.new_tensor(delta)[:, None] + grid.offsets
            radius = torch.linalg.vector_norm(delta, dim=2)
            index = torch.as_tensor(tiles[sl], device=grid.values.device)
            grid.values.index_add_(0, index, correction(radius))
    return grid.unpack()


def _facets(step):
    """Voronoi neighbors of one voxel and shared face area divided by distance."""
    # In a reduced lattice all face neighbors are in the first shell of images.
    reduced, transform = minkowski_reduce(step)
    offsets = np.array(list(product((-1, 0, 1), repeat=3)))
    points = offsets @ reduced
    center = len(points) // 2
    vor = Voronoi(points)
    shifts, factors = [], []
    for (a, b), facet in vor.ridge_dict.items():
        if center not in (a, b):
            continue
        neighbor = a if b == center else b
        v = vor.vertices[facet]
        area = np.linalg.norm(np.cross(v, np.roll(v, 1, axis=0)).sum(axis=0)) / 2
        if area > 0:
            shifts.append(offsets[neighbor] @ transform)
            factors.append(area / np.linalg.norm(points[neighbor]))
    return np.array(shifts), np.array(factors)


def _nearest_atoms(sinks, shape, cell, positions):
    """Match maxima to periodic images, including maxima across a cell face."""
    reduced, _ = minkowski_reduce(cell)
    inv = np.linalg.inv(reduced)
    shifts = np.array(list(product((-1, 0, 1), repeat=3)))
    images = ((positions @ inv) % 1)[None] + shifts[:, None]
    tree = cKDTree(images.reshape(-1, 3) @ reduced)
    for indices in sinks.split(65536):
        xyz = np.column_stack(np.unravel_index(indices.cpu().numpy(), shape))
        wrapped = ((xyz / shape @ cell @ inv) % 1) @ reduced
        nearest = tree.query(wrapped)[1] % len(positions)
        yield indices, torch.as_tensor(nearest, device=sinks.device)


@torch.no_grad()
def bader_partition(density, cell, positions, *, reference=None, volumes=True):
    """Return Bader electron counts and volumes (Å³) for a periodic density (e/Å³).

    Provide a NumPy array or torch tensor on the fractional grid starting at zero,
    row cell vectors and Cartesian atomic positions in Å. If provided, reference
    on the same grid determines the basins. Only density is integrated. By
    default density also defines the basins. Assign each maximum to the
    nearest periodic atom. Use the Yu–Trinkle weight method (J. Chem.
    Phys. 134, 064111, 2011, Eqs. 6–7). With volumes=False, return counts only.
    """
    rho = torch.as_tensor(density, dtype=torch.float64).contiguous()
    cell, positions = np.asarray(cell, float), np.asarray(positions, float)
    if rho.ndim != 3 or not rho.numel() or not torch.isfinite(rho).all():
        raise ValueError("density must be a nonempty finite 3D array")
    if cell.shape != (3, 3) or not np.isfinite(cell).all() or not np.linalg.det(cell):
        raise ValueError("cell must contain three finite, independent vectors")
    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or not len(positions)
        or not np.isfinite(positions).all()
    ):
        raise ValueError(
            "positions must contain at least one finite Cartesian position"
        )
    field = rho
    if reference is not None:
        field = torch.as_tensor(
            reference, dtype=rho.dtype, device=rho.device
        ).contiguous()
        if field.shape != rho.shape or not torch.isfinite(field).all():
            raise ValueError(
                "reference must be finite and have the same shape as density"
            )
    shape = np.array(rho.shape)
    volume = abs(np.linalg.det(cell)) / rho.numel()
    shifts, factors = _facets(cell / shape[:, None])
    pending = torch.zeros_like(rho, dtype=torch.int32)
    maximum = torch.ones_like(rho, dtype=torch.bool)
    for shift in shifts:
        other = torch.roll(field, tuple(-shift), (0, 1, 2))
        pending += other < field
        maximum &= other <= field
    field = field.flatten()
    rho = rho.flatten()
    pending = pending.flatten()
    maximum = maximum.flatten()
    pending[maximum] = -1
    current = torch.where(pending == 0)[0]
    # Propagate integrals uphill instead of storing a vector of basin weights
    # per voxel. A voxel is ready once every lower neighbor has contributed.
    flow = (
        torch.stack((rho, torch.ones_like(rho)), 1) if volumes else rho[:, None].clone()
    )
    # A common scale cancels in the flux ratios and avoids underflow in tails.
    weights = rho.new_tensor(factors / factors.min())
    strides = (int(shape[1] * shape[2]), int(shape[2]), 1)
    offsets = torch.as_tensor(shifts.T.copy(), device=rho.device)
    while current.numel():
        ready = []
        for src in current.split(32768):
            target = 0
            for stride, size, offset in zip(strides, shape, offsets):
                coord = (src // stride) % int(size)
                target = target + ((coord[:, None] + offset) % int(size)) * stride
            delta = field[target] - field[src, None]
            higher = delta > 0
            flux = delta.clamp_min_(0).mul_(weights)
            flux /= flux.sum(1, keepdim=True)
            flow.index_add_(
                0,
                target.flatten(),
                (flux[:, :, None] * flow[src, None]).reshape(-1, flow.shape[1]),
            )
            pending.index_add_(0, target.flatten(), higher.int().flatten(), alpha=-1)
            ready.append(torch.unique(target[higher & (pending[target] == 0)]))
        current = torch.cat(ready)
    if not volumes:
        # Empty vacuum regions need no nearest-atom search for charges alone.
        maximum &= flow[:, 0] != 0
    sums = rho.new_zeros((len(positions), flow.shape[1]))
    for ix, atom in _nearest_atoms(torch.where(maximum)[0], shape, cell, positions):
        sums.index_add_(0, atom, flow[ix])
    result = (sums.T * volume).cpu().numpy()
    return tuple(result) if volumes else result[0]


def write_cube(path, atoms, density, valence):
    """Write a single scalar field in atomic units with z varying fastest."""
    with open(path, "w", encoding="ascii") as f:
        f.write("CatHamIP valence electron density (e/bohr^3)\n")
        f.write("OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z\n")
        f.write(f"{len(atoms):5d}  0.0  0.0  0.0\n")
        f.writelines(
            "{:5d} {:16.12f} {:16.12f} {:16.12f}\n".format(
                size, *(vector / (size * BOHR))
            )
            for size, vector in zip(density.shape, atoms.cell)
        )
        f.writelines(
            "{:5d} {:12.6f} {:16.10f} {:16.10f} {:16.10f}\n".format(
                z, charge, *(xyz / BOHR)
            )
            for z, charge, xyz in zip(atoms.numbers, valence, atoms.positions)
        )
        # Six values per line, with a new line at the end of each z row.
        nz = density.shape[2]
        fmt = "\n".join(" %16.9E" * min(6, nz - i) for i in range(0, nz, 6))
        np.savetxt(f, density.reshape(-1, nz) * BOHR**3, fmt=fmt)


def read_cube(path):
    """Read a scalar density cube in atomic units for bader_partition.

    Return density (e/Å³), cell (Å) and atomic positions relative to the
    grid origin (Å), in that order.
    """
    with open(path, encoding="utf-8") as f:
        f.readline()
        f.readline()
        header = f.readline().split()
        count = int(header[0])
        if count <= 0 or (len(header) > 4 and int(header[4]) != 1):
            raise ValueError("Expected one scalar density per grid point")
        origin = np.array(header[1:4], float)
        grid = np.array([f.readline().split()[:4] for _ in range(3)], float)
        shape = grid[:, 0].astype(int)
        if (shape <= 0).any():
            raise ValueError("Expected a cube in atomic units with positive grid sizes")
        positions = np.array([f.readline().split()[2:5] for _ in range(count)], float)
        rho = np.fromfile(f, sep=" ").reshape(shape)
    return (
        rho / BOHR**3,
        grid[:, 1:] * shape[:, None] * BOHR,
        (positions - origin) * BOHR,
    )
