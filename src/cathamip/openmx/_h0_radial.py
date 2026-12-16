"""Load DFT_DATA19 and build double-precision radial tables for PAOs, nonlocal
projectors, and neutral-atom projectors.

The interpolation follows RadialF, FT_PAO, and FT_ProExpn_VNA from OpenMX 4.0
(openmx4.0_gpu v1.1.1, GPL-3.0-or-later) and NLRF_BesselF from a version based on
openmx4.0_gpu v1.1.1. For CatHamIP, the C interpolation and radial transform routines
were ported to Python and PyTorch and modified to process grid points in batches.

Ported 2026-11-25. Last modified 2026-12-17.
"""

import re
from functools import lru_cache
from math import pi
from pathlib import Path
from zipfile import ZipFile

import torch

from ._openmx_tables import field, legendre, numbers, section
from ._two_center import bessel


@lru_cache(maxsize=16)
def nodes(n, device):
    return tuple(torch.as_tensor(x, device=device) for x in legendre(n))


def quadrature(low, high, device, n=300):
    x, w = nodes(n, device)
    return ((high - low) * x + (high + low)) * 0.5, w * ((high - low) * 0.5)


def trapezoid(low, high, device):
    step = (high - low) / 900
    grid = torch.arange(901, device=device, dtype=torch.float64)
    weights = torch.ones_like(grid) * step
    weights[::900] *= 0.5
    return low + grid * step, weights


def _cubic(f1, f2, f3, f4, h1, h2, h3, y1, y2):
    g1 = ((f3 - f2) * h1 / h2 + (f2 - f1) * h2 / h1) / (h1 + h2)
    g2 = ((f4 - f3) * h2 / h3 + (f3 - f2) * h3 / h2) / (h2 + h3)
    return y2 * y2 * (3 * f2 + h2 * g1 + (2 * f2 + h2 * g1) * y2) + y1 * y1 * (
        3 * f3 - h2 * g2 - (2 * f3 - h2 * g2) * y1
    )


class Interpolation:
    """Four-point OpenMX interpolation on a nonuniform grid, reusing indices and
    coefficients for the same output grid.
    """

    def __init__(self, grid, points, first=False):
        m = torch.searchsorted(grid.contiguous(), points.contiguous()).clamp(
            1 if first else 2, len(grid) - 1
        )
        x = grid[m - 1]
        left = torch.where(m == 1, m + 1, m - 2)
        right = torch.where(m == len(grid) - 1, m - 2, m + 1)
        self.indices = left, m - 1, m, right
        h2 = grid[m] - x
        self.steps = (
            x - grid[left],
            h2,
            grid[right] - grid[m],
            (points - x) / h2,
            (points - grid[m]) / h2,
        )
        self.outside = points > grid[-1]

    def __call__(self, table):
        shape = (-1,) + (1,) * (table.ndim - 1)
        h1, h2, h3, y1, y2 = (t.view(shape) for t in self.steps)
        f1, f2, f3, f4 = (table[i] for i in self.indices)
        result = _cubic(f1, f2, f3, f4, h1, h2, h3, y1, y2)
        return result.masked_fill(self.outside.view(shape), 0)


def nonlocal_bessel(grid, points, table):
    """Interpolate as in NLRF_BesselF. The first table axis indexes wavenumbers and the
    remaining axes index projectors.
    """
    n = len(grid)
    if n == 0:
        raise ValueError(
            "The nonlocal projector wavenumber table must contain at least one point"
        )
    shape = (-1,) + (1,) * (table.ndim - 1)
    outside = (points > grid[-1]).view(shape)
    if n == 1:
        return torch.where(outside, 0, table[0])

    eps = 1e-14
    if n == 2:
        width = grid[1] - grid[0]
        step = (points - grid[0]).clamp_min(0).view(shape)
        value = table[0] + (table[1] - table[0]) * step / width.masked_fill(
            width.abs() <= eps, 1
        )
        return torch.where(width.abs() <= eps, table[0], value).masked_fill(outside, 0)

    # Extrapolate from m=2 even in the first interval. Use m=1 only below the lower bound.
    m = torch.searchsorted(grid.contiguous(), points.contiguous()).clamp(2, n - 1)
    m = torch.where(points < grid[0], 1, m)
    left = torch.where(m == 1, m + 1, m - 2)
    right = torch.where(m == n - 1, m - 2, m + 1)
    x2, x3 = grid[m - 1], grid[m]
    h1, h2, h3 = x2 - grid[left], x3 - x2, grid[right] - x3
    h1 = torch.where(m == 1, -(h2 + h3), h1)
    h3 = torch.where(m == n - 1, -(h1 + h2), h3)
    linear = (h1.abs() <= eps) | (h2.abs() <= eps) | (h3.abs() <= eps)
    linear |= ((h1 + h2).abs() <= eps) | ((h2 + h3).abs() <= eps)
    f2, f3 = table[m - 1], table[m]
    dx = (points - x2).view(shape)
    width = h2.masked_fill(h2.abs() <= eps, 1).view(shape)
    fallback = torch.where(
        (h2.abs() <= eps).view(shape), f2, f2 + (f3 - f2) * dx / width
    )
    # Avoid zero denominators in the four-point formula where linear interpolation takes over.
    a, b, c = (h.masked_fill(linear, 1).view(shape) for h in (h1, h2, h3))
    value = _cubic(
        table[left],
        f2,
        f3,
        table[right],
        a,
        b,
        c,
        dx / b,
        (points - x3).view(shape) / b,
    )
    return torch.where(linear.view(shape), fallback, value).masked_fill(outside, 0)


def origin(grid, table, points):
    h2, h3 = grid[4] - grid[3], grid[5] - grid[4]
    slope = ((table[5] - table[4]) * h2 / h3 + (table[4] - table[3]) * h3 / h2) / (
        h2 + h3
    )
    return table[4] + slope / (2 * grid[4]) * (points.square() - grid[4].square())


def transform(grid, shells, cutoff, first=False):
    r, dr = trapezoid(grid[0], cutoff + 0.5, grid.device)
    sample = Interpolation(grid, r, first)
    k = torch.arange(900, device=r.device, dtype=r.dtype) * (60 / 900)
    kernel = bessel(k[:, None] * r, max(shells))
    return {
        l: kernel[l] @ ((dr * r * r)[:, None] * sample(t)) for l, t in shells.items()
    }


class Atom:
    """Transfer tabulated data from text files once and keep the tables on the same device."""

    def __init__(self, path, basis, pseudo, device):
        stem, suffix = basis.split("-")
        path = Path(path)
        pao_name, vps_name = f"PAO/{stem}.pao", f"VPS/{pseudo}.vps"
        if path.suffix == ".zip" and path.is_file():
            with ZipFile(path) as data:
                pao, vps = data.read(pao_name), data.read(vps_name)
        else:
            pao, vps = (path / pao_name).read_bytes(), (path / vps_name).read_bytes()
        pao, vps = pao.decode(encoding="utf-8"), vps.decode(encoding="utf-8")
        if float(field(pao, "AtomSpecies")) != float(field(vps, "AtomSpecies")):
            raise ValueError(f"PAO and VPS atomic numbers differ: {stem}, {pseudo}")

        def table(text, name):
            return torch.as_tensor(numbers(section(text, name)), device=device)

        data = [
            table(pao, f"pseudo.atomic.orbitals.L={l}")
            for l in range(int(field(pao, "PAO.Lmax")) + 1)
        ]
        self.x, self.r = data[0][:, 0], data[0][:, 1]
        self.all_orbitals = [t[:, 2:] for t in data]
        self.orbitals = {}
        for letter, count in re.findall(r"([spdfg])(\d+)", suffix):
            l = "spdfg".index(letter)
            if int(count) > self.all_orbitals[l].shape[1]:
                raise ValueError(f"Too few orbitals in the PAO file for basis {basis}")
            self.orbitals[l] = self.all_orbitals[l][:, : int(count)]
        self.cutoff = float(field(pao, "radial.cutoff.pao"))
        self.density = table(pao, "valence.charge.density")[:, 2]
        # VPS density.PCC contains log(r), r (bohr), and the spin-summed
        # partial-core density (e/bohr³). Read_VPS in OpenMX SetPara_DFT.c
        # adds column three directly to the normalized free-atom density.
        self.pcc = None
        if "<density.pcc" in vps.lower():
            pcc = numbers(section(vps, "density.PCC"))
            # Bound image enumeration before transfer to the device. Keep two
            # extra knots for cubic interpolation past the last density > 10⁻¹².
            last = (abs(pcc[:, 2]) > 1e-12).nonzero()[0].max(initial=0)
            self.pcc_cutoff = float(pcc[min(last + 2, len(pcc) - 1), 1])
            self.pcc = torch.as_tensor(pcc, device=device)
        self.charge = (
            float(field(vps, "valence.electron"))
            + float(field(vps, "AtomSpecies"))
            - float(field(vps, "total.electron"))
        )
        project = numbers(section(vps, "project.energies")[1:])
        v = table(vps, "Pseudo.Potentials")
        self.rv, self.core = v[:, 1], v[:, 2]
        cols = v[:, 3:].reshape(len(v), len(project), -1)
        energies, radial = {}, {}
        for l in sorted(set(map(int, project[:, 0]))):
            group = (project[:, 0] == l).nonzero()[0].tolist()
            e = torch.as_tensor(project[group, 1:], device=device)
            if e.shape[1] == 2:
                w = e.new_tensor([l + 1, l]) / (2 * l + 1)
                energies[l], radial[l] = e @ w, cols[:, group] @ w
            else:
                energies[l], radial[l] = e[:, 0], cols[:, group, 0]
        self.energy = orbital_weights(energies)
        kt = torch.arange(900, device=device, dtype=torch.float64) * (60 / 900)
        k, _ = trapezoid(1e-6, 60, device)
        kg, _ = quadrature(1e-6, 60, device)
        ft = transform(self.r, self.orbitals, self.cutoff)

        def on_grid(tables, grid):
            sample = Interpolation(kt, grid)
            return {l: sample(t) for l, t in tables.items()}

        self.basis = on_grid(ft, k)
        self.basis_q = on_grid(ft, kg)
        projector_ft = transform(self.rv, radial, self.cutoff, first=True)
        self.projectors = {
            l: nonlocal_bessel(kt, k, t) for l, t in projector_ft.items()
        }


def orbital_weights(energy):
    return torch.cat([e.repeat_interleave(2 * l + 1) for l, e in energy.items()])


def normalized_density(atom):
    """Normalize the PAO free-atom density with the OpenMX 4π∫ρ r³ d(log r) sum."""
    x = atom.x
    return atom.density * (
        atom.charge / (4 * pi * (x[1] - x[0]) * (atom.density * (3 * x).exp()).sum())
    )


def density_interpolator(x, r, density):
    """Interpolate a spherical density on the uniform logarithmic radial mesh."""
    y = torch.cat(
        (
            (2 * density[0] - density[1]).view(1),
            density,
            (2 * density[-1] - density[-2]).view(1),
        )
    )

    def interpolate(log_r):
        t = ((len(x) - 1) * (log_r - x[0]) / (x[-1] - x[0])).clamp(0, len(x) - 1)
        i = t.long().clamp_max(len(x) - 2)
        dt = t - i
        a, b, c, d = (y[i + j] for j in range(4))
        rho = b + 0.5 * dt * (
            (((d - a - 3 * (c - b)) * dt - d + 4 * c - 5 * b + 2 * a) * dt) + (c - a)
        )
        return torch.where(log_r < x[0], origin(r, y, log_r.exp()), rho)

    return interpolate


def neutral_potential(atom):
    x, rv = atom.x, atom.rv
    interpolate = density_interpolator(x, atom.r, normalized_density(atom))

    def integral(low, high, power):
        log_r, w = quadrature(low, high, x.device, 1500)
        rho = interpolate(log_r)
        return (w * rho * (power * log_r).exp()).sum(1)

    log_r = rv.log()[:, None]
    hartree = 4 * pi * (integral(x[0], log_r, 3) / rv + integral(log_r, x[-1], 2))
    idx = (rv - atom.cutoff).abs().argmin()
    hartree *= -atom.core[idx] / hartree[idx]
    return (20 * (atom.cutoff - rv)).sigmoid() * (atom.core + hartree)


def neutral_projectors(atom, max_l, potential, r, dr, kernel):
    rv = atom.rv
    device = rv.device
    norm_r, norm_dr = quadrature(rv[0], rv[-1], device)
    norm_w = norm_dr * norm_r.square()
    sample = Interpolation(rv, norm_r)
    on_vps = Interpolation(atom.r, rv)
    on_r = Interpolation(rv, r)
    proj_ft, energies = {}, {}
    for l in range(max_l + 1):
        last = len(atom.all_orbitals) - 1
        parent = min(l, last)
        orbital = atom.all_orbitals[parent]
        phi = torch.where(
            (rv < atom.r[0])[:, None], orbital[0] if parent == 0 else 0, on_vps(orbital)
        )
        count = phi.shape[1]
        tail = []
        for m in range(count, 12):
            power = m if l <= last else m - count + 1
            tail.append(
                (0.1 * potential + 1e-13) ** power * phi[:, 0 if l <= last else -1]
            )
        if l > last:
            phi = phi * rv[:, None] ** (l - last)
        phi = torch.column_stack((phi, *tail))[:, :12]
        norms = (norm_w[:, None] * sample(phi).square()).sum(0)
        phi = phi * torch.where(norms > 1e-17, norms.rsqrt(), 0)
        proj = torch.empty_like(phi)
        sampled = r.new_empty((len(norm_r), 12))
        pe = r.new_empty(12)
        weighted = norm_w[:, None] * sample(phi * potential[:, None])
        for m in range(12):
            coeff = (weighted[:, m] @ sampled[:, :m]) * pe[:m]
            proj[:, m] = phi[:, m] - proj[:, :m] @ coeff
            sampled[:, m] = sample(proj[:, m])
            norm = (norm_w * sampled[:, m] * sample(proj[:, m] * potential)).sum()
            pe[m] = torch.where(norm.abs() >= 1e-15, 1 / norm, 0)
        norms = (norm_w[:, None] * sampled.square()).sum(0)
        energies[l] = torch.where(norms.abs() >= 1e-15, pe / norms.square(), 0)
        values = on_r((proj * norms) * potential[:, None])
        proj_ft[l] = kernel[l] @ ((dr * r * r)[:, None] * values)
    return proj_ft, energies


def neutral_tables(atom, max_l):
    rv = atom.rv
    device = rv.device
    potential = neutral_potential(atom)
    k, _ = quadrature(1e-6, 60, device)
    r, dr = quadrature(rv[0], atom.cutoff + 0.5, device)
    kernel = bessel(k[:, None] * r, max(max_l, 2 * max(atom.orbitals)))
    proj_ft, energies = neutral_projectors(atom, max_l, potential, r, dr, kernel)
    x, dx = trapezoid(atom.r[0].sqrt(), (atom.cutoff + 0.5) ** 0.5, device)
    xx = x * x
    v = torch.where(
        xx < rv[0], origin(rv, potential, xx), Interpolation(rv, xx)(potential)
    )
    v = torch.where(xx > atom.cutoff, 0, v)
    crude = bessel(k[:, None] * xx, 0)[0] @ (dx * 2 * x**5 * v)
    resample = Interpolation(atom.r, r)
    shells = {l: resample(t) for l, t in atom.orbitals.items()}
    pairs = {}
    for a, va in shells.items():
        for b, vb in shells.items():
            p = (va[:, :, None] * vb[:, None, :]).flatten(1)
            for l in range(abs(a - b), a + b + 1, 2):
                pairs[a, b, l] = ((kernel[l] * (dr * r * r)) @ p).view(
                    len(k), va.shape[1], vb.shape[1]
                )
    return proj_ft, orbital_weights(energies), crude, pairs
