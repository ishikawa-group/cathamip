"""Two-center integrals in OpenMX real-orbital order. Lengths are in bohr and
wavenumbers in bohr⁻¹.

The integration conventions follow Set_OLP_Kin and Set_ProExpn_VNA from a version of
OpenMX 4.0 based on openmx4.0_gpu v1.1.1 (GPL-3.0-or-later). For CatHamIP, the C
routines for two-center integrals were ported to Python and PyTorch and modified to process
displacements for each element pair in batches.

Ported 2026-11-25. Last modified 2026-12-07.
"""

from functools import lru_cache
from math import factorial, pi, prod, sqrt

import torch

from ._openmx_tables import gaunt_tensor

_VNA_BLOCK_BYTES = 64 * 1024**2


def distance(delta, *, squared=False):
    # Match NumPy's summation order for three terms. This affects acos near the poles and
    # float rounding in VNA.
    x, y, z = delta.unbind(-1)
    square = (x * x + y * y) + z * z
    return square if squared else square.sqrt()


def bessel(x, order):
    """Evaluate j_l(x) by a convergent series near the origin, where upward recurrence
    is unstable.
    """
    if x.is_cuda and x.dtype == torch.float64 and not x.requires_grad:
        from ..model.fast import triton_available

        if triton_available(x.device):
            from ._bessel_kernel import evaluate

            return evaluate(x, order)
    safe = x.clamp_min(1e-100)
    j0 = torch.where(x == 0, 1, x.sin() / safe)
    result = [j0]
    prev, current = j0, (j0 - x.cos()) / safe
    for ell in range(1, order + 1):
        small = x < ell + 0.5
        t = x.clamp_max(ell + 0.5)
        u = -t.square()
        series = 1
        for k in range(22, 0, -1):
            series = 1 + u * series / (2 * k * (2 * ell + 2 * k + 1))
        current = torch.where(
            small, t**ell / prod(range(1, 2 * ell + 2, 2)) * series, current
        )
        result.append(current)
        prev, current = current, (2 * ell + 1) * current / safe - prev
    return result


def harmonics(delta, radius, order):
    # Follow OpenMX xyz2spherical conventions at the origin and poles and for the azimuth.
    x, y, z = delta.unbind(1)
    xy = (x * x + y * y).sqrt()
    theta = torch.where(radius >= 1e-14, z / radius, 0).clamp(-1, 1).acos()
    phi = torch.where(xy >= 1e-14, y / xy, 0).clamp(-1, 1).asin()
    phi = torch.where((x < 0) & (xy >= 1e-14), pi - phi, phi)
    cosine, sine = theta.cos(), theta.sin()
    legendre = {}
    diagonal = torch.ones_like(x)
    for m in range(order + 1):
        previous, here = 0, diagonal
        for ell in range(m, order + 1):
            norm = sqrt(
                (2 * ell + 1) / (4 * pi) * factorial(ell - m) / factorial(ell + m)
            )
            legendre[ell, m] = here * norm
            previous, here = (
                here,
                ((2 * ell + 1) * cosine * here - (ell + m) * previous) / (ell - m + 1),
            )
        diagonal = -(2 * m + 1) * sine * diagonal
    phase = torch.polar(
        torch.ones_like(phi[:, None]),
        -phi[:, None] * torch.arange(order + 1, device=phi.device),
    )
    result = []
    for ell in range(order + 1):
        positive = (
            torch.stack([legendre[ell, m] for m in range(ell + 1)], dim=1)
            * phase[:, : ell + 1]
        )
        signs = [(-1) ** m for m in range(ell, 0, -1)]
        negative = positive[:, 1:].flip([1]).conj() * phi.new_tensor(signs)
        result.append(torch.cat((negative, positive), dim=1))
    return result


@lru_cache(maxsize=128)
def layout(left, right, device):
    """Map radial shells and magnetic quantum numbers to row-major OpenMX blocks."""
    rows = sum(n * (2 * a + 1) for a, n in left)
    cols = sum(n * (2 * b + 1) for b, n in right)
    levels = 1 + min(max(a for a, _ in left), max(b for b, _ in right))
    # Index the appended zero column with -1 so that absent couplings vanish.
    ir = torch.full((levels, rows, cols), -1, dtype=torch.long)
    im = torch.full_like(ir, -1)
    ro = mo = 0
    coeffs, shells = [], []
    for ell in range(max(a for a, _ in left) + max(b for b, _ in right) + 1):
        gaunt, pairs = [], []
        ia = 0
        for a, na in left:
            wa = na * (2 * a + 1)
            ib = 0
            for b, nb in right:
                wb = nb * (2 * b + 1)
                if abs(a - b) <= ell <= a + b and (a + b + ell) % 2 == 0:
                    pairs.append((a, b))
                    gaunt.append(
                        torch.as_tensor(gaunt_tensor(a, b, ell)).reshape(
                            2 * ell + 1, -1
                        )
                    )
                    t = (ell - abs(a - b)) // 2
                    sr = torch.arange(na * nb).view(na, 1, nb, 1)
                    sm = torch.arange((2 * a + 1) * (2 * b + 1)).view(
                        1, 2 * a + 1, 1, 2 * b + 1
                    )
                    shape = (na, 2 * a + 1, nb, 2 * b + 1)
                    ir[t, ia : ia + wa, ib : ib + wb] = (
                        (sr + ro).expand(shape).reshape(wa, wb)
                    )
                    im[t, ia : ia + wa, ib : ib + wb] = (
                        (sm + mo).expand(shape).reshape(wa, wb)
                    )
                    ro += na * nb
                    mo += (2 * a + 1) * (2 * b + 1)
                ib += wb
            ia += wa
        if pairs:
            coeffs.append(torch.cat(gaunt, 1).to(device))
            shells.append((ell, pairs))
    return (
        shells,
        coeffs,
        ir.flatten(1).to(device),
        im.flatten(1).to(device),
        rows,
        cols,
    )


class Integral:
    """Two-center integrals for multiple displacements sharing an element pair's radial
    products and Gaunt coefficients.
    """

    def __init__(self, left, right, weights, pairs=None, *, vna_projection=False):
        self.layout = layout(
            tuple((l, v.shape[1]) for l, v in left.items()),
            tuple((l, v.shape[1]) for l, v in right.items()),
            weights.device,
        )
        self.weights = weights
        self.vna_projection = vna_projection
        self.radial = []
        for ell, shells in self.layout[0]:
            tables = []
            for a, b in shells:
                if pairs is None:
                    values = left[a][:, :, None] * right[b][:, None]
                    phase = (-1) ** ((-a + b + ell) // 2)
                else:
                    values = pairs[a, b, ell]
                    phase = 1
                tables.append(values.flatten(1) * (8 * phase))
            self.radial.append(torch.cat(tables, 1))

    def __call__(self, kernels, angular, inverse):
        shells, coeffs, ir, im, rows, cols = self.layout
        radial, angle = [], []
        for (ell, _), weight, gaunt in zip(shells, self.radial, coeffs, strict=True):
            radial.append((kernels[ell] * self.weights) @ weight)
            angle.append((angular[ell] @ gaunt).real)
        radial.append(radial[0].new_zeros((len(kernels[0]), 1)))
        angle.append(angle[0].new_zeros((len(inverse), 1)))
        radii = torch.cat(radial, 1)
        directions = torch.cat(angle, 1)
        del radial, angle

        def contract(part):
            r = radii[inverse[part]]
            y = directions[part]
            result = r[:, ir[0]] * y[:, im[0]]
            for ri, mi in zip(ir[1:], im[1:], strict=True):
                result += r[:, ri] * y[:, mi]
            return result.view(-1, rows, cols)

        if not self.vna_projection:
            return contract(slice(None))
        # Preserve the GEMM shape and addition order for each element while normally keeping
        # each double-precision work array within 64 MiB.
        step = max(1, _VNA_BLOCK_BYTES // (rows * cols * radii.element_size()))
        if len(inverse) <= step:
            return contract(slice(None)).float()
        table = radii.new_empty((len(inverse), rows, cols), dtype=torch.float32)
        for start in range(0, len(inverse), step):
            part = slice(start, start + step)
            table[part].copy_(contract(part))
        return table
