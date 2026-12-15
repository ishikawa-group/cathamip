"""OpenMX 4.0 atomic data formats, Gauss–Legendre quadrature, and Gaunt coefficients for
real PAOs.

The conventions follow Gaunt.c, SetPara_DFT.c, and Gauss_Legendre2 from a version
based on openmx4.0_gpu v1.1.1 (GPL-3.0-or-later). For CatHamIP, the C quadrature and
angular coefficient routines were ported to Python and NumPy and modified to evaluate
nodes in batches. Riccardo Gusmeroli wrote s3j in Gaunt.c (GPL-2.0-or-later). This
implementation uses the Racah sum for integer orbital angular momenta.

Ported 2026-11-26. Quadrature and coefficients last modified 2026-11-26.
File reading last modified 2026-11-27.
Comments and messages last modified 2026-12-07.
"""

import re
from functools import cache
from math import factorial, pi, sqrt

import numpy as np


def field(text, name):
    return re.search(
        r"^\s*" + re.escape(name) + r"\s+(\S+)", text, re.IGNORECASE | re.MULTILINE
    )[1]


def section(text, name):
    match = re.search(
        r"^\s*<" + re.escape(name) + r"\s*\n(.*?)^\s*" + re.escape(name) + r">",
        text,
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    if match is None:
        raise ValueError(f"DFT_DATA19 does not contain {name}")
    return match[1].strip().splitlines()


def numbers(lines):
    return np.loadtxt(lines, ndmin=2, encoding="utf-8")


def legendre(n):
    """Use the Newton stopping criterion and the derivative just before the update, as
    in Gauss_Legendre2.
    """
    z = np.cos(np.pi * (np.arange(1, n // 2 + 1) - 0.25) / (n + 0.5))
    active = np.ones(z.shape, bool)
    weight = np.empty_like(z)
    while np.any(active):
        x = z[active]
        p, prev = np.ones_like(x), np.zeros_like(x)
        for j in range(1, n + 1):
            p, prev = ((2 * j - 1) * x * p - (j - 1) * prev) / j, p
        derivative = n * (x * p - prev) / (x * x - 1)
        updated = x - p / derivative
        weight[active] = 2 / ((1 - updated**2) * derivative**2)
        z[active] = updated
        active[active] = abs(updated - x) > 1e-13
    return np.r_[-z, z[::-1]], np.r_[weight, weight[::-1]]


def wigner3j(a, b, c, m, n, p):
    """Evaluate the finite Racah sum for integer orbital angular momenta."""
    f = factorial
    norm = f(a + b - c) * f(a - b + c) * f(b + c - a) / f(a + b + c + 1)
    for ell, q in ((a, m), (b, n), (c, p)):
        norm *= f(ell - q) * f(ell + q)
    denom = sum(
        (-1) ** k
        / (
            f(k)
            * f(a + b - c - k)
            * f(a - m - k)
            * f(b + n - k)
            * f(c - b + m + k)
            * f(c - a - n + k)
        )
        for k in range(max(0, b - c - m, a + n - c), min(a + b - c, a - m, b + n) + 1)
    )
    return (-1) ** (a - b - p) * sqrt(norm) * denom


@cache
def real_basis(ell):
    order = {1: [1, 0], 2: [0, 2, 1]}.get(ell, list(range(ell + 1)))
    rows = []
    for m in order:
        row = np.zeros(2 * ell + 1, complex)
        if m == 0:
            row[ell] = 1
            rows.append(row)
        else:
            row[ell - m], row[ell + m] = 1, (-1) ** m
            rows.append(row / sqrt(2))
            odd = row.copy()
            odd[ell + m] *= -1
            rows.append(1j * odd / sqrt(2))
    return np.array(rows)


@cache
def gaunt_tensor(a, b, ell):
    """Transform the coefficients of Y_lm* into the OpenMX orbital order for real
    spherical harmonics.
    """
    common = sqrt((2 * a + 1) * (2 * b + 1) * (2 * ell + 1) / (4 * pi)) * wigner3j(
        a, b, ell, 0, 0, 0
    )
    g = np.zeros((2 * ell + 1, 2 * a + 1, 2 * b + 1))
    for i in range(-a, a + 1):
        for j in range(-b, b + 1):
            m = i - j
            if abs(m) <= ell:
                g[m + ell, i + a, j + b] = (
                    (-1) ** i * common * wigner3j(a, b, ell, -i, j, m)
                )
    return real_basis(a).conj() @ g @ real_basis(b).T
