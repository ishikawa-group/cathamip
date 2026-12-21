"""eSEN building blocks adapted from fairchem (MIT).

Node features are ``[N, (lmax + 1)^2, C]`` spherical-harmonic coefficients in e3nn's real basis
(l-major: l = 0, then the 3 coefficients of l = 1, ...). Every edge is processed in its own frame,
rotated so that the edge points along +y (e3nn's polar axis): there a coefficient of order m only
mixes with the one of order -m, and the SO(2) convolutions are linear maps per |m|. In the edge
frame, coefficients with |m| <= mmax are kept and arranged "m-major": the m = 0 coefficients of
every l, then the +m and the -m coefficients of every l >= m for m = 1 .. mmax.

Edge orientation: ``edge_index[0]`` is the neighbor (source) j,
``edge_index[1]`` the center (target) i, ``d_ij = x_j - x_i + S C``; messages go to i.
"""

from __future__ import annotations

import itertools
import math

import torch
from e3nn import o3

# The two quaternion charts are blended for ey in [BLEND_START, BLEND_START + BLEND_WIDTH].
BLEND_START = -0.9
BLEND_WIDTH = 1.8


def _smooth_step(t: torch.Tensor) -> torch.Tensor:
    """C-infinity step from 0 (t <= 0) to 1 (t >= 1): ``sigmoid((2t - 1) / (t (1 - t)))``."""
    t = t.clamp(0.0, 1.0)
    eps = torch.finfo(t.dtype).eps
    step = torch.sigmoid((2.0 * t - 1.0) / (t * (1.0 - t)).clamp(min=eps))
    step = torch.where(t < eps, torch.zeros_like(step), step)
    return torch.where(t > 1.0 - eps, torch.ones_like(step), step)


def _unit_quaternion(q: torch.Tensor) -> torch.Tensor:
    # the clamp keeps the unused chart finite at its own singularity (it gets zero weight there)
    eps = torch.finfo(q.dtype).eps
    return q / torch.sqrt(torch.clamp(q.square().sum(dim=-1, keepdim=True), min=eps))


def edge_to_y_quaternion(unit: torch.Tensor) -> torch.Tensor:
    """Unit quaternions ``(w, x, y, z)`` of rotations that take the unit vectors ``unit`` to +y.

    Two charts: ``(1 + ey, -ez, 0, ex)`` (singular only at -y) and ``(-ez, 1 - ey, ex, 0)``
    (singular only at +y), linearly blended and normalized with a C-infinity weight over
    ``ey in [-0.9, 0.9]``. Both charts send the edge to +y and differ by a rotation about y, so
    the blend does too, and it has no singular direction (edges along +-y included, where Euler
    angles are singular). It is not continuous everywhere: the charts are aligned by the sign of
    their dot product, ``-2 ez`` before normalization, so where ez changes sign inside the blend
    band the frame jumps by a rotation of up to 180 degrees about y (the roll). The SO(2)
    convolutions are equivariant under that roll, so the model's energy and forces are
    continuous.
    """
    ex, ey, ez = unit.unbind(dim=-1)
    zero = torch.zeros_like(ex)
    chart_plus = _unit_quaternion(torch.stack([1.0 + ey, -ez, zero, ex], dim=-1))
    chart_minus = _unit_quaternion(torch.stack([-ez, 1.0 - ey, ex, zero], dim=-1))
    weight = _smooth_step((ey - BLEND_START) / BLEND_WIDTH).unsqueeze(-1)
    aligned = torch.where(
        (chart_plus * chart_minus).sum(dim=-1, keepdim=True) < 0,
        -chart_minus,
        chart_minus,
    )
    return torch.nn.functional.normalize(
        (1.0 - weight) * aligned + weight * chart_plus, dim=-1
    )


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of unit quaternions ``(w, x, y, z)``: ``[..., 4] -> [..., 3, 3]``."""
    w, x, y, z = q.unbind(dim=-1)
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


def _sphere_points(count: int) -> torch.Tensor:
    """``count`` points of a Fibonacci lattice on the unit sphere."""
    k = torch.arange(count, dtype=torch.float64) + 0.5
    polar = torch.acos(1.0 - 2.0 * k / count)
    azimuth = math.pi * (1.0 + math.sqrt(5.0)) * k
    return torch.stack(
        [
            torch.cos(azimuth) * torch.sin(polar),
            torch.sin(azimuth) * torch.sin(polar),
            torch.cos(polar),
        ],
        dim=-1,
    )


def m_major_layout(lmax: int, mmax: int) -> tuple[list[int], list[int]]:
    """Indices of the l-major coefficients (``l^2 + l + m``) kept in the edge frame, in m-major
    order, and the number of degrees, ``lmax - m + 1``, for each order m = 0 .. mmax."""
    order: list[int] = [degree * degree + degree for degree in range(lmax + 1)]
    for m in range(1, mmax + 1):
        order += [degree * degree + degree + m for degree in range(m, lmax + 1)]
        order += [degree * degree + degree - m for degree in range(m, lmax + 1)]
    return order, [lmax - m + 1 for m in range(mmax + 1)]


class EdgeFrame(torch.nn.Module):
    """Rotations of node features into the frame of every edge (edge along +y).

    ``D^l(R)`` for the rotation R of :func:`edge_to_y_quaternion` is computed exactly from the
    spherical harmonics: ``Y^l(R p_k) = D^l(R) Y^l(p_k)`` at fixed points ``p_k``, so
    ``D^l = Y^l(R P) pinv(Y^l(P))``, a polynomial of degree l in R (no angles, no singular
    directions). Forward returns ``wigner`` ``[E, M, (lmax+1)^2]`` (to the edge frame, kept
    coefficients in m-major order) and its transpose (back to the node frame).
    """

    points: torch.Tensor
    block_indices: torch.Tensor

    def __init__(self, lmax: int, mmax: int) -> None:
        super().__init__()
        if not 0 <= mmax <= lmax:
            raise ValueError("Require 0 <= mmax <= lmax")
        self.lmax, self.mmax = int(lmax), int(mmax)
        self.harmonics = o3.SphericalHarmonics(
            list(range(self.lmax + 1)), normalize=False, normalization="component"
        )
        points = _sphere_points(2 * (2 * self.lmax + 1)).to(torch.get_default_dtype())
        self.register_buffer("points", points, persistent=False)
        for degree in range(self.lmax + 1):
            basis = o3.spherical_harmonics(
                degree, points, normalize=True, normalization="component"
            )
            self.register_buffer(
                f"pinv_{degree}", torch.linalg.pinv(basis), persistent=False
            )
        order, m_sizes = m_major_layout(self.lmax, self.mmax)
        self.m_sizes = m_sizes
        # Map the retained rows of each diagonal block directly to m-major
        # storage. Each entry has a unique destination, including for m = 0.
        self.n_rows = len(order)
        row = {coefficient: i for i, coefficient in enumerate(order)}
        size = (self.lmax + 1) ** 2
        indices = []
        for degree in range(self.lmax + 1):
            span = range(degree**2, (degree + 1) ** 2)
            indices.extend(row[i] * size + j for i in span if i in row for j in span)
        self.register_buffer(
            "block_indices", torch.tensor(indices, dtype=torch.long), persistent=False
        )

    def rotation(self, vectors: torch.Tensor) -> torch.Tensor:
        """``[E, 3] -> [E, 3, 3]``, the rotation taking each (nonzero) vector to +y."""
        return quaternion_to_matrix(
            edge_to_y_quaternion(torch.nn.functional.normalize(vectors, dim=-1))
        )

    def wigner_blocks(self, rotation: torch.Tensor) -> list[torch.Tensor]:
        """``D^l`` for l = 0 .. lmax: ``[E, 2l+1, 2l+1]``."""
        rotated = torch.einsum("eij,kj->eki", rotation, self.points)  # [E, K, 3]
        # Higher-degree harmonics reuse the lower-degree polynomials. Share
        # their evaluation and derivative graph across all degrees.
        degrees = list(range(self.lmax + 1))
        samples = self.harmonics(rotated)
        blocks = []
        for degree, sampled in enumerate(
            samples.split([2 * l + 1 for l in degrees], -1)
        ):
            pinv = getattr(self, f"pinv_{degree}")
            blocks.append(torch.einsum("mk,ekn->enm", pinv, sampled.contiguous()))
        return blocks

    def forward(self, vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        blocks = self.wigner_blocks(self.rotation(vectors))
        size = (self.lmax + 1) ** 2
        rows = []
        for degree, block in enumerate(blocks):
            m = min(degree, self.mmax)
            rows.append(block[:, degree - m : degree + m + 1].flatten(1))
        packed = vectors.new_zeros((len(vectors), self.n_rows * size))
        values = torch.cat(rows, dim=1).to(vectors.dtype)
        packed.index_copy_(1, self.block_indices, values)
        wigner = packed.view(len(vectors), self.n_rows, size)
        return wigner, wigner.transpose(1, 2)


class GaussianSmearing(torch.nn.Module):
    """``exp(-(r - mu_k)^2 / (2 (width * delta)^2))`` for K centers ``mu_k`` evenly spaced on
    ``[start, stop]`` (spacing delta)."""

    offsets: torch.Tensor

    def __init__(self, start: float, stop: float, num: int, width: float = 2.0) -> None:
        super().__init__()
        if num < 2:
            raise ValueError("At least two Gaussians are required")
        offsets = torch.linspace(start, stop, num)
        self.register_buffer("offsets", offsets, persistent=False)
        self.coefficient = -0.5 / float(width * (offsets[1] - offsets[0])) ** 2

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.coefficient * (r.reshape(-1, 1) - self.offsets).square())


class RadialMLP(torch.nn.Module):
    """``Linear -> LayerNorm -> SiLU -> ... -> Linear`` (biases everywhere)."""

    def __init__(self, sizes: list[int]) -> None:
        super().__init__()
        modules: list[torch.nn.Module] = []
        for index, (fan_in, fan_out) in enumerate(itertools.pairwise(sizes)):
            modules.append(torch.nn.Linear(fan_in, fan_out))
            if index < len(sizes) - 2:
                modules += [torch.nn.LayerNorm(fan_out), torch.nn.SiLU()]
        self.net = torch.nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _degree_of_coefficient(lmax: int) -> torch.Tensor:
    return torch.tensor(
        [degree for degree in range(lmax + 1) for _ in range(2 * degree + 1)],
        dtype=torch.long,
    )


class ESENRMSNorm(torch.nn.Module):
    """RMS normalization of spherical-harmonic features ``[N, (lmax+1)^2, C]``:

    subtract the channel mean of the l = 0 coefficient; ``n = mean_c sum_l (1 / (lmax + 1))
    mean_m x_{lm c}^2``; ``x <- w_{l c} x / sqrt(n + eps)``; add a bias to l = 0.
    """

    degree: torch.Tensor
    balance: torch.Tensor

    def __init__(self, lmax: int, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.lmax, self.channels, self.eps = int(lmax), int(channels), float(eps)
        self.affine_weight = torch.nn.Parameter(
            torch.ones(self.lmax + 1, self.channels)
        )
        self.affine_bias = torch.nn.Parameter(torch.zeros(self.channels))
        degree = _degree_of_coefficient(self.lmax)
        self.register_buffer("degree", degree, persistent=False)
        balance = 1.0 / ((2.0 * degree + 1.0) * (self.lmax + 1))
        self.register_buffer(
            "balance", balance.to(torch.get_default_dtype()), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scalars = x[:, :1, :] - x[:, :1, :].mean(dim=2, keepdim=True)
        x = torch.cat([scalars, x[:, 1:, :]], dim=1)
        norm = torch.einsum("nic,i->nc", x.square(), self.balance).mean(dim=1)  # [N]
        scale = (norm + self.eps).rsqrt()[:, None, None]
        out = x * scale * self.affine_weight.index_select(0, self.degree)
        return torch.cat([out[:, :1, :] + self.affine_bias, out[:, 1:, :]], dim=1)


class SO3Linear(torch.nn.Module):
    """Channel mixing per degree: ``y_{lm} = W_l x_{lm}`` (+ bias on l = 0)."""

    degree: torch.Tensor

    def __init__(self, in_features: int, out_features: int, lmax: int) -> None:
        super().__init__()
        self.in_features, self.out_features, self.lmax = (
            in_features,
            out_features,
            int(lmax),
        )
        bound = 1.0 / math.sqrt(in_features)
        self.weight = torch.nn.Parameter(
            torch.empty(self.lmax + 1, out_features, in_features).uniform_(
                -bound, bound
            )
        )
        self.bias = torch.nn.Parameter(torch.zeros(out_features))
        self.register_buffer(
            "degree", _degree_of_coefficient(self.lmax), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.einsum("nmi,moi->nmo", x, self.weight.index_select(0, self.degree))
        if torch.compiler.is_compiling():
            # The degree stride of the transposed batched product depends on
            # the number of atoms. Keep it fixed across the scalar split.
            out = out.contiguous()
        return torch.cat([out[:, :1, :] + self.bias, out[:, 1:, :]], dim=1)


class GateActivation(torch.nn.Module):
    """SiLU on the l = 0 coefficient; each coefficient of degree l >= 1 is multiplied by
    ``sigmoid(g_l)`` of its channel. ``gate_index`` gives the degree - 1 of each non-scalar
    coefficient of the layout (l-major node features or m-major edge features)."""

    gate_index: torch.Tensor

    def __init__(self, lmax: int, channels: int, degrees: list[int]) -> None:
        super().__init__()
        self.lmax, self.channels = int(lmax), int(channels)
        if degrees[0] != 0 or any(d < 1 for d in degrees[1:]):
            raise ValueError("the layout must start with the only l = 0 coefficient")
        index = torch.tensor([d - 1 for d in degrees[1:]], dtype=torch.long)
        self.register_buffer("gate_index", index, persistent=False)

    def forward(self, gates: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """``gates``: ``[B, lmax * channels]`` (degree-major); ``x``: ``[B, K, channels]``."""
        weights = torch.sigmoid(gates).reshape(-1, self.lmax, self.channels)
        weights = weights.index_select(1, self.gate_index)
        return torch.cat(
            [torch.nn.functional.silu(x[:, :1, :]), x[:, 1:, :] * weights], dim=1
        )


class SO2Convolution(torch.nn.Module):
    """Linear maps of edge-frame features (m-major, ``[E, M, C_in] -> [E, M, C_out]``) that commute
    with rotations about the edge axis.

    m = 0: one ``Linear`` (with bias) over the ``(lmax + 1) C_in`` coefficients of all degrees.
    m >= 1: the +m and -m coefficients ``(x_r, x_i)`` of the ``n = lmax - m + 1`` degrees are
    mapped as a complex number: ``(W1 x_r - W2 x_i, W2 x_r + W1 x_i)`` with ``[W1; W2] = fc``
    (no bias; initialized to the ``Linear`` default times 1/sqrt 2). With ``radial_sizes`` the
    input of every order is first multiplied by edge weights from a radial MLP of the edge
    features (or precomputed, ``radial``); ``extra_m0`` extra m = 0 outputs (the gates) are
    returned separately, taken from the front of the m = 0 output.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        lmax: int,
        mmax: int,
        radial_sizes: list[int] | None = None,
        extra_m0: int = 0,
    ) -> None:
        super().__init__()
        self.in_channels, self.out_channels = int(in_channels), int(out_channels)
        self.lmax, self.mmax, self.extra_m0 = int(lmax), int(mmax), int(extra_m0)
        self.m_sizes = [self.lmax - m + 1 for m in range(self.mmax + 1)]
        self.fc_m0 = torch.nn.Linear(
            self.m_sizes[0] * self.in_channels,
            self.m_sizes[0] * self.out_channels + extra_m0,
        )
        self.fc_m = torch.nn.ModuleList()
        for n in self.m_sizes[1:]:
            fc = torch.nn.Linear(
                n * self.in_channels, 2 * n * self.out_channels, bias=False
            )
            with torch.no_grad():
                fc.weight.mul_(1.0 / math.sqrt(2.0))
            self.fc_m.append(fc)
        self.edge_split = [n * self.in_channels for n in self.m_sizes]
        self.radial = (
            None
            if radial_sizes is None
            else RadialMLP([*radial_sizes, sum(self.edge_split)])
        )

    def radial_weights(
        self, edge_features: torch.Tensor | None, radial: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...] | None:
        """The edge weights of every order: ``radial`` (this convolution's radial MLP applied to
        the edge features, computed by the caller) or the MLP of ``edge_features``."""
        if self.radial is None:
            return None
        if radial is None:
            if edge_features is None:
                raise ValueError("this convolution needs edge features")
            radial = self.radial(edge_features)
        return radial.split(self.edge_split, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        edge_features: torch.Tensor | None = None,
        radial: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        edges = x.shape[0]
        splits = [self.m_sizes[0]] + [2 * n for n in self.m_sizes[1:]]
        by_m = x.split(splits, dim=1)
        weights = self.radial_weights(edge_features, radial)
        # explicit sizes throughout: E may be 0 (a structure without edges)
        x0 = by_m[0].reshape(edges, self.m_sizes[0] * self.in_channels)
        if weights is not None:
            x0 = x0 * weights[0]
        x0 = self.fc_m0(x0)
        gates = x0[:, : self.extra_m0] if self.extra_m0 else None
        out = [
            x0[:, self.extra_m0 :].reshape(edges, self.m_sizes[0], self.out_channels)
        ]
        for m, fc in enumerate(self.fc_m, start=1):
            n = self.m_sizes[m]
            xm = by_m[m].reshape(edges, 2, n * self.in_channels)  # (+m rows, -m rows)
            if weights is not None:
                xm = xm * weights[m].unsqueeze(1)
            half = n * self.out_channels
            # a 2-D input, so that one matrix product is always used: for a 3-D input, torch's
            # matmul folds or batches depending on whether the weight requires grad, and the
            # rounding (hence inference with frozen parameters) would differ
            y = fc(xm.reshape(2 * edges, n * self.in_channels)).reshape(
                edges, 2, 2 * half
            )
            # y: (W1 x_r, W2 x_r), (W1 x_i, W2 x_i)
            w1_r, w2_r = y[:, 0, :half], y[:, 0, half:]
            w1_i, w2_i = y[:, 1, :half], y[:, 1, half:]
            out.append((w1_r - w2_i).reshape(edges, n, self.out_channels))
            out.append((w2_r + w1_i).reshape(edges, n, self.out_channels))
        return torch.cat(out, dim=1), gates


class EdgeDegreeEmbedding(torch.nn.Module):
    """``x_i += (1 / rescale) sum_j D_ij^T [radial_ij(m = 0), 0, ...] u(r_ij)``: the m = 0
    coefficients of every degree from a radial MLP of the edge features, rotated back to the node
    frame, times the envelope."""

    def __init__(
        self, channels: int, lmax: int, radial_sizes: list[int], rescale: float = 5.0
    ) -> None:
        super().__init__()
        self.channels, self.lmax, self.rescale = (
            int(channels),
            int(lmax),
            float(rescale),
        )
        self.radial = RadialMLP([*radial_sizes, (self.lmax + 1) * self.channels])

    def forward(
        self,
        x: torch.Tensor,
        edge_features: torch.Tensor,
        wigner_inv_envelope: torch.Tensor,
        center: torch.Tensor,
        radial: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``radial``: the radial MLP applied to ``edge_features``, if the caller computed it."""
        if radial is None:
            radial = self.radial(edge_features)
        radial = radial.reshape(-1, self.lmax + 1, self.channels)
        rotated = torch.bmm(wigner_inv_envelope[:, :, : self.lmax + 1], radial)
        return x + scatter_sum(rotated / self.rescale, center, x.shape[0])


class ESENBlock(torch.nn.Module):
    """Pre-norm residual block: ``x += Edgewise(norm_1(x))``, ``x += Atomwise(norm_2(x))``.

    Edgewise: ``D_ij [x_j, x_i]`` (channels concatenated) -> SO(2) convolution with edge weights
    and ``lmax * hidden`` gates -> gate -> SO(2) convolution -> ``D_ij^T u(r_ij)`` -> sum over
    the neighbors j of i (no normalization). Atomwise (spectral): gates from an MLP of the l = 0
    coefficients, per-degree linear -> gate -> per-degree linear.
    """

    def __init__(
        self,
        channels: int,
        hidden: int,
        lmax: int,
        mmax: int,
        radial_sizes: list[int],
    ) -> None:
        super().__init__()
        self.channels, self.hidden, self.lmax, self.mmax = channels, hidden, lmax, mmax
        self.norm_1 = ESENRMSNorm(lmax, channels)
        self.conv_1 = SO2Convolution(
            2 * channels,
            hidden,
            lmax,
            mmax,
            radial_sizes=radial_sizes,
            extra_m0=lmax * hidden,
        )
        edge_degrees = list(range(lmax + 1))
        for m in range(1, mmax + 1):
            edge_degrees += 2 * list(range(m, lmax + 1))
        self.edge_gate = GateActivation(lmax, hidden, edge_degrees)
        self.conv_2 = SO2Convolution(hidden, channels, lmax, mmax)
        self.norm_2 = ESENRMSNorm(lmax, channels)
        self.scalar_mlp = torch.nn.Linear(channels, lmax * hidden)
        self.linear_1 = SO3Linear(channels, hidden, lmax)
        self.node_gate = GateActivation(
            lmax, hidden, _degree_of_coefficient(lmax).tolist()
        )
        self.linear_2 = SO3Linear(hidden, channels, lmax)

    def edge_messages(
        self, h: torch.Tensor, wigner: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """``D_ij [h_j, h_i]``: the features of both ends of every edge (channels concatenated)
        rotated into the edge's frame, ``[E, M, 2C]``."""
        neighbor, center = edge_index
        return torch.bmm(wigner, torch.cat([h[neighbor], h[center]], dim=2))

    def forward(
        self,
        x: torch.Tensor,
        edge_features: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: torch.Tensor,
        wigner_inv_envelope: torch.Tensor,
        radial: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``radial``: the radial MLP of ``conv_1`` applied to ``edge_features``, if the caller
        computed it."""
        center = edge_index[1]
        h = self.norm_1(x)
        messages = self.edge_messages(h, wigner, edge_index)
        messages, gates = self.conv_1(messages, edge_features, radial)
        assert gates is not None
        messages, _ = self.conv_2(self.edge_gate(gates, messages))
        x = x + scatter_sum(
            torch.bmm(wigner_inv_envelope, messages), center, x.shape[0]
        )
        h = self.norm_2(x)
        gates = torch.nn.functional.silu(self.scalar_mlp(h[:, 0, :]))
        return x + self.linear_2(self.node_gate(gates, self.linear_1(h)))


class PolynomialEnvelope(torch.nn.Module):
    """DimeNet-style polynomial envelope of ``x = r / cutoff``:

    ``u(x) = 1 - (p+1)(p+2)/2 x^p + p(p+2) x^(p+1) - p(p+1)/2 x^(p+2)`` for ``x < 1`` and 0 beyond.

    ``u(0) = 1`` and ``u(1) = u'(1) = u''(1) = 0``, so energies built from ``u`` are C2 at the
    cutoff and forces are C1; near the cutoff ``u ~ (1 - x)^3``. The polynomial is finite for every
    ``x``, so masking with ``torch.where`` cannot leak NaN gradients.

    It is evaluated in the equivalent factored form ``u = (1 - x)^3 sum_(k<p) (k+1)(k+2)/2 x^k``
    (the series of ``(1 - x)^-3`` truncated after ``x^(p-1)``, summed by Horner's method). The
    expanded form loses precision to cancellation near the cutoff: in float32 its error reaches
    5.7e-6 there, it is negative for thousands of distances within 0.01 Å of a 5 Å cutoff, and the
    error of its derivative reaches 2e-5. The factored form keeps float32's relative precision
    (3e-7) and agrees with the expanded form to 1e-14 in float64, as do its first and second
    derivatives.
    """

    def __init__(self, cutoff: float, p: int = 6) -> None:
        super().__init__()
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        if p < 1:
            raise ValueError("p must be at least 1")
        self.cutoff = float(cutoff)
        self.p = int(p)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        p = self.p
        x = r / self.cutoff
        series = torch.full_like(x, 0.5 * p * (p + 1))  # the coefficient of x^(p-1)
        for k in range(p - 2, -1, -1):
            series = series * x + 0.5 * (k + 1) * (k + 2)
        poly = (1.0 - x) ** 3 * series
        return torch.where(x < 1.0, poly, torch.zeros_like(poly))

    def extra_repr(self) -> str:
        return f"cutoff={self.cutoff}, p={self.p}"


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Sum rows of ``src`` into ``dim_size`` buckets given by ``index`` (along dimension 0)."""
    out = torch.zeros((dim_size, *src.shape[1:]), dtype=src.dtype, device=src.device)
    return out.index_add(0, index, src)
