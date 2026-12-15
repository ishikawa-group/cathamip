"""Build PAO-pair corrections ΔH (Ha) from reflection-symmetric eSEN features and
Clebsch–Gordan coefficients.
"""

import math

import torch
from e3nn import o3
from torch import nn

from ..openmx.topology import BASIS, BOHR
from .layers import (
    EdgeDegreeEmbedding,
    EdgeFrame,
    ESENBlock,
    ESENRMSNorm,
    GateActivation,
    GaussianSmearing,
    PolynomialEnvelope,
    SO2Convolution,
    scatter_sum,
)

DEGREES = (0, 0, 0, 1, 1, 2, 2, 3)
MULTIPLICITY = (3, 2, 2, 1)
BOUNDS = (0, 3, 9, 19, 26)


class MirrorSO2Convolution(SO2Convolution):
    """SO(2) convolution without the ``W2`` (±m mixing) term: commutes with reflection in
    planes containing the edge axis, so natural-parity inputs give natural-parity outputs."""

    def __init__(
        self, in_channels, out_channels, lmax, mmax, radial_sizes=None, extra_m0=0
    ):
        super().__init__(in_channels, out_channels, lmax, mmax, radial_sizes, extra_m0)
        self.fc_m = nn.ModuleList(
            nn.Linear(n * self.in_channels, n * self.out_channels, bias=False)
            for n in self.m_sizes[1:]
        )

    def forward(self, x, edge_features=None, radial=None):
        edges = x.shape[0]
        splits = [self.m_sizes[0]] + [2 * n for n in self.m_sizes[1:]]
        by_m = x.split(splits, dim=1)
        weights = self.radial_weights(edge_features, radial)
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
            xm = by_m[m].reshape(edges, 2, n * self.in_channels)
            if weights is not None:
                xm = xm * weights[m].unsqueeze(1)
            y = fc(xm.reshape(2 * edges, n * self.in_channels)).reshape(
                edges, 2, n, self.out_channels
            )
            out += [y[:, 0], y[:, 1]]
        return torch.cat(out, dim=1), gates


class MirrorESENBlock(ESENBlock):
    def __init__(self, channels, hidden, lmax, mmax, radial_sizes):
        super().__init__(channels, hidden, lmax, mmax, radial_sizes)
        self.conv_1 = MirrorSO2Convolution(
            2 * channels, hidden, lmax, mmax, radial_sizes, extra_m0=lmax * hidden
        )
        self.conv_2 = MirrorSO2Convolution(hidden, channels, lmax, mmax)


def turn(x, lmax, mmax):
    """J on m-major edge features: (x₊ₘ, x₋ₘ) → (−x₋ₘ, x₊ₘ) for m ≥ 1, zero for m = 0."""
    parts = [torch.zeros_like(x[:, : lmax + 1])]
    start = lmax + 1
    for m in range(1, mmax + 1):
        n = lmax - m + 1
        plus, minus = x[:, start : start + n], x[:, start + n : start + 2 * n]
        parts += [-minus, plus]
        start += 2 * n
    return torch.cat(parts, dim=1)


class BlockAssembler(nn.Module):
    """Linear maps from degree-L channels to shell-pair components, then Clebsch–Gordan coupling into 26×26 blocks."""

    def __init__(self, channels, orders=range(7)):
        super().__init__()
        self.register_buffer("_cg_matrix", None, persistent=False)
        self.keys = {}
        self.groups = []
        for la in range(4):
            for lb in range(4):
                for ell in range(abs(la - lb), la + lb + 1):
                    if ell not in orders:
                        continue
                    cls = (la + lb + ell) % 2
                    keys = self.keys.setdefault((ell, cls), [])
                    start = len(keys)
                    keys.extend(range(MULTIPLICITY[la] * MULTIPLICITY[lb]))
                    self.groups.append((la, lb, ell, cls, start, len(keys)))
                    cg = o3.wigner_3j(la, lb, ell) * math.sqrt(2 * ell + 1)
                    self.register_buffer(
                        f"cg_{la}_{lb}_{ell}",
                        cg.reshape((2 * la + 1) * (2 * lb + 1), 2 * ell + 1),
                        persistent=False,
                    )
        self.weight = nn.ParameterDict(
            {
                f"{ell}_{cls}": nn.Parameter(
                    torch.randn(len(keys), channels) * (0.01 / math.sqrt(channels))
                )
                for (ell, cls), keys in self.keys.items()
            }
        )

    def _coupling_matrix(self):
        # Fixed Clebsch–Gordan map from (shell pair, L, m) coefficients to orbital pairs, with
        # no learned weights.
        offsets = {}
        size = 0
        for key, shells in self.keys.items():
            offsets[key] = size
            size += len(shells) * (2 * key[0] + 1)
        sample = next(iter(self.weight.values()))
        matrix = sample.new_zeros(size, 26 * 26)
        for la, lb, ell, cls, start, _ in self.groups:
            cg = getattr(self, f"cg_{la}_{lb}_{ell}")
            ma, mb, width = 2 * la + 1, 2 * lb + 1, 2 * ell + 1
            for a in range(MULTIPLICITY[la]):
                for b in range(MULTIPLICITY[lb]):
                    row = offsets[ell, cls] + (start + a * MULTIPLICITY[lb] + b) * width
                    block = matrix[row : row + width].view(width, 26, 26)
                    i, j = BOUNDS[la] + a * ma, BOUNDS[lb] + b * mb
                    block[:, i : i + ma, j : j + mb] = cg.T.reshape(width, ma, mb)
        return matrix

    def forward(self, natural, pseudo):
        """``natural``/``pseudo``: ``[n, 49, C]`` l-major global-frame channels."""
        n = natural.shape[0]
        coeff = {}
        for ell, cls in self.keys:
            source = natural if cls == 0 else pseudo
            span = source[:, ell * ell : (ell + 1) ** 2]
            coeff[(ell, cls)] = torch.einsum(
                "nmc,qc->nqm", span, self.weight[f"{ell}_{cls}"]
            )
        if self._cg_matrix is None:
            self._cg_matrix = self._coupling_matrix()
        packed = torch.cat([v.flatten(1) for v in coeff.values()], dim=1)
        return (packed @ self._cg_matrix).view(n, 26, 26)


class HamiltonianReadout(nn.Module):
    def __init__(
        self,
        *,
        width=64,
        depth=4,
        lmax=4,
        mmax=2,
        cutoff=5.0,
        readout_channels=64,
        readout_mmax=4,
        readout_lmax=6,
        branch_depth=0,
    ):
        super().__init__()
        if branch_depth:
            raise ValueError(
                "Set branch_depth to 0 for this weights format. The Hamiltonian output head uses the shared layer output directly."
            )
        if not (0 < mmax <= lmax <= readout_lmax and 0 < readout_mmax <= readout_lmax):
            raise ValueError(
                "Require 0 < mmax <= lmax <= readout_lmax and 0 < readout_mmax <= readout_lmax"
            )
        self.lmax, self.cutoff = lmax, cutoff
        self.rl, self.rm = readout_lmax, readout_mmax
        self.embedding = nn.Embedding(119, width)
        self.src = nn.Embedding(119, width)
        self.dst = nn.Embedding(119, width)
        self.radial = GaussianSmearing(0, cutoff, 64)
        self.envelope = PolynomialEnvelope(cutoff, 5)
        self.frame = EdgeFrame(lmax, mmax)
        sizes = [64 + 2 * width, width, width]
        self.degree = EdgeDegreeEmbedding(width, lmax, sizes, 5)
        self.layers = nn.ModuleList(
            MirrorESENBlock(width, width, lmax, mmax, sizes) for _ in range(depth)
        )
        self.norm = ESENRMSNorm(lmax, width)
        # Pair readout for all atom pairs with overlapping PAOs.
        rc = readout_channels
        self.pair_radial = GaussianSmearing(0, 12.0, 96)
        self.pair_src = nn.Embedding(119, width)
        self.pair_dst = nn.Embedding(119, width)
        psizes = [96 + 2 * width, rc, rc]
        self.pair_frame = EdgeFrame(readout_lmax, readout_mmax)
        self.pair_conv_1 = MirrorSO2Convolution(
            2 * width,
            rc,
            readout_lmax,
            readout_mmax,
            psizes,
            extra_m0=readout_lmax * rc,
        )
        degrees = list(range(readout_lmax + 1))
        for m in range(1, readout_mmax + 1):
            degrees += 2 * list(range(m, readout_lmax + 1))
        self.pair_gate = GateActivation(readout_lmax, rc, degrees)
        self.pair_conv_2 = MirrorSO2Convolution(rc, 2 * rc, readout_lmax, readout_mmax)
        self.offsite = BlockAssembler(rc)
        self.onsite = BlockAssembler(rc)
        self.node_lift = nn.Linear(width, rc, bias=False)
        self.register_buffer("reference", torch.zeros(119, 26, 26))
        radii = torch.zeros(119)
        for k, b in BASIS.items():
            radii[k] = b["radius_bohr"] * BOHR
        self.register_buffer("radii", radii)
        transform = torch.block_diag(
            *[
                o3.Irrep(l, 1).D_from_matrix(
                    torch.eye(3, dtype=torch.float64)[[1, 2, 0]]
                )[p]
                for l, p in zip(
                    DEGREES,
                    [
                        [0],
                        [0],
                        [0],
                        [2, 0, 1],
                        [2, 0, 1],
                        [2, 4, 0, 3, 1],
                        [2, 4, 0, 3, 1],
                        [3, 4, 2, 5, 1, 6, 0],
                    ],
                )
            ]
        )
        self.register_buffer("orbital_transform", transform.float())

    def pad(self, x):
        size = (self.rl + 1) ** 2
        return torch.cat((x, x.new_zeros(x.shape[0], size - x.shape[1], x.shape[2])), 1)

    def pair_channels(self, x, z, a, b, vectors):
        """Rows on the shells of ``a``: natural and pseudo channels, global frame ``[E,49,C]``."""
        length = vectors.norm(dim=1)
        feats = torch.cat(
            (self.pair_radial(length), self.pair_src(z[b]), self.pair_dst(z[a])), 1
        )
        w, wi = self.pair_frame(vectors)
        rotated = torch.bmm(w, torch.cat((x[a], x[b]), 2))
        msg, gates = self.pair_conv_1(rotated, feats)
        msg, _ = self.pair_conv_2(self.pair_gate(gates, msg))
        rc = msg.shape[2] // 2
        nat, pse = msg[:, :, :rc], turn(msg[:, :, rc:], self.rl, self.rm)
        natural = torch.bmm(wi, nat)
        pseudo = torch.bmm(wi, pse)
        return natural, pseudo

    def forward(self, g, pairs, *, node_features=None):
        z = g.z[pairs.atoms]
        pos = g.pos[pairs.atoms]
        i, j, off = pairs.i, pairs.j, pairs.offsite
        vectors = pos[j] - pos[i] + pairs.shift
        dist = vectors.norm(dim=1)
        if node_features is None:
            near = off & (dist < self.cutoff)
            v = vectors[near]
            edges = torch.stack(
                (torch.cat((j[near], i[near])), torch.cat((i[near], j[near])))
            )
            disp = torch.cat((v, -v))
            length = disp.norm(dim=1)
            w, wi = self.frame(disp)
            envelope = self.envelope(length)
            wi = wi * envelope[:, None, None]
            f = torch.cat(
                (self.radial(length), self.src(z[edges[0]]), self.dst(z[edges[1]])), 1
            )
            scalar = self.embedding(z)[:, None, :]
            x = torch.cat(
                (
                    scalar,
                    scalar.new_zeros(len(z), (self.lmax + 1) ** 2 - 1, scalar.shape[2]),
                ),
                1,
            )
            x = self.degree(x, f, wi, edges[1])
            for layer in self.layers:
                x = layer(x, f, edges, w, wi)
            x = self.norm(x)
        else:
            x = node_features[pairs.atoms]
        x = self.pad(x)
        out = x.new_zeros(len(i), 26, 26)
        ids = torch.where(off)[0]
        a, b = i[ids], j[ids]
        vec = vectors[ids]
        radius = self.radii[z[a]] + self.radii[z[b]]
        taper = (1 - (dist[ids] / radius).clamp(max=1).square()).square()
        ends = torch.cat((a, b))
        natural, pseudo = self.pair_channels(
            x, z, ends, torch.cat((b, a)), torch.cat((vec, -vec))
        )
        forward, reverse = self.offsite(natural, pseudo).chunk(2)
        block = forward + reverse.transpose(1, 2)
        out[ids] = block * (0.5 * taper)[:, None, None]
        # On-site: own node channels plus neighbor sums of the pair channels (both parities).
        site = torch.where(~off)[0]
        n_atoms = len(z)
        weight = taper.repeat(2)[:, None, None]
        scale = x.new_ones(n_atoms).index_add(0, ends, taper.repeat(2).square()).rsqrt()
        nat_sum = scatter_sum(natural * weight, ends, n_atoms)
        pse_sum = scatter_sum(pseudo * weight, ends, n_atoms)
        own = self.node_lift(x)
        atom = i[site]
        k = scale[atom][:, None, None]
        onsite = self.onsite(own[atom] + nat_sum[atom] * k, pse_sum[atom] * k)
        onsite = 0.5 * (onsite + onsite.transpose(1, 2))
        native = self.orbital_transform @ out @ self.orbital_transform.T
        native[site] = (
            self.orbital_transform @ onsite @ self.orbital_transform.T
            + self.reference[z[atom]]
        )
        return native, x[:, 0]
