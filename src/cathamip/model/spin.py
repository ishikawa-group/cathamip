"""Collinear atomic magnetic moments (μB) and spin splitting proportional to the overlap matrix.
The exchange field is in hartrees (Ha).

The exchange field for each orbital is a linear combination of atomic magnetic moments.
If all moments vanish, the two spin Hamiltonians coincide. Each matrix element uses
the mean of the exchange fields of its row and column orbitals.
"""

import os
from itertools import pairwise

import torch
from torch import nn

from .layers import GaussianSmearing, scatter_sum
from .network import JointModel

# Radial shell of each of the 26 native slots: s1 s2 s3 p1 p2 d1 d2 f.
SHELL_OF_SLOT = (0, 1, 2) + (3,) * 3 + (4,) * 3 + (5,) * 5 + (6,) * 5 + (7,) * 7
SHELLS = 8
SCALE_HA = 1e-3  # spin outputs are learned in units of 1 mHa (27 meV)


def mlp(sizes, zero_last=True):
    layers = []
    for a, b in pairwise(sizes):
        layers += [nn.Linear(a, b), nn.SiLU()]
    net = nn.Sequential(*layers[:-1])
    if zero_last:
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


class SpinSplitting(nn.Module):
    def __init__(self, width, cutoff, hidden, types):
        super().__init__()
        self.cutoff = cutoff
        self.kappa = nn.Embedding(119, SHELLS)
        nn.init.zeros_(self.kappa.weight)
        self.types = nn.Embedding(119, types)
        self.radial = GaussianSmearing(0, cutoff, 32)
        self.own = mlp([width + types, hidden, SHELLS])
        self.pair = mlp([32 + 2 * (width + types), hidden, hidden, SHELLS])
        self.register_buffer(
            "slot_shell", torch.tensor(SHELL_OF_SLOT), persistent=False
        )

    def fields(self, features, z, moments, i, j, vectors, offsite):
        """u [atoms, 8], linear in ``moments`` [atoms]."""
        node = torch.cat((features, self.types(z)), dim=-1)
        u = moments[:, None] * (self.kappa(z) + self.own(node)) * SCALE_HA
        length = vectors.norm(dim=-1)
        near = offsite & (length < self.cutoff)
        a, b, r = i[near], j[near], length[near]
        if r.numel():
            center = torch.cat((a, b))
            other = torch.cat((b, a))
            rr = torch.cat((r, r))
            envelope = (1 - (rr / self.cutoff).square()).square()
            phi = self.pair(torch.cat((self.radial(rr), node[center], node[other]), -1))
            u = u + SCALE_HA * scatter_sum(
                phi * (envelope * moments[other])[:, None], center, len(z)
            )
        return u

    def forward(self, features, z, moments, i, j, vectors, offsite, overlap):
        u = self.fields(features, z, moments, i, j, vectors, offsite)
        slot = u[:, self.slot_shell]  # [atoms, 26]
        out = 0.5 * (slot[i][:, :, None] + slot[j][:, None, :]) * overlap
        return out


DEFAULT_MOMENT_GATE = "hard"


def resolve_moment_gate(mode=None):
    """If mode is omitted, use CATHAMIP_MOMENT_GATE if set, or "hard" otherwise."""
    if mode is None:
        mode = os.environ.get("CATHAMIP_MOMENT_GATE", DEFAULT_MOMENT_GATE)
    if mode not in ("hard", "sigmoid"):
        raise ValueError("moment_gate must be 'hard' or 'sigmoid'")
    return mode


class MomentReadout(nn.Module):
    """Return atomic magnetic moments (μB) by applying a binary or sigmoid gate to the
    predicted signed moment.
    """

    def __init__(self, width, hidden, types, gate):
        super().__init__()
        if not gate:
            raise ValueError("A spin-polarized model requires a moment gate")
        self.types = nn.Embedding(119, types)
        self.net = mlp([width + types, hidden, hidden, 1])
        self.gate = mlp([width + types, hidden, 1])

    def forward(self, features, z, mode):
        node = torch.cat((features, self.types(z)), dim=-1)
        magnitude = self.net(node).squeeze(-1)
        logit = self.gate(node).squeeze(-1)
        gate = (
            torch.sigmoid(logit)
            if mode == "sigmoid"
            else (logit > 0).to(magnitude.dtype)
        )
        return magnitude * gate


class SpinModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.base = JointModel(config["network"])
        self.spin = SpinSplitting(**config["spin"])
        self.moment = MomentReadout(**config["moment"])

    def forward(self, graph, pairs, overlap, moment_gate, *, node_features=None):
        mean, features = self.base.ham(graph, pairs, node_features=node_features)
        z = graph.z[pairs.atoms]
        moments = self.moment(features, z, moment_gate)
        pos = graph.pos[pairs.atoms]
        vectors = pos[pairs.j] - pos[pairs.i] + pairs.shift
        diff = self.spin(
            features, z, moments, pairs.i, pairs.j, vectors, pairs.offsite, overlap
        )
        return mean, diff, moments
