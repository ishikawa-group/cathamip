"""Shared eSEN layers, conservative forces, stress, and real-space Hamiltonian corrections."""

from dataclasses import dataclass

import torch
from torch import nn

from .fast import _batched_radial_outputs, use_fast
from .hamiltonian import HamiltonianReadout
from .layers import EdgeFrame, GaussianSmearing, PolynomialEnvelope, scatter_sum


@dataclass
class Graph:
    z: torch.Tensor
    pos: torch.Tensor  # Å
    index: torch.Tensor  # [2,E], neighbor then center
    shift: torch.Tensor  # Cartesian, applied to neighbor
    batch: torch.Tensor
    volume: torch.Tensor


@dataclass
class HamiltonianPairs:
    atoms: torch.Tensor  # local atom -> index into Graph
    i: (
        torch.Tensor
    )  # one canonical representative per transpose pair, including on-site
    j: torch.Tensor
    shift: torch.Tensor  # Cartesian shift of j
    offsite: torch.Tensor


class EnergyReadout(nn.Module):
    """Differentiate the sum of atomic energies with respect to positions (Å) and
    symmetric strain.
    """

    def __init__(self, shared, width, cutoff, lmax, mmax):
        super().__init__()
        self.cutoff = cutoff
        for name in ("embedding", "src", "dst", "degree", "layers", "norm"):
            setattr(self, name, getattr(shared, name))
        self.radial = GaussianSmearing(0, cutoff, 64)
        self.envelope = PolynomialEnvelope(cutoff, 5)
        self.frame = EdgeFrame(lmax, mmax)
        self.energy = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.register_buffer("e0", torch.zeros(119, dtype=torch.float64))
        self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer(
            "voigt", torch.tensor([0, 4, 8, 5, 2, 1]), persistent=False
        )

    def radial_mlps(self):
        return [self.degree.radial] + [block.conv_1.radial for block in self.layers]

    def forward(self, g, properties, *, return_node_features=False, create_graph=False):
        wants = set(properties)
        j, i = g.index
        pos = g.pos.detach().requires_grad_("forces" in wants)
        v = pos[j] - pos[i] + g.shift
        strain = None
        if "stress" in wants:
            strain = pos.new_zeros((len(g.volume), 3, 3), requires_grad=True)
            eps = 0.5 * (strain + strain.transpose(-1, -2))
            v = v + torch.bmm(v[:, None, :], eps[g.batch[i]]).squeeze(1)
        length = v.norm(dim=1)
        w, wi = self.frame(v)
        wi = wi * self.envelope(length)[:, None, None]
        f = torch.cat((self.radial(length), self.src(g.z[j]), self.dst(g.z[i])), dim=-1)
        radials = _batched_radial_outputs(self, f)
        scalar = self.embedding(g.z)[:, None, :]
        rest = (self.frame.lmax + 1) ** 2 - 1
        x = torch.cat(
            (scalar, scalar.new_zeros((len(scalar), rest, scalar.shape[-1]))), dim=1
        )
        x = self.degree(x, f, wi, i, radials[0])
        for layer, rad in zip(self.layers, radials[1:]):
            x = layer(x, f, g.index, w, wi, rad)
        result = {}
        normalized = self.norm(x)
        if return_node_features:
            # Keep position and strain differentiation history out of the ΔH output head.
            result["node_features"] = normalized.detach()
        atomic = (
            self.energy(normalized[:, 0]).flatten().double() * self.scale + self.e0[g.z]
        )
        e = scatter_sum(atomic, g.batch, len(g.volume))
        result["energy"] = e
        inputs = [t for t in (pos, strain) if t is not None and t.requires_grad]
        if inputs:
            derivatives = torch.autograd.grad(
                e.sum(),
                inputs,
                allow_unused=True,
                create_graph=create_graph,
            )
            if "forces" in wants:
                result["forces"] = (
                    -derivatives[0] if derivatives[0] is not None else pos * 0
                )
            if strain is not None:
                grad = derivatives[-1] if derivatives[-1] is not None else strain * 0
                stress = grad / g.volume[:, None, None]
                result["stress"] = stress.flatten(1).index_select(1, self.voigt)
        return result


class JointModel(nn.Module):
    """Compute EFS on the geometric neighbor graph and ΔH for atom pairs within PAO
    overlap range.
    """

    def __init__(self, config):
        super().__init__()
        self.ham = HamiltonianReadout(**config)
        self.efs = EnergyReadout(
            self.ham,
            **{key: config[key] for key in ("width", "cutoff", "lmax", "mmax")},
        )
        self.cutoff = self.efs.cutoff
        use_fast(self.efs)

    def forward(self, graph, properties, pairs=None):
        with_h = "delta_h" in properties
        efs = set(properties) & {"energy", "forces", "stress"}
        out = self.efs(graph, efs, return_node_features=with_h) if efs else {}
        if with_h:
            with torch.no_grad():
                out["delta_h"], _ = self.ham(
                    graph, pairs, node_features=out.pop("node_features", None)
                )
        return out
