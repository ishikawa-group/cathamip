"""Contiguous SO(2) blocks and optional CUDA FP32 kernels for energies and derivatives."""

from functools import lru_cache
from importlib.util import find_spec
from types import MethodType

import torch
from torch.nn import functional as F

from .layers import EdgeDegreeEmbedding, EdgeFrame, ESENBlock, GateActivation


@lru_cache
def triton_available(device):
    """The fast kernels target NVIDIA GPUs of the Ampere generation or newer; the CPU path does not need Triton."""
    device = torch.device(device)
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device)[0] >= 8
        and find_spec("triton") is not None
    )


def radial_product(x, weights):
    if (
        not torch.compiler.is_compiling()
        and x.is_cuda
        and x.dtype == weights.dtype == torch.float32
        and triton_available(x.device)
    ):
        from ._radial_kernel import product

        return product(x, weights)
    return x * weights.unsqueeze(1)


def mirror_so2_forward(self, x, edge_features=None, radial=None):
    """``MirrorSO2Convolution``: the +m and -m rows share the same weights (no W2 term)."""
    edges = x.size(0)
    n0, *orders = self.m_sizes
    parts = x.split([n0, *[2 * n for n in orders]], dim=1)
    scales = self.radial_weights(edge_features, radial)
    scalar = parts[0].reshape(edges, n0 * self.in_channels)
    if scales is not None:
        scalar = radial_product(scalar[:, None, :], scales[0]).squeeze(1)
    scalar = self.fc_m0(scalar)
    gate = None
    if self.extra_m0:
        gate, scalar = scalar.split([self.extra_m0, n0 * self.out_channels], dim=1)
    out = [scalar.reshape(edges, n0, self.out_channels)]
    for order, (part, n, fc) in enumerate(
        zip(parts[1:], orders, self.fc_m, strict=True), 1
    ):
        value = part.reshape(edges, 2, n * self.in_channels)
        if scales is not None:
            value = radial_product(value, scales[order])
        y = F.linear(value.reshape(2 * edges, n * self.in_channels), fc.weight)
        out.append(y.reshape(edges, 2 * n, self.out_channels))
    return torch.cat(out, dim=1), gate


def gated_forward(self, gates, x):
    scalar, tensors = x.split((1, x.size(1) - 1), dim=1)
    weights = torch.sigmoid(gates).reshape(-1, self.lmax, self.channels)
    if (
        not torch.compiler.is_compiling()
        and self.fast_edge_groups is not None
        and tensors.is_cuda
        and tensors.dtype == weights.dtype == torch.float32
        and triton_available(x.device)
    ):
        from ._gate_kernel import product

        gated = product(tensors, weights, self.fast_edge_groups, self.gate_index)
    else:
        gated = tensors * weights.index_select(1, self.gate_index)
    return torch.cat((F.silu(scalar), gated), dim=1)


def edge_messages(self, h, wigner, edge_index):
    neighbor, center = edge_index.unbind(0)
    ends = torch.cat((h.index_select(0, neighbor), h.index_select(0, center)), dim=2)
    return torch.bmm(wigner, ends)


def use_fast(model):
    from .hamiltonian import MirrorSO2Convolution

    for name, module in model.named_modules():
        if isinstance(module, MirrorSO2Convolution):
            module.forward = MethodType(mirror_so2_forward, module)
        elif isinstance(module, GateActivation):
            module.fast_edge_groups = (
                tuple(module.gate_index.tolist())
                if name.endswith("edge_gate")
                else None
            )
            module.forward = MethodType(gated_forward, module)
        elif isinstance(module, ESENBlock):
            module.edge_messages = MethodType(edge_messages, module)


def compile_inference(model, compile_model):
    """Compile the shared layers and edge frames if compile_model is True.

    Graph construction stays eager. compile_model accepts only False and True.
    """
    if not isinstance(compile_model, bool):
        raise TypeError("compile_model must be False or True")
    if not compile_model:
        return
    for module in model.modules():
        if isinstance(module, (EdgeFrame, EdgeDegreeEmbedding, ESENBlock)):
            module.compile(dynamic=True, fullgraph=True)


def _batched_radial_outputs(
    self, edge_features: torch.Tensor
) -> list[torch.Tensor | None]:
    """Evaluate the first layers of all radial MLPs in one matrix product."""
    mlps = self.radial_mlps()
    firsts = [mlp.net[0] for mlp in mlps]
    hidden = torch.nn.functional.linear(
        edge_features,
        torch.cat([first.weight for first in firsts]),
        torch.cat([first.bias for first in firsts]),
    ).split([first.out_features for first in firsts], dim=1)
    outputs: list[torch.Tensor | None] = []
    for mlp, h in zip(mlps, hidden, strict=True):
        for module in list(mlp.net)[1:]:
            h = module(h)
        outputs.append(h)
    return outputs
