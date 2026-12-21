"""TorchSim interface for energy, forces, and stress using the ASE calculator's weights."""

import numpy as np
import torch
from torch_sim.models.interface import ModelInterface
from torch_sim.neighbors import torch_nl_linked_cell

from .calculator import CatHamIPCalculator
from .model.fast import compile_inference
from .model.network import Graph
from .openmx.topology import pairs


class CatHamIPTorchSim(ModelInterface):
    """Compute energy (eV), forces (eV/Å), and stress (eV/Å³) for a TorchSim batch."""

    def __init__(
        self,
        model="cathamip_pbe_v1_ft",
        *,
        device="cpu",
        dtype=torch.float32,
        compute_stress=True,
        compute_forces=True,
        dispersion=False,
        d3_damping="bj",
        d3_three_body=False,
        d3_cutoff=14.0,
        compile_model=False,
    ):
        """Load a registered model (default "cathamip_pbe_v1_ft") or a weights file.

        device defaults to "cpu". dtype accepts torch.float32 (default) or torch.float64.
        compute_stress and compute_forces control stress and force calculations, respectively.
        Both default to True. dispersion=True adds the PBE-D3 correction (default False).
        d3_damping selects "bj" (default) or "zero" damping. d3_three_body enables
        the three-body term (default False). d3_cutoff defaults to 14.0 Å.
        Set compile_model=True to compile the shared layers and edge rotations
        with torch.compile. The first call incurs compilation overhead.
        """
        super().__init__()
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        calc = CatHamIPCalculator(
            model,
            device=device,
            mode="efs",
            dispersion=dispersion,
            d3_damping=d3_damping,
            d3_three_body=d3_three_body,
            d3_cutoff=d3_cutoff,
        )
        self.d3 = calc.d3
        self.model = calc.model
        # Preserve the precision of per-element reference energies e0 in the floating-point buffer.
        if dtype == torch.float64:
            self.model.double()
        compile_inference(self.model, compile_model)
        self._device = next(self.model.parameters()).device
        self._dtype = dtype
        self._compute_stress = compute_stress
        self._compute_forces = compute_forces
        self.cutoff = self.model.cutoff
        self.supported_z = calc.supported_z
        allowed = torch.zeros(119, dtype=torch.bool, device=self.device)
        allowed[list(self.supported_z)] = True
        self.register_buffer("allowed", allowed, persistent=False)

    @ModelInterface.compute_stress.setter
    def compute_stress(self, value):
        self._compute_stress = bool(value)

    @ModelInterface.compute_forces.setter
    def compute_forces(self, value):
        self._compute_forces = bool(value)

    @torch.no_grad()
    def forward(self, state, **kwargs):
        pos, z, system = state.positions, state.atomic_numbers, state.system_idx
        if pos.device != self.device or pos.dtype != self.dtype:
            raise ValueError(
                "The TorchSim state and model must have the same device and dtype"
            )
        if not (
            (z >= 1) & (z < len(self.allowed)) & self.allowed[z.clamp(0, 118)]
        ).all():
            raise ValueError(
                "The state contains atomic numbers for elements unsupported by the model"
            )
        cells = state.row_vector_cell.contiguous().double()
        pbc = state.pbc.expand(len(cells), 3)
        volume = torch.linalg.det(cells).abs()
        periodic = bool(pbc.all())
        if self.compute_stress and (not periodic or not (volume > 0).all()):
            raise ValueError(
                "Stress requires a three-dimensional cell with positive volume and all axes periodic"
            )
        if periodic:
            # TorchSim uses row-vector cells. The first index is the central atom and the second
            # is the neighbor (a periodic image).
            ij, owner, shifts = torch_nl_linked_cell(
                pos.double(), cells, pbc, self.cutoff, system
            )
            shift = (shifts.double().unsqueeze(2) * cells[owner]).sum(1)
            index = ij.flip(0)
        else:
            # Use ASE conventions for rank-deficient cells and structures with partial periodicity.
            indices, offsets = [], []
            for n, cell in enumerate(cells.cpu().numpy()):
                ids = torch.where(system == n)[0]
                i, j, s = pairs(
                    z[ids].cpu().numpy(),
                    pos[ids].double().cpu().numpy(),
                    cell,
                    pbc[n].cpu().numpy(),
                    self.cutoff,
                )
                indices.append(
                    ids[
                        torch.as_tensor(
                            np.stack((j, i)), device=self.device, dtype=torch.long
                        )
                    ]
                )
                offsets.append(torch.as_tensor(s @ cell, device=self.device))
            index, shift = torch.cat(indices, dim=1), torch.cat(offsets)
        properties = ["energy"]
        if self.compute_forces:
            properties.append("forces")
        if self.compute_stress:
            properties.append("stress")
        with torch.enable_grad():
            pred = self.model(
                Graph(
                    z, pos, index, shift.to(self.dtype), system, volume.to(self.dtype)
                ),
                properties,
            )
        if self.d3 is not None:
            neighbors = None
            if periodic:
                if self.d3.cutoff != self.cutoff:
                    ij, _, shifts = torch_nl_linked_cell(
                        pos.double(), cells, pbc, self.d3.cutoff, system
                    )
                neighbors = ij, shifts
            correction = self.d3(
                z,
                pos,
                cells,
                pbc,
                system,
                forces=self.compute_forces,
                stress=self.compute_stress,
                neighbors=neighbors,
            )
            for key in pred:
                pred[key] = pred[key] + correction[key]
        out = {k: v.detach().to(self.dtype) for k, v in pred.items()}
        if self.compute_stress:
            # Convert tension-positive stress (eV/Å³) from ASE order (xx yy zz yz xz xy) to a
            # symmetric tensor.
            out["stress"] = out["stress"][:, [0, 5, 4, 5, 1, 3, 4, 3, 2]].reshape(
                -1, 3, 3
            )
        return out
