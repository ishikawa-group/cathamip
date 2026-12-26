"""ASE energies (eV), forces (eV/Å), stress (eV/Å³, tension-positive), ΔH (Ha)."""

import json
import os
from dataclasses import dataclass

import numpy as np
import torch
from ase.calculators.calculator import (
    Calculator,
    PropertyNotImplementedError,
    all_changes,
)

from .model.fast import compile_inference
from .model.network import Graph, HamiltonianPairs, JointModel
from .model.spin import SpinModel, resolve_moment_gate
from .openmx.topology import (
    BASIS,
    BASIS_SHA,
    BOHR,
    RESOURCES,
    orbital_mask,
    pairs,
    representative_pairs,
)


@dataclass
class Geometry:
    z: np.ndarray
    pos: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    i: np.ndarray
    j: np.ndarray
    shift: np.ndarray
    h0: np.ndarray | None = None
    overlap: np.ndarray | None = None


@dataclass
class Prediction:
    record: Geometry
    # Both ΔH components are in compact real-space block order (Ha).
    mean: np.ndarray
    diff: np.ndarray
    moments: np.ndarray | None


def list_models():
    """Map registered model names to filenames, SHA-256 hashes, byte sizes, and training
    details.
    """
    return json.loads((RESOURCES / "manifest.json").read_text(encoding="utf-8"))[
        "models"
    ]


def ase_inputs(
    atoms, device, with_h=False, *, cutoff=5.0, with_efs_graph=True, pair_indices=None
):
    z, pos, cell, pbc = atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc
    if with_efs_graph:
        i, j, sh = pairs(z, pos, cell, pbc, cutoff)
    else:
        i = j = np.empty(0, dtype=int)
        sh = np.empty((0, 3), dtype=int)
    tensor = lambda x, dtype: torch.as_tensor(x, device=device, dtype=dtype)
    g = Graph(
        tensor(z, torch.long),
        tensor(pos, torch.float32),
        tensor(np.stack((j, i)), torch.long),
        tensor(sh @ cell, torch.float32),
        tensor(np.zeros(len(z)), torch.long),
        tensor([abs(np.linalg.det(cell))], torch.float32),
    )
    if not with_h:
        return g, None, None
    n = len(z)
    ii, jj, shifts = (
        representative_pairs(z, pos, cell, pbc)
        if pair_indices is None
        else pair_indices
    )
    h = HamiltonianPairs(
        tensor(np.arange(n), torch.long),
        tensor(ii, torch.long),
        tensor(jj, torch.long),
        tensor(shifts @ cell, torch.float32),
        tensor(np.arange(len(ii)) >= n, torch.bool),
    )
    return g, h, (ii, jj, shifts)


class CatHamIPCalculator(Calculator):
    """ASE calculator for energy (eV), forces (eV/Å), stress (eV/Å³), and ΔH.

    ΔH is the spin-averaged correction for each atom-pair block, computed on request in hartrees (Ha).
    """

    def __init__(
        self,
        model="cathamip_pbe_v1_ft",
        *,
        mode="efsh",
        device="cpu",
        data_path=None,
        dispersion=False,
        d3_damping="bj",
        d3_three_body=False,
        d3_cutoff=14.0,
        moment_gate=None,
        compile_model=False,
        **kwargs,
    ):
        """Load a registered model (default "cathamip_pbe_v1_ft") or a weights file.

        mode="efsh" (default) computes energy, forces, stress (EFS), and ΔH.
        Use "efs" for EFS alone or "h" for ΔH alone. device defaults to "cpu".
        data_path accepts a DFT_DATA19 directory or zip archive. If omitted,
        the calculator uses OPENMX_DATA_PATH, then falls back to the bundled data.
        dispersion=True adds a PBE-D3 correction to EFS (default False).
        d3_damping selects "bj" (default) or "zero" damping. d3_three_body
        enables the three-body term (default False). d3_cutoff defaults to 14.0 Å.
        moment_gate selects the gate for atomic magnetic moments ("hard" or "sigmoid").
        It defaults to CATHAMIP_MOMENT_GATE if set, or "hard" otherwise.
        Set compile_model=True to compile the shared layers and edge rotations
        with torch.compile. The first call incurs compilation overhead.
        ASE Calculator arguments such as label and directory pass through directly.
        """
        # ASE silently stores unknown keywords in parameters. Allow only its own
        # arguments so that misspellings raise an error.
        unknown = set(kwargs) - {
            "restart",
            "ignore_bad_restart_file",
            "label",
            "atoms",
            "directory",
        }
        if unknown:
            raise TypeError(f"Unknown CatHamIPCalculator arguments: {sorted(unknown)}")
        super().__init__(**kwargs)
        self.moment_gate = resolve_moment_gate(moment_gate)
        models = list_models()
        if isinstance(model, str) and model in models:
            weights_path = RESOURCES / models[model]["file"]
            if not weights_path.is_file():
                raise FileNotFoundError(
                    f"The pip distribution does not include the weights for {model!r}. "
                    f"Get src/cathamip/resources/{weights_path.name} from the source "
                    "repository and pass its path to model=."
                )
        elif isinstance(model, (str, os.PathLike)) and os.path.isfile(model):
            weights_path = model
        else:
            raise ValueError(
                f"Unknown model {model!r}. Choose from {list(models)} "
                "or provide a path to an existing weights file."
            )
        self.data_path = (
            data_path or os.getenv("OPENMX_DATA_PATH") or RESOURCES / "DFT_DATA19.zip"
        )
        self._assembler = None
        self._electronic_geometry = None
        selection = {
            "efs": ["energy", "forces", "stress"],
            "efsh": ["energy", "forces", "stress", "delta_h"],
            "h": ["delta_h"],
        }
        if mode not in selection:
            raise ValueError(f"Unknown mode {mode!r}. Choose efs, efsh or h")
        self.mode = mode
        self.implemented_properties = selection[mode].copy()
        saved = torch.load(weights_path, map_location="cpu", weights_only=True)
        if not isinstance(saved, dict) or saved.get("format") != "cathamip.v1":
            raise ValueError("Expected a weights file in cathamip.v1 format")
        if not {
            "model",
            "config",
            "state_dict",
            "basis_sha256",
            "species",
            "openmx_species",
            "properties",
        }.issubset(saved):
            raise ValueError("The weights file is missing required keys")
        if saved["basis_sha256"] != BASIS_SHA:
            raise ValueError("Checkpoint basis does not match this package")
        properties = saved["properties"]
        if not set(self.implemented_properties).issubset(properties):
            raise ValueError(
                f"These weights support the following properties: {properties}"
            )
        self.supported_z = frozenset(saved["species"])
        self.spin_model = None
        config = saved["config"]
        if saved["model"] == "collinear":
            spin = SpinModel(config)
            spin.load_state_dict(saved["state_dict"])
            spin.to(device).eval().requires_grad_(False)
            self.model = spin.base.efs
            if mode != "efs":
                self.spin_model = spin
        elif saved["model"] == "spin_degenerate":
            joint = JointModel(config["network"])
            joint.load_state_dict(saved["state_dict"])
            self.model = joint.efs if mode == "efs" else joint
        else:
            raise ValueError(
                "The model type in the weights file must be collinear or spin_degenerate"
            )
        self.openmx_species = saved["openmx_species"]
        self._checkpoint_metadata = {
            k: v for k, v in saved.items() if k != "state_dict"
        }
        self.device = torch.device(device)
        self.model.to(self.device).eval().requires_grad_(False)
        compile_inference(
            self.spin_model if self.spin_model is not None else self.model,
            compile_model,
        )

        self.d3 = None
        if dispersion and "energy" in self.implemented_properties:
            from .dftd3 import DFTD3

            self.d3 = DFTD3(
                damping=d3_damping, three_body=d3_three_body, cutoff=d3_cutoff
            ).to(self.device)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        if properties is None:
            properties = self.implemented_properties
        if set(properties) - set(self.implemented_properties):
            raise PropertyNotImplementedError(str(properties))
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        unknown = set(atoms.numbers) - self.supported_z
        if unknown:
            raise ValueError(f"Unsupported atomic numbers: {sorted(unknown)}")
        if "stress" in properties and (atoms.cell.rank != 3 or not atoms.pbc.all()):
            raise PropertyNotImplementedError(
                "Stress requires a fully periodic 3D cell"
            )
        with_h = "delta_h" in properties
        joint = self.spin_model.base if self.spin_model is not None else self.model
        h_only = set(properties) == {"delta_h"}
        g, h, meta = ase_inputs(
            atoms,
            self.device,
            with_h,
            cutoff=self.model.cutoff,
            with_efs_graph=not h_only,
        )
        with torch.set_grad_enabled(bool({"forces", "stress"} & set(properties))):
            if with_h:
                pred = joint(g, properties, h)
            else:
                pred = self.model(g, properties)
        if self.d3 is not None and "energy" in pred:
            correction = self.d3(
                g.z,
                torch.as_tensor(atoms.positions, device=self.device),
                torch.as_tensor(atoms.cell.array[None], device=self.device),
                torch.as_tensor(atoms.pbc[None], device=self.device),
                g.batch,
                forces="forces" in pred,
                stress="stress" in pred,
            )
            for key, value in correction.items():
                pred[key] = pred[key] + value
        result = {} if system_changes else self.results.copy()
        for key, val in pred.items():
            array = val.detach().cpu().numpy()
            if key == "energy":
                result[key] = float(array[0])
            elif key == "stress":
                result[key] = array[0]
            elif key == "forces":
                result[key] = array
            else:
                i, j, sh = meta
                # Reuse each atom's orbital indices across its pair blocks.
                slots = [np.flatnonzero(row) for row in orbital_mask(atoms.numbers)]
                rows = [s[:, None] for s in slots]
                blocks = [a[rows[b], slots[c]] for a, b, c in zip(array, i, j)]
                result[key] = {
                    "i": i,
                    "j": j,
                    "cell_shift": sh,
                    "blocks": blocks,
                    "unit": "Ha",
                    "basis_sha": BASIS_SHA,
                    "orbital_slots": [BASIS[k]["slots"] for k in atoms.numbers],
                    "convention": "H_ji(-T) = H_ij(T).T; one representative per pair",
                }
        self.results = result

    def get_electronic_structure(
        self,
        atoms,
        *,
        kpts=None,
        kspacing=0.22,
        kweights=None,
        sigma=0.1,
        temperature=300.0,
        tau=0.01,
        window=(-10.0, 5.0),
        reference="fermi",
        projection="mulliken",
        electrons=None,
        max_matrices="auto",
        cache_eigenvectors=False,
    ):
        """Compute H₀, S, ΔH, and the electronic structure at the sampled k points.

        With kpts=None, kspacing (default 0.22 Å⁻¹) sets the mesh along periodic axes.
        Pass three positive integers for a Monkhorst–Pack mesh or an array of shape
        (K, 3) for fractional k-point coordinates. For one point, use [[0.5, 0, 0]].
        kweights gives relative weights for explicit points (default: equal weights).
        The Gaussian width sigma and energy window are in eV, and temperature is in K.
        Window bounds are always relative to the Fermi level μ. Use electrons to
        override the neutral valence electron count. max_matrices limits the number
        of matrices processed at once. On CUDA, the default ("auto") uses available
        memory and a cap that rises from 48 to 1024 matrices as the basis shrinks.
        The CPU limit is 4, with larger batches for the density matrix of small
        systems. Directions with overlap eigenvalues at or below the dimensionless
        threshold tau (default 0.01) are discarded. reference can
        be "fermi", "absolute", or an energy origin in eV. projection can be "mulliken"
        or "lowdin". Missing cell vectors along nonperiodic axes are filled with vacuum.

        Set cache_eigenvectors=True to reuse the sampled PAO coefficients for
        COHP, ICOHP, and densities. This retains up to 16 N² bytes on the
        calculation device per distinct k point and spin channel for N PAOs,
        even when max_matrices limits the batch size. By default, coefficients
        are released after each batch.
        """
        from .electronic.structure import ElectronicStructure, sampling
        from .openmx.assembly import BatchH0

        if not isinstance(cache_eigenvectors, (bool, np.bool_)):
            raise TypeError("cache_eigenvectors must be True or False")
        if "delta_h" not in self.implemented_properties:
            raise PropertyNotImplementedError(
                'Use mode="efsh" or "h" to compute the electronic structure'
            )
        symbols = atoms.get_chemical_symbols()
        unknown = set(symbols) - self.openmx_species.keys()
        if unknown:
            raise ValueError(f"No OpenMX basis for elements: {sorted(unknown)}")
        if not len(atoms) or set(atoms.numbers) - self.supported_z:
            raise ValueError(
                "Provide at least one atom and use only elements supported by the model"
            )
        # For ASE molecules and slabs, add vacuum only along missing nonperiodic axes.
        missing = ~atoms.cell.mask()
        if missing.any():
            if (missing & atoms.pbc).any():
                raise ValueError("Missing lattice vector along a periodic axis")
            atoms = atoms.copy()
            vacuum = max(BASIS[z]["radius_bohr"] for z in atoms.numbers) * BOHR + 1
            atoms.center(vacuum=vacuum, axis=np.flatnonzero(missing))
        mesh, points, weights = sampling(atoms, kpts, kspacing, kweights)
        if self._assembler is None:
            self._assembler = BatchH0(self.openmx_species, self.data_path, self.device)
        # Reuse H₀ and S across meshes and projections. Cache only the latest geometry.
        record = self._electronic_geometry
        if record is None or not (
            np.array_equal(record.z, atoms.numbers)
            and np.array_equal(record.pos, atoms.positions)
            and np.array_equal(record.cell, atoms.cell.array)
            and np.array_equal(record.pbc, atoms.pbc)
        ):
            indices = representative_pairs(
                atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc
            )
            record = Geometry(
                atoms.get_atomic_numbers(),
                atoms.get_positions(),
                atoms.cell.array.copy(),
                atoms.pbc.copy(),
                *indices,
            )
            ((record.h0, record.overlap),) = self._assembler.compact([record])
        pred = self._predict_blocks(atoms, record)
        self._electronic_geometry = record
        return ElectronicStructure(
            atoms,
            pred,
            self.device,
            radial={z: self._assembler.atoms[z] for z in set(atoms.numbers)},
            spin_resolved=self.spin_model is not None,
            kmesh=mesh,
            kspacing=kspacing,
            kpoints=points,
            kweights=weights,
            sigma=sigma,
            temperature=temperature,
            tau=tau,
            window=window,
            reference=reference,
            projection=projection,
            max_matrices=max_matrices,
            cache_eigenvectors=cache_eigenvectors,
            electrons=sum(self.openmx_species[s]["valence"] for s in symbols)
            if electrons is None
            else electrons,
        )

    @torch.no_grad()
    def _predict_blocks(self, atoms, record):
        graph, pairs, _ = ase_inputs(
            atoms,
            self.device,
            with_h=True,
            with_efs_graph=False,
            pair_indices=(record.i, record.j, record.shift),
        )
        mean, diff, moments = self._compact_blocks(
            graph, pairs, record.z, record.overlap
        )
        return Prediction(
            record,
            mean.double().cpu().numpy(),
            diff.double().cpu().numpy(),
            None if moments is None else moments.cpu().numpy(),
        )

    def _compact_blocks(self, graph, pairs, z, overlap_values, *, node_features=None):
        slots = torch.as_tensor(orbital_mask(z), device=self.device)
        mask = slots[pairs.i, :, None] & slots[pairs.j, None, :]

        def compact(blocks):
            n = len(slots)
            blocks[:n] = (blocks[:n] + blocks[:n].mT) * 0.5
            return blocks[mask]

        if self.spin_model is None:
            # JointModel.forward evaluates the Hamiltonian without gradients.
            blocks, _ = self.model.ham(graph, pairs, node_features=node_features)
            mean = compact(blocks)
            return mean, torch.zeros_like(mean), None
        overlap = graph.pos.new_zeros(mask.shape)
        overlap[mask] = torch.as_tensor(
            overlap_values, dtype=overlap.dtype, device=self.device
        )
        mean, diff, moments = self.spin_model(
            graph, pairs, overlap, self.moment_gate, node_features=node_features
        )
        return compact(mean), compact(diff), moments

    def get_delta_h(self, atoms=None):
        return self.get_property("delta_h", atoms)
