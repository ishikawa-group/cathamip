"""OpenMX collinear scfout and ASE single-point results in native PAO order."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers

from .topology import (
    BASIS,
    BASIS_SHA,
    BOHR,
    RESOURCES,
    orbital_counts,
    representative_pairs,
)


def check_atomic_data(species, data_path):
    """Check the input PAO/VPS names and the actual DFT_DATA19 file contents."""
    data = json.loads((RESOURCES / "manifest.json").read_text())["atomic_data"]
    for symbol, (pao, vps) in species.items():
        basis = BASIS.get(atomic_numbers.get(symbol))
        if basis is None or (pao, vps) != (
            basis["pao"],
            data["species"][symbol]["vps"],
        ):
            raise ValueError(
                f"OpenMX PAO/VPS for {symbol} does not match CatHamIP: {pao}, {vps}"
            )
        for member in (f"PAO/{pao.split('-')[0]}.pao", f"VPS/{vps}.vps"):
            file = Path(data_path) / member
            if (
                not file.is_file()
                or hashlib.sha256(file.read_bytes()).hexdigest()
                != data["members"][member]["sha256"]
            ):
                raise ValueError(f"Missing or mismatched DFT_DATA19 file: {member}")


@dataclass
class OpenMXRecord:
    """One structure in a 3D cell. E, F, and stress (positive in tension) are in ASE units.

    Stress uses Voigt order xx, yy, zz, yz, xz, xy. Fine-tuning uses stress
    only for fully periodic structures. H↑, H↓ and H₀ (Ha)
    and S are flattened in representative PAO pair order.
    """

    atoms: Atoms
    energy: float
    forces: np.ndarray
    stress: np.ndarray
    h_up: np.ndarray
    h_down: np.ndarray
    h0: np.ndarray
    overlap: np.ndarray

    def __post_init__(self):
        atoms = self.atoms
        if not len(atoms) or atoms.cell.rank != 3:
            raise ValueError("EFSH records require atoms in a 3D cell")
        if np.shape(self.forces) != (len(atoms), 3) or np.shape(self.stress) != (6,):
            raise ValueError(
                "Expected one force vector per atom and six Voigt stress components"
            )
        matrices = (self.h_up, self.h_down, self.h0, self.overlap)
        if self.h0.ndim != 1 or any(m.shape != self.h0.shape for m in matrices):
            raise ValueError("H↑, H↓, H₀ and S must have the same flat PAO layout")
        if not np.any(self.overlap) or not all(
            np.isfinite(x).all()
            for x in (
                atoms.positions,
                atoms.cell.array,
                self.energy,
                self.forces,
                self.stress,
                *matrices,
            )
        ):
            raise ValueError("Expected finite EFSH values and nonzero overlap")

    def save(self, path):
        np.savez_compressed(
            path,
            basis_sha256=BASIS_SHA,
            numbers=self.atoms.numbers,
            positions=self.atoms.positions,
            cell=self.atoms.cell.array,
            pbc=self.atoms.pbc,
            energy=self.energy,
            forces=self.forces,
            stress=self.stress,
            h_up=self.h_up,
            h_down=self.h_down,
            h0=self.h0,
            overlap=self.overlap,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if data["basis_sha256"].item() != BASIS_SHA:
                raise ValueError("Record basis does not match CatHamIP")
            atoms = Atoms(
                numbers=data["numbers"],
                positions=data["positions"],
                cell=data["cell"],
                pbc=data.get("pbc", True),
            )
            return cls(
                atoms,
                float(data["energy"]),
                **{
                    key: data[key]
                    for key in ("forces", "stress", "h_up", "h_down", "h0", "overlap")
                },
            )


def _read_matrices(path, atoms, indices):
    """Gather native version-3 blocks, including translations of wrapped atoms."""
    with open(path, "rb") as stream:

        def take(dtype, count):
            values = np.fromfile(stream, dtype, int(count))
            if len(values) != count:
                raise ValueError("Truncated OpenMX scfout")
            return values

        n, code, _, _, _, last_cell, order = take("<i4", 7)
        if code != 4 * 3 + 1 or n != len(atoms) or last_cell < 0 or order < 0:
            raise ValueError(
                "Expected a version-3 scfout file from a collinear spin-polarized calculation for these atoms"
            )
        cells = last_cell + 1
        stream.seek(32 * int(cells), 1)  # Cartesian translations
        translations = take("<i4", 4 * cells).reshape(-1, 4)[:, 1:]
        norb = take("<i4", n)
        if not np.array_equal(norb, orbital_counts(atoms.numbers)):
            raise ValueError("OpenMX orbital counts disagree with the model basis")
        count = 1 + take("<i4", n)
        if np.any(count < 1):
            raise ValueError("Invalid scfout neighbor counts")
        i = np.repeat(np.arange(n), count)
        j = take("<i4", len(i)) - 1
        image = take("<i4", len(i))
        if np.any((j < 0) | (j >= n)) or np.any((image < 0) | (image >= cells)):
            raise ValueError("Invalid scfout neighbor indices")
        cell = take("<f8", 12).reshape(3, 4)[:, 1:] * BOHR
        stream.seek(96, 1)  # reciprocal cell
        pos = take("<f8", 4 * n).reshape(n, 4)[:, 1:] * BOHR
        offsets = np.rint((pos - atoms.positions) @ np.linalg.inv(cell)).astype(int)
        if not (
            np.allclose(cell, atoms.cell, atol=1e-6, rtol=0)
            and np.allclose(pos - offsets @ cell, atoms.positions, atol=1e-6, rtol=0)
        ):
            raise ValueError("scfout cell or positions differ from the ASE structure")

        starts = np.r_[0, np.cumsum(norb[i] * norb[j])]
        native = {
            (a, b, *t): slice(start, end)
            for a, b, t, start, end in zip(
                i, j, translations[image], starts[:-1], starts[1:], strict=True
            )
        }
        ii, jj, shift = indices
        shift = shift + offsets[ii] - offsets[jj]
        keys = [(a, b, *t) for a, b, t in zip(ii, jj, shift, strict=True)]
        reverse = {(b, a, *(-t)) for a, b, t in zip(ii, jj, shift, strict=True)}
        if len(native) != len(i) or set(native) != set(keys) | reverse:
            raise ValueError("OpenMX and CatHamIP PAO neighbor pairs differ")

        def compact():
            blocks = take("<f8", starts[-1])
            return np.concatenate([blocks[native[key]] for key in keys])

        h_up, h_down, overlap = compact(), compact(), compact()
        # Position/momentum operators, real/imaginary DM, solver and 10 scalars.
        stream.seek(8 * int(starts[-1]) * (3 * int(order) + 7) + 84, 1)
        (lines,) = take("<i4", 1)
        text = stream.read()
        if len(text) != 256 * int(lines):
            raise ValueError("Unexpected OpenMX scfout input trailer")
        inputs = [
            text[i : i + 256].split(b"\0")[0].decode().split("#")[0].strip()
            for i in range(0, len(text), 256)
        ]
    return h_up, h_down, overlap, inputs


def _input_block(lines, name):
    lower = [line.lower() for line in lines]
    start, end = lower.index("<" + name), lower.index(name + ">")
    return [line.split() for line in lines[start + 1 : end] if line]


class OpenMXRecordReader:
    """Convert pairs of ASE structures and scfout files, reusing the radial integral tables
    across frames.

    data_path is the DFT_DATA19 directory used for the SCF calculation (or an identical copy).
    """

    def __init__(self, data_path):
        from .assembly import BatchH0

        self.data_path = Path(data_path)
        species = json.loads((RESOURCES / "manifest.json").read_text())["atomic_data"][
            "species"
        ]
        self.assembler = BatchH0(species, self.data_path, "cpu")

    def read(self, atoms, scfout):
        from ..calculator import Geometry

        if not atoms.pbc.all() or atoms.cell.rank != 3:
            raise ValueError("EFSH records require a fully periodic 3D cell for stress")
        indices = representative_pairs(
            atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc
        )
        up, down, overlap, lines = _read_matrices(scfout, atoms, indices)
        species = {
            row[0]: tuple(row[1:3])
            for row in _input_block(lines, "definition.of.atomic.species")
        }
        symbols = [row[1] for row in _input_block(lines, "atoms.speciesandcoordinates")]
        if (
            symbols != atoms.get_chemical_symbols()
            or not set(symbols) <= species.keys()
        ):
            raise ValueError("OpenMX input species or atom order differs from ASE")
        check_atomic_data(species, self.data_path)
        # A relocated scfout may point back to a different computer. When its
        # original database is accessible, verify those files as well.
        for line in lines:
            fields = line.split(maxsplit=1)
            if len(fields) == 2 and fields[0].lower() == "data.path":
                original = Path(scfout).parent / fields[1]
                if original.is_dir() and original.resolve() != self.data_path.resolve():
                    check_atomic_data(species, original)
                break
        geometry = Geometry(
            atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc, *indices
        )
        ((h0, reconstructed),) = self.assembler.compact([geometry])
        if not np.allclose(overlap, reconstructed, rtol=0, atol=1e-6):
            raise ValueError("scfout overlap disagrees with CatHamIP basis or geometry")
        return OpenMXRecord(
            atoms.copy(),
            atoms.get_potential_energy(apply_constraint=False),
            atoms.get_forces(apply_constraint=False),
            atoms.get_stress(apply_constraint=False),
            up,
            down,
            h0,
            overlap,
        )
