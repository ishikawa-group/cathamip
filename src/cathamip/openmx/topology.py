"""Native OpenMX orbital slots; cell offsets refer to the image of j in H_ij(T)."""

import hashlib
import json
from pathlib import Path

import numpy as np
from ase.neighborlist import primitive_neighbor_list

RESOURCES = Path(__file__).resolve().parents[1] / "resources"
BASIS_PATH = RESOURCES / "basis.json"
BASIS = {v["z"]: v for v in json.loads(BASIS_PATH.read_text(encoding="utf-8")).values()}
BASIS_SHA = hashlib.sha256(BASIS_PATH.read_bytes()).hexdigest()
BOHR = 0.529177249  # OpenMX 4.0 BohrR in angstroms (openmx_common.h)


def pairs(z, pos, cell, pbc, cutoff=None):
    if cutoff is None:
        unknown = sorted(set(z) - BASIS.keys())
        if unknown:
            raise ValueError(f"OpenMX basis unavailable for Z={unknown}")
        cutoff = [BASIS[int(k)]["radius_bohr"] * BOHR for k in z]
    pbc = np.broadcast_to(pbc, (3,))
    cell, pos = np.asarray(cell), np.asarray(pos)
    i, j, shift = primitive_neighbor_list(
        "ijS", pbc, cell, pos, cutoff, self_interaction=False
    )
    # OpenMX places T=0 first within an atom pair, then sorts images lexicographically.
    nonzero = np.any(shift != 0, axis=1)
    order = np.lexsort((shift[:, 2], shift[:, 1], shift[:, 0], nonzero, j, i))
    return i[order], j[order], shift[order]


def reverse_edges(i, j, shift):
    lookup = {(a, b, *t): n for n, (a, b, t) in enumerate(zip(i, j, shift))}
    return np.asarray(
        [lookup[(b, a, *(-t))] for a, b, t in zip(i, j, shift)], dtype=np.int64
    )


def orbital_mask(z):
    mask = np.zeros((len(z), 26), dtype=bool)
    for idx, k in enumerate(z):
        mask[idx, BASIS[int(k)]["slots"]] = True
    return mask


def orbital_counts(z):
    return np.array([len(BASIS[int(k)]["slots"]) for k in z])


HARTREE_EV = 27.211386024367243  # ase.units.Hartree


def representative_pairs(z, pos, cell, pbc):
    """On-site blocks first, then one directed edge for each pair of opposite edges (calculator order)."""
    i, j, t = pairs(z, pos, cell, pbc)
    keep = np.arange(len(i)) < reverse_edges(i, j, t)
    n = len(z)
    a = np.arange(n)
    return (
        np.r_[a, i[keep]],
        np.r_[a, j[keep]],
        np.vstack((np.zeros((n, 3), int), t[keep])),
    )
