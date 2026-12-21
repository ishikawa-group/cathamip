"""Native OpenMX orbital slots; cell offsets refer to the image of j in H_ij(T)."""

import hashlib
import json
from pathlib import Path

import numpy as np
from ase.neighborlist import PrimitiveNeighborList, primitive_neighbor_list

RESOURCES = Path(__file__).resolve().parents[1] / "resources"
BASIS_PATH = RESOURCES / "basis.json"
BASIS = {v["z"]: v for v in json.loads(BASIS_PATH.read_text(encoding="utf-8")).values()}
BASIS_SHA = hashlib.sha256(BASIS_PATH.read_bytes()).hexdigest()
BOHR = 0.529177249  # OpenMX 4.0 BohrR in angstroms (openmx_common.h)


def _radii(z):
    unknown = sorted(set(z) - BASIS.keys())
    if unknown:
        raise ValueError(f"OpenMX basis unavailable for Z={unknown}")
    return np.array([BASIS[int(k)]["radius_bohr"] * BOHR for k in z])


def _ordered(i, j, shift):
    # OpenMX places T=0 first within an atom pair, then sorts images lexicographically.
    nonzero = np.any(shift != 0, axis=1)
    order = np.lexsort((shift[:, 2], shift[:, 1], shift[:, 0], nonzero, j, i))
    return i[order], j[order], shift[order]


def pairs(z, pos, cell, pbc, cutoff=None):
    pbc = np.broadcast_to(pbc, (3,))
    cell, pos = np.asarray(cell), np.asarray(pos)
    if cutoff is None:
        cutoff = _radii(z)
    elif np.isscalar(cutoff) and len(z) >= 32 and pbc.all():
        # A uniform distance cutoff corresponds to equal atomic radii.
        # Expand the half list before sorting to preserve the directed graph.
        radii = np.full(len(z), cutoff / 2)
        i, j, shift = _tree_neighbors(radii, pos, cell, pbc)
        return _ordered(np.r_[i, j], np.r_[j, i], np.vstack((shift, -shift)))
    return _ordered(
        *primitive_neighbor_list("ijS", pbc, cell, pos, cutoff, self_interaction=False)
    )


def _tree_neighbors(radii, pos, cell, pbc):
    """Find one direction per pair without padding bins to the densest bin."""
    # ASE's tree wraps positions. Include a small skin, then apply the strict
    # cutoff in the original coordinates, as in primitive_neighbor_list.
    neighbors = PrimitiveNeighborList(radii, skin=1e-8, self_interaction=False)
    neighbors.update(np.broadcast_to(pbc, (3,)), cell, pos)
    indices, images = zip(*(neighbors.get_neighbors(i) for i in range(len(radii))))
    i = np.repeat(np.arange(len(radii)), list(map(len, indices)))
    j, shift = np.concatenate(indices), np.concatenate(images)
    delta = pos[j] - pos[i] + shift @ cell
    keep = np.sqrt((delta * delta).sum(axis=1)) < radii[i] + radii[j]
    return i[keep], j[keep], shift[keep]


def _tree_pairs(z, pos, cell, pbc):
    i, j, shift = _tree_neighbors(_radii(z), pos, cell, pbc)
    # The first directed edge in OpenMX order has i < j or, for periodic
    # self-images, a negative first nonzero translation component.
    tx, ty, tz = shift.T
    first = np.where(tx, tx, np.where(ty, ty, tz))
    reverse = (i > j) | ((i == j) & (first > 0))
    shift[reverse] *= -1
    return _ordered(np.minimum(i, j), np.maximum(i, j), shift)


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
    n = len(z)
    if n >= 64:
        i, j, t = _tree_pairs(z, np.asarray(pos), np.asarray(cell), pbc)
    else:
        i, j, t = pairs(z, pos, cell, pbc)
        keep = np.arange(len(i)) < reverse_edges(i, j, t)
        i, j, t = i[keep], j[keep], t[keep]
    a = np.arange(n)
    return (
        np.r_[a, i],
        np.r_[a, j],
        np.vstack((np.zeros((n, 3), int), t)),
    )
