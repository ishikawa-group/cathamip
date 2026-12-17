"""Bloch sums of real-space PAO blocks, double-precision generalized eigensolvers, and
Mulliken projections.
"""

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import expit

from ..openmx.topology import HARTREE_EV, orbital_counts

TOL = 1e-8


class BlochBlocks:
    def __init__(self, r, channels, device):
        counts = orbital_counts(r.z)
        offset = np.r_[0, np.cumsum(counts)]
        self.n = int(offset[-1])
        shifts, inv = np.unique(r.shift, axis=0, return_inverse=True)
        self.shifts = torch.as_tensor(shifts, dtype=torch.float64, device=device)
        self.channels = len(channels)
        self.device = torch.device(device)
        values = np.stack([r.overlap, *channels], dtype=np.float64)
        values[:, : sum(counts**2)] *= 0.5
        rows, cols = counts[r.i], counts[r.j]
        widths = rows * cols
        starts = widths.cumsum() - widths
        self.periodic = None
        # Pack blocks by translation and shape so PyTorch and CUDA read the same values.
        kinds, group = np.unique(
            np.column_stack((inv.flatten(), rows, cols)), axis=0, return_inverse=True
        )
        packed = values if len(kinds) == 1 else np.empty_like(values)
        bases, locals_, slices = [], [], []
        packed_starts = np.empty_like(starts)
        cursor = 0
        for g, (_, nr, nc) in enumerate(kinds):
            edges = np.flatnonzero(group == g)
            base = offset[r.i[edges]] * self.n + offset[r.j[edges]]
            local = (np.arange(nr)[:, None] * self.n + np.arange(nc)).ravel()
            sl = slice(cursor, cursor + len(edges) * nr * nc)
            if len(kinds) > 1:
                take = starts[edges, None] + np.arange(nr * nc)
                packed[:, sl] = values[:, take.ravel()]
            packed_starts[edges] = cursor + np.arange(len(edges)) * nr * nc
            bases.append(base)
            locals_.append(local)
            slices.append(sl)
            cursor = sl.stop
        packed = torch.as_tensor(packed, device=device)
        # Keep the location of each representative block for bond projections.
        self.i, self.j, self.shift = r.i, r.j, r.shift
        self.offset, self.image = offset, inv.ravel()
        self.starts, self.packed = packed_starts, packed
        base_groups = torch.as_tensor(np.concatenate(bases), device=device).split(
            list(map(len, bases))
        )
        local_groups = torch.as_tensor(np.concatenate(locals_), device=device).split(
            list(map(len, locals_))
        )
        self.blocks = [
            (int(t), base, local, packed[:, sl])
            for (t, _, _), base, local, sl in zip(
                kinds, base_groups, local_groups, slices
            )
        ]
        if len(shifts) > 1 and self.device.type == "cuda":
            from ..model.fast import triton_available

            if triton_available(self.device):
                from ._bloch_kernel import pack_pairs

                self.periodic = pack_pairs(
                    r.i, r.j, inv.flatten(), offset, widths, cols, packed_starts, packed
                )

    def block(self, edge):
        """Return the two PAO slices and the packed S and H blocks for one edge."""
        i, j = self.i[edge], self.j[edge]
        left = slice(self.offset[i], self.offset[i + 1])
        right = slice(self.offset[j], self.offset[j + 1])
        rows, cols = left.stop - left.start, right.stop - right.start
        start = self.starts[edge]
        values = self.packed[:, start : start + rows * cols]
        return left, right, values.view(-1, rows, cols)

    def density_indices(self):
        """Map (translation, row, column) into packed pair order for the k sum."""
        # Limit the dense Fourier transform to 32 MiB in complex128. Larger
        # systems contract only the stored blocks.
        if self.channels * len(self.shifts) * self.n**2 > 2**21:
            return None
        return torch.cat(
            [
                (t * self.n**2 + base[:, None] + local).flatten()
                for t, base, local, _ in self.blocks
            ]
        )

    def accumulate_density(self, out, phase, pairs, indices, scratch):
        """Sum a completed batch of occupied orbital products over k points."""
        pairs = pairs.flatten(2)
        if indices is not None:
            # S_ij(k) uses +k·T. Multiply by that phase without conjugating it.
            # Sum all k points before gathering the representative PAO blocks.
            translated = phase.T @ pairs.transpose(0, 1)
            torch.index_select(translated.real.flatten(1), 1, indices, out=scratch)
        else:
            start = 0
            for t, base, local, values in self.blocks:
                index = (base[:, None] + local).flatten()
                stop = start + values.shape[-1]
                scratch[:, start:stop] = (
                    pairs[:, :, index] * phase[:, t, None, None]
                ).real.sum(0)
                start = stop
        # An OOM before this point can safely retry the same k points.
        out.add_(scratch)

    def phase(self, k, *, real=False):
        if real:
            # When every component of 2k is an integer, the phase is exactly +1 or -1.
            signs = ((k.remainder(1) * 2) @ self.shifts.T).remainder(2)
            return 1 - 2 * signs
        angle = (2 * torch.pi * k) @ self.shifts.T
        return torch.complex(angle.cos(), angle.sin())

    def at(self, k, *, real=False):
        return self.assemble(self.phase(k, real=real))

    def assemble(self, phase):
        h = phase.new_zeros((len(phase), self.channels + 1, self.n**2))
        # Each matrix element occurs once per translation. Sum in lexicographic translation order.
        if (
            self.periodic is not None
            and len(phase)
            and not (phase.requires_grad and torch.is_grad_enabled())
        ):
            from ._bloch_kernel import sum_pairs

            sum_pairs(phase, h, self.n, *self.periodic)
        else:
            for t, base, local, values in self.blocks:
                index = (base[:, None] + local).flatten()
                contribution = phase[:, t, None, None] * values
                if len(self.shifts) == 1:
                    h.index_copy_(2, index, contribution)
                else:
                    h[:, :, index] += contribution
                del contribution
        h = h.view(len(phase), self.channels + 1, self.n, self.n)
        if self.n <= 512:
            return h + h.mH
        # Symmetrize the diagonal tile, then update the rectangular tiles to its right and below
        # as a pair. This avoids a second dense matrix for every channel in large systems.
        for start in range(0, self.n, 256):
            end = min(start + 256, self.n)
            diagonal = h[..., start:end, start:end]
            diagonal.copy_(diagonal + diagonal.mH)
            upper = h[..., start:end, end:]
            lower = h[..., end:, start:end]
            upper.add_(lower.mH)
            lower.copy_(upper.mH)
        return h


def _check_width(a):
    # Wider products improve CUDA throughput for large single matrices.
    # Limit the wider complex128 temporaries to 64 MiB apiece.
    n = a.shape[-1]
    if a.is_cuda and n >= 2048 and a.numel() == n * n:
        return max(256, min(1024, 2**22 // n))
    return n if n <= 512 else 256


def _orthogonality(left, right, start):
    gram = left.mH @ right
    width = right.shape[-1]
    gram[..., start : start + width, :].diagonal(dim1=-2, dim2=-1).sub_(1)
    return gram.abs().amax((-2, -1))


def _checked_eigh(a):
    """Diagonalize Hermitian matrices for canonical orthogonalization and retry only
    the matrices that fail the accuracy checks.
    """
    n = a.shape[-1]
    cpu = torch.zeros(a.shape[:-2], device=a.device, dtype=torch.bool)
    gpu = torch.zeros_like(cpu)

    def valid(h, e, u):
        ok = torch.ones(h.shape[:-2], device=h.device, dtype=torch.bool)
        width = _check_width(h)
        for start in range(0, n, width):
            sl = slice(start, start + width)
            cols = u[..., sl]
            delta = h @ cols
            delta.sub_(cols * e[..., None, sl])
            ok &= (delta.abs().amax((-2, -1)) < TOL) & (
                _orthogonality(u, cols, start) < TOL
            )
        return ok

    try:
        e, u = torch.linalg.eigh(a)
        ok = valid(a, e, u)
    except torch.linalg.LinAlgError:
        e, u, ok = torch.empty_like(a.real[..., 0]), torch.empty_like(a), cpu.clone()
    for indices in (~ok).nonzero().tolist():
        i = tuple(indices)
        if a.is_cuda:
            # A successful batched decomposition can still return inaccurate eigenvectors.
            gpu[i] = True
            try:
                ei, ui = torch.linalg.eigh(a[i])
                if valid(a[i], ei, ui):
                    e[i], u[i] = ei, ui
                    continue
            except torch.linalg.LinAlgError:
                pass
        ei, ui = (
            torch.as_tensor(v, device=a.device)
            for v in eigh(a[i].cpu().numpy(), driver="evd")
        )
        if not valid(a[i], ei, ui):
            raise ValueError(
                "Hermitian eigenpairs failed the residual and orthogonality checks even after "
                "recomputation on the CPU. Check that the input matrix is finite and Hermitian."
            )
        e[i], u[i], cpu[i] = ei, ui, True
    return e, u, cpu, gpu


def _errors(h, s, e, c, projector, groups, orthogonal):
    """Check generalized and projected residuals and S-orthogonality for all columns,
    and find projection weights per level.
    """
    rank = c.shape[-1]
    r = e.new_zeros(e.shape[:-1])
    p, o = r.clone(), r.clone()
    w = (
        torch.empty_like(e)
        if groups is None
        else e.new_empty((*e.shape[:-1], groups[1], rank))
    )
    width = _check_width(h)
    for start in range(0, rank, width):
        sl = slice(start, start + width)
        cols = c[..., sl]
        sc = s @ cols
        delta = h @ cols
        delta.sub_(sc * e[..., None, sl])
        r = torch.maximum(r, torch.linalg.vector_norm(delta, dim=-2).amax(-1))
        if projector is not None:
            p = torch.maximum(
                p, torch.linalg.vector_norm(projector.mH @ delta, dim=-2).amax(-1)
            )
        o = torch.maximum(o, _orthogonality(c, sc, start))
        if groups is None:
            w[..., sl] = (cols.conj() * sc).real.sum(-2)
        else:
            orbital = (
                (cols.conj() * sc).real
                if orthogonal is None
                else orthogonal[..., sl].abs().square()
            )
            w[..., sl].zero_().index_add_(-2, groups[0], orbital)
    return r, r if projector is None else p, o, w


def _cpu_pair(h, s, tau):
    hn, sn = h.cpu().numpy(), s.cpu().numpy()
    u = None
    if tau:
        v, u = eigh(sn, driver="evd")
        keep = v > tau
        if not keep.any():
            raise ValueError(
                "No basis functions remain because no eigenvalue of the overlap matrix S exceeds tau. Lower tau."
            )
        u = u[:, keep]
        x = u / np.sqrt(v[keep])
        e, c = eigh(x.conj().T @ hn @ x, driver="evd")
        c = x @ c
    else:
        e, c = eigh(hn, sn, driver="gvd")
    return tuple(
        None if a is None else torch.as_tensor(a, device=h.device) for a in (e, c, u)
    )


def _bond_terms(c, bonds, ch, phases):
    # The reverse block contributes the complex conjugate. On-site blocks
    # already carry a factor of 1/2 in the packed representation.
    for left, right, t, block in bonds:
        product = block[ch].to(c.dtype) @ c[..., right, :]
        term = (c[..., left, :].conj() * product).sum(-2)
        yield 2 * (phases[..., t, None] * term).real


def _solve(
    h,
    s,
    tau,
    *,
    groups=None,
    lowdin=False,
    bonds=None,
    phase=None,
    occupations=None,
    vectors=False,
    coefficients=None,
):
    """Group structures and k points on the first axis and channels such as spin on the
    second to share the factors of S. Return PAO coefficients with vectors=True
    or their products with k-weighted occupations in place of level weights.
    """
    m, channels, n = h.shape[:3]
    device = h.device
    eout = s.real.new_full((m, channels, n), float("nan"))
    if vectors or occupations is not None:
        wout = torch.empty_like(h)
    elif bonds is not None:
        wout = s.real.new_zeros((m, channels, len(bonds), n))
    elif groups is not None:
        wout = s.real.new_zeros((m, channels, groups[1], n))
    else:
        wout = torch.zeros_like(eout)

    def store(idx, ch, e, c, w):
        rank = e.shape[-1]
        eout[idx, ch, :rank] = e
        if coefficients is not None:
            # A LAPACK retry can replace a rejected result with a different
            # rank. Zero the tail so every discarded column contributes zero.
            coefficients[idx, ch, :, :rank] = c
            coefficients[idx, ch, :, rank:] = 0
        if vectors:
            wout[idx, ch, :, :rank] = c
            wout[idx, ch, :, rank:] = float("nan")
            return
        if occupations is not None:
            # A LAPACK retry overwrites the failed row of weighted c_i* c_j
            # before the Fourier sum.
            f = occupations[idx, ch, :rank]
            wout[idx, ch] = (c.conj() * f[..., None, :]) @ c.mT
            return
        if bonds is None:
            wout[idx, ch, ..., :rank] = w
            return
        for p, term in enumerate(_bond_terms(c, bonds, ch, phase[idx])):
            wout[idx, ch, p, :rank] = term

    diagnostics = s.real.new_empty((m, channels, 3))
    retry = torch.ones((m, channels), dtype=torch.bool, device=device)
    used_cpu = torch.zeros_like(retry)
    used_gpu_retry = torch.zeros_like(retry)
    try:
        if tau or lowdin:
            v, u, s_cpu, s_gpu = _checked_eigh(s)
            used_cpu |= s_cpu[:, None]
            used_gpu_retry |= s_gpu[:, None]
            ok = torch.ones_like(s_cpu)
            ranks = (v > tau).sum(-1)
            if not tau and (ranks != n).any():
                raise ValueError(
                    "Full-basis Löwdin projection requires a positive-definite S"
                )
        else:
            chol, info = torch.linalg.cholesky_ex(s)
            ok = info == 0
            ranks = torch.full_like(info, n)
        for rank in ranks[ok].unique().tolist():
            if rank == 0:
                raise ValueError(
                    "No basis functions remain because no eigenvalue of the overlap matrix S exceeds tau. Lower tau."
                )
            # If all k points have the same dimension, use views of H, S, and the eigenvectors.
            idx = (
                slice(None)
                if (ok & (ranks == rank)).all()
                else torch.where(ok & (ranks == rank))[0]
            )
            projector = u[idx, :, -rank:] if tau or lowdin else None
            if projector is not None:
                x = projector / v[idx, None, -rank:].sqrt()
            else:
                eye = torch.eye(n, dtype=h.dtype, device=device)
                factor = chol[idx].mH
                x = torch.linalg.solve_triangular(
                    factor, eye.expand_as(factor), upper=True
                )
                del eye, factor
            sk = s[idx]
            for ch in range(channels):
                hk = h[idx, ch]
                reduced = x.mH @ hk @ x
                if tau or lowdin:
                    e, y, h_cpu, h_gpu = _checked_eigh(reduced)
                    used_cpu[idx, ch] |= h_cpu
                    used_gpu_retry[idx, ch] |= h_gpu
                    del reduced
                else:
                    e, y = torch.linalg.eigh(reduced)
                c = x @ y
                orthogonal = projector @ y if lowdin and groups is not None else None
                del y
                r, p, o, w = _errors(
                    hk, sk, e, c, projector if tau else None, groups, orthogonal
                )
                del orthogonal
                good = torch.isfinite(r) & (p < TOL) & (o < TOL)
                if not (tau or lowdin):
                    # Solve the Cholesky-reduced standard problem again with LAPACK and check
                    # against the original H and S.
                    used_cpu[idx, ch] |= ~good
                    for row in (~good).nonzero().flatten().tolist():
                        en, un = (
                            torch.as_tensor(a, device=device)
                            for a in eigh(reduced[row].cpu().numpy(), driver="evd")
                        )
                        c[row] = x[row] @ un
                        rn, pn, on, wn = _errors(
                            hk[row], sk[row], en, c[row], None, groups, None
                        )
                        e[row], w[row], r[row], p[row], o[row] = en, wn, rn, pn, on
                        good[row] = (pn < TOL) & (on < TOL)
                    del reduced
                store(idx, ch, e, c, w)
                del c
                diagnostics[idx, ch] = torch.stack((r, p, o), dim=-1)
                retry[idx, ch] = ~good
    except torch.linalg.LinAlgError:
        # If the batch call fails, send only the unverified matrices to LAPACK.
        pass

    for i, j in retry.nonzero().tolist():
        e, c, projector = _cpu_pair(h[i, j], s[i], tau)
        orthogonal = None
        if lowdin and groups is not None:
            v, u, _, _ = _checked_eigh(s[i])
            orthogonal = u @ (v.clamp_min(0).sqrt()[:, None] * (u.mH @ c))
        r, p, o, w = _errors(h[i, j], s[i], e, c, projector, groups, orthogonal)
        # Residuals along directions removed by basis reduction can be physically nonzero.
        if not (torch.isfinite(r) & (p < TOL) & (o < TOL)):
            raise ValueError(
                "The generalized eigenproblem failed the accuracy checks even after recomputation "
                f"on the CPU (residual {r}, projected residual {p}, S-orthogonality error {o}). "
                "Check the Hamiltonian H, the overlap matrix S, and the basis reduction threshold tau."
            )
        eout[i, j].fill_(float("nan"))
        wout[i, j].zero_()
        store(i, j, e, c, w)
        diagnostics[i, j] = torch.stack((r, p, o))
    return eout * HARTREE_EV, wout, diagnostics, retry | used_cpu, used_gpu_retry


def _gap_mu(levels, valid, weights, electrons, kt):
    def residual(mu):
        return (
            np.einsum("skn,k->", expit((mu - levels) / kt) * valid, weights) - electrons
        )

    margin = max(2.0, 64 * kt)
    retained = levels[valid]
    return brentq(
        residual, retained.min() - margin, retained.max() + margin, xtol=1e-12
    )
