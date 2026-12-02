"""A flashier-style EBMF engine on PyTorch.

``Flash`` reimplements the fitting algorithms of the R package flashier
(Willwerscheid et al.): greedy addition of factors, backfitting with
extrapolation, the null check, fixed factors and intercepts. It uses the same
variational objective (ELBO) and bookkeeping, so fits can be compared with
flashier directly. Two additions serve stacked data sets (e.g. several cell
lines in one matrix): a residual variance per (row group, column)
(``var_type="group_column"``) and priors fitted separately per row group
(:class:`~cebmf_torch.flash.ebnm.GroupPrior`).

Model::

    Y = sum_k l_k f_k' + E,   E_ij ~ N(0, 1 / tau_ij),
    l_k ~ g_l^(k),  f_k ~ g_f^(k)  (priors estimated by empirical Bayes)

Implementation notes
--------------------
The engine keeps the data ``Y`` (NaN replaced by 0), the observed mask ``Z``
and the residual ``R = Z * (Y - L F')``. A factor update changes ``R`` by a
rank-one term (O(NP)); sums of squared residuals per noise cell are reduced
block by block. The variance part of E[R^2] is kept per factor, so a factor
update costs O(NP) regardless of the number of factors.
"""

from __future__ import annotations

import math
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .ebnm import EBNM, GroupPrior, get_prior, subset_prior
from .mask import ColumnMask
from .noise import Noise

_LOG_2PI = math.log(2.0 * math.pi)
_DBL_EPS = float(np.finfo(np.float64).eps)


@dataclass
class FlashResult:
    """Summary of a fit (the analogue of a flashier ``flash`` object).

    Matrices are on the CPU as float64 numpy arrays; factors are columns.
    """

    n_factors: int
    elbo: float
    L_pm: np.ndarray
    F_pm: np.ndarray
    L_psd: np.ndarray
    F_psd: np.ndarray
    L_lfsr: np.ndarray | None
    F_lfsr: np.ndarray | None
    pve: np.ndarray
    residuals_sd: np.ndarray | tuple[np.ndarray, np.ndarray] | None
    fitted_g: list
    fixed: list
    history: list = field(default_factory=list)
    #: Noisy variance: estimated SD added to S, per cell of ``var_type`` (sqrt(sigma^2_c)).
    extra_sd: np.ndarray | None = None

    def fitted(self) -> np.ndarray:
        """Posterior mean of the low-rank part, L F'."""
        return self.L_pm @ self.F_pm.T


def _as_tensor(x, dtype, device) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(dtype=dtype, device=device)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def _nm_loglik(x: Tensor, s: Tensor, m: Tensor, m2: Tensor) -> Tensor:
    """E_q log N(x | theta, s^2), summed over entries with finite positive s (float64)."""
    x, s, m, m2 = (t.to(torch.float64) for t in (x, s, m, m2))
    ok = torch.isfinite(s) & (s > 0)
    if not bool(ok.all()):
        x, s, m, m2 = x[ok], s[ok], m[ok], m2[ok]
    s2 = s.square()
    return -0.5 * (torch.log(2 * math.pi * s2) + (m2 - 2 * x * m + x.square()) / s2).sum()


class Flash:
    """Empirical Bayes matrix factorization with flashier's algorithms.

    Parameters
    ----------
    data : array-like or Tensor
        N x P data matrix; NaN entries are missing.
    S : float, array-like or None
        Known standard errors (scalar, (N,), (P,) or (N, P)). With
        ``var_type=None`` the noise is fixed at ``S``. With an estimated
        ``var_type`` as well, as in flashier: if ``S`` is a scalar or a vector
        along the dimension of ``var_type`` (rows for 1, columns for 2), the
        estimated SDs are bounded below by ``S``; otherwise (an N x P matrix, or a
        vector along the other dimension) the variance of entry (i, j) is
        ``S_ij^2 + sigma^2_c`` with ``sigma^2_c`` estimated per cell of
        ``var_type`` ("noisy" variance). Not available with Kronecker variance.
    var_type : int, str or None
        0 / ``"constant"``, 1 / ``"row"``, 2 / ``"column"`` (flashier codes),
        ``(1, 2)`` / ``"kronecker"`` (tau_ij = tau1_i tau2_j, flashier
        ``var_type = c(1, 2)``), ``"group_column"`` (one variance per (row
        group, column); needs ``row_groups``), or None when ``S`` is given.
    row_groups : array-like or None
        (N,) labels of row groups (any hashable values). Used by
        ``var_type="group_column"`` and by :meth:`add_intercept`.
    dtype : torch.dtype
        float64 (default; the ELBO sums ~NP terms) or float32.
    device : str, torch.device or None
        Defaults to CUDA when available, else the CPU with a warning. Pass
        ``"cuda"`` explicitly in GPU jobs so that a missing GPU is an error.
    block_elems : int
        Maximum entries per row block in N x P reductions (bounds temporaries).
    cache_mask : bool
        Keep the observed-entry mask as a float N x P matrix (default; only for row blocks
        without a column structure, see ``structured_mask``). This costs one more N x P array but
        avoids converting the boolean mask block by block every time it
        enters a product (about a quarter of the GPU time of a greedy iteration otherwise).
    structured_mask : bool
        Use the column structure of the observed-entry mask where a row block has one (default):
        when the rows of a block share their missing columns apart from at most 1% of the
        block's entries (e.g. the genes not expressed in one cell line, plus each construct's
        own target gene), products with the mask and masked rank updates use the column
        pattern and the list of exceptions instead of an N x P mask (see
        :class:`~cebmf_torch.flash.mask.ColumnMask`); no float mask is kept for such blocks.
        Results are the same up to rounding.
    cache_precision : bool
        Noisy variance (known S plus an estimated variance) only: keep the precisions
        1 / (S^2 + sigma^2) as an N x P matrix between updates of sigma^2 (default), instead of
        recomputing them block by block for every factor side. Costs one more N x P array; on
        a GPU, the cache is turned off with a warning when that array would not fit (with
        headroom) when it is first needed.
    ebnm_device : str, torch.device or None
        Device for the prior (EBNM) fits; default: ``device``. Each fit works on
        one vector of length N or P with many small operations, so for short
        vectors the CPU can be faster than the GPU (fewer kernel launches).
    verbose : int
        0 silent, 1 progress per factor and every ``progress_every`` seconds in
        backfits, 2 every iteration.
    progress_every : float
        Seconds between backfit progress lines at ``verbose=1``.
    """

    # ------------------------------------------------------------------ setup
    def __init__(
        self,
        data,
        S=None,
        var_type: int | str | tuple | list | None = 0,
        row_groups=None,
        dtype: torch.dtype = torch.float64,
        device=None,
        block_elems: int = 2**26,
        cache_mask: bool = True,
        cache_precision: bool = True,
        structured_mask: bool = True,
        ebnm_device=None,
        verbose: int = 1,
        progress_every: float = 60.0,
    ):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            else:
                # Silent CPU fallback can waste a GPU allocation (e.g. a torch build for a newer
                # CUDA than the driver supports); say so. Pass device="cuda" to fail instead.
                warnings.warn(
                    "No usable GPU found (torch.cuda.is_available() is False); running on the CPU. "
                    'Pass device="cuda" to make a missing GPU an error.',
                    stacklevel=2,
                )
                device = "cpu"
        self.device = torch.device(device)
        self.ebnm_device = self.device if ebnm_device is None else torch.device(ebnm_device)
        self.dtype = dtype
        self.verbose = verbose
        self.progress_every = progress_every

        Y = _as_tensor(data, dtype, self.device)
        if Y.ndim != 2:
            raise ValueError("data must be a matrix")
        self.N, self.P = Y.shape
        Z = torch.isfinite(Y)

        # Row groups: map labels to 0..G-1 (order of first appearance).
        self.group_labels = None
        self.row_groups = None
        if row_groups is not None:
            labels = np.asarray(row_groups)
            if labels.shape != (self.N,):
                raise ValueError(f"row_groups must have length {self.N}")
            uniq, inv = np.unique(labels, return_inverse=True)
            self.group_labels = list(uniq)
            self.row_groups = torch.as_tensor(inv, device=self.device).long()

        # Noise structure.
        if isinstance(var_type, (list, tuple, np.ndarray)):
            if sorted(int(v) for v in var_type) != [1, 2]:
                raise ValueError("the only multi-dimensional var_type is (1, 2) (Kronecker)")
            vt = "kronecker"
        else:
            vt = {0: "constant", 1: "row", 2: "column"}.get(var_type, var_type)
        if vt is not None and vt not in ("constant", "row", "column", "group_column", "kronecker"):
            raise ValueError(
                "var_type must be 0, 1, 2, (1, 2), 'constant', 'row', 'column', 'kronecker' or 'group_column'"
            )
        if S is not None and vt is not None:
            if vt == "kronecker":
                raise NotImplementedError("S together with Kronecker variance is not implemented")
            S_t = _as_tensor(S, dtype, self.device)
            if S_t.ndim == 0:
                S_dim = "constant"
            elif S_t.ndim == 1 and S_t.numel() == self.N and S_t.numel() != self.P:
                S_dim = "row"
            elif S_t.ndim == 1 and S_t.numel() == self.P and S_t.numel() != self.N:
                S_dim = "column"
            elif S_t.shape == (self.N, self.P):
                S_dim = None
            else:
                raise ValueError("S must be a scalar, a vector of length N or P, or an N x P matrix")
            if S_dim is not None and not bool((torch.isfinite(S_t) & (S_t > 0)).all()):
                raise ValueError("S must be finite and positive")
            if S_dim == "constant" or S_dim == vt:
                # flashier: tau = pmin(1 / S^2, estimated tau), i.e. SD >= S.
                self.noise = Noise(
                    vt,
                    self.N,
                    self.P,
                    estimate=True,
                    dtype=dtype,
                    device=self.device,
                    row_groups=self.row_groups,
                    tau_max=1.0 / S_t.square(),
                )
            else:
                if S_dim == "row":
                    S_t = S_t[:, None].expand(self.N, self.P)
                elif S_dim == "column":
                    S_t = S_t[None, :].expand(self.N, self.P)
                bad = ~(torch.isfinite(S_t) & (S_t > 0))
                if bool((bad & Z).any()):
                    warnings.warn("Entries with non-finite or non-positive S are treated as missing.", stacklevel=2)
                Z = Z & ~bad
                del bad
                # One N x P temporary: S_t may be the caller's tensor, so it is not changed in place.
                S2 = S_t.square().masked_fill_(~Z, math.inf)
                del S_t
                self.noise = Noise(
                    "noisy",
                    self.N,
                    self.P,
                    estimate=True,
                    dtype=dtype,
                    device=self.device,
                    row_groups=self.row_groups,
                    base=vt,
                    S2=S2.contiguous(),
                )
        elif S is not None:
            S_t = _as_tensor(S, dtype, self.device)
            if S_t.ndim == 0:
                kind, tau = "constant", 1.0 / S_t.square()
            elif S_t.ndim == 1 and S_t.numel() == self.N and S_t.numel() != self.P:
                kind, tau = "row", 1.0 / S_t.square()
            elif S_t.ndim == 1 and S_t.numel() == self.P and S_t.numel() != self.N:
                kind, tau = "column", 1.0 / S_t.square()
            elif S_t.shape == (self.N, self.P):
                kind = "full"
                bad = ~(torch.isfinite(S_t) & (S_t > 0))
                if bool((bad & Z).any()):
                    warnings.warn("Entries with non-finite or non-positive S are treated as missing.", stacklevel=2)
                Z = Z & ~bad
                del bad
                tau = S_t.square().reciprocal_().masked_fill_(~Z, 0.0)
            else:
                raise ValueError("S must be a scalar, a vector of length N or P, or an N x P matrix")
            del S_t
            self.noise = Noise(kind, self.N, self.P, estimate=False, dtype=dtype, device=self.device, tau=tau)
            del tau  # Noise keeps its own copy
        else:
            if vt is None:
                raise ValueError("var_type=None needs S")
            self.noise = Noise(
                vt, self.N, self.P, estimate=True, dtype=dtype, device=self.device, row_groups=self.row_groups
            )

        self.Y = Y.masked_fill(~Z, 0.0)
        self.Z = Z
        self.any_missing = not bool(Z.all())
        del Y

        self.block_elems = block_elems
        br = max(1, min(self.N, block_elems // max(self.P, 1)))
        self.blocks = [(r0, min(r0 + br, self.N)) for r0 in range(0, self.N, br)]
        if self.noise.cells == "group_column":
            # Rows sorted by group (e.g. stacked cell lines): split blocks at group boundaries, so
            # that per-(group, column) quantities of a block are one broadcast row.
            g = self.row_groups.cpu().numpy()
            starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
            if len(starts) == int(g.max()) + 1:
                ends = np.r_[starts[1:], self.N]
                self.blocks = [
                    (r0, min(r0 + br, int(e))) for s0, e in zip(starts, ends, strict=True) for r0 in range(s0, e, br)
                ]
            self.noise.set_blocks(self.blocks)
        # Per block: a ColumnMask (structured mask), a float copy of the mask (cache_mask) or None.
        self.mask_blocks: dict[tuple[int, int], ColumnMask | Tensor | None] = {}
        for r0, r1 in self.blocks:
            m = None
            if structured_mask and self.noise.kind != "full":
                m = ColumnMask.detect(Z[r0:r1], dtype)
            if m is None and cache_mask:
                m = Z[r0:r1].to(dtype)
            self.mask_blocks[(r0, r1)] = m

        # Factor state.
        self.K = 0
        self.L = torch.zeros(self.N, 0, dtype=dtype, device=self.device)
        self.F = torch.zeros(self.P, 0, dtype=dtype, device=self.device)
        self.L2 = self.L.clone()
        self.F2 = self.F.clone()
        self.KL = torch.zeros(0, 2, dtype=torch.float64, device=self.device)
        self.V = torch.zeros((0, *self.noise.stat_shape), dtype=torch.float64, device=self.device)
        self.g: list[list[Any]] = []
        self.ebnm: list[list[EBNM]] = []
        self.is_zero: list[bool] = []
        self.is_valid: list[bool] = []
        self.fix: list[tuple[int, Tensor] | None] = []  # (dim, fixed mask) or None
        self.history: list[dict] = []
        self.checkpoint_extra: dict = {}

        self.R = self.Y.clone()
        # Kronecker and noisy noise need E[R^2] entry by entry: they keep
        # W = sum_k Z * (E[l_k^2] E[f_k^2]' - E[l_k]^2 E[f_k]^2') (N x P) and the moments each factor
        # last contributed to it (W_rec: l2, l^2, f2, f^2).
        self.kron = self.noise.kind == "kronecker"
        self.noisy = self.noise.kind == "noisy"
        self.track_W = self.kron or self.noisy
        self._noisy_scale = None  # mean S^2 per cell (noisy noise; computed once)
        # Noisy noise: precisions 1 / (S2 + sigma^2) (N x P), valid for the tau tensor _T_ref at
        # version _T_ver (see _Tb).
        self.cache_precision = cache_precision and self.noisy
        self.T: Tensor | None = None
        self._T_ref: Tensor | None = None
        self._T_ver = -1
        self.W = torch.zeros_like(self.Y) if self.track_W else None
        self.W_rec = [self.L.clone(), self.L.clone(), self.F.clone(), self.F.clone()]
        self.R2 = self.noise.zeros_stat()  # sum of R^2 per cell (tau-weighted for 'full')

        counts = torch.zeros(self.noise.count_shape, dtype=torch.float64, device=self.device)
        log_tau = None
        for r0, r1 in self.blocks:
            self.noise.add_counts(counts, self.Z[r0:r1].to(dtype), r0, r1)
        if self.noise.kind == "full":
            log_tau = torch.where(self.Z, torch.log(torch.where(self.Z, self.noise.tau, 1.0)), 0.0).sum(
                dtype=torch.float64
            )
        self.noise.set_counts(counts, log_tau)
        if self.noise.cells == "group_column" and bool((counts.sum(1) == 0).any()):
            raise ValueError("a row group has no observed entries")

        # flashier's default convergence tolerance (flash_init).
        self.tol = math.sqrt(_DBL_EPS) * self.N * self.P
        self._refresh_R2()
        self._update_tau_and_obj()

    # ----------------------------------------------------------- small helpers
    def _log(self, level: int, msg: str) -> None:
        if self.verbose >= level:
            print(msg, flush=True)

    def _Zb(self, r0: int, r1: int) -> Tensor | ColumnMask:
        """The observed-entry mask of the block r0:r1, as floats or as a ColumnMask (both
        support ``Zb @ X`` and ``Zb.T @ U``)."""
        m = self.mask_blocks.get((r0, r1))
        return self.Z[r0:r1].to(self.dtype) if m is None else m

    @property
    def n_structured_blocks(self) -> int:
        """Number of row blocks whose mask is used through its column structure."""
        return sum(isinstance(m, ColumnMask) for m in self.mask_blocks.values())

    def _masked_addmm_(self, Mb: Tensor, r0: int, r1: int, A: Tensor, B: Tensor, alpha: float) -> None:
        """Mb += alpha * Z * (A B') for the block r0:r1 of a matrix that is 0 at missing entries
        (A: the block's n_b x m slice, B: P x m)."""
        m = self.mask_blocks.get((r0, r1))
        if isinstance(m, ColumnMask):
            m.addmm_(Mb, A, B, alpha)
        else:
            Mb.addmm_(A, B.T, alpha=alpha)
            Mb.masked_fill_(~self.Z[r0:r1], 0.0)

    def _ER2(self) -> Tensor:
        return self.R2 + (self.V.sum(0) if self.K else 0.0)

    def _refresh_R2(self) -> None:
        R2 = self.noise.zeros_stat()
        for r0, r1 in self.blocks:
            self.noise.add_sq(R2, self.R[r0:r1], r0, r1)
        self.R2 = R2

    def _recompute_R(self) -> None:
        for r0, r1 in self.blocks:
            m = self.mask_blocks.get((r0, r1))
            if isinstance(m, ColumnMask):
                m.sub_outer(self.Y[r0:r1], self.L[r0:r1], self.F, out=self.R[r0:r1])
            else:
                Rb = self.Y[r0:r1] - self.L[r0:r1] @ self.F.T
                self.R[r0:r1] = Rb.masked_fill_(~self.Z[r0:r1], 0.0)

    def _rank1_R(self, lv: Tensor, fv: Tensor, alpha: float) -> None:
        """R += alpha * Z * (lv fv')."""
        self._rank_R(lv[:, None], fv[:, None], alpha)

    def _rank_R(self, A: Tensor, B: Tensor, alpha: float) -> None:
        """R += alpha * Z * (A B') for A (N x m) and B (P x m): one pass over R."""
        for r0, r1 in self.blocks:
            self._masked_addmm_(self.R[r0:r1], r0, r1, A[r0:r1], B, alpha)

    def _alloc_precision_cache(self) -> Tensor | None:
        """Allocate the N x P precision buffer, or turn the cache off with a warning (returns None)
        when it would leave too little GPU memory: less than max(10% of the GPU, 8 row blocks) for
        temporaries and prior fits. Memory PyTorch has cached but not used counts as free."""
        nbytes = self.Y.numel() * self.Y.element_size()
        reason = None
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            headroom = max(0.1 * total, 8 * self.block_elems * self.Y.element_size())
            if nbytes + headroom > free:
                gb = 2**30
                reason = f"needs {nbytes / gb:.1f} GB plus {headroom / gb:.1f} GB headroom, {free / gb:.1f} GB free"
        if reason is None:
            try:
                return torch.empty_like(self.Y)
            except torch.cuda.OutOfMemoryError:
                reason = "out of GPU memory"
        warnings.warn(
            f"cache_precision turned off ({reason}): precisions are recomputed for each factor side, "
            "which is slower. Pass cache_precision=False to silence this warning.",
            stacklevel=3,
        )
        self.cache_precision = False
        return None

    def _Tb(self, r0: int, r1: int) -> Tensor:
        """Precisions 1 / (S2 + sigma^2) of the rows r0:r1 (noisy noise; 0 at missing entries).

        With ``cache_precision``, all of them are kept in the N x P buffer T, rebuilt whenever
        tau (sigma^2) is a different tensor, or was changed in place, since T was formed.
        """
        nz = self.noise
        if not self.cache_precision:
            return nz.block_tau(r0, r1)
        t = nz.tau
        if self._T_ref is not t or self._T_ver != t._version:
            if self.T is None:
                self.T = self._alloc_precision_cache()
                if self.T is None:
                    return nz.block_tau(r0, r1)
            for b0, b1 in self.blocks:
                torch.reciprocal(nz.S2[b0:b1] + nz.expand(t, b0, b1), out=self.T[b0:b1])
            self._T_ref, self._T_ver = t, t._version
        return self.T[r0:r1]

    def _variance_term(self, k: int) -> Tensor:
        """Per-cell sums of Z_ij Var(l_ik f_jk) = Z_ij (E[l^2] E[f^2] - E[l]^2 E[f]^2).

        For Kronecker and noisy noise, brings factor k's part of the N x P buffer W up to date
        instead.
        """
        if self.track_W:
            self._W_sync([k])
            return self.noise.zeros_stat()
        return self._variance_terms([k])[0]

    def _variance_terms(self, ks: list[int]) -> Tensor:
        """Variance terms (see _variance_term) of the factors ks, (len(ks), *stat_shape), from one
        pass over the mask: the products with [E[l^2], -E[l]^2] of all factors at once."""
        out = torch.zeros((len(ks), *self.noise.stat_shape), dtype=torch.float64, device=self.device)
        if not ks:
            return out
        idx = torch.as_tensor(ks, dtype=torch.long, device=self.device)
        l2, ll = self.L2[:, idx], self.L[:, idx].square()
        f2, ff = self.F2[:, idx], self.F[:, idx].square()
        # Factors without posterior variance (e.g. fixed intercepts) contribute nothing.
        var = ~((l2 == ll).all(0) & (f2 == ff).all(0))
        sel = torch.nonzero(var).flatten().tolist()
        if not sel:
            return out
        if len(sel) < len(ks):
            l2, ll, f2, ff = (M[:, sel] for M in (l2, ll, f2, ff))
        m = len(sel)
        A = torch.cat([l2, -ll], 1)
        B = torch.cat([f2, ff], 1)
        acc = torch.zeros((2 * m, *self.noise.stat_shape), dtype=torch.float64, device=self.device)
        for r0, r1 in self.blocks:
            self.noise.add_outer(acc, self._Zb(r0, r1), r0, r1, A[r0:r1], B)
        out[sel] = acc[:m] + acc[m:]
        return out

    def _data_loglik(self) -> Tensor:
        if self.noisy:
            return self._noisy_loglik()
        return self.noise.loglik(None if self.kron else self._ER2())

    def _update_tau_and_obj(self, update_tau: bool = True) -> None:
        if update_tau and self.noisy:
            self.obj = float(self.KL.sum() + self._noisy_estimate())
            return
        if update_tau:
            if self.kron:
                self._kron_estimate_tau()
            else:
                self.noise.update(self._ER2())
        self.obj = float(self.KL.sum() + self._data_loglik())

    # ----------------------------------------------------------- noisy noise
    def _er2_block(self, r0: int, r1: int) -> Tensor:
        """E[R^2] for the rows r0:r1 (0 at missing entries)."""
        return self.R[r0:r1].square().add_(self.W[r0:r1])

    def _noisy_estimate(self, maxiter: int = 100) -> Tensor:
        """Estimate sigma^2 per cell (flashier estimate.noisy.tau / optimize.noisy); returns the
        expected log-likelihood of the data at the estimate.

        In each cell c, sigma^2 minimises f(x) = sum_{ij in c} log(S2_ij + x) + E[R_ij^2] / (S2_ij + x)
        over [0, max(E[R^2] - S2)] (the expected log-likelihood is -(n log(2 pi) + sum_c f_c) / 2).
        If f'(0) >= 0 the estimate is 0. Otherwise f' < 0 at 0 and f' >= 0 at the upper end, and
        the root of f' in this bracket (a local minimum of f) is found for all cells at once, one
        pass over the data per step: a Newton step when it stays inside the bracket, else a
        false-position step (Illinois variant, superlinear also when the root is close to an end
        of the bracket). Cells start at the current estimate, or at the moment estimate
        mean(E[R^2] - S2) when that lies outside the bracket.

        A cell stops when the next Newton step would raise the ELBO by at most
        ``1e-3 * tol / n_cells`` (f'^2 / (4 f''), so the total error is far below the ELBO
        tolerance ``tol``), when a Newton step changes sigma^2 by at most sqrt(eps) of the data
        type times (sigma^2 + mean S^2 of the cell), or when the bracket is that narrow. The cell
        keeps the last point at which f was evaluated, so the log-likelihood comes from the same
        pass.
        """
        nz = self.noise
        shape = nz.cell_shape
        f64 = torch.float64
        dev = self.device
        n = nz.counts.clamp_min(1)
        if self._noisy_scale is None:
            s2sum = torch.zeros(shape, dtype=f64, device=dev)
            for r0, r1 in self.blocks:
                nz.add_cells(s2sum, torch.where(self.Z[r0:r1], nz.S2[r0:r1], 0.0), r0, r1)
            self._noisy_scale = s2sum / n
        scale = self._noisy_scale
        hi = torch.full(shape, -math.inf, dtype=f64, device=dev)
        d0 = torch.zeros(shape, dtype=f64, device=dev)
        f0 = torch.zeros(shape, dtype=f64, device=dev)
        esum = torch.zeros(shape, dtype=f64, device=dev)
        for r0, r1 in self.blocks:
            E, S2, obs = self._er2_block(r0, r1), nz.S2[r0:r1], self.Z[r0:r1]
            nz.max_cells(hi, E - S2, r0, r1)  # -inf at missing entries (S2 = inf)
            inv = 1.0 / S2  # 0 at missing entries
            Einv = E * inv
            nz.add_cells(d0, inv * (1.0 - Einv), r0, r1)
            nz.add_cells(f0, torch.log(S2).masked_fill_(~obs, 0.0) + Einv, r0, r1)
            nz.add_cells(esum, E, r0, r1)
        active = (hi > 0) & (d0 < 0)
        lo, flo = torch.zeros_like(hi), d0
        hi = hi.clamp_min(0.0)
        fhi = torch.full_like(hi, math.inf)  # f'(hi) >= 0; its value is not known yet
        side = torch.zeros_like(hi)  # which end the last step replaced (-1 lo, +1 hi)
        x = nz.tau.to(f64)
        x = torch.where((x > lo) & (x < hi), x, (esum / n) - scale)
        x = torch.where((x > lo) & (x < hi), x, 0.5 * hi)
        x = torch.where(active, x, torch.zeros_like(x))
        fx = f0.clone()  # f at the current point of each cell
        gain_tol = 1e-3 * self.tol / max(1, int((nz.counts > 0).sum()))
        step_tol = math.sqrt(float(torch.finfo(self.dtype).eps))
        for _ in range(maxiter):
            if not bool(active.any()):
                break
            d1 = torch.zeros(shape, dtype=f64, device=dev)
            d2 = torch.zeros_like(d1)
            fv = torch.zeros_like(d1)
            xd = x.to(self.dtype)
            for r0, r1 in self.blocks:
                E, obs = self._er2_block(r0, r1), self.Z[r0:r1]
                v = nz.S2[r0:r1] + nz.expand(xd, r0, r1)
                inv = 1.0 / v
                Einv = E * inv
                nz.add_cells(d1, inv * (1.0 - Einv), r0, r1)
                nz.add_cells(d2, inv.square() * (2.0 * Einv - 1.0), r0, r1)
                nz.add_cells(fv, torch.log(v).masked_fill_(~obs, 0.0) + Einv, r0, r1)
            fx = torch.where(active, fv, fx)
            neg = active & (d1 < 0)
            pos = active & (d1 >= 0)
            # Illinois: when the same end is replaced twice in a row, halve f' at the other end.
            fhi = torch.where(neg & (side < 0), 0.5 * fhi, fhi)
            flo = torch.where(pos & (side > 0), 0.5 * flo, flo)
            lo, flo = torch.where(neg, x, lo), torch.where(neg, d1, flo)
            hi, fhi = torch.where(pos, x, hi), torch.where(pos, d1, fhi)
            side = torch.where(neg, -1.0, torch.where(pos, 1.0, side))
            convex = d2 > 0
            gain = torch.where(convex, d1.square() / (4.0 * torch.where(convex, d2, 1.0)), math.inf)
            newton = x - d1 / torch.where(convex, d2, 1.0)
            ok = convex & (newton > lo) & (newton < hi)
            finite = torch.isfinite(fhi) & (fhi > flo)
            fp = lo - flo * (hi - lo) / torch.where(finite, fhi - flo, 1.0)
            fp_ok = finite & (fp > lo) & (fp < hi)
            xn = torch.where(ok, newton, torch.where(fp_ok, fp, 0.5 * (lo + hi)))
            tol_c = step_tol * (xn.abs() + scale)
            # Step size only counts for Newton steps: a false-position step from a far end of the
            # bracket can be tiny without being close to the root.
            done = (ok & ((gain <= gain_tol) | ((xn - x).abs() <= tol_c))) | (hi - lo <= tol_c)
            # Converged cells keep the evaluated point (whose f is known); the others move on.
            x = torch.where(active & ~done, xn, x)
            active = active & ~done
        nz.tau = x.to(self.dtype)
        n_obs = nz.counts.sum()
        return -0.5 * (n_obs * _LOG_2PI + fx.sum())

    def _noisy_loglik(self) -> Tensor:
        """-1/2 sum over observed entries of log(2 pi / tau) + tau E[R^2] (flashier calc.obj)."""
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        for r0, r1 in self.blocks:
            obs = self.Z[r0:r1]
            tau = self._Tb(r0, r1)
            terms = _LOG_2PI - torch.log(torch.where(obs, tau, 1.0)) + tau * self._er2_block(r0, r1)
            total += torch.where(obs, terms, 0.0).sum(dtype=torch.float64)
        return -0.5 * total

    # ------------------------------------------------------- Kronecker noise
    def _kron_moments(self) -> list[Tensor]:
        return [self.L2, self.L.square(), self.F2, self.F.square()]

    def _W_sync(self, ks: list[int]) -> None:
        """Update W for factors ks: add their current variance terms, remove the recorded ones."""
        cur = self._kron_moments()
        ks = [k for k in ks if not all(torch.equal(c[:, k], r[:, k]) for c, r in zip(cur, self.W_rec, strict=True))]
        if not ks:
            return
        idx = torch.as_tensor(ks, dtype=torch.long, device=self.device)
        l2n, lln, f2n, ffn = (c[:, idx] for c in cur)
        l2o, llo, f2o, ffo = (r[:, idx] for r in self.W_rec)
        A = torch.cat([l2n, -lln, -l2o, llo], 1)
        B = torch.cat([f2n, ffn, f2o, ffo], 1)
        for r0, r1 in self.blocks:
            self._masked_addmm_(self.W[r0:r1], r0, r1, A[r0:r1], B, 1.0)
        for c, r in zip(cur, self.W_rec, strict=True):
            r[:, idx] = c[:, idx]

    def _W_rebuild(self) -> None:
        """Recompute W from all factors (removes accumulated rounding error)."""
        cur = self._kron_moments()
        self.W_rec = [c.clone() for c in cur]
        A = torch.cat([cur[0], -cur[1]], 1)
        B = torch.cat([cur[2], cur[3]], 1)
        for r0, r1 in self.blocks:
            m = self.mask_blocks.get((r0, r1))
            if isinstance(m, ColumnMask):
                m.mm(A[r0:r1], B, out=self.W[r0:r1])
            else:
                self.W[r0:r1] = (A[r0:r1] @ B.T).masked_fill_(~self.Z[r0:r1], 0.0)

    def _kron_estimate_tau(self, tol: float | None = None, maxiter: int = 100) -> None:
        """flashier estimate.kronecker.tau: alternate tau1 = n_i / sum_j tau2_j E[R_ij^2] and
        tau2 = p_j / sum_i tau1_i E[R_ij^2] (R^2 floored at sqrt(eps)), warm-started at the
        current tau, until the largest change of the L2-normalised vectors, relative to the
        largest precision, is at most ``tol`` (default sqrt(eps))."""
        tol = math.sqrt(_DBL_EPS) if tol is None else tol
        floor = math.sqrt(_DBL_EPS)
        nz = self.noise
        n1, n2 = (c.to(self.dtype) for c in nz.split(nz.counts))
        t1, t2 = (t.clone() for t in nz.split())

        def er2(r0, r1):
            return self.R[r0:r1].square().clamp_min_(floor).add_(self.W[r0:r1])

        def unit(v):
            nv = v.norm()
            return v / nv if nv > 0 else v

        for _ in range(maxiter):
            o1, o2 = t1, t2
            s1 = torch.empty(self.N, dtype=self.dtype, device=self.device)
            for r0, r1 in self.blocks:
                s1[r0:r1] = er2(r0, r1) @ t2
            t1 = torch.where(n1 > 0, n1 / s1, torch.zeros_like(s1))
            s2 = torch.zeros(self.P, dtype=self.dtype, device=self.device)
            for r0, r1 in self.blocks:
                s2 += er2(r0, r1).T @ t1[r0:r1]
            t2 = torch.where(n2 > 0, n2 / s2, torch.zeros_like(s2))
            chg = max(float((unit(t1) - unit(o1)).abs().max()), float((unit(t2) - unit(o2)).abs().max()))
            if chg / max(float(t1.max()), float(t2.max())) <= tol:
                break
        nz.tau = torch.cat([t1, t2])

    def obj_valid(self) -> bool:
        return all(self.is_valid)

    # ------------------------------------------------------------ factor state
    def _append(self, lv: Tensor, fv: Tensor, ebnm_pair: list[EBNM]) -> int:
        k = self.K
        self.L = torch.cat([self.L, lv[:, None]], 1)
        self.F = torch.cat([self.F, fv[:, None]], 1)
        self.L2 = torch.cat([self.L2, lv.square()[:, None]], 1)
        self.F2 = torch.cat([self.F2, fv.square()[:, None]], 1)
        self.KL = torch.cat([self.KL, self.KL.new_zeros(1, 2)], 0)
        self.V = torch.cat([self.V, self.noise.zeros_stat()[None]], 0)
        # A new factor has l2 = l^2 and f2 = f^2, so it adds nothing to W.
        lv2, fv2 = lv.square()[:, None], fv.square()[:, None]
        self.W_rec = [torch.cat([r, v], 1) for r, v in zip(self.W_rec, (lv2, lv2, fv2, fv2), strict=True)]
        self.g.append([None, None])
        self.ebnm.append(list(ebnm_pair))
        self.is_zero.append(bool((lv == 0).all() or (fv == 0).all()))
        self.is_valid.append(False)
        self.fix.append(None)
        self.K += 1
        return k

    def _drop(self, ks: list[int]) -> None:
        keep = [k for k in range(self.K) if k not in set(ks)]
        idx = torch.as_tensor(keep, dtype=torch.long, device=self.device)
        if self.track_W:
            for M in (self.L, self.F, self.L2, self.F2):
                M[:, ks] = 0.0
            self._W_sync(list(ks))
        self.W_rec = [r[:, idx] for r in self.W_rec]
        self.L, self.F = self.L[:, idx], self.F[:, idx]
        self.L2, self.F2 = self.L2[:, idx], self.F2[:, idx]
        self.KL, self.V = self.KL[idx], self.V[idx]
        self.g = [self.g[k] for k in keep]
        self.ebnm = [self.ebnm[k] for k in keep]
        self.is_zero = [self.is_zero[k] for k in keep]
        self.is_valid = [self.is_valid[k] for k in keep]
        self.fix = [self.fix[k] for k in keep]
        self.K = len(keep)

    def _snapshot(self, k: int) -> dict:
        return {
            "k": k,
            "l": self.L[:, k].clone(),
            "f": self.F[:, k].clone(),
            "l2": self.L2[:, k].clone(),
            "f2": self.F2[:, k].clone(),
            "KL": self.KL[k].clone(),
            "V": self.V[k].clone(),
            "g": list(self.g[k]),
            "is_zero": self.is_zero[k],
            "is_valid": self.is_valid[k],
            "tau": self.noise.tau.clone(),
            "R2": self.R2.clone(),
            "obj": self.obj,
        }

    def _restore(self, snap: dict) -> None:
        k = snap["k"]
        # R += Z * (l f' - l_snap f_snap')
        self._rank_R(torch.stack([self.L[:, k], -snap["l"]], 1), torch.stack([self.F[:, k], snap["f"]], 1), 1.0)
        self.L[:, k], self.F[:, k] = snap["l"], snap["f"]
        self.L2[:, k], self.F2[:, k] = snap["l2"], snap["f2"]
        self.KL[k], self.V[k] = snap["KL"], snap["V"]
        self.g[k] = snap["g"]
        self.is_zero[k], self.is_valid[k] = snap["is_zero"], snap["is_valid"]
        self.noise.tau, self.R2, self.obj = snap["tau"], snap["R2"], snap["obj"]
        if self.track_W:
            self._W_sync([k])

    def _snapshot_all(self) -> dict:
        return {
            "L": self.L.clone(),
            "F": self.F.clone(),
            "L2": self.L2.clone(),
            "F2": self.F2.clone(),
            "KL": self.KL.clone(),
            "V": self.V.clone(),
            "g": [list(gk) for gk in self.g],
            "is_zero": list(self.is_zero),
            "is_valid": list(self.is_valid),
            "tau": self.noise.tau.clone(),
            "R2": self.R2.clone(),
            "obj": self.obj,
        }

    def _restore_all(self, snap: dict) -> None:
        self.L, self.F, self.L2, self.F2 = snap["L"], snap["F"], snap["L2"], snap["F2"]
        self.KL, self.V = snap["KL"], snap["V"]
        self.g = snap["g"]
        self.is_zero, self.is_valid = snap["is_zero"], snap["is_valid"]
        self.noise.tau, self.R2, self.obj = snap["tau"], snap["R2"], snap["obj"]
        self._recompute_R()
        if self.track_W:
            self._W_rebuild()

    # ------------------------------------------------------- one-factor update
    def _side_args(self, k: int, n: int, other_R: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Normal-means data (x, s) for side n (0 = L, 1 = F) of factor k.

        With weights tau_ij (0 at missing entries), "this" the side being updated and "other"
        the other side: denom = sum tau E[other^2] and num = sum tau (R + this other_R') E[other],
        i.e. sum tau R E[other] + E[this] sum tau E[other] other_R. Here other_R is the value of
        the other side that R currently reflects (default: its current value). It lets
        _update_factor update the F side from an R that does not yet include the new L
        (R_new + l_new f' = R_old + l_old f'), and then update R once for both sides.
        """
        nz = self.noise
        noisy = self.noisy
        if n == 0:
            this, other, other2 = self.L[:, k], self.F[:, k], self.F2[:, k]
        else:
            this, other, other2 = self.F[:, k], self.L[:, k], self.L2[:, k]
        cross = other.square() if other_R is None else other * other_R
        V = torch.stack([other2, cross], 1)
        if n == 0:
            denom = torch.empty(self.N, dtype=self.dtype, device=self.device)
            num = torch.empty_like(denom)
            for r0, r1 in self.blocks:
                Rb = self.R[r0:r1]
                if noisy:
                    T = self._Tb(r0, r1)
                    ZV = T @ V  # T is 0 at missing entries: it is its own mask
                    RV = (T * Rb) @ other
                else:
                    ZV = nz.wmatmat(self._Zb(r0, r1), r0, r1, V)
                    RV = nz.wmatvec(Rb, r0, r1, other)
                denom[r0:r1] = ZV[:, 0]
                num[r0:r1] = RV + this[r0:r1] * ZV[:, 1]
        else:
            ZV = torch.zeros(self.P, 2, dtype=self.dtype, device=self.device)
            num = torch.zeros(self.P, dtype=self.dtype, device=self.device)
            for r0, r1 in self.blocks:
                Rb = self.R[r0:r1]
                if noisy:
                    T = self._Tb(r0, r1)
                    ZV += T.T @ V[r0:r1]
                    num += (T * Rb).T @ other[r0:r1]
                else:
                    ZV += nz.wrmatmat(self._Zb(r0, r1), r0, r1, V[r0:r1])
                    num += nz.wrmatvec(Rb, r0, r1, other[r0:r1])
            denom = ZV[:, 0]
            num += this * ZV[:, 1]
        return self._nm_data(num, denom)

    @staticmethod
    def _nm_data(num: Tensor, denom: Tensor) -> tuple[Tensor, Tensor]:
        """(x, s) = (num / denom, 1 / sqrt(denom)); s = inf where denom = 0."""
        pos = denom > 0
        s2 = torch.where(pos, 1.0 / torch.where(pos, denom, torch.ones_like(denom)), torch.full_like(denom, math.inf))
        x = torch.where(pos, num * s2, torch.zeros_like(num))
        return x, s2.sqrt()

    def _free_idx(self, k: int, n: int) -> Tensor | None:
        """Indices of side n of factor k that are estimated (None = all)."""
        fx = self.fix[k]
        if fx is None or fx[0] != n:
            return None
        return torch.nonzero(~fx[1]).flatten()

    def _all_fixed(self, k: int, n: int) -> bool:
        fx = self.fix[k]
        return fx is not None and fx[0] == n and bool(fx[1].all())

    def _solve(
        self,
        k: int,
        n: int,
        warmstart: bool,
        output_lfsr: bool = False,
        fix_g: bool = False,
        other_R: Tensor | None = None,
    ):
        x, s = self._side_args(k, n, other_R)
        idx = self._free_idx(k, n)
        eb = self.ebnm[k][n]
        if idx is not None:
            x, s, eb = x[idx], s[idx], subset_prior(eb, idx)
        g_init = self.g[k][n] if (warmstart or fix_g) else None
        dev = self.ebnm_device
        xe, se = (x, s) if dev == self.device else (x.to(dev), s.to(dev))
        try:
            res = eb(xe, se, g_init=g_init, fix_g=fix_g, output_lfsr=output_lfsr)
        except Exception:
            if g_init is None or fix_g:
                raise
            res = eb(xe, se, g_init=None, output_lfsr=output_lfsr)
        if dev != self.device:
            res.mean, res.mean2 = res.mean.to(self.device), res.mean2.to(self.device)
            res.log_lik = res.log_lik.to(self.device)
            if res.lfsr is not None:
                res.lfsr = res.lfsr.to(self.device)
        return res, x, s, idx

    def _update_side(self, k: int, n: int, warmstart: bool, other_R: Tensor | None = None) -> None:
        """Update side n of factor k. R is not changed (see _update_factor); other_R is the value
        of the other side that R reflects (see _side_args)."""
        res, x, s, idx = self._solve(k, n, warmstart, other_R=other_R)
        EF, EF2 = (self.L, self.L2) if n == 0 else (self.F, self.F2)
        if idx is None:
            new, new2 = res.mean, res.mean2
        else:
            new, new2 = EF[:, k].clone(), EF2[:, k].clone()
            new[idx], new2[idx] = res.mean, res.mean2
        EF[:, k], EF2[:, k] = new, new2
        self.KL[k, n] = res.log_lik - _nm_loglik(x, s, res.mean, res.mean2)
        self.g[k][n] = res.g
        if bool((new.abs() < _DBL_EPS).all()):
            self._log(2, f"  factor {k + 1} is zero")
            self.is_zero[k] = True

    def _update_factor(self, k: int, warmstart: bool, update_tau: bool = True) -> None:
        if self.is_zero[k]:
            return
        l0, f0 = self.L[:, k].clone(), self.F[:, k].clone()  # the factor R reflects
        for n in (0, 1):
            if not self.is_zero[k] and not self._all_fixed(k, n):
                self._update_side(k, n, warmstart, other_R=l0 if n == 1 else None)
        # One pass over R for both sides: R -= Z * (l f' - l0 f0') = Z * ((l - l0) f0' + l (f - f0)').
        lv, fv = self.L[:, k], self.F[:, k]
        self._rank_R(torch.stack([lv - l0, lv], 1), torch.stack([f0, fv - f0], 1), -1.0)
        self.V[k] = self._variance_term(k)
        if update_tau:
            self._refresh_R2()
            self._update_tau_and_obj()
        self.is_valid[k] = True

    # ------------------------------------------------------------- initialisation
    def _resolve_ebnm(self, ebnm) -> list[EBNM]:
        if isinstance(ebnm, (list, tuple)):
            if len(ebnm) != 2:
                raise ValueError("ebnm must be one prior or a pair (loadings prior, factors prior)")
            return [get_prior(ebnm[0]), get_prior(ebnm[1])]
        e = get_prior(ebnm)
        return [e, e]

    def _greedy_init(self, signs: list[int], tol: float | None = None, maxiter: int = 100, seed: int = 666):
        """flashier's flash_greedy_init_default: rank-one alternating LS on the residual."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        dims = (self.N, self.P)
        tol = 1.0 / max(dims) if tol is None else tol
        EF = [
            torch.randn(d, generator=gen, dtype=torch.float64).to(self.dtype).to(self.device) / math.sqrt(d)
            for d in dims
        ]
        for n in (0, 1):
            if signs[n] == 1:
                EF[n] = EF[n].abs()
            elif signs[n] == -1:
                EF[n] = -EF[n].abs()
        order = [n for n in (0, 1) if signs[n] == 0] + [n for n in (0, 1) if signs[n] != 0]

        def normalize(v):
            nv = v.norm()
            return v / nv if nv > 0 else v

        for _ in range(maxiter):
            old = [normalize(e).clone() for e in EF]
            for n in order:
                if n == 0:
                    num = torch.empty(self.N, dtype=self.dtype, device=self.device)
                    den = torch.empty_like(num)
                    fv = EF[1]
                    for r0, r1 in self.blocks:
                        num[r0:r1] = self.R[r0:r1] @ fv
                        den[r0:r1] = self._Zb(r0, r1) @ fv.square()
                else:
                    num = torch.zeros(self.P, dtype=self.dtype, device=self.device)
                    den = torch.zeros_like(num)
                    lv = EF[0]
                    for r0, r1 in self.blocks:
                        num += self.R[r0:r1].T @ lv[r0:r1]
                        den += self._Zb(r0, r1).T @ lv[r0:r1].square()
                ok = den > 0
                new = torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(num))
                if signs[n] == 1:
                    new = new.clamp_min(0)
                elif signs[n] == -1:
                    new = new.clamp_max(0)
                EF[n] = new
            chg = max(float((normalize(e) - o).abs().max()) for e, o in zip(EF, old, strict=True))
            if chg <= tol:
                break
        norms = [float(e.norm()) for e in EF]
        if all(nv > 0 for nv in norms):
            scale = math.sqrt(norms[0] * norms[1])
            EF = [e / nv * scale for e, nv in zip(EF, norms, strict=True)]
        else:
            warnings.warn("The initialization failed to find a non-zero factor.", stacklevel=3)
            EF = [torch.zeros_like(e) for e in EF]
        return EF

    # ================================================================== API
    def greedy(
        self,
        Kmax: int = 1,
        ebnm="point_normal",
        maxiter: int = 500,
        tol: float | None = None,
        warmstart: bool = False,
        init_seed: int = 666,
        checkpoint: str | None = None,
        checkpoint_every: float = 600.0,
    ) -> Flash:
        """Add up to ``Kmax`` factors one at a time (flashier ``flash_greedy``).

        With ``checkpoint`` (a file path), the fit is saved with :meth:`save` at most every
        ``checkpoint_every`` seconds after a factor is added, and when greedy addition ends
        (``extra = {"stage": "greedy" | "greedy_done"}``); resume with :meth:`load`.
        """
        tol = self.tol if tol is None else tol
        last_save = time.perf_counter()
        pair = self._resolve_ebnm(ebnm)
        signs = [pair[0].sign, pair[1].sign]
        added = 0
        t0 = time.perf_counter()
        while added < Kmax:
            t_factor = time.perf_counter()
            prev_obj, prev_valid = self.obj, self.obj_valid()
            snap_tau, snap_R2 = self.noise.tau.clone(), self.R2.clone()
            l0, f0 = self._greedy_init(signs, seed=init_seed)
            k = self._append(l0, f0, pair)
            self._rank1_R(l0, f0, -1.0)
            self._refresh_R2()
            self._update_tau_and_obj()
            it, conv = 0, math.inf
            while conv > tol and it < maxiter and not self.is_zero[k]:
                it += 1
                snap = self._snapshot(k)
                self._update_factor(k, warmstart=warmstart)
                diff = self.obj - snap["obj"]
                if snap["is_valid"] and diff < 0:
                    self._log(2, f"  objective decreased by {diff:.3g}; keeping the previous iterate")
                    self._restore(snap)
                    break
                conv = diff if snap["is_valid"] else math.inf
                self._log(2, f"  factor {k + 1} iter {it}: ELBO {self.obj:.6f} (diff {conv:.3g})")
            accepted = (not self.is_zero[k]) and (self.obj > prev_obj + tol or not prev_valid)
            if accepted:
                added += 1
                secs = time.perf_counter() - t_factor
                self._log(1, f"factor {k + 1} added after {it} iterations ({secs:.1f} s): ELBO {self.obj:.4f}")
                self.history.append(
                    {"step": "greedy", "k": k + 1, "iterations": it, "elbo": self.obj, "seconds": secs}
                )
                if checkpoint and time.perf_counter() - last_save >= checkpoint_every:
                    self.save(checkpoint, extra={"stage": "greedy"})
                    last_save = time.perf_counter()
            else:
                self._rank1_R(self.L[:, k], self.F[:, k], 1.0)
                self._drop([k])
                self.noise.tau, self.R2, self.obj = snap_tau, snap_R2, prev_obj
                self._log(1, f"factor {k + 1} did not increase the ELBO; greedy addition stops")
                break
        self._log(1, f"greedy: {added} factors added in {time.perf_counter() - t0:.1f} s")
        if checkpoint:
            self.save(checkpoint, extra={"stage": "greedy_done"})
        return self

    def backfit(
        self,
        kset=None,
        extrapolate: bool = True,
        warmstart: bool = True,
        maxiter: int = 500,
        tol: float | None = None,
        checkpoint: str | None = None,
        checkpoint_every: float = 600.0,
    ) -> Flash:
        """Refit factors in turn until the ELBO converges (flashier ``flash_backfit``).

        With ``checkpoint``, the fit is saved at most every ``checkpoint_every`` seconds
        (``extra = {"stage": "backfit", "iteration": it}``) and at the end
        (``{"stage": "backfit_done"}``). A resumed backfit restarts the extrapolation
        step size, which only affects speed.
        """
        tol = self.tol if tol is None else tol
        if self.K == 0:
            return self
        kset = list(range(self.K)) if kset is None else list(kset)
        t0 = time.perf_counter()
        last = [t0]
        start_obj = self.obj
        it = 0

        last_save = [t0]

        def progress(msg: str) -> None:
            now = time.perf_counter()
            if self.verbose >= 2 or (self.verbose >= 1 and now - last[0] >= self.progress_every):
                print(f"backfit iter {it} ({now - t0:.0f} s): ELBO {self.obj:.6f}, {msg}", flush=True)
                last[0] = now
            if checkpoint and now - last_save[0] >= checkpoint_every:
                self.save(checkpoint, extra={"stage": "backfit", "iteration": it})
                last_save[0] = time.perf_counter()

        self._log(1, f"backfit: {len(kset)} factors, tol {tol:.3g}, maxiter {maxiter}")
        if not extrapolate:
            conv = dict.fromkeys(kset, math.inf)
            while it < maxiter and max(conv.values()) > tol:
                it += 1
                for k in kset:
                    if self.is_zero[k]:
                        conv[k] = 0.0
                        continue
                    snap = self._snapshot(k)
                    valid_before = self.obj_valid()
                    self._update_factor(k, warmstart=warmstart)
                    if self.obj > snap["obj"] or not valid_before:
                        conv[k] = self.obj - snap["obj"] if valid_before else math.inf
                    else:
                        self._log(2, f"  factor {k + 1}: ELBO decreased by {self.obj - snap['obj']:.3g}; reverted")
                        self._restore(snap)
                        conv[k] = 0.0
                progress(f"max change {max(conv.values()):.3g}")
        else:
            beta, b_inc, b_dec, b_max = 0.5 / 1.2, 1.2, 0.5, 2.0
            old = self._snapshot_all()
            conv = math.inf
            while it < maxiter and conv > tol:
                it += 1
                cur = self._snapshot_all()
                cur_valid = self.obj_valid()
                self._extrapolate(old, beta)
                self._update_kset(kset, warmstart)
                if self.obj - cur["obj"] < tol:
                    self._restore_all(cur)
                    self._update_kset(kset, warmstart)
                    beta *= b_dec
                else:
                    beta = min(beta * b_inc, b_max)
                old = cur
                conv = self.obj - cur["obj"] if (cur_valid and self.obj_valid()) else math.inf
                progress(f"change {conv:.3g} (tol {tol:.3g}), beta {beta:.3g}")
        secs = time.perf_counter() - t0
        self._log(1, f"backfit: {it} iterations, ELBO {self.obj:.4f} ({self.obj - start_obj:+.4g}), {secs:.1f} s")
        if it == maxiter:
            self._log(1, f"backfit: reached maxiter = {maxiter} before converging")
        self.history.append({"step": "backfit", "iterations": it, "elbo": self.obj, "seconds": secs})
        if checkpoint:
            self.save(checkpoint, extra={"stage": "backfit_done", "iteration": it})
        return self

    def _update_kset(self, kset: list[int], warmstart: bool) -> None:
        for k in kset:
            if not self.is_zero[k]:
                self._update_factor(k, warmstart=warmstart, update_tau=False)
        self._refresh_R2()
        self._update_tau_and_obj()

    def _extrapolate(self, old: dict, beta: float) -> None:
        """Move L, F, their second moments and tau along the last step (flashier extrapolate.f)."""
        skip = torch.as_tensor(self.is_zero, device=self.device)

        def ext(new, prev):
            out = new + beta * (new - prev)
            if bool(skip.any()):
                out[:, skip] = new[:, skip]
            return out

        L, F = ext(self.L, old["L"]), ext(self.F, old["F"])
        L2 = torch.maximum(ext(self.L2, old["L2"]), L.square() + 1e-10)
        F2 = torch.maximum(ext(self.F2, old["F2"]), F.square() + 1e-10)
        # Fixed entries keep their values.
        for k, fx in enumerate(self.fix):
            if fx is None:
                continue
            n, mask = fx
            if n == 0:
                L[mask, k], L2[mask, k] = self.L[mask, k], self.L2[mask, k]
            else:
                F[mask, k], F2[mask, k] = self.F[mask, k], self.F2[mask, k]
        self.L, self.F, self.L2, self.F2 = L, F, L2, F2
        if self.noise.estimate:
            t = self.noise.tau
            # Precisions stay positive; noisy noise extrapolates its estimated variances (>= 0).
            self.noise.tau = (t + beta * (t - old["tau"])).clamp_min(0.0 if self.noisy else 1e-10)
        self._recompute_R()
        if self.track_W:
            self._W_rebuild()
        else:
            self.V = self._variance_terms(list(range(self.K)))
        self._refresh_R2()

    def nullcheck(self, kset=None, remove: bool = True, tol: float | None = None) -> Flash:
        """Zero out factors that do not improve the ELBO (flashier ``flash_nullcheck``)."""
        tol = self.tol if tol is None else tol
        kset = list(range(self.K)) if kset is None else list(kset)
        n_removed = 0
        for k in kset:
            if not self.is_valid[k] or self.is_zero[k]:
                continue
            snap = self._snapshot(k)
            self._set_zero(k)
            if self.obj - snap["obj"] >= -tol:
                n_removed += 1
                self._log(1, f"nullcheck: factor {k + 1} removed (ELBO change {self.obj - snap['obj']:.3g})")
            else:
                self._restore(snap)
        if remove:
            zero = [k for k in range(self.K) if self.is_zero[k]]
            if zero:
                for k in zero:
                    self._rank1_R(self.L[:, k], self.F[:, k], 1.0)
                self._drop(zero)
                self._refresh_R2()
                self._update_tau_and_obj()
        self.history.append({"step": "nullcheck", "removed": n_removed, "elbo": self.obj})
        return self

    def _set_zero(self, k: int) -> None:
        self._rank1_R(self.L[:, k], self.F[:, k], 1.0)
        for M in (self.L, self.F, self.L2, self.F2):
            M[:, k] = 0.0
        self.KL[k] = 0.0
        self.V[k] = 0.0
        if self.track_W:
            self._W_sync([k])
        self.g[k] = [None, None]
        self.is_zero[k] = True
        self._refresh_R2()
        self._update_tau_and_obj()

    def factors_init(self, L, F, ebnm="point_normal") -> list[int]:
        """Add factors with given initial values (flashier ``flash_factors_init``).

        Returns the indices of the new factors. Their ELBO is not valid until
        they have been updated (e.g. by :meth:`backfit`).
        """
        L = _as_tensor(L, self.dtype, self.device)
        F = _as_tensor(F, self.dtype, self.device)
        if L.ndim == 1:
            L, F = L[:, None], F[:, None]
        if L.shape[0] != self.N or F.shape[0] != self.P or L.shape[1] != F.shape[1]:
            raise ValueError("L must be N x m and F must be P x m")
        pair = self._resolve_ebnm(ebnm)
        new = []
        for j in range(L.shape[1]):
            k = self._append(L[:, j], F[:, j], pair)
            self.is_zero[k] = False
            new.append(k)
        self._recompute_R()
        self._refresh_R2()
        self._update_tau_and_obj()
        return new

    def factors_fix(self, kset, which_dim: str = "loadings", fixed_idx=None) -> Flash:
        """Fix the loadings (L) or factors (F) of factors ``kset`` (flashier ``flash_factors_fix``).

        ``fixed_idx`` selects the fixed entries (boolean vector or index list);
        default all.
        """
        n = {"loadings": 0, "factors": 1}[which_dim]
        dim = self.N if n == 0 else self.P
        for k in kset:
            if fixed_idx is None:
                mask = torch.ones(dim, dtype=torch.bool, device=self.device)
            else:
                fi = torch.as_tensor(np.asarray(fixed_idx), device=self.device)
                if fi.dtype == torch.bool:
                    mask = fi.clone()
                else:
                    mask = torch.zeros(dim, dtype=torch.bool, device=self.device)
                    mask[fi.long()] = True
            if self.fix[k] is not None and self.fix[k][0] != n:
                raise ValueError("a factor can only have fixed entries along one dimension")
            self.fix[k] = (n, mask)
            # Fixed entries have no posterior variance.
            if n == 0:
                self.L2[mask, k] = self.L[mask, k].square()
            else:
                self.F2[mask, k] = self.F[mask, k].square()
            self.V[k] = self._variance_term(k)
        return self

    def add_intercept(self, groups: bool = False, ebnm="normal", backfit: bool = True) -> list[int]:
        """Add a fixed intercept (flashier ``flash_add_intercept(rowwise = TRUE)``).

        The loadings are fixed at 1 and the gene vector (F) is estimated with
        ``ebnm`` (default: normal prior). With ``groups=True`` there is one
        intercept per row group (loadings = group indicator), e.g. one control
        baseline per cell line.
        """
        if groups:
            if self.row_groups is None:
                raise ValueError("groups=True needs row_groups")
            G = int(self.row_groups.max()) + 1
            Lmat = torch.zeros(self.N, G, dtype=self.dtype, device=self.device)
            Lmat[torch.arange(self.N, device=self.device), self.row_groups] = 1.0
        else:
            Lmat = torch.ones(self.N, 1, dtype=self.dtype, device=self.device)
        Fmat = torch.zeros(self.P, Lmat.shape[1], dtype=self.dtype, device=self.device)
        for j in range(Lmat.shape[1]):
            rs = torch.zeros(self.P, dtype=self.dtype, device=self.device)
            cnt = torch.zeros_like(rs)
            for r0, r1 in self.blocks:
                w = Lmat[r0:r1, j]
                rs += self.R[r0:r1].T @ w
                cnt += self._Zb(r0, r1).T @ w
            Fmat[:, j] = torch.where(cnt > 0, rs / cnt.clamp_min(1), torch.zeros_like(rs))
        ks = self.factors_init(Lmat, Fmat, ebnm=ebnm)
        self.factors_fix(ks, "loadings")
        if backfit:
            self.backfit(kset=ks)
        return ks

    # ------------------------------------------------------------- checkpoints
    def save(self, path: str, extra: dict | None = None) -> None:
        """Save the fit (factors, priors, noise, history), not the data.

        The file holds L, F, their second moments, KL terms, fitted priors and prior
        specifications, fixed entries, flags, the noise precisions, the ELBO and the
        history (with ``torch.save``; written to a temporary file, then renamed). Restore
        with :meth:`load`, which needs the same data. ``extra`` is stored as given.
        """
        state = {
            "format": 1,
            "N": self.N,
            "P": self.P,
            "K": self.K,
            "noise_kind": self.noise.kind,
            "noise_estimate": self.noise.estimate,
            "noise_base": self.noise.base,
            "group_labels": self.group_labels,
            "L": self.L.cpu(),
            "F": self.F.cpu(),
            "L2": self.L2.cpu(),
            "F2": self.F2.cpu(),
            "KL": self.KL.cpu(),
            "V": self.V.cpu(),
            "tau": self.noise.tau.cpu(),
            "g": self.g,
            "ebnm": self.ebnm,
            "is_zero": list(self.is_zero),
            "is_valid": list(self.is_valid),
            "fix": [None if fx is None else (fx[0], fx[1].cpu()) for fx in self.fix],
            "obj": self.obj,
            "history": list(self.history),
            "extra": dict(extra or {}),
        }
        tmp = f"{path}.tmp"
        torch.save(state, tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, data, **kwargs) -> Flash:
        """Restore a fit saved with :meth:`save`.

        ``data`` and ``kwargs`` (``S``, ``var_type``, ``row_groups``, ``dtype``, ``device``,
        ...) must describe the same data as when the fit was saved; dimensions, noise
        structure and row groups are checked. The residual is rebuilt from the data and
        the restored ELBO is compared with the saved one. The saved ``extra`` dict is
        available as ``.checkpoint_extra``.
        """
        state = torch.load(path, map_location="cpu", weights_only=False)
        fl = cls(data, **kwargs)
        if (state["N"], state["P"]) != (fl.N, fl.P):
            raise ValueError(f"checkpoint is for a {state['N']} x {state['P']} matrix, data are {fl.N} x {fl.P}")
        saved = (state["noise_kind"], state["noise_estimate"], state.get("noise_base"))
        if saved != (fl.noise.kind, fl.noise.estimate, fl.noise.base):
            raise ValueError("checkpoint was saved with another noise structure")
        if state["group_labels"] is not None and list(state["group_labels"]) != list(fl.group_labels or []):
            raise ValueError("checkpoint was saved with other row groups")
        dev, dt = fl.device, fl.dtype
        fl.K = state["K"]
        fl.L, fl.F = state["L"].to(dev, dt), state["F"].to(dev, dt)
        fl.L2, fl.F2 = state["L2"].to(dev, dt), state["F2"].to(dev, dt)
        fl.KL = state["KL"].to(dev)
        fl.V = state["V"].to(dev)
        fl.noise.tau = state["tau"].to(dev, dt)
        fl.g, fl.ebnm = state["g"], state["ebnm"]
        fl.is_zero, fl.is_valid = list(state["is_zero"]), list(state["is_valid"])
        fl.fix = [None if fx is None else (fx[0], fx[1].to(dev)) for fx in state["fix"]]
        fl.history = list(state["history"])
        fl.checkpoint_extra = state["extra"]
        fl._recompute_R()
        if fl.track_W:
            fl._W_rebuild()
        fl._refresh_R2()
        fl._update_tau_and_obj(update_tau=False)
        if abs(fl.obj - state["obj"]) > 1e-6 * max(1.0, abs(state["obj"])):
            warnings.warn(
                f"restored ELBO {fl.obj:.6f} differs from the saved {state['obj']:.6f}; are the data the same?",
                stacklevel=2,
            )
        return fl

    # ----------------------------------------------------------------- output
    def result(self, lfsr: bool = True) -> FlashResult:
        """Collect posterior summaries (flashier's wrap-up)."""

        def np64(t):
            return t.detach().to("cpu", torch.float64).numpy()

        L, F = np64(self.L), np64(self.F)
        L_psd = np.sqrt(np.clip(np64(self.L2) - L**2, 0, None))
        F_psd = np.sqrt(np.clip(np64(self.F2) - F**2, 0, None))
        L_lfsr = F_lfsr = None
        if lfsr and self.K:
            L_lfsr = np.full((self.N, self.K), np.nan)
            F_lfsr = np.full((self.P, self.K), np.nan)
            for k in range(self.K):
                if self.is_zero[k]:
                    continue
                for n, out in ((0, L_lfsr), (1, F_lfsr)):
                    if self._all_fixed(k, n) or self.g[k][n] is None:
                        continue
                    res, _, _, idx = self._solve(k, n, warmstart=True, output_lfsr=True, fix_g=True)
                    vals = np64(res.lfsr)
                    if idx is None:
                        out[:, k] = vals
                    else:
                        out[np64(idx).astype(int), k] = vals
        # PVE (flashier calc.pve).
        Sk = np64(self.L2.sum(0)) * np64(self.F2.sum(0))
        Sk[np.asarray(self.is_zero, dtype=bool)] = 0.0
        if self.noise.kind == "full":
            t = self.noise.tau
            var_tau = float(torch.where(self.Z, 1.0 / torch.where(self.Z, t, 1.0), 0.0).sum(dtype=torch.float64))
        elif self.noisy:
            nz = self.noise
            var_tau = sum(
                float(
                    torch.where(self.Z[r0:r1], nz.S2[r0:r1] + nz.expand(nz.tau, r0, r1), 0.0).sum(dtype=torch.float64)
                )
                for r0, r1 in self.blocks
            )
        elif self.kron:
            v1, v2 = (torch.where(t > 0, 1.0 / torch.where(t > 0, t, 1.0), 0.0) for t in self.noise.split())
            var_tau = sum(float(v1[r0:r1] @ (self._Zb(r0, r1) @ v2)) for r0, r1 in self.blocks)
        else:
            var_tau = self.noise.var_from_tau()
        pve = Sk / (Sk.sum() + var_tau) if self.K else np.zeros(0)
        rsd = self.noise.residual_sd()
        if rsd is not None:
            rsd = tuple(np64(r) for r in rsd) if isinstance(rsd, tuple) else np64(rsd)
        fixed = []
        for fx in self.fix:
            fixed.append(None if fx is None else ("loadings" if fx[0] == 0 else "factors", np64(fx[1]).astype(bool)))
        return FlashResult(
            n_factors=self.K,
            elbo=self.obj,
            L_pm=L,
            F_pm=F,
            L_psd=L_psd,
            F_psd=F_psd,
            L_lfsr=L_lfsr,
            F_lfsr=F_lfsr,
            pve=pve,
            residuals_sd=rsd,
            extra_sd=np64(self.noise.tau.clamp_min(0).sqrt()) if self.noisy else None,
            fitted_g=[list(gk) for gk in self.g],
            fixed=fixed,
            history=list(self.history),
        )


def flash(
    data,
    S=None,
    ebnm="point_normal",
    var_type: int | str | None = 0,
    greedy_Kmax: int = 50,
    backfit: bool = False,
    nullcheck: bool = True,
    row_groups=None,
    verbose: int = 1,
    **kwargs,
) -> FlashResult:
    """One-call interface mirroring flashier's ``flash()``."""
    fl = Flash(data, S=S, var_type=var_type, row_groups=row_groups, verbose=verbose, **kwargs)
    fl.greedy(Kmax=greedy_Kmax, ebnm=ebnm)
    if backfit:
        fl.backfit()
    if nullcheck:
        fl.nullcheck()
    return fl.result()


__all__ = ["Flash", "FlashResult", "flash", "GroupPrior"]
