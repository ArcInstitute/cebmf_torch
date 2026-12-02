"""Residual-variance structures for the flash engine.

The precision ``tau_ij`` of entry (i, j) is shared within a *cell*:

=================  ==========================  ======================
kind               tau_ij                      flashier equivalent
=================  ==========================  ======================
``"constant"``     tau                         ``var_type = 0``
``"row"``          tau_i                       ``var_type = 1``
``"column"``       tau_j                       ``var_type = 2``
``"group_column"`` tau_{g(i), j}               none (new)
``"kronecker"``    tau_i^(1) tau_j^(2)         ``var_type = c(1, 2)``
``"full"``         tau_ij (fixed only)         ``S`` matrix, ``var_type = NULL``
``"noisy"``        1 / (S_ij^2 + sigma^2_c)    ``S`` matrix + ``var_type`` 0, 1 or 2
=================  ==========================  ======================

Every kind except ``"full"`` can be estimated (the maximum-likelihood update
``tau_c = n_c / E[sum of squared residuals in c]``) or fixed from user-supplied
standard errors. ``"group_column"`` gives each (row group, column) pair its own
variance, e.g. one residual SD per (cell line, gene) when rows from several
cell lines are stacked.

``"kronecker"`` stores ``tau = cat(tau1, tau2)`` (length N + P) and is estimated
only (by alternating updates, see :meth:`Flash._kron_estimate_tau`); it has no
per-cell sufficient statistics, so ``add_sq`` and ``add_outer`` do nothing for
it and the expected squared residuals are handled by the engine.

``"noisy"`` (flashier's "noisy" variance types) adds an estimated variance
``sigma^2_c`` to known variances ``S_ij^2``. The cells ``c`` follow a base kind
(``"constant"``, ``"row"``, ``"column"`` or ``"group_column"``) and ``tau`` holds
the estimated ``sigma^2`` per cell, not a precision. ``S2`` (N x P, infinite at
missing entries) stays on the device and the precisions are formed block by
block. The estimate is computed by :meth:`Flash._noisy_estimate`.

With ``tau_max`` set, a simple kind's estimated precision is capped at ``tau_max``,
i.e. the residual SD is at least S (flashier's ``pmin(given.tau, est.tau)`` when S
is a scalar or a vector along the dimension of ``var_type``).

All cell reductions take row blocks of the residual matrix ``R`` (zero at
missing entries) and of the observed mask ``Z`` so that no extra N x P buffer
is needed.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

KINDS = ("constant", "row", "column", "group_column", "full", "kronecker", "noisy")
NOISY_BASES = ("constant", "row", "column", "group_column")
_LOG_2PI = math.log(2.0 * math.pi)


class Noise:
    """Precision structure and its sufficient statistics.

    Parameters
    ----------
    kind : str
        One of :data:`KINDS`.
    N, P : int
        Data dimensions.
    estimate : bool
        Estimate tau (True) or keep the given value fixed (False).
    row_groups : Tensor or None
        (N,) integer labels 0..G-1, required for ``"group_column"``.
    tau : Tensor or None
        Fixed precision (``estimate=False``): 0-d, (N,), (P,), (G, P) or (N, P).
    base : str or None
        Cell structure of ``"noisy"`` noise (one of :data:`NOISY_BASES`).
    S2 : Tensor or None
        (N, P) known variances for ``"noisy"`` noise; ``inf`` at missing entries.
    tau_max : Tensor or None
        Upper bound on an estimated simple precision (broadcastable to the cells).
    """

    def __init__(
        self, kind, N, P, estimate, dtype, device, row_groups=None, tau=None, base=None, S2=None, tau_max=None
    ):
        if kind not in KINDS:
            raise ValueError(f"noise kind must be one of {KINDS}, got {kind!r}")
        if kind == "full" and estimate:
            raise ValueError("a full (N x P) precision matrix can only be fixed, not estimated")
        if kind == "kronecker" and not estimate:
            raise ValueError("Kronecker precisions can only be estimated, not fixed")
        if kind == "noisy" and (base not in NOISY_BASES or S2 is None or not estimate):
            raise ValueError(f"'noisy' noise is estimated and needs S2 and a base kind in {NOISY_BASES}")
        self.kind, self.N, self.P, self.estimate = kind, N, P, estimate
        self.base = base if kind == "noisy" else None
        self.S2 = S2
        self.dtype, self.device = dtype, device
        self.row_groups = None
        self.G = 1
        if self.cells == "group_column":
            if row_groups is None:
                raise ValueError("noise kind 'group_column' needs row_groups")
            self.row_groups = torch.as_tensor(row_groups, device=device).long()
            if self.row_groups.shape != (N,):
                raise ValueError(f"row_groups must have length N = {N}")
            self.G = int(self.row_groups.max()) + 1
        shape = self.cell_shape
        self.tau_max = None
        if tau_max is not None:
            self.tau_max = torch.as_tensor(tau_max, dtype=dtype, device=device).expand(shape).clone()
        if kind == "noisy":
            self.tau = torch.zeros(shape, dtype=dtype, device=device)  # sigma^2 per cell
        elif tau is None:
            self.tau = torch.ones(shape, dtype=dtype, device=device)
        else:
            self.tau = torch.as_tensor(tau, dtype=dtype, device=device).reshape(shape).clone()
        self.block_group: dict = {}  # (r0, r1) -> group of a single-group row block
        self.counts: Tensor | None = None  # observed entries per cell (float64)
        self.log_tau_full: Tensor | None = None  # sum of log tau over observed entries ("full")

    # ------------------------------------------------------------------ shapes
    @property
    def cells(self) -> str:
        """The cell structure: the kind itself, or the base kind of ``"noisy"`` noise."""
        return self.base if self.kind == "noisy" else self.kind

    @property
    def cell_shape(self) -> tuple:
        return {
            "constant": (),
            "row": (self.N,),
            "column": (self.P,),
            "group_column": (self.G, self.P),
            "full": (self.N, self.P),
            "kronecker": (self.N + self.P,),
        }[self.cells]

    @property
    def stat_shape(self) -> tuple:
        """Shape of the residual sums of squares (scalar for ``full``: tau-weighted; unused
        for ``kronecker``)."""
        return () if self.kind in ("full", "kronecker", "noisy") else self.cell_shape

    @property
    def count_shape(self) -> tuple:
        """Shape of the observed-entry counts: per cell, rows then columns for ``kronecker``."""
        return () if self.kind == "full" else self.cell_shape

    def split(self, t: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """(tau1, tau2) of a Kronecker precision vector (default: the current tau)."""
        t = self.tau if t is None else t
        return t[: self.N], t[self.N :]

    def zeros_stat(self) -> Tensor:
        return torch.zeros(self.stat_shape, dtype=torch.float64, device=self.device)

    # ------------------------------------------------------------- noisy noise
    def set_blocks(self, blocks: list[tuple[int, int]]) -> None:
        """Record the row blocks that lie within one group (``group_column`` cells)."""
        self.block_group = {}
        if self.row_groups is None:
            return
        for r0, r1 in blocks:
            g = self.row_groups[r0:r1]
            if bool((g == g[0]).all()):
                self.block_group[(r0, r1)] = int(g[0])

    def expand(self, c: Tensor, r0: int, r1: int) -> Tensor:
        """Per-cell values ``c`` broadcast to the rows r0:r1 of an N x P block."""
        k = self.cells
        if k == "constant":
            return c
        if k == "row":
            return c[r0:r1, None]
        if k == "column":
            return c[None, :]
        g = self.block_group.get((r0, r1))
        if g is not None:
            return c[g][None, :]
        return c[self.row_groups[r0:r1]]

    def block_tau(self, r0: int, r1: int, t: Tensor | None = None) -> Tensor:
        """Precisions 1 / (S2 + sigma^2) of the rows r0:r1 (0 at missing entries)."""
        t = self.tau if t is None else t
        return 1.0 / (self.S2[r0:r1] + self.expand(t, r0, r1))

    def add_cells(self, out: Tensor, Mb: Tensor, r0: int, r1: int) -> None:
        """Accumulate per-cell sums of the block ``Mb`` (rows r0:r1) into ``out`` (float64)."""
        k = self.cells
        f64 = torch.float64
        if k == "constant":
            out += Mb.sum(dtype=f64)
        elif k == "row":
            out[r0:r1] += Mb.sum(1, dtype=f64)
        elif k == "column":
            out += Mb.sum(0, dtype=f64)
        elif (r0, r1) in self.block_group:
            out[self.block_group[(r0, r1)]] += Mb.sum(0, dtype=f64)
        else:
            out.index_add_(0, self.row_groups[r0:r1], Mb.to(f64))

    def max_cells(self, out: Tensor, Mb: Tensor, r0: int, r1: int) -> None:
        """Per-cell maxima of the block ``Mb`` into ``out`` (in place)."""
        k = self.cells
        Mb = Mb.to(out.dtype)
        if k == "constant":
            out.copy_(torch.maximum(out, Mb.max()))
        elif k == "row":
            out[r0:r1] = torch.maximum(out[r0:r1], Mb.max(1).values)
        elif k == "column":
            out.copy_(torch.maximum(out, Mb.max(0).values))
        elif (r0, r1) in self.block_group:
            g = self.block_group[(r0, r1)]
            out[g] = torch.maximum(out[g], Mb.max(0).values)
        else:
            idx = self.row_groups[r0:r1, None].expand_as(Mb)
            out.scatter_reduce_(0, idx, Mb, reduce="amax")

    # ------------------------------------------------------------- weighting
    def wmatmat(self, M: Tensor, r0: int, r1: int, V: Tensor, T: Tensor | None = None) -> Tensor:
        """sum_j tau_ij M_ij V_jm for the rows r0:r1 of a block ``M`` (V: P x m; result n_b x m).

        For ``noisy`` noise, ``T`` are the block's precisions (default: computed here).
        """
        t = self.tau
        k = self.kind
        if k == "noisy":
            return (M * (self.block_tau(r0, r1) if T is None else T)) @ V
        if k == "constant":
            return t * (M @ V)
        if k == "row":
            return t[r0:r1, None] * (M @ V)
        if k == "column":
            return M @ (t[:, None] * V)
        if k == "group_column":
            g = self.block_group.get((r0, r1))
            if g is not None:
                return M @ (t[g][:, None] * V)
            m = V.shape[1]
            # (P, G * m): column (g, m) holds tau_g * V_m.
            TV = (t.T[:, :, None] * V[:, None, :]).reshape(self.P, self.G * m)
            out = (M @ TV).reshape(r1 - r0, self.G, m)
            gi = self.row_groups[r0:r1]
            return out[torch.arange(r1 - r0, device=M.device), gi]
        if k == "kronecker":
            t1, t2 = self.split(t)
            return t1[r0:r1, None] * (M @ (t2[:, None] * V))
        return (M * t[r0:r1]) @ V

    def wrmatmat(self, M: Tensor, r0: int, r1: int, U: Tensor, T: Tensor | None = None) -> Tensor:
        """sum_i tau_ij M_ij U_im over the rows r0:r1 (U: the block's n_b x m slice; result P x m)."""
        t = self.tau
        k = self.kind
        if k == "noisy":
            return (M * (self.block_tau(r0, r1) if T is None else T)).T @ U
        if k == "constant":
            return t * (M.T @ U)
        if k == "row":
            return M.T @ (t[r0:r1, None] * U)
        if k == "column":
            return t[:, None] * (M.T @ U)
        if k == "group_column":
            g = self.block_group.get((r0, r1))
            if g is not None:
                return t[g][:, None] * (M.T @ U)
            m = U.shape[1]
            gi = self.row_groups[r0:r1]
            # (n_b, G * m): row i holds U_i in the columns of its group.
            X = torch.zeros(r1 - r0, self.G, m, dtype=M.dtype, device=M.device)
            X[torch.arange(r1 - r0, device=M.device), gi] = U
            Y = (M.T @ X.reshape(r1 - r0, self.G * m)).reshape(self.P, self.G, m)
            return (Y * t.T[:, :, None]).sum(1)
        if k == "kronecker":
            t1, t2 = self.split(t)
            return t2[:, None] * (M.T @ (t1[r0:r1, None] * U))
        return (M * t[r0:r1]).T @ U

    def wmatvec(self, M: Tensor, r0: int, r1: int, v: Tensor) -> Tensor:
        """sum_j tau_ij M_ij v_j for the rows r0:r1 of a block ``M``."""
        return self.wmatmat(M, r0, r1, v[:, None])[:, 0]

    def wrmatvec(self, M: Tensor, r0: int, r1: int, u: Tensor) -> Tensor:
        """sum_i tau_ij M_ij u_i over the rows r0:r1 (u is the block's slice)."""
        return self.wrmatmat(M, r0, r1, u[:, None])[:, 0]

    # ------------------------------------------------------------ statistics
    def add_sq(self, out: Tensor, Rb: Tensor, r0: int, r1: int) -> None:
        """Accumulate per-cell sums of R^2 for one row block into ``out``."""
        k = self.kind
        if k == "constant":
            out += Rb.square().sum(dtype=torch.float64)
        elif k == "row":
            out[r0:r1] += Rb.square().sum(1, dtype=torch.float64)
        elif k == "column":
            out += Rb.square().sum(0, dtype=torch.float64)
        elif k == "group_column":
            out.index_add_(0, self.row_groups[r0:r1], Rb.square().to(torch.float64))
        elif k in ("kronecker", "noisy"):
            return
        else:
            out += (Rb.square() * self.tau[r0:r1]).sum(dtype=torch.float64)

    def add_outer(self, out: Tensor, Zb: Tensor, r0: int, r1: int, A: Tensor, B: Tensor) -> None:
        """Accumulate per-cell sums of Z_ij A_im B_jm into ``out[m]`` for each column m
        (A: the block's n_b x m slice, B: P x m; ``out`` has shape (m, *stat_shape)). One pass
        over the block's mask for all m."""
        k = self.kind
        f64 = torch.float64
        if k in ("kronecker", "noisy"):
            return
        if k == "constant":
            out += ((Zb @ B) * A).sum(0, dtype=f64)
        elif k == "row":
            out[:, r0:r1] += (A * (Zb @ B)).T.to(f64)
        elif k == "column":
            out += ((Zb.T @ A) * B).T.to(f64)
        elif k == "group_column":
            g = self.block_group.get((r0, r1))
            if g is not None:
                out[:, g] += ((Zb.T @ A) * B).T.to(f64)
                return
            m = A.shape[1]
            gi = self.row_groups[r0:r1]
            X = torch.zeros(r1 - r0, self.G, m, dtype=Zb.dtype, device=Zb.device)
            X[torch.arange(r1 - r0, device=Zb.device), gi] = A
            Y = (Zb.T @ X.reshape(r1 - r0, self.G * m)).reshape(self.P, self.G, m)
            out += (Y * B[:, None, :]).permute(2, 1, 0).to(f64)
        else:
            out += (((Zb * self.tau[r0:r1]) @ B) * A).sum(0, dtype=f64)

    def add_counts(self, out: Tensor, Zb: Tensor, r0: int, r1: int) -> None:
        k = self.cells
        if k == "constant":
            out += Zb.sum(dtype=torch.float64)
        elif k == "row":
            out[r0:r1] += Zb.sum(1, dtype=torch.float64)
        elif k == "column":
            out += Zb.sum(0, dtype=torch.float64)
        elif k == "group_column":
            out.index_add_(0, self.row_groups[r0:r1], Zb.to(torch.float64))
        elif k == "kronecker":
            out[r0:r1] += Zb.sum(1, dtype=torch.float64)
            out[self.N :] += Zb.sum(0, dtype=torch.float64)
        else:
            out += Zb.sum(dtype=torch.float64)

    def set_counts(self, counts: Tensor, log_tau_full: Tensor | None = None) -> None:
        self.counts = counts
        self.log_tau_full = log_tau_full

    # ---------------------------------------------------------- update / ELBO
    def update(self, ER2: Tensor) -> None:
        """Maximum-likelihood update of tau from expected residual sums of squares."""
        if not self.estimate:
            return
        if self.kind in ("kronecker", "noisy"):
            raise RuntimeError(f"{self.kind!r} noise is estimated by the Flash engine")
        n = self.counts
        tau = n / ER2.clamp_min(torch.finfo(torch.float64).eps)
        tau = torch.where(n > 0, tau, torch.ones_like(tau)).to(self.dtype)
        if self.tau_max is not None:
            tau = torch.minimum(tau, self.tau_max)  # flashier pmin(given.tau, est.tau)
        self.tau = tau

    def loglik(self, ER2: Tensor) -> Tensor:
        """Expected log-likelihood of the data given E[R^2] per cell (float64)."""
        if self.kind == "noisy":
            raise RuntimeError("the log-likelihood of 'noisy' noise is computed by Flash._noisy_loglik")
        if self.kind == "full":
            n = self.counts
            return -0.5 * (n * _LOG_2PI - self.log_tau_full + ER2)
        if self.kind == "kronecker":
            # flashier calc.obj: at the estimate, sum_ij tau_ij E[R_ij^2] = n (number observed).
            n = self.counts
            tau = self.tau.to(torch.float64)
            obs = n > 0
            log_tau = torch.where(obs, torch.log(torch.where(obs, tau, torch.ones_like(tau))), torch.zeros_like(tau))
            n_obs = n[: self.N].sum()
            return -0.5 * (n_obs * (_LOG_2PI + 1.0) - (n * log_tau).sum())
        n = self.counts
        tau = self.tau.to(torch.float64)
        obs = n > 0
        terms = n * (_LOG_2PI - torch.log(torch.where(obs, tau, torch.ones_like(tau)))) + tau * ER2
        return -0.5 * torch.where(obs, terms, torch.zeros_like(terms)).sum()

    def var_from_tau(self) -> float:
        """Total residual variance over observed entries (for the PVE)."""
        if self.kind in ("full", "kronecker", "noisy"):
            raise RuntimeError(f"the residual variance of {self.kind!r} noise is computed by Flash.result")
        n = self.counts
        tau = self.tau.to(torch.float64)
        return float(torch.where(n > 0, n / tau, torch.zeros_like(tau)).sum())

    def residual_sd(self) -> Tensor | tuple[Tensor, Tensor] | None:
        """SD per cell; for ``kronecker`` the pair (row SDs, column SDs), whose product is
        the SD of an entry (the split of the scale between them is arbitrary)."""
        if self.kind in ("full", "noisy"):
            return None
        if self.kind == "kronecker":
            return tuple(1.0 / t.sqrt() for t in self.split())
        return 1.0 / self.tau.sqrt()
