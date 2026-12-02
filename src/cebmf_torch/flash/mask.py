"""Observed-entry masks of row blocks with a column structure.

In stacked data such as (cell line, construct) x gene matrices, the rows of one line share their
missing columns (genes not expressed in the line), apart from a few single entries (e.g. a
construct's own target gene). The mask of such a row block is a column pattern c (P,) plus a
sparse list of exceptions: entries missing in an observed column (sign -1) or observed in a
missing column (sign +1),

    Z_ij = c_j + sum_e sign_e [i = row_e, j = col_e].

:class:`ColumnMask` stands in for the float mask of a block in the products the engine forms
(``Z @ X``, ``Z.T @ U``) and in masked rank updates, without an N x P pass over a mask.
"""

from __future__ import annotations

import torch
from torch import Tensor


class ColumnMask:
    """The mask of an n x P row block: a column pattern with sparse exceptions.

    Supports ``mask @ X`` (X: P or P x m), ``mask.T @ U`` (U: n or n x m) and masked updates of
    blocks of matrices that are 0 at missing entries.
    """

    def __init__(self, c: Tensor, rows: Tensor, cols: Tensor, sign: Tensor, n_rows: int):
        self.cb = c  # bool (P,)
        self.c = c.to(sign.dtype)
        self.rows, self.cols, self.sign = rows, cols, sign
        self.n_rows = n_rows
        self.shape = (n_rows, c.shape[0])
        miss = sign < 0
        self.miss_rows, self.miss_cols = rows[miss], cols[miss]
        self.extra_rows, self.extra_cols = rows[~miss], cols[~miss]
        self.n_exc = int(rows.numel())
        self.has_extra = int(self.extra_rows.numel()) > 0

    @classmethod
    def detect(cls, Zb: Tensor, dtype: torch.dtype, max_frac: float = 0.01) -> ColumnMask | None:
        """The column structure of the boolean block mask ``Zb``: c_j = observed in at least half
        of the rows. None when the exceptions exceed ``max_frac`` of the block's entries."""
        n = Zb.shape[0]
        c = 2 * Zb.sum(0, dtype=torch.int64) >= n
        exc = Zb != c[None, :]
        n_exc = int(exc.sum())
        if n_exc > max_frac * Zb.numel():
            return None
        rows, cols = torch.nonzero(exc, as_tuple=True)
        sign = torch.where(Zb[rows, cols], 1.0, -1.0).to(dtype)
        return cls(c, rows, cols, sign, n)

    def dense(self) -> Tensor:
        Z = self.c[None, :].expand(self.shape).clone()
        Z[self.rows, self.cols] += self.sign
        return Z

    # ---------------------------------------------------------------- products
    def __matmul__(self, X: Tensor) -> Tensor:
        """Z @ X for X (P,) or (P, m)."""
        vec = X.ndim == 1
        X2 = X[:, None] if vec else X
        out = (self.c @ X2)[None, :].expand(self.n_rows, X2.shape[1]).clone()
        if self.n_exc:
            out.index_add_(0, self.rows, self.sign[:, None] * X2[self.cols])
        return out[:, 0] if vec else out

    def rmatmul(self, U: Tensor) -> Tensor:
        """Z.T @ U for U (n,) or (n, m)."""
        vec = U.ndim == 1
        U2 = U[:, None] if vec else U
        out = self.c[:, None] * U2.sum(0)[None, :]
        if self.n_exc:
            out.index_add_(0, self.cols, self.sign[:, None] * U2[self.rows])
        return out[:, 0] if vec else out

    @property
    def T(self) -> _Transposed:
        return _Transposed(self)

    # --------------------------------------------------------- masked updates
    def addmm_(self, Mb: Tensor, A: Tensor, B: Tensor, alpha: float = 1.0) -> Tensor:
        """Mb += alpha * Z * (A B') for a block Mb that is 0 at missing entries (A: n x m,
        B: P x m). Missing columns get a zero update; the exceptions are fixed entry by entry."""
        Mb.addmm_(A, (B * self.c[:, None]).T, alpha=alpha)
        return self._fix(Mb, A, B, alpha)

    def sub_outer(self, Yb: Tensor, A: Tensor, B: Tensor, out: Tensor) -> Tensor:
        """out = Z * (Yb - A B') for a block Yb that is 0 at missing entries."""
        torch.addmm(Yb, A, (B * self.c[:, None]).T, alpha=-1.0, out=out)
        return self._fix(out, A, B, -1.0)

    def mm(self, A: Tensor, B: Tensor, out: Tensor) -> Tensor:
        """out = Z * (A B')."""
        torch.mm(A, (B * self.c[:, None]).T, out=out)
        return self._fix(out, A, B, 1.0)

    def _fix(self, Mb: Tensor, A: Tensor, B: Tensor, alpha: float) -> Tensor:
        if self.miss_rows.numel():
            Mb[self.miss_rows, self.miss_cols] = 0.0
        if self.has_extra:
            r, c = self.extra_rows, self.extra_cols
            Mb[r, c] += alpha * (A[r] * B[c]).sum(1)
        return Mb


class _Transposed:
    def __init__(self, m: ColumnMask):
        self.m = m

    def __matmul__(self, U: Tensor) -> Tensor:
        return self.m.rmatmul(U)
