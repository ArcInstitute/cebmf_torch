"""Empirical Bayes normal means (EBNM) solvers for the flash engine.

Each solver mirrors the corresponding prior family of the R package ``ebnm``
(used by ``flashier``): it fits a prior ``g`` by maximising the marginal
log-likelihood of ``x_i ~ N(theta_i, s_i^2)``, ``theta_i ~ g``, and returns
posterior first and second moments, the maximised log-likelihood, the fitted
``g`` (which can be passed back as ``g_init``, or held fixed with
``fix_g=True``), and optionally the local false sign rate (lfsr).

Conventions shared with ``ebnm``:

* Entries with infinite (or non-positive) ``s`` carry no information. They are
  left out of the likelihood and their posterior equals the prior.
* lfsr = min(P(theta >= 0 | x), P(theta <= 0 | x)); a point mass at zero counts
  on both sides.
* The mode of every prior is fixed at zero.

All optimisation runs in float64 on the input device; results are cast back to
the input dtype.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as tF
from torch import Tensor

from cebmf_torch.ebnm.point_laplace import _laplace_slab_terms
from cebmf_torch.utils.maths import logg_exp_convolved_with_normal, posterior_moments_exp
from cebmf_torch.utils.mixture import autoselect_scales_mix_norm

_LOG_2PI = math.log(2.0 * math.pi)


@dataclass
class EBNMResult:
    """Output of an EBNM solver.

    Attributes
    ----------
    mean, mean2 : Tensor
        Posterior first and second moments (same length as ``x``).
    log_lik : Tensor
        Marginal log-likelihood of the entries with finite ``s`` (0-d, float64).
    g : Any
        Fitted prior; pass back as ``g_init`` (warm start) or with ``fix_g=True``.
    lfsr : Tensor or None
        Local false sign rates, when requested.
    """

    mean: Tensor
    mean2: Tensor
    log_lik: Tensor
    g: Any
    lfsr: Tensor | None = None


def _norm_logpdf(x: Tensor, var: Tensor) -> Tensor:
    return -0.5 * (_LOG_2PI + torch.log(var) + x.square() / var)


def _minimize(loss_fn, params: list[Tensor], max_iter: int, tol: float) -> None:
    """Minimise ``loss_fn`` over ``params`` in place with L-BFGS (strong Wolfe).

    ``tol`` is relative to the size of the objective (a sum over entries): the
    gradient tolerance is ``tol * |loss|`` and the change tolerance
    ``1e-3 * tol * |loss|``.
    """
    with torch.no_grad():
        scale = abs(float(loss_fn()))
    scale = max(scale, 1.0) if math.isfinite(scale) else 1.0
    opt = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=max_iter,
        max_eval=int(max_iter * 1.5) + 1,
        tolerance_grad=tol * scale,
        tolerance_change=tol * 1e-3 * scale,
        history_size=10,
        line_search_fn="strong_wolfe",
    )
    big = torch.tensor(1e300, dtype=params[0].dtype, device=params[0].device)

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        if not torch.isfinite(loss):
            # Push the line search back towards the feasible region.
            return big.clone().requires_grad_(False)
        loss.backward()
        return loss

    try:
        opt.step(closure)
    except RuntimeError:
        pass


class EBNM:
    """Base class. Subclasses implement ``_estimate``, ``_posterior``, ``_prior_moments`` and ``_null_g``.

    Attributes
    ----------
    sign : int
        +1 if the prior is supported on [0, inf), -1 on (-inf, 0], else 0. Used
        by the greedy initialisation (sign constraints).
    """

    sign: int = 0
    name: str = "ebnm"

    def __init__(self, max_iter: int = 200, tol: float = 1e-9):
        self.max_iter = max_iter
        self.tol = tol

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"

    def __call__(
        self, x: Tensor, s: Tensor, g_init: Any = None, fix_g: bool = False, output_lfsr: bool = False
    ) -> EBNMResult:
        dtype = x.dtype
        x64 = x.to(torch.float64)
        s64 = torch.as_tensor(s, dtype=torch.float64, device=x.device).expand_as(x64)
        finite = torch.isfinite(s64) & (s64 > 0)
        all_finite = bool(finite.all())
        xf, sf = (x64, s64) if all_finite else (x64[finite], s64[finite])
        if fix_g and g_init is None:
            raise ValueError("fix_g=True requires g_init")
        if xf.numel() == 0:
            # No information at all: the prior cannot be estimated. Keep g_init
            # if given, else the degenerate point mass at zero.
            g = g_init if g_init is not None else self._null_g(x64)
            mean = torch.zeros_like(x64)
            mean2 = torch.zeros_like(x64)
            lfsr = None
            pm, pm2, plfsr = self._prior_moments(g, x64)
            mean[:], mean2[:] = pm, pm2
            if output_lfsr:
                lfsr = torch.full_like(x64, float(plfsr))
            return EBNMResult(mean.to(dtype), mean2.to(dtype), x64.new_zeros(()), g, lfsr)

        g = g_init if fix_g else self._estimate(xf, sf, g_init)
        mf, m2f, ll, lf = self._posterior(xf, sf, g, output_lfsr)
        if all_finite:
            mean, mean2, lfsr = mf, m2f, lf
        else:
            pm, pm2, plfsr = self._prior_moments(g, x64)
            mean = torch.full_like(x64, float(pm))
            mean2 = torch.full_like(x64, float(pm2))
            mean[finite], mean2[finite] = mf, m2f
            lfsr = None
            if output_lfsr:
                lfsr = torch.full_like(x64, float(plfsr))
                lfsr[finite] = lf
        mean2 = torch.maximum(mean2, mean.square())
        return EBNMResult(mean.to(dtype), mean2.to(dtype), ll, g, None if lfsr is None else lfsr.to(dtype))

    # --- to implement -----------------------------------------------------------------
    def _estimate(self, x: Tensor, s: Tensor, g_init: Any) -> Any:
        raise NotImplementedError

    def _posterior(self, x: Tensor, s: Tensor, g: Any, output_lfsr: bool):
        """Return (mean, mean2, log_lik, lfsr or None) for finite-s entries."""
        raise NotImplementedError

    def _prior_moments(self, g: Any, ref: Tensor) -> tuple[float, float, float]:
        """Prior mean, second moment and lfsr (posterior = prior when s = inf)."""
        raise NotImplementedError

    def _null_g(self, ref: Tensor) -> Any:
        raise NotImplementedError


# ---------------------------------------------------------------------------------------
# normal: g = N(0, sd^2)
# ---------------------------------------------------------------------------------------
@dataclass
class NormalG:
    sd: float


class Normal(EBNM):
    """``ebnm_normal`` with mode 0: g = N(0, sd^2)."""

    name = "normal"

    def _null_g(self, ref):
        return NormalG(0.0)

    def _loglik(self, x, s, var):
        return _norm_logpdf(x, s.square() + var).sum()

    def _estimate(self, x, s, g_init):
        if g_init is not None and g_init.sd > 0:
            beta0 = 2.0 * math.log(g_init.sd)
        else:
            beta0 = math.log(max(float((x.square() - s.square()).mean()), float(s.square().mean()) * 1e-2, 1e-300))
        beta = torch.tensor(beta0, dtype=x.dtype, device=x.device, requires_grad=True)
        _minimize(lambda: -self._loglik(x, s, beta.exp()), [beta], self.max_iter, self.tol)
        with torch.no_grad():
            sd = math.exp(0.5 * float(beta))
            # Boundary: sd = 0 (all shrunk to zero) if that is better.
            cands = [
                (float(self._loglik(x, s, x.new_tensor(sd**2))), sd),
                (float(self._loglik(x, s, x.new_tensor(0.0))), 0.0),
            ]
            if g_init is not None:
                cands.append((float(self._loglik(x, s, x.new_tensor(g_init.sd**2))), g_init.sd))
            sd = max((c for c in cands if math.isfinite(c[0])), key=lambda c: c[0])[1]
        return NormalG(sd)

    def _posterior(self, x, s, g, output_lfsr):
        var = x.new_tensor(g.sd**2)
        s2 = s.square()
        ll = self._loglik(x, s, var)
        shrink = var / (var + s2)
        m = shrink * x
        v = shrink * s2
        lfsr = None
        if output_lfsr:
            sd = v.sqrt()
            lfsr = torch.where(sd > 0, torch.special.ndtr(-m.abs() / sd.clamp_min(1e-300)), torch.ones_like(m))
        return m, m.square() + v, ll.detach(), lfsr

    def _prior_moments(self, g, ref):
        return 0.0, g.sd**2, 0.5 if g.sd > 0 else 1.0


# ---------------------------------------------------------------------------------------
# point families: g = (1 - w) delta_0 + w * slab(beta)
# ---------------------------------------------------------------------------------------
def _log_mix(w: float, lf: Tensor, lg: Tensor) -> Tensor:
    """Per-entry log((1 - w) e^lf + w e^lg) for w in [0, 1]."""
    if w >= 1.0:
        return lg
    if w <= 0.0:
        return lf
    return torch.logaddexp(lf + math.log1p(-w), lg + math.log(w))


def _best_weight(lf: Tensor, lg: Tensor, rounds: int = 4, n_grid: int = 64) -> float:
    """Maximise sum_i log((1 - w) e^lf_i + w e^lg_i) over w in [0, 1] (concave in w).

    The derivative is decreasing in w. Its root is bracketed on a logit grid
    that is refined ``rounds`` times; all grid points of a round are evaluated
    in one batched operation (few host syncs on a GPU).
    """
    d = lg - lf
    e = torch.exp(-d.abs())[:, None]  # in (0, 1]
    pos = (d > 0)[:, None]
    num = torch.where(pos, 1 - e, e - 1)

    def grad(w: Tensor) -> Tensor:
        # d/dw = sum_i (e^d_i - 1) / (w e^d_i + 1 - w), written without overflow.
        den = torch.where(pos, w + (1 - w) * e, w * e + (1 - w))
        return (num / den).sum(0)

    ends = grad(lf.new_tensor([0.0, 1.0]))
    if float(ends[1]) >= 0:
        return 1.0
    if float(ends[0]) <= 0:
        return 0.0
    lo, hi = -40.0, 40.0
    for _ in range(rounds):
        z = torch.linspace(lo, hi, n_grid, dtype=lf.dtype, device=lf.device)
        gz = grad(torch.sigmoid(z))
        i = int((gz > 0).sum())  # grad is decreasing: first i points have grad > 0
        lo = float(z[i - 1]) if i > 0 else lo
        hi = float(z[i]) if i < n_grid else hi
    return float(torch.sigmoid(torch.tensor(0.5 * (lo + hi), dtype=torch.float64)))


class _PointFamily(EBNM):
    """Shared fitting for point-mass-plus-slab priors with one slab parameter ``beta``.

    Fit: joint L-BFGS over (logit w, beta), then coordinate refinement (exact
    concave maximisation over w, L-BFGS over beta), which also reaches the
    boundaries w = 0 and w = 1 where the logit parameterisation stalls. The
    result is never worse than ``g_init`` (warm start) or the spike-only prior.
    """

    max_polish = 10

    # subclasses: _slab(x, s, beta) -> per-entry log density; _beta0(x, s);
    # _to_g(w, beta); _from_g(g) -> (w, beta)

    def _null_g(self, ref):
        return self._to_g(0.0, 0.0)

    def _loglik_at(self, x, s, lf, w, beta: float) -> float:
        if w <= 0:
            return float(lf.sum())
        lg = self._slab(x, s, x.new_tensor(beta))
        return float(_log_mix(w, lf, lg).sum())

    def _estimate(self, x, s, g_init):
        lf = _norm_logpdf(x, s.square())
        candidates = []
        if g_init is not None:
            w_i, b_i = self._from_g(g_init)
            if w_i > 0:
                candidates.append((self._loglik_at(x, s, lf, w_i, b_i), w_i, b_i))
            w0, b0 = min(max(w_i, 1e-3), 1 - 1e-3), (b_i if w_i > 0 else self._beta0(x, s))
        else:
            w0, b0 = 0.5, self._beta0(x, s)
        alpha = torch.tensor(math.log(w0 / (1 - w0)), dtype=x.dtype, device=x.device, requires_grad=True)
        beta = torch.tensor(b0, dtype=x.dtype, device=x.device, requires_grad=True)

        def joint():
            lg = self._slab(x, s, beta)
            return -torch.logaddexp(lf + tF.logsigmoid(-alpha), lg + tF.logsigmoid(alpha)).sum()

        # A warm start at (or next to) a boundary w = 0 / w = 1 goes straight to the
        # coordinate refinement: there the logit parameterisation stalls.
        at_boundary = g_init is not None and not (0.01 <= w_i <= 0.99)
        if g_init is None:
            # Dense data: if the slab alone (w = 1), fitted in beta, has a non-negative
            # derivative in w at w = 1, then w = 1 is optimal and the joint fit can be skipped.
            b1 = beta.detach().clone().requires_grad_(True)
            _minimize(lambda: -self._slab(x, s, b1).sum(), [b1], self.max_iter, self.tol)
            with torch.no_grad():
                if _best_weight(lf, self._slab(x, s, b1.detach())) >= 1.0:
                    at_boundary = True
                    alpha.fill_(math.log(1 / 1e-3 - 1))
                    beta.copy_(b1.detach())
        if not at_boundary:
            _minimize(joint, [alpha, beta], self.max_iter, self.tol)
        w = float(torch.sigmoid(alpha.detach()))
        prev = -math.inf
        n_polish = self.max_polish if (w < 0.01 or w > 0.99) else 0
        for _ in range(n_polish):
            with torch.no_grad():
                w = _best_weight(lf, self._slab(x, s, beta.detach()))
            if w <= 0:
                break

            def slab_only(w_fixed=w):
                return -_log_mix(w_fixed, lf, self._slab(x, s, beta)).sum()

            _minimize(slab_only, [beta], self.max_iter, self.tol)
            ll = self._loglik_at(x, s, lf, w, float(beta.detach()))
            if ll - prev <= 1e-12 * (1.0 + abs(ll)):
                break
            prev = ll
        b = float(beta.detach())
        if w > 0 and math.isfinite(b):
            candidates.append((self._loglik_at(x, s, lf, w, b), w, b))
        candidates.append((float(lf.sum()), 0.0, b0))
        candidates = [c for c in candidates if math.isfinite(c[0])]
        _, w, b = max(candidates, key=lambda c: c[0])
        return self._to_g(w, b)

    def _gamma(self, x, s, w, lg):
        """Posterior slab probability and log marginal density per entry."""
        lf = _norm_logpdf(x, s.square())
        lden = _log_mix(w, lf, lg)
        if w >= 1.0:
            return torch.ones_like(x), lden
        return torch.exp(lg + math.log(w) - lden), lden


@dataclass
class PointNormalG:
    w: float  # slab weight (1 - pi0)
    sd: float


class PointNormal(_PointFamily):
    """``ebnm_point_normal`` with mode 0 (flashier's default prior). beta = log sd^2."""

    name = "point_normal"

    def _slab(self, x, s, beta):
        return _norm_logpdf(x, s.square() + beta.exp())

    def _beta0(self, x, s):
        return math.log(max(float(x.square().mean()), 1e-300))

    def _to_g(self, w, beta):
        return PointNormalG(w, math.exp(0.5 * beta))

    def _from_g(self, g):
        return g.w, 2.0 * math.log(max(g.sd, 1e-300))

    def _posterior(self, x, s, g, output_lfsr):
        s2 = s.square()
        if g.w <= 0.0:
            z = torch.zeros_like(x)
            return z, z, _norm_logpdf(x, s2).sum(), (torch.ones_like(x) if output_lfsr else None)
        var = x.new_tensor(g.sd**2)
        gamma, lden = self._gamma(x, s, min(g.w, 1.0), _norm_logpdf(x, s2 + var))
        shrink = var / (var + s2)
        m = shrink * x
        v = shrink * s2
        lfsr = (1 - gamma) + gamma * torch.special.ndtr(-m.abs() / v.sqrt()) if output_lfsr else None
        return gamma * m, gamma * (m.square() + v), lden.sum(), lfsr

    def _prior_moments(self, g, ref):
        return 0.0, g.w * g.sd**2, 1.0 - g.w / 2.0


@dataclass
class PointLaplaceG:
    w: float
    a: float  # rate (1 / scale)


class PointLaplace(_PointFamily):
    """``ebnm_point_laplace`` with mode 0. beta = log rate."""

    name = "point_laplace"

    def _slab(self, x, s, beta):
        lg, _, _ = _laplace_slab_terms(x, s, beta.exp())
        return lg

    def _beta0(self, x, s):
        return -0.5 * math.log(max(float(x.square().mean()) / 2.0, 1e-300))

    def _to_g(self, w, beta):
        return PointLaplaceG(w, math.exp(beta))

    def _from_g(self, g):
        return g.w, math.log(max(g.a, 1e-300))

    def _posterior(self, x, s, g, output_lfsr):
        if g.w <= 0.0:
            z = torch.zeros_like(x)
            return z, z, _norm_logpdf(x, s.square()).sum(), (torch.ones_like(x) if output_lfsr else None)
        a = x.new_tensor(g.a)
        lg, lg1, lsum = _laplace_slab_terms(x, s, a)
        gamma, lden = self._gamma(x, s, min(g.w, 1.0), lg)
        lam = torch.exp(lg1 - lsum)
        lam = torch.where(torch.isfinite(lsum), lam, torch.full_like(lsum, 0.5))
        m_pos, m2_pos = posterior_moments_exp(x, s, a)
        m_neg, m2_neg = posterior_moments_exp(-x, s, a)
        mean = gamma * (lam * m_pos - (1 - lam) * m_neg)
        mean2 = gamma * (lam * m2_pos + (1 - lam) * m2_neg)
        lfsr = (1 - gamma) + gamma * torch.minimum(lam, 1 - lam) if output_lfsr else None
        return mean, mean2, lden.sum(), lfsr

    def _prior_moments(self, g, ref):
        return 0.0, 2.0 * g.w / g.a**2, 1.0 - g.w / 2.0


@dataclass
class PointExpG:
    w: float
    a: float


class PointExponential(_PointFamily):
    """``ebnm_point_exponential`` with mode 0 (nonnegative prior). beta = log rate."""

    name = "point_exponential"
    sign = 1

    def _slab(self, x, s, beta):
        return logg_exp_convolved_with_normal(x, s, beta.exp())

    def _beta0(self, x, s):
        return -0.5 * math.log(max(float(x.square().mean()), 1e-300))

    def _to_g(self, w, beta):
        return PointExpG(w, math.exp(beta))

    def _from_g(self, g):
        return g.w, math.log(max(g.a, 1e-300))

    def _posterior(self, x, s, g, output_lfsr):
        if g.w <= 0.0:
            z = torch.zeros_like(x)
            return z, z, _norm_logpdf(x, s.square()).sum(), (torch.ones_like(x) if output_lfsr else None)
        a = x.new_tensor(g.a)
        gamma, lden = self._gamma(x, s, min(g.w, 1.0), logg_exp_convolved_with_normal(x, s, a))
        m, m2 = posterior_moments_exp(x, s, a)
        return gamma * m, gamma * m2, lden.sum(), ((1 - gamma) if output_lfsr else None)

    def _prior_moments(self, g, ref):
        return g.w / g.a, 2.0 * g.w / g.a**2, 1.0 - g.w


# ---------------------------------------------------------------------------------------
# normal scale mixture: g = sum_k pi_k N(0, sd_k^2), sd_0 = 0
# ---------------------------------------------------------------------------------------
@dataclass
class NormalMixG:
    pi: Tensor  # (K,)
    sd: Tensor  # (K,), sd[0] == 0


class NormalScaleMixture(EBNM):
    """``ebnm_normal_scale_mixture``: mixture of zero-mean normals on a fixed grid.

    The grid comes from :func:`cebmf_torch.utils.mixture.autoselect_scales_mix_norm`
    (``mult = sqrt(2)``), which is close to, but not identical with, ebnm's
    grid; log-likelihoods therefore agree with ebnm only approximately. Weights
    are fitted by EM without penalty (ebnm's mixsqp maximises the same
    objective).
    """

    name = "normal_scale_mixture"

    def __init__(self, max_iter: int = 1000, tol: float = 1e-9, mult: float = math.sqrt(2.0)):
        super().__init__(max_iter, tol)
        self.mult = mult

    def _null_g(self, ref):
        return NormalMixG(ref.new_tensor([1.0]), ref.new_tensor([0.0]))

    @staticmethod
    def _comp_loglik(x, s, sd):
        return _norm_logpdf(x[:, None], s.square()[:, None] + sd.square()[None, :])

    def _estimate(self, x, s, g_init):
        if g_init is not None:
            sd = g_init.sd.to(x)
            logpi = torch.log(g_init.pi.to(x).clamp_min(1e-300))
        else:
            sd = autoselect_scales_mix_norm(x, s, mult=self.mult).to(x)
            logpi = torch.full_like(sd, -math.log(sd.numel()))
        L = self._comp_loglik(x, s, sd)
        prev = -math.inf
        with torch.no_grad():
            for _ in range(self.max_iter):
                lw = L + logpi[None, :]
                lden = torch.logsumexp(lw, dim=1, keepdim=True)
                ll = float(lden.sum())
                logpi = torch.logsumexp(lw - lden, dim=0) - math.log(x.numel())
                if ll - prev < self.tol * max(1.0, abs(ll)):
                    break
                prev = ll
        return NormalMixG(logpi.exp(), sd)

    def _posterior(self, x, s, g, output_lfsr):
        sd = g.sd.to(x)
        logpi = torch.log(g.pi.to(x).clamp_min(1e-300))
        L = self._comp_loglik(x, s, sd)
        lw = L + logpi[None, :]
        lden = torch.logsumexp(lw, dim=1, keepdim=True)
        r = torch.exp(lw - lden)  # (n, K)
        var = sd.square()[None, :]
        s2 = s.square()[:, None]
        shrink = var / (var + s2)
        m = shrink * x[:, None]
        v = shrink * s2
        mean = (r * m).sum(1)
        mean2 = (r * (m.square() + v)).sum(1)
        lfsr = None
        if output_lfsr:
            sdv = v.sqrt()
            pos = sd[None, :] > 0
            p_neg = torch.where(pos, torch.special.ndtr(-m / sdv.clamp_min(1e-300)), torch.zeros_like(m))
            p_pos = torch.where(pos, torch.special.ndtr(m / sdv.clamp_min(1e-300)), torch.zeros_like(m))
            p0 = (r * (~pos)).sum(1)
            lfsr = torch.minimum(p0 + (r * p_neg).sum(1), p0 + (r * p_pos).sum(1)).clamp(0, 1)
        return mean, mean2, lden.sum(), lfsr

    def _prior_moments(self, g, ref):
        pi, sd = g.pi, g.sd
        p0 = float(pi[sd == 0].sum())
        return 0.0, float((pi * sd.square()).sum()), p0 + (1 - p0) / 2.0


# ---------------------------------------------------------------------------------------
# grouped prior (flashier's ebnm_group)
# ---------------------------------------------------------------------------------------
@dataclass
class GroupG:
    g: list = field(default_factory=list)


class GroupPrior(EBNM):
    """A separate prior per group of entries (``ebnm_group`` in ebnm/flashier).

    Parameters
    ----------
    base : EBNM
        Prior family, fitted independently within each group.
    groups : Tensor
        Integer group label (0..G-1) for each entry of the side this prior is
        used on (e.g. the line of each row when used on the loadings).
    """

    name = "group"

    def __init__(self, base: EBNM, groups: Tensor):
        super().__init__(base.max_iter, base.tol)
        self.base = base
        self.sign = base.sign
        groups = torch.as_tensor(groups).long()
        self.groups = groups
        self.n_groups = int(groups.max()) + 1 if groups.numel() else 0
        self._idx_cache: dict = {}

    def __repr__(self) -> str:
        return f"GroupPrior({self.base!r}, n_groups={self.n_groups})"

    def _indices(self, device):
        key = str(device)
        if key not in self._idx_cache:
            g = self.groups.to(device)
            self._idx_cache[key] = [torch.nonzero(g == j).flatten() for j in range(self.n_groups)]
        return self._idx_cache[key]

    def __call__(self, x, s, g_init=None, fix_g=False, output_lfsr=False):
        if x.numel() != self.groups.numel():
            raise ValueError(f"GroupPrior: {x.numel()} entries but {self.groups.numel()} group labels")
        s = torch.as_tensor(s, dtype=x.dtype, device=x.device).expand_as(x)
        mean = torch.empty_like(x)
        mean2 = torch.empty_like(x)
        lfsr = torch.empty_like(x) if output_lfsr else None
        ll = x.new_zeros((), dtype=torch.float64)
        gs = []
        for j, idx in enumerate(self._indices(x.device)):
            gi = None if g_init is None else g_init.g[j]
            if idx.numel() == 0:
                gs.append(gi)
                continue
            res = self.base(x[idx], s[idx], g_init=gi, fix_g=fix_g, output_lfsr=output_lfsr)
            mean[idx], mean2[idx] = res.mean, res.mean2
            if output_lfsr:
                lfsr[idx] = res.lfsr
            ll = ll + res.log_lik
            gs.append(res.g)
        return EBNMResult(mean, mean2, ll, GroupG(gs), lfsr)


def subset_prior(ebnm: EBNM, idx: Tensor) -> EBNM:
    """Restrict a prior to a subset of entries (only matters for :class:`GroupPrior`)."""
    if isinstance(ebnm, GroupPrior):
        sub = GroupPrior(ebnm.base, ebnm.groups.to(idx.device)[idx].cpu())
        sub.n_groups = ebnm.n_groups
        return sub
    return ebnm


PRIORS = {
    "normal": Normal,
    "point_normal": PointNormal,
    "point_laplace": PointLaplace,
    "point_exponential": PointExponential,
    "normal_scale_mixture": NormalScaleMixture,
}


def get_prior(prior: str | EBNM) -> EBNM:
    """Return an EBNM solver from a name or pass an instance through."""
    if isinstance(prior, EBNM):
        return prior
    try:
        return PRIORS[prior]()
    except KeyError:
        raise ValueError(f"Unknown prior {prior!r}; choose from {sorted(PRIORS)} or pass an EBNM instance") from None
