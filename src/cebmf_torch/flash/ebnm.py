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

On a GPU, the slab log-densities of the point priors (evaluated a few times per fit, with
their gradients) are compiled with ``torch.compile``, which fuses their few hundred
elementwise operations into a handful of kernels; a prior fit is then about twice as fast.
See :func:`set_compile`.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as tF
from torch import Tensor

from cebmf_torch.ebnm.point_laplace import _laplace_slab_terms
from cebmf_torch.utils.maths import _logcdf_normal, logg_exp_convolved_with_normal, posterior_moments_exp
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


_SQ2 = math.sqrt(2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
_T_ASYMP = 30.0


def _logg_exp_fast(x: Tensor, s: Tensor, a: Tensor) -> Tensor:
    """log density of Exp(rate a) convolved with N(0, s^2) at x, for the optimisers.

    Same values as :func:`cebmf_torch.utils.maths.logg_exp_convolved_with_normal`
    (to ~1e-15) with about a fifth of the tensor operations, which matters on a GPU
    where each operation is a kernel launch. With t = s a - x/s: for t < 0 the
    regular formula; for 0 <= t < 30 the scaled complementary error function,
    log g = log a - z^2/2 + log(erfcx(t / sqrt 2) / 2); for t >= 30 its asymptotic
    series, with -log(t/a) written so that d/d(log a) = -z/t has no cancellation.
    Per-entry gradients agree with the reference to ~1e-10 (relative).
    """
    z = x / s
    sr = s * a
    t = sr - z
    neg = t < 0
    mid = (~neg) & (t < _T_ASYMP)
    big = t >= _T_ASYMP
    zero = torch.zeros_like(t)
    # t < 0
    zr = torch.where(neg, z, zero)
    srr = torch.where(neg, sr, zero)
    v_neg = torch.log(a) + srr * (0.5 * srr - zr) + _logcdf_normal(zr - srr)
    # 0 <= t < 30
    tm = torch.where(mid, t, zero)
    zm = torch.where(mid, z, zero)
    v_mid = torch.log(a) - 0.5 * zm.square() + torch.log(torch.special.erfcx(tm / _SQ2)) - math.log(2.0)
    # t >= 30: erfcx(t/sqrt2)/2 = 1/(t sqrt(2 pi)) (1 - 1/t^2 + 3/t^4 - 15/t^6 + 105/t^8 - 945/t^10 + ...)
    tb = torch.where(big, t, torch.full_like(t, _T_ASYMP))
    zb = torch.where(big, z, zero)
    sb = torch.where(big, s, torch.ones_like(s))
    srb = torch.where(big, sr, torch.full_like(sr, 2 * _T_ASYMP))
    u = 1.0 / tb.square()
    series = torch.log1p(u * (-1 + u * (3 + u * (-15 + u * (105 + u * (-945 + u * 10395))))))
    small_z = zb.abs() < 0.5 * srb
    # -log(t/a): with |z| < sr/2 use -log(s) - log1p(-z/sr) (derivative -z/t without cancellation);
    # otherwise log(a) - log(t) (sr/t <= 2: no cancellation either).
    q = torch.where(small_z, -zb / srb, zero)
    lt_a = torch.where(small_z, -torch.log(sb) - torch.log1p(q), torch.log(a) - torch.log(tb))
    v_big = lt_a - 0.5 * zb.square() - _LOG_SQRT_2PI + series
    return torch.where(neg, v_neg, torch.where(mid, v_mid, v_big))


# ---------------------------------------------------------------------------------------
# torch.compile of the slab log-densities
# ---------------------------------------------------------------------------------------
_COMPILE = {"mode": os.environ.get("CEBMF_FLASH_COMPILE", "auto"), "backend": "inductor"}
_compiled: dict = {}  # eager function -> compiled function, or None after a failure


def set_compile(mode: str | bool = "auto", backend: str = "inductor") -> None:
    """Choose when the point priors' slab log-densities are compiled with ``torch.compile``.

    ``mode``: ``"auto"`` (default: on CUDA tensors only), ``True``/``"1"`` (always; on the CPU
    this needs a C++ compiler and gains less) or ``False``/``"0"`` (never). The default can also
    be set with the environment variable ``CEBMF_FLASH_COMPILE``. The kernels work for any input
    size; they are compiled once per gradient pattern, in the first prior fits of a session
    (seconds; ``TORCHINDUCTOR_CACHE_DIR`` keeps them across runs). If
    compiling fails, the solver warns and continues uncompiled; results agree to ~1e-12.
    ``backend`` is passed to ``torch.compile`` (e.g. ``"eager"`` to test the tracing only).
    """
    mode = {True: "1", False: "0"}.get(mode, mode)
    if mode not in ("auto", "1", "0"):
        raise ValueError("mode must be 'auto', True or False")
    _COMPILE.update(mode=mode, backend=backend)
    _compiled.clear()


def _use_compile(x: Tensor) -> bool:
    mode = _COMPILE["mode"]
    return mode == "1" or (mode == "auto" and x.is_cuda)


def _slab_call(fn, x: Tensor, s: Tensor, beta: Tensor) -> Tensor:
    """``fn(x, s, beta)``, compiled when enabled (see :func:`set_compile`). The first call of
    each function compiles its forward and backward on the current inputs; on failure the
    function stays uncompiled for the rest of the session."""
    if not _use_compile(x):
        return fn(x, s, beta)
    if fn not in _compiled:
        cf = None
        try:
            # Size-generic kernels from the start (dynamic=True): one version per grad pattern,
            # whatever the input sizes (they vary, e.g. when entries with infinite s are left
            # out). torch's default (dynamic=None) switches to size-generic kernels only at the
            # second size seen; on an H100 that made fits with n = 115,500 3x slower than eager.
            cf = torch.compile(fn, backend=_COMPILE["backend"], dynamic=True)
            b = beta.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                cf(x.detach(), s.detach(), b).sum().backward()
        except Exception as e:  # noqa: BLE001 -- any compiler failure: fall back to eager
            warnings.warn(
                f"torch.compile of {fn.__qualname__} failed ({type(e).__name__}: {str(e)[:200]}); "
                "using the uncompiled function. Set CEBMF_FLASH_COMPILE=0 to skip compiling.",
                stacklevel=3,
            )
            cf = None
        _compiled[fn] = cf
    cf = _compiled[fn]
    if cf is None:
        return fn(x, s, beta)
    # Two call patterns only: with a gradient (grad mode on, inputs as given) or without one
    # (no_grad, detached inputs). Compiled code is specialised on the grad mode and on each
    # input's requires_grad, so passing the mixed cases through (grad mode off while beta
    # requires grad, e.g. a loss evaluated under no_grad; or the reverse) adds versions; with
    # scalar and per-entry beta that exceeded torch's recompile limit of 8 per function.
    if torch.is_grad_enabled() and (beta.requires_grad or x.requires_grad or s.requires_grad):
        return cf(x, s, beta)
    with torch.no_grad():
        return cf(x.detach(), s.detach(), beta.detach())


def _norm_logpdf(x: Tensor, var: Tensor) -> Tensor:
    return -0.5 * (_LOG_2PI + torch.log(var) + x.square() / var)


def _minimize(loss_fn, params: list[Tensor], max_iter: int, tol: float, scale: float | None = None) -> float | None:
    """Minimise ``loss_fn`` over ``params`` in place with L-BFGS (strong Wolfe).

    ``tol`` is relative to the size of the objective (a sum over entries): the
    gradient tolerance is ``tol * |loss|`` and the change tolerance
    ``1e-3 * tol * |loss|``, with |loss| at the start, or ``scale`` when the caller
    already knows it (saves one evaluation).

    Returns the loss at the final parameters when L-BFGS evaluated it there (the line
    search usually ends on an evaluated point), else None.
    """
    if scale is None:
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
    seen_p: list[Tensor] = []
    seen_f: list[Tensor] = []

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        # A non-finite loss pushes the line search back towards the feasible region: report a
        # huge loss and no gradient, decided on the device (no host sync before L-BFGS's own).
        ok = torch.isfinite(loss)
        for p in params:
            if p.grad is not None:
                p.grad = torch.where(ok, p.grad, torch.zeros_like(p.grad))
        out = torch.where(ok, loss.detach(), big)
        seen_p.append(torch.cat([p.detach().reshape(-1) for p in params]))
        seen_f.append(out)
        return out

    try:
        opt.step(closure)
    except RuntimeError:
        return None
    if not seen_p:
        return None
    # The loss at the final parameters, if evaluated there (one host sync).
    final = torch.cat([p.detach().reshape(-1) for p in params])
    hit = (torch.stack(seen_p) == final).all(1)
    f = torch.stack(seen_f)
    last = torch.where(hit, torch.arange(len(seen_f), device=f.device), -1).max()
    found, value = torch.stack([last.to(f.dtype), f[last.clamp_min(0)]]).tolist()
    return value if found >= 0 and value < 1e300 else None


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


def _log_mix_t(w: Tensor, lf: Tensor, lg: Tensor) -> Tensor:
    """Per-entry log((1 - w) e^lf + w e^lg) with a per-entry weight tensor (w in [0, 1])."""
    return torch.logaddexp(lf + torch.log1p(-w), lg + torch.log(w))


def _segment_sum(v: Tensor, gidx: Tensor, G: int) -> Tensor:
    """Sums of v over entries of each group (differentiable)."""
    return torch.zeros((G, *v.shape[1:]), dtype=v.dtype, device=v.device).index_add(0, gidx, v)


def _best_weight_grouped(lf: Tensor, lg: Tensor, gidx: Tensor, G: int, rounds: int = 4, n_grid: int = 64) -> Tensor:
    """:func:`_best_weight` for G groups at once; returns the (G,) optimal weights."""
    d = lg - lf
    e = torch.exp(-d.abs())[:, None]
    pos = (d > 0)[:, None]
    num = torch.where(pos, 1 - e, e - 1)

    def grad(wmat: Tensor) -> Tensor:  # (G, m) weights -> (G, m) derivatives
        w = wmat[gidx]
        den = torch.where(pos, w + (1 - w) * e, w * e + (1 - w))
        return _segment_sum(num / den, gidx, G)

    ends = grad(lf.new_tensor([0.0, 1.0]).expand(G, 2))
    at_one = ends[:, 1] >= 0
    at_zero = (ends[:, 0] <= 0) & ~at_one
    lo = torch.full((G,), -40.0, dtype=lf.dtype, device=lf.device)
    hi = torch.full((G,), 40.0, dtype=lf.dtype, device=lf.device)
    t = torch.linspace(0.0, 1.0, n_grid, dtype=lf.dtype, device=lf.device)
    for _ in range(rounds):
        z = lo[:, None] + (hi - lo)[:, None] * t[None, :]
        i = (grad(torch.sigmoid(z)) > 0).sum(1)
        new_lo = torch.where(i > 0, z.gather(1, (i - 1).clamp(min=0)[:, None]).squeeze(1), lo)
        new_hi = torch.where(i < n_grid, z.gather(1, i.clamp(max=n_grid - 1)[:, None]).squeeze(1), hi)
        lo, hi = new_lo, new_hi
    w = torch.sigmoid(0.5 * (lo + hi))
    w = torch.where(at_one, torch.ones_like(w), w)
    return torch.where(at_zero, torch.zeros_like(w), w)


class _PointFamily(EBNM):
    """Shared fitting for point-mass-plus-slab priors with one slab parameter ``beta``.

    Fit: joint L-BFGS over (logit w, beta), then coordinate refinement (exact
    concave maximisation over w, L-BFGS over beta), which also reaches the
    boundaries w = 0 and w = 1 where the logit parameterisation stalls. The
    result is never worse than ``g_init`` (warm start) or the spike-only prior.
    """

    max_polish = 10
    # Solver for the joint (logit w, beta) fit of GroupPrior's groups: "newton" (per group,
    # see _newton_grouped) or "lbfgs" (one L-BFGS run over all groups).
    grouped_solver = "newton"

    # subclasses: _slab_fn(x, s, beta) (staticmethod) -> per-entry log density (beta may be per
    # entry); _beta0_m2(mean of x^2) -> default beta; _to_g(w, beta); _from_g(g) -> (w, beta)

    def _slab(self, x, s, beta):
        return _slab_call(type(self)._slab_fn, x, s, beta)

    def _beta0(self, x, s) -> float:
        return float(self._beta0_m2(x.square().mean()))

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
        scale = None  # |log-likelihood| near the start (tolerance scale of the L-BFGS runs)
        if g_init is not None:
            w_i, b_i = self._from_g(g_init)
            if w_i > 0:
                ll_i = self._loglik_at(x, s, lf, w_i, b_i)
                candidates.append((ll_i, w_i, b_i))
                scale = abs(ll_i) if math.isfinite(ll_i) else None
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
        ll_end = None  # log-likelihood at the final (w, beta), when already evaluated
        if not at_boundary:
            f = _minimize(joint, [alpha, beta], self.max_iter, self.tol, scale=scale)
            ll_end = None if f is None else -f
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

            f = _minimize(slab_only, [beta], self.max_iter, self.tol, scale=scale)
            ll = self._loglik_at(x, s, lf, w, float(beta.detach())) if f is None else -f
            ll_end = ll
            if math.isfinite(ll):
                scale = abs(ll)
            if ll - prev <= 1e-12 * (1.0 + abs(ll)):
                break
            prev = ll
        b = float(beta.detach())
        if w > 0 and math.isfinite(b):
            ll_b = ll_end if ll_end is not None else self._loglik_at(x, s, lf, w, b)
            candidates.append((ll_b, w, b))
        candidates.append((float(lf.sum()), 0.0, b0))
        candidates = [c for c in candidates if math.isfinite(c[0])]
        _, w, b = max(candidates, key=lambda c: c[0])
        return self._to_g(w, b)

    def _estimate_grouped(self, x, s, gidx: Tensor, G: int, g_inits: list | None) -> list:
        """Fit one prior per group at once (same steps as :meth:`_estimate`, vectorised).

        The groups' objectives are independent, so their sum is optimised jointly
        over (logit w, beta) vectors of length G; boundary refinement and the
        choice among candidates (optimum, warm start, spike only) are per group.
        """
        dt, dev = x.dtype, x.device
        # The summed objective is ~G times larger than one group's: keep per-group precision.
        tol = self.tol / max(G, 1)
        lf = _norm_logpdf(x, s.square())
        cnt = torch.bincount(gidx, minlength=G)
        has_data = cnt > 0
        m2 = _segment_sum(x.square(), gidx, G) / cnt.clamp(min=1)
        b_default = self._beta0_m2(m2)
        w_init = torch.full((G,), math.nan, dtype=dt, device=dev)
        b_init = torch.full((G,), math.nan, dtype=dt, device=dev)
        if g_inits is not None:
            for j, gj in enumerate(g_inits):
                if gj is not None:
                    w_init[j], b_init[j] = self._from_g(gj)
        has_init = ~torch.isnan(w_init)
        w0 = torch.where(has_init, w_init.clamp(1e-3, 1 - 1e-3), torch.full_like(w_init, 0.5))
        b0 = torch.where(has_init & (w_init > 0), b_init, b_default)
        alpha = torch.log(w0 / (1 - w0)).requires_grad_(True)
        beta = b0.clone().requires_grad_(True)

        def slab(b):
            return self._slab(x, s, b[gidx])

        if bool((~has_init).any()):
            # Dense groups: optimum at w = 1 (see _estimate).
            b1 = beta.detach().clone().requires_grad_(True)
            _minimize(lambda: -_segment_sum(slab(b1), gidx, G).sum(), [b1], self.max_iter, tol)
            with torch.no_grad():
                dense = (~has_init) & (_best_weight_grouped(lf, slab(b1.detach()), gidx, G) >= 1.0)
                alpha[dense] = math.log(1 / 1e-3 - 1)
                beta[dense] = b1.detach()[dense]

        def joint():
            a = alpha[gidx]
            return -_segment_sum(torch.logaddexp(lf + tF.logsigmoid(-a), slab(beta) + tF.logsigmoid(a)), gidx, G).sum()

        if self.grouped_solver == "newton":
            # All groups with data, also those starting at w = 1e-3 or 1 - 1e-3 (a warm start at
            # a boundary, or dense): a spike-only warm start can still gain a small slab. Groups
            # that move to a boundary stop there and the refinement below handles them.
            free = has_data
            if bool(free.any()):
                a_new, b_new = self._newton_grouped(x, s, lf, gidx, G, alpha.detach(), beta.detach(), free)
                with torch.no_grad():
                    alpha.copy_(a_new)
                    beta.copy_(b_new)
        else:
            _minimize(joint, [alpha, beta], self.max_iter, tol)
        w = torch.sigmoid(alpha.detach())
        polish = (w < 0.01) | (w > 0.99)
        if bool(polish.any()):
            prev = -math.inf
            for _ in range(self.max_polish):
                with torch.no_grad():
                    w = torch.where(polish, _best_weight_grouped(lf, slab(beta.detach()), gidx, G), w)
                wi = w[gidx]
                _minimize(
                    lambda wi=wi: -_segment_sum(_log_mix_t(wi, lf, slab(beta)), gidx, G).sum(),
                    [beta],
                    self.max_iter,
                    tol,
                )
                with torch.no_grad():
                    ll = float(_segment_sum(_log_mix_t(w[gidx], lf, slab(beta)), gidx, G)[polish].sum())
                if ll - prev <= 1e-12 * (1.0 + abs(ll)):
                    break
                prev = ll

        with torch.no_grad():
            b = beta.detach()
            ll_opt = _segment_sum(_log_mix_t(w[gidx], lf, slab(b)), gidx, G)
            ll_spike = _segment_sum(lf, gidx, G)
            wi = torch.where(has_init, w_init, torch.full_like(w_init, 0.5))
            bi = torch.where(has_init, b_init, b0)
            ll_init = _segment_sum(_log_mix_t(wi[gidx], lf, slab(bi)), gidx, G)
            neg = torch.full_like(ll_opt, -math.inf)
            ll_opt = torch.where(torch.isfinite(ll_opt) & torch.isfinite(b), ll_opt, neg)
            ll_init = torch.where(has_init & (w_init > 0) & torch.isfinite(ll_init), ll_init, neg)
            cands = torch.stack([ll_opt, ll_init, ll_spike], 1)
            choice = cands.argmax(1).tolist()
        w_l, b_l, wi_l, bi_l, b0_l = (t.tolist() for t in (w, b, w_init, b_init, b0))
        out = []
        for j in range(G):
            if not bool(has_data[j]):
                out.append(None if g_inits is None else g_inits[j])
            elif choice[j] == 0:
                out.append(self._to_g(w_l[j], b_l[j]))
            elif choice[j] == 1:
                out.append(self._to_g(wi_l[j], bi_l[j]))
            else:
                out.append(self._to_g(0.0, b0_l[j]))
        return out

    def _newton_grouped(self, x, s, lf, gidx, G, alpha, beta, free, max_steps: int = 50):
        """Maximise each group's log-likelihood over (alpha = logit w, beta) by Newton's method.

        All groups are updated together, one pass over the entries per evaluation. The
        gradient is exact; the beta curvature of the slab log-density comes from a forward
        difference of its gradient (accurate enough for the step; the fixed point depends only
        on the gradient). Each group has a backtracking line search and stops when the
        predicted gain falls below ``tol * (1 + |loglik|)``; groups whose w leaves
        [1e-4, 1 - 1e-4] stop (the boundary refinement takes over). Returns (alpha, beta).
        """
        cnt = torch.bincount(gidx, minlength=G).to(x.dtype)
        alpha, beta = alpha.clone(), beta.clone()
        active = free.clone()

        def slab_d(b):  # per-entry slab log-density and its derivative in beta
            be = b[gidx].detach().requires_grad_(True)
            with torch.enable_grad():
                lg = self._slab(x, s, be)
                (d,) = torch.autograd.grad(lg.sum(), be)
            return lg.detach(), d

        def loglik(a, lg):
            ae = a[gidx]
            return _segment_sum(torch.logaddexp(lf + tF.logsigmoid(-ae), lg + tF.logsigmoid(ae)), gidx, G)

        with torch.no_grad():
            lg, d1 = slab_d(beta)
            ll = loglik(alpha, lg)
            for _ in range(max_steps):
                if not bool(active.any()):
                    break
                h = 1e-5 * (1.0 + beta.abs())
                _, d1h = slab_d(beta + h)
                d2 = (d1h - d1) / h[gidx]
                ae = alpha[gidx]
                pi = torch.sigmoid(ae)
                r = torch.sigmoid(ae + lg - lf)
                rr = r * (1 - r)
                ga = _segment_sum(r - pi, gidx, G)
                gb = _segment_sum(r * d1, gidx, G)
                pis = torch.sigmoid(alpha)
                haa = _segment_sum(rr, gidx, G) - cnt * pis * (1 - pis)
                hab = _segment_sum(rr * d1, gidx, G)
                hbb = _segment_sum(rr * d1.square() + r * d2, gidx, G)
                # Make -H positive definite (Levenberg shift by the largest eigenvalue of H).
                tr, det = haa + hbb, haa * hbb - hab.square()
                lam_max = 0.5 * tr + torch.sqrt((0.25 * tr.square() - det).clamp_min(0))
                shift = torch.where(lam_max >= 0, lam_max + 1e-8 * (1 + tr.abs()), torch.zeros_like(lam_max))
                naa, nbb, nab = shift - haa, shift - hbb, -hab
                ndet = naa * nbb - nab.square()
                da = (nbb * ga - nab * gb) / ndet
                db = (naa * gb - nab * ga) / ndet
                gain = 0.5 * (ga * da + gb * db)  # predicted increase
                ok = torch.isfinite(da) & torch.isfinite(db)
                active &= ok & (gain > self.tol * (1.0 + ll.abs()))
                if not bool(active.any()):
                    break
                # Limit steps in logit (5) and beta (2), then backtrack per group.
                f = torch.minimum(torch.ones_like(da), torch.minimum(5.0 / da.abs(), 2.0 / db.abs()))
                da, db = da * f, db * f
                t = torch.where(active, torch.ones_like(da), torch.zeros_like(da))
                for _ in range(30):
                    a_try, b_try = alpha + t * da, beta + t * db
                    lg_try = self._slab(x, s, b_try[gidx])
                    ll_try = loglik(a_try, lg_try)
                    good = torch.isfinite(ll_try) & (ll_try >= ll - 1e-12 * (1.0 + ll.abs()))
                    bad = active & (t > 0) & ~good
                    if not bool(bad.any()):
                        break
                    t = torch.where(bad, 0.5 * t, t)
                    t = torch.where(bad & (t < 1e-10), torch.zeros_like(t), t)
                moved = active & (t > 0)
                active &= moved
                alpha = torch.where(moved, alpha + t * da, alpha)
                beta = torch.where(moved, beta + t * db, beta)
                lg, d1 = slab_d(beta)
                ll = loglik(alpha, lg)
                w = torch.sigmoid(alpha)
                active &= (w > 1e-4) & (w < 1 - 1e-4)
        return alpha, beta

    def _gamma(self, x, s, w: Tensor, lg: Tensor):
        """Posterior slab probability and log marginal density per entry (w per entry, in [0, 1])."""
        lf = _norm_logpdf(x, s.square())
        lden = _log_mix_t(w, lf, lg)
        return torch.exp(lg + torch.log(w) - lden), lden

    def _posterior(self, x, s, g, output_lfsr):
        w, b = self._from_g(g)
        mean, mean2, lden, lfsr = self._post_t(x, s, x.new_tensor(min(max(w, 0.0), 1.0)), x.new_tensor(b), output_lfsr)
        return mean, mean2, lden.sum(), lfsr

    def _post_t(self, x, s, w: Tensor, beta: Tensor, output_lfsr: bool):
        """Posterior mean, second moment, per-entry log marginal density and lfsr.

        ``w`` and ``beta`` are broadcastable to ``x`` (one value per entry allows
        several priors, e.g. one per group, in one call).
        """
        raise NotImplementedError


@dataclass
class PointNormalG:
    w: float  # slab weight (1 - pi0)
    sd: float


class PointNormal(_PointFamily):
    """``ebnm_point_normal`` with mode 0 (flashier's default prior). beta = log sd^2."""

    name = "point_normal"

    @staticmethod
    def _slab_fn(x, s, beta):
        return _norm_logpdf(x, s.square() + beta.exp())

    def _beta0_m2(self, m2: Tensor) -> Tensor:
        return torch.log(m2.clamp_min(1e-300))

    def _to_g(self, w, beta):
        return PointNormalG(w, math.exp(0.5 * beta))

    def _from_g(self, g):
        return g.w, 2.0 * math.log(max(g.sd, 1e-300))

    def _post_t(self, x, s, w, beta, output_lfsr):
        s2 = s.square()
        var = beta.exp()
        gamma, lden = self._gamma(x, s, w, _norm_logpdf(x, s2 + var))
        shrink = var / (var + s2)
        m = shrink * x
        v = shrink * s2
        lfsr = (1 - gamma) + gamma * torch.special.ndtr(-m.abs() / v.sqrt()) if output_lfsr else None
        return gamma * m, gamma * (m.square() + v), lden, lfsr

    def _prior_moments(self, g, ref):
        return 0.0, g.w * g.sd**2, 1.0 - g.w / 2.0


@dataclass
class PointLaplaceG:
    w: float
    a: float  # rate (1 / scale)


class PointLaplace(_PointFamily):
    """``ebnm_point_laplace`` with mode 0. beta = log rate."""

    name = "point_laplace"

    @staticmethod
    def _slab_fn(x, s, beta):
        a = beta.exp()
        return torch.logaddexp(_logg_exp_fast(x, s, a), _logg_exp_fast(-x, s, a)) - math.log(2.0)

    def _beta0_m2(self, m2: Tensor) -> Tensor:
        return -0.5 * torch.log((m2 / 2.0).clamp_min(1e-300))

    def _to_g(self, w, beta):
        return PointLaplaceG(w, math.exp(beta))

    def _from_g(self, g):
        return g.w, math.log(max(g.a, 1e-300))

    def _post_t(self, x, s, w, beta, output_lfsr):
        a = beta.exp()
        lg, lg1, lsum = _laplace_slab_terms(x, s, a)
        gamma, lden = self._gamma(x, s, w, lg)
        lam = torch.exp(lg1 - lsum)
        lam = torch.where(torch.isfinite(lsum), lam, torch.full_like(lsum, 0.5))
        m_pos, m2_pos = posterior_moments_exp(x, s, a)
        m_neg, m2_neg = posterior_moments_exp(-x, s, a)
        mean = gamma * (lam * m_pos - (1 - lam) * m_neg)
        mean2 = gamma * (lam * m2_pos + (1 - lam) * m2_neg)
        lfsr = (1 - gamma) + gamma * torch.minimum(lam, 1 - lam) if output_lfsr else None
        return mean, mean2, lden, lfsr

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

    @staticmethod
    def _slab_fn(x, s, beta):
        return _logg_exp_fast(x, s, beta.exp())

    def _beta0_m2(self, m2: Tensor) -> Tensor:
        return -0.5 * torch.log(m2.clamp_min(1e-300))

    def _to_g(self, w, beta):
        return PointExpG(w, math.exp(beta))

    def _from_g(self, g):
        return g.w, math.log(max(g.a, 1e-300))

    def _post_t(self, x, s, w, beta, output_lfsr):
        a = beta.exp()
        gamma, lden = self._gamma(x, s, w, logg_exp_convolved_with_normal(x, s, a))
        m, m2 = posterior_moments_exp(x, s, a)
        return gamma * m, gamma * m2, lden, ((1 - gamma) if output_lfsr else None)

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

    def __init__(self, base: EBNM, groups: Tensor, batched: bool = True):
        super().__init__(base.max_iter, base.tol)
        self.base = base
        # Point priors fit all groups in one vectorised optimisation (much faster on a GPU).
        self.batched = batched and isinstance(base, _PointFamily)
        self.sign = base.sign
        groups = torch.as_tensor(groups).long()
        self.groups = groups
        self.n_groups = int(groups.max()) + 1 if groups.numel() else 0
        self._idx_cache: dict = {}

    def __repr__(self) -> str:
        return f"GroupPrior({self.base!r}, n_groups={self.n_groups})"

    def __getstate__(self):
        # Index caches hold device tensors; rebuild them after unpickling.
        state = dict(self.__dict__)
        state["_idx_cache"] = {}
        state["groups"] = self.groups.cpu()
        return state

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
        g_fit = None
        if self.batched and not fix_g:
            x64, s64 = x.to(torch.float64), s.to(torch.float64)
            gidx = self.groups.to(x.device)
            ok = torch.isfinite(s64) & (s64 > 0)
            g_fit = self.base._estimate_grouped(
                x64[ok], s64[ok], gidx[ok], self.n_groups, None if g_init is None else list(g_init.g)
            )
        if g_fit is not None or (fix_g and self.batched):
            gl = list(g_fit) if g_fit is not None else list(g_init.g)
            return self._posterior_batched(x, s, gl, g_init, output_lfsr)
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

    def _posterior_batched(self, x, s, gl, g_init, output_lfsr):
        """Posteriors of all groups in one call (point families), given fitted priors ``gl``."""
        base = self.base
        dtype = x.dtype
        x64, s64 = x.to(torch.float64), s.to(torch.float64)
        gidx = self.groups.to(x.device)
        gs = [gj if gj is not None else (None if g_init is None else g_init.g[j]) for j, gj in enumerate(gl)]
        pars = [base._from_g(gj if gj is not None else base._null_g(x64)) for gj in gs]
        W = x64.new_tensor([min(max(w, 0.0), 1.0) for w, _ in pars])
        B = x64.new_tensor([b for _, b in pars])
        ok = torch.isfinite(s64) & (s64 > 0)
        all_ok = bool(ok.all())
        mean = torch.zeros_like(x64)
        mean2 = torch.zeros_like(x64)
        lfsr = torch.ones_like(x64) if output_lfsr else None
        if all_ok:
            mean, mean2, lden, lf = base._post_t(x64, s64, W[gidx], B[gidx], output_lfsr)
            if output_lfsr:
                lfsr = lf
            ll = lden.sum()
        else:
            m, m2, lden, lf = base._post_t(x64[ok], s64[ok], W[gidx[ok]], B[gidx[ok]], output_lfsr)
            mean[ok], mean2[ok] = m, m2
            if output_lfsr:
                lfsr[ok] = lf
            ll = lden.sum()
            # Entries without information: posterior = their group's prior.
            for j in torch.unique(gidx[~ok]).tolist():
                gj = gs[j] if gs[j] is not None else base._null_g(x64)
                pm, pm2, plfsr = base._prior_moments(gj, x64)
                sel = (~ok) & (gidx == j)
                mean[sel], mean2[sel] = pm, pm2
                if output_lfsr:
                    lfsr[sel] = plfsr
        mean2 = torch.maximum(mean2, mean.square())
        return EBNMResult(mean.to(dtype), mean2.to(dtype), ll, GroupG(gs), None if lfsr is None else lfsr.to(dtype))


def subset_prior(ebnm: EBNM, idx: Tensor) -> EBNM:
    """Restrict a prior to a subset of entries (only matters for :class:`GroupPrior`)."""
    if isinstance(ebnm, GroupPrior):
        sub = GroupPrior(ebnm.base, ebnm.groups.to(idx.device)[idx].cpu(), batched=ebnm.batched)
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
