flashier-style EBMF (``cebmf_torch.flash``)
===========================================

:class:`cebmf_torch.flash.Flash` reimplements the fitting algorithms of the R
package `flashier <https://github.com/willwerscheid/flashier>`_ on PyTorch, so
that the same models can be fitted to large matrices on a GPU. It uses
flashier's variational objective (ELBO) and bookkeeping; fits can be compared
with flashier number for number.

.. contents::
   :local:

Model and algorithms
--------------------

.. math::

   Y = \sum_k \ell_k f_k^\top + E, \qquad E_{ij} \sim N(0, 1/\tau_{ij}),
   \qquad \ell_k \sim g^{(k)}_\ell, \; f_k \sim g^{(k)}_f,

where the priors :math:`g` are estimated by empirical Bayes (one empirical
Bayes normal means problem per factor and side). The engine provides:

=====================================  ==========================================
flashier                               ``Flash``
=====================================  ==========================================
``flash_init(data, S, var_type)``      ``Flash(data, S=..., var_type=...)``
``flash_greedy(Kmax, ebnm_fn)``        ``.greedy(Kmax, ebnm=...)``
``flash_backfit()``                    ``.backfit()`` (extrapolation on by default)
``flash_nullcheck()``                  ``.nullcheck()``
``flash_factors_init(init)``           ``.factors_init(L, F, ebnm=...)``
``flash_factors_fix(kset, which_dim)`` ``.factors_fix(kset, which_dim=...)``
``flash_add_intercept(rowwise=TRUE)``  ``.add_intercept()``
``fl$L_pm``, ``fl$F_lfsr``, ``fl$pve`` ``.result()`` (:class:`FlashResult`)
``flash(...)``                         :func:`cebmf_torch.flash.flash`
=====================================  ==========================================

Methods return the ``Flash`` object, so calls can be chained::

    from cebmf_torch.flash import Flash

    fl = Flash(Y, var_type=2)                 # residual variance per column
    fl.add_intercept(ebnm="normal")
    fl.greedy(Kmax=50, ebnm="point_laplace").backfit().nullcheck()
    res = fl.result()                         # L_pm, F_pm, L_psd, F_psd, L_lfsr, F_lfsr, pve, elbo

Priors
------

``ebnm`` takes a name or an :class:`~cebmf_torch.flash.EBNM` instance, or a
pair ``(loadings prior, factors prior)``. Point priors fix the mode at zero, as
ebnm does by default.

======================== ============================= =====================================
name                     ebnm function                 notes
======================== ============================= =====================================
``point_normal``         ``ebnm_point_normal``         flashier's default
``point_laplace``        ``ebnm_point_laplace``
``point_exponential``    ``ebnm_point_exponential``    nonnegative
``normal``               ``ebnm_normal``               e.g. for intercepts
``normal_scale_mixture`` ``ebnm_normal_scale_mixture`` grid differs from ebnm's (see below)
======================== ============================= =====================================

The parametric families agree with ebnm 1.1-42 in log-likelihood (to 1e-6),
posterior moments and lfsr (to about 1e-4). ``normal_scale_mixture`` uses
cebmf_torch's scale grid, which is finer than ebnm's, so its fit is close to but
not identical with ebnm's.

:class:`~cebmf_torch.flash.GroupPrior` fits a separate prior per group of
entries, like ebnm's ``ebnm_group``. On the loadings of stacked data (rows from
several cell lines, say) each group gets its own sparsity and scale, so a factor
can be strong in one group and absent from another. For the point priors, all
groups are fitted at once: one Newton iteration per group on (logit w, slab
parameter), each pass over the entries serving all groups, with its own line
search and stopping rule. This converges in a few steps where one L-BFGS run
over all groups' parameters needed hundreds of evaluations (and stopped at its
iteration cap); ``_PointFamily.grouped_solver = "lbfgs"`` restores that solver.

Residual variance
-----------------

``var_type`` follows flashier: ``0`` (constant), ``1`` (per row), ``2`` (per
column) and ``(1, 2)`` (Kronecker, flashier's ``c(1, 2)``: the precision of entry
(i, j) is :math:`\tau_{ij} = \tau^{(1)}_i \tau^{(2)}_j`). In addition,
``var_type="group_column"`` estimates one variance per (row group, column), given
``row_groups``. With known standard errors ``S`` (scalar, row or column vector, or
matrix) and ``var_type=None`` the noise is fixed.

Known and estimated variance can be combined by passing both ``S`` and
``var_type``. As in flashier, the shape of ``S`` decides the model:

* **Noisy** -- ``S`` is an N x P matrix, or a vector along the other dimension (one SE
  per column with ``var_type=1``, per row with ``var_type=2``, either with
  ``var_type=0``): :math:`\mathrm{Var}(E_{ij}) = S_{ij}^2 + \sigma^2_c`, with
  :math:`\sigma^2_c` estimated per cell of ``var_type`` (overall, row, column or
  (group, column)).
* **Bounded** -- ``S`` is a scalar, or a vector along the dimension of ``var_type``: the
  variance is estimated as without ``S``, but the SD is at least ``S`` (flashier's
  ``pmin(1/S^2, tau)``).

For the noisy model each :math:`\sigma^2_c` minimises
:math:`\sum_{ij \in c} \log(S_{ij}^2 + x) + E[R_{ij}^2] / (S_{ij}^2 + x)` over
:math:`x \ge 0` (flashier's ``optimize.noisy``); all cells are solved at once by a
Newton iteration safeguarded by bisection. ``result().extra_sd`` holds
:math:`\sigma_c` and ``residuals_sd`` is ``None``, as in flashier. Like Kronecker
variance, the noisy model keeps the posterior-variance part of :math:`E[R^2]` as an
N x P matrix, and :math:`S^2` as another. Backfit extrapolation moves
:math:`\sigma^2_c` (flashier moves the precisions :math:`\tau_{ij}`); this changes the
path, not the fixed point. ``var_type="group_column"`` with an ``S`` matrix gives
:math:`S_{ij}^2 + \sigma^2_{g(i), j}`, e.g. per-construct standard errors plus an extra
variance per (cell line, gene). The noisy Kronecker model is not implemented
(flashier has it only for data without missing entries).

As in flashier, the Kronecker precisions are estimated by alternating
:math:`\tau^{(1)}_i = n_i / \sum_j \tau^{(2)}_j E[R_{ij}^2]` and
:math:`\tau^{(2)}_j = p_j / \sum_i \tau^{(1)}_i E[R_{ij}^2]` (:math:`n_i`,
:math:`p_j`: observed entries in row i and column j) after every factor update,
warm-started at the current values. Only the product :math:`\tau^{(1)}_i
\tau^{(2)}_j` is identified, so ``residuals_sd`` is a pair (row SDs, column SDs)
whose outer product gives the SD of each entry. These updates need the expected
squared residuals entry by entry, so the engine keeps one more N x P matrix (the
posterior-variance part of :math:`E[R^2]`) and makes a few passes over the data
per update.

Stacked data sets
-----------------

For rows from several groups (e.g. Perturb-seq constructs from several cell
lines), use a variance per (group, column), one intercept per group and, if
wanted, group-specific priors on the loadings::

    from cebmf_torch.flash import Flash, GroupPrior, get_prior

    fl = Flash(Y, var_type="group_column", row_groups=line_of_row)
    fl.add_intercept(groups=True)            # one fixed baseline per line
    lprior = GroupPrior(get_prior("point_laplace"), fl.row_groups)
    fl.greedy(Kmax=100, ebnm=(lprior, "point_laplace")).backfit().nullcheck()

Factors added with :meth:`~cebmf_torch.flash.Flash.factors_init` (for
example fixed covariates) are not scored until they are updated. As in
flashier, while any factor is unscored the greedy step accepts every non-zero
new factor, so it does not stop when the ELBO stops rising and runs to
``Kmax``. To keep the stopping rule, update such factors first, e.g.
``fl.backfit(kset=covariate_factors)``, before ``fl.greedy(...)``.

Missing entries (NaN) are skipped, so genes that are not measured in a group
can simply be left missing in that group's rows.

Checkpoints
-----------

Long fits can be saved and resumed. :meth:`~cebmf_torch.flash.Flash.save` writes the
factors, fitted priors, fixed entries, noise and history (not the data);
:meth:`~cebmf_torch.flash.Flash.load` restores them given the same data and settings and
checks that the ELBO is unchanged. ``greedy`` and ``backfit`` take ``checkpoint=path`` and
``checkpoint_every=seconds`` to save periodically; the saved ``extra`` dict (``stage``,
``iteration``) is available as ``fl.checkpoint_extra`` after loading::

    fl.greedy(Kmax=200, ebnm=..., checkpoint="fit.pt")
    ...
    fl = Flash.load("fit.pt", Y, var_type="group_column", row_groups=lines)
    if fl.checkpoint_extra["stage"] == "greedy_done":
        fl.backfit(checkpoint="fit.pt")

Computation
-----------

The engine keeps the data, the observed mask and the residual matrix
:math:`R = Z \odot (Y - LF^\top)` on the device. A factor update costs O(NP),
whatever the number of factors: the factor side statistics are computed from
the current :math:`R` (the F side corrects for the new loadings, which are not
yet in :math:`R`), and :math:`R` is then changed once, by a rank-two term, for
both sides. Sums over the N x P matrix are done in row blocks
(``block_elems``) to bound temporary memory; when the rows are sorted by group
(e.g. stacked cell lines), blocks do not cross group boundaries. When the
rows of a block share their missing columns (e.g. genes not expressed in a
cell line), apart from at most 1% of the block's entries (e.g. each
construct's own target gene), the block's mask is kept as that column pattern
plus a list of exceptions (``structured_mask``, default): products with the
mask and the masking of rank updates then cost O(P) plus the number of
exceptions instead of a pass over the block. Two N x P caches trade memory
for time and can be turned off: the float observed mask (``cache_mask``; only
kept for blocks without a column structure) and, for noisy variance, the
precisions
:math:`1/(S^2 + \sigma^2)` between updates of :math:`\sigma^2`
(``cache_precision``). Use ``dtype=torch.float64`` (default) when ELBO
differences matter: flashier's convergence tolerance is
:math:`\sqrt{\epsilon}\,NP`.

On a GPU, the prior fits are limited by kernel launches, not arithmetic. The
slab log-densities of the point priors are therefore compiled with
``torch.compile`` (size-generic kernels, compiled once per session), which
makes a prior fit about twice as fast. Control this with
``cebmf_torch.flash.set_compile`` or the environment variable
``CEBMF_FLASH_COMPILE`` (``auto``: CUDA only, the default; ``1``; ``0``); if
compiling fails, the fit continues uncompiled with a warning. The first
compile takes about half a minute; set ``TORCHINDUCTOR_CACHE_DIR`` to shared
storage in batch jobs so that later jobs reuse the kernels (a few seconds).

Not implemented yet: tensors, low-rank or sparse data input, posterior
samplers, noisy Kronecker variance, parallel backfits and timeouts.
