"""Tests of the flashier-style engine (cebmf_torch.flash) against ebnm / flashier.

Reference values come from tests/fixtures/generate_flash_reference.R (ebnm 1.1-42,
flashier 1.0.60).
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cebmf_torch.flash import Flash, GroupPrior, get_prior

FIXTURES = Path(__file__).parent / "fixtures"
EBNM_CASES = json.loads((FIXTURES / "ebnm_flash_reference.json").read_text())
FLASH_CASES = json.loads((FIXTURES / "flash_reference.json").read_text())

PARAMETRIC = ["point_normal", "point_laplace", "point_exponential", "normal"]


def _case(family):
    return next(c for c in EBNM_CASES if c["family"] == family)


# ----------------------------------------------------------------------------- EBNM
@pytest.mark.parametrize("family", PARAMETRIC)
def test_ebnm_matches_r(family):
    c = _case(family)
    x = torch.tensor(c["x"], dtype=torch.float64)
    s = torch.tensor(c["s"], dtype=torch.float64)
    res = get_prior(family)(x, s, output_lfsr=True)
    assert float(res.log_lik) == pytest.approx(c["log_lik"], abs=1e-6)
    np.testing.assert_allclose(res.mean.numpy(), c["mean"], atol=1e-4)
    np.testing.assert_allclose(res.mean2.numpy(), c["mean2"], atol=5e-4, rtol=1e-4)
    np.testing.assert_allclose(res.lfsr.numpy(), c["lfsr"], atol=1e-4)


def test_normal_scale_mixture_close_to_r():
    """Different grids: our log-likelihood should be at least as good up to a small margin."""
    c = _case("normal_scale_mixture")
    x = torch.tensor(c["x"], dtype=torch.float64)
    s = torch.tensor(c["s"], dtype=torch.float64)
    res = get_prior("normal_scale_mixture")(x, s, output_lfsr=True)
    assert float(res.log_lik) > c["log_lik"] - 1.0
    assert np.corrcoef(res.mean.numpy(), c["mean"])[0, 1] > 0.99
    assert ((res.lfsr.numpy() < 0.05) == (np.array(c["lfsr"]) < 0.05)).mean() > 0.95


@pytest.mark.parametrize("family", PARAMETRIC + ["normal_scale_mixture"])
def test_ebnm_fixed_g_and_infinite_s(family):
    c = _case(family)
    x = torch.tensor(c["x"], dtype=torch.float64)
    s = torch.tensor(c["s"], dtype=torch.float64)
    solver = get_prior(family)
    fit = solver(x, s, output_lfsr=True)
    again = solver(x, s, g_init=fit.g, fix_g=True, output_lfsr=True)
    torch.testing.assert_close(again.mean, fit.mean)
    torch.testing.assert_close(again.lfsr, fit.lfsr)
    # Entries without information: posterior = prior, left out of the likelihood.
    s_inf = s.clone()
    s_inf[[3, 17]] = math.inf
    res = solver(x, s_inf, g_init=fit.g, fix_g=True, output_lfsr=True)
    keep = torch.ones_like(x, dtype=torch.bool)
    keep[[3, 17]] = False
    ref = solver(x[keep], s[keep], g_init=fit.g, fix_g=True)
    assert float(res.log_lik) == pytest.approx(float(ref.log_lik))
    assert float(res.mean[3]) == pytest.approx(float(res.mean[17]))
    assert torch.isfinite(res.mean2).all()


def test_point_prior_never_worse_than_warm_start():
    c = _case("point_laplace")
    x = torch.tensor(c["x"], dtype=torch.float64)
    s = torch.tensor(c["s"], dtype=torch.float64)
    solver = get_prior("point_laplace")
    best = solver(x, s)
    # A warm start at the optimum must not move to a worse fit.
    again = solver(x, s, g_init=best.g)
    assert float(again.log_lik) >= float(best.log_lik) - 1e-9


def test_group_prior_with_one_group_equals_base():
    c = _case("point_normal")
    x = torch.tensor(c["x"], dtype=torch.float64)
    s = torch.tensor(c["s"], dtype=torch.float64)
    base = get_prior("point_normal")
    a = base(x, s, output_lfsr=True)
    b = GroupPrior(base, torch.zeros(len(x), dtype=torch.long))(x, s, output_lfsr=True)
    torch.testing.assert_close(a.mean, b.mean)
    assert float(a.log_lik) == pytest.approx(float(b.log_lik))


def test_group_prior_fits_groups_separately():
    c = _case("point_normal")
    x = torch.tensor(c["x"], dtype=torch.float64)
    s = torch.tensor(c["s"], dtype=torch.float64)
    groups = torch.arange(len(x)) % 2
    res = GroupPrior(get_prior("point_normal"), groups)(x, s)
    ll = sum(float(get_prior("point_normal")(x[groups == j], s[groups == j]).log_lik) for j in (0, 1))
    assert float(res.log_lik) == pytest.approx(ll)
    assert len(res.g.g) == 2


# ---------------------------------------------------------------------------- flash
def _matrix(v):
    a = np.array(v, dtype=float)
    a[a == -999] = np.nan
    return a


def _abs_cos(A, B):
    """|cosine| between matching columns of A and B."""
    return np.abs((A * B).sum(0)) / (np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0))


@pytest.mark.parametrize("case", FLASH_CASES, ids=[c["name"] for c in FLASH_CASES])
def test_flash_matches_flashier(case):
    Y = _matrix(case["Y"])
    S = None if case.get("S") is None else np.array(case["S"], dtype=float)
    var_type = None if case["var_type"] == "none" else case["var_type"]
    prior = "point_laplace" if "_pl" in case["name"] else "point_normal"
    fl = Flash(Y, S=S, var_type=var_type, device="cpu", verbose=0)
    if case["intercept"]:
        fl.add_intercept()
    assert fl.obj == pytest.approx(case["elbo_init"], abs=1e-4)
    fl.greedy(Kmax=case["Kmax"], ebnm=prior)
    assert fl.K == case["k_greedy"]
    assert fl.obj == pytest.approx(case["elbo_greedy"], abs=0.5)
    fl.backfit()
    fl.nullcheck()
    res = fl.result()
    assert res.n_factors == case["n_factors"]
    assert res.elbo == pytest.approx(case["elbo"], abs=0.05)

    K = res.n_factors
    L_r = np.array(case["L_pm"]).reshape(-1, K)
    F_r = np.array(case["F_pm"]).reshape(-1, K)
    np.testing.assert_allclose(res.fitted(), L_r @ F_r.T, atol=0.02)
    np.testing.assert_allclose(res.pve, case["pve"], atol=2e-3)
    if case["residuals_sd"]:
        np.testing.assert_allclose(res.residuals_sd, case["residuals_sd"], rtol=1e-3)
    if case.get("noisy_extra_var") is not None:
        # Noisy variance: the estimated variance added to S^2, per row / column / overall.
        np.testing.assert_allclose(res.extra_sd**2, case["noisy_extra_var"], atol=1e-3)
    if case.get("residuals_sd_kron"):
        # Row and column SDs are identified only up to a common scale: compare the products.
        rows, cols = (np.array(v) for v in case["residuals_sd_kron"])
        np.testing.assert_allclose(np.outer(*res.residuals_sd), np.outer(rows, cols), rtol=1e-3)

    # Factors come in the same (greedy) order as in flashier; signs may differ.
    assert (_abs_cos(F_r, res.F_pm) > 0.99).all()
    assert (_abs_cos(L_r, res.L_pm) > 0.99).all()
    # Same optimum (ELBO within 1e-3): lfsr must agree closely. Otherwise the fits sit at
    # slightly different optima (e.g. a weakly identified rotation of two factors) and
    # borderline entries can move; then only the bulk and the calls are compared.
    same_optimum = abs(res.elbo - case["elbo"]) < 1e-3
    for name in ("L_lfsr", "F_lfsr"):
        ref = case.get(name)
        if ref is None:
            continue
        ref = np.array([[np.nan if v in ("NA", None) else v for v in row] for row in ref], dtype=float)
        ours = getattr(res, name)
        assert (np.isfinite(ref) == np.isfinite(ours)).all()
        both = np.isfinite(ref)
        diff = np.abs(ours[both] - ref[both])
        if same_optimum:
            assert diff.max() < 0.02
        else:
            assert np.quantile(diff, 0.95) < 0.05
        for cut in (0.01, 0.05):
            agree = ((ours[both] < cut) == (ref[both] < cut)).mean()
            assert agree > (0.99 if same_optimum else 0.97)


def _stacked(seed=0, G=3, n=60, P=50, K=3, missing_block=0.3):
    """Rows from G groups with group-specific noise per column and missing column blocks."""
    rng = np.random.default_rng(seed)
    N = G * n
    groups = np.repeat(np.arange(G), n)
    L = rng.normal(size=(N, K)) * (rng.random((N, K)) < 0.3)
    L[groups == 0, 2] = 0.0  # factor 3 absent in group 0
    F = rng.normal(size=(P, K)) * (rng.random((P, K)) < 0.5)
    sd = rng.uniform(0.2, 0.8, size=(G, P))
    Y = L @ F.T + rng.normal(size=(N, P)) * sd[groups]
    Y += rng.normal(size=(G, P))[groups]  # group intercepts
    for g in range(G):
        cols = rng.random(P) < missing_block
        Y[np.ix_(groups == g, cols)] = np.nan
    return Y, groups


def test_group_column_with_one_group_equals_column():
    Y, _ = _stacked()
    a = Flash(Y, var_type=2, device="cpu", verbose=0).greedy(Kmax=3)
    b = Flash(Y, var_type="group_column", row_groups=np.zeros(len(Y)), device="cpu", verbose=0).greedy(Kmax=3)
    assert a.K == b.K
    assert a.obj == pytest.approx(b.obj, abs=1e-6)
    torch.testing.assert_close(a.noise.tau, b.noise.tau[0])


def test_grouped_model_monotone_and_consistent():
    Y, groups = _stacked()
    fl = Flash(Y, var_type="group_column", row_groups=groups, device="cpu", verbose=0)
    fl.add_intercept(groups=True)
    lprior = GroupPrior(get_prior("point_laplace"), torch.as_tensor(groups))
    fl.greedy(Kmax=4, ebnm=(lprior, get_prior("point_laplace")))
    assert fl.K >= 3 + 2
    # One sequential sweep never decreases the ELBO.
    for _ in range(3):
        for k in range(fl.K):
            before = fl.obj
            fl._update_factor(k, warmstart=True)
            assert fl.obj >= before - 1e-8
    fl.backfit()
    fl.nullcheck()
    # Incremental bookkeeping equals a recomputation from scratch.
    obj = fl.obj
    fl._recompute_R()
    fl._refresh_R2()
    for k in range(fl.K):
        fl.V[k] = fl._variance_term(k)
    fl._update_tau_and_obj(update_tau=False)
    assert fl.obj == pytest.approx(obj, abs=1e-6)
    res = fl.result()
    # Intercepts are fixed: no lfsr on their loadings.
    assert np.isnan(res.L_lfsr[:, :3]).all()
    assert res.residuals_sd.shape == (3, Y.shape[1])
    # The factor that is absent from group 0 has a near-null prior there.
    free = list(range(3, fl.K))
    w0 = [fl.g[k][0].g[0].w for k in free]
    assert min(w0) < 0.2


def test_grouped_intercept_recovers_group_means():
    rng = np.random.default_rng(3)
    groups = np.repeat([0, 1], 100)
    mu = rng.normal(size=(2, 30)) * 2
    Y = mu[groups] + rng.normal(size=(200, 30)) * 0.1
    fl = Flash(Y, var_type="group_column", row_groups=groups, device="cpu", verbose=0)
    ks = fl.add_intercept(groups=True)
    F = fl.F[:, ks].numpy()
    np.testing.assert_allclose(F.T, Y.reshape(2, 100, 30).mean(1), atol=0.05)


def test_float32_runs():
    Y, groups = _stacked(seed=4)
    fl = Flash(Y, var_type=2, dtype=torch.float32, device="cpu", verbose=0)
    fl.greedy(Kmax=3, ebnm="point_laplace").backfit(maxiter=50).nullcheck()
    res = fl.result()
    assert res.n_factors >= 2
    assert np.isfinite(res.elbo)


@pytest.mark.parametrize("family", ["point_normal", "point_laplace", "point_exponential"])
def test_batched_group_prior_equals_loop(family):
    """The vectorised fit over groups reaches the same per-group optima as fitting each group alone."""
    rng = np.random.default_rng(0)
    G, n = 6, 300
    groups = np.repeat(np.arange(G), n)
    parts = []
    for g in range(G):
        if g == 0:
            theta = np.zeros(n)  # no signal: w -> 0
        elif g == 1:
            theta = rng.laplace(0, 2, n)  # dense: w -> 1
        else:
            theta = np.where(rng.random(n) < 0.1 * g, rng.laplace(0, 1 + 0.3 * g, n), 0.0)
        if family == "point_exponential":
            theta = np.abs(theta)
        parts.append(theta + rng.normal(0, 0.7, n))
    x = torch.tensor(np.concatenate(parts))
    s = torch.full_like(x, 0.7)
    gl = torch.as_tensor(groups)
    base = get_prior(family)
    loop = GroupPrior(base, gl, batched=False)(x, s, output_lfsr=True)
    bat = GroupPrior(base, gl, batched=True)(x, s, output_lfsr=True)
    for j in range(G):
        sel = gl == j
        ll_loop = float(base(x[sel], s[sel], g_init=loop.g.g[j], fix_g=True).log_lik)
        ll_bat = float(base(x[sel], s[sel], g_init=bat.g.g[j], fix_g=True).log_lik)
        assert ll_bat == pytest.approx(ll_loop, abs=1e-5)
    assert (bat.lfsr - loop.lfsr).abs().max() < 5e-3
    # A warm start from the batched fit does not get worse.
    again = GroupPrior(base, gl)(x, s, g_init=bat.g)
    assert float(again.log_lik) >= float(bat.log_lik) - 1e-8


def test_save_load_roundtrip_and_resume(tmp_path):
    """A saved fit restores to the same ELBO and state; a resumed backfit keeps improving."""
    Y, groups = _stacked(seed=5)
    kw = {"var_type": "group_column", "row_groups": groups, "device": "cpu", "verbose": 0}
    fl = Flash(Y, **kw)
    fl.add_intercept(groups=True)
    lprior = GroupPrior(get_prior("point_laplace"), torch.as_tensor(groups))
    ck = tmp_path / "fit.pt"
    fl.greedy(Kmax=3, ebnm=(lprior, "point_laplace"), checkpoint=str(ck), checkpoint_every=0.0)
    assert ck.exists()
    fl.backfit(maxiter=3)
    fl.save(str(ck), extra={"stage": "test"})

    back = Flash.load(str(ck), Y, **kw)
    assert back.checkpoint_extra == {"stage": "test"}
    assert back.K == fl.K
    assert back.obj == pytest.approx(fl.obj, abs=1e-6)
    torch.testing.assert_close(back.R, fl.R)
    torch.testing.assert_close(back.noise.tau, fl.noise.tau)
    assert [fx is None for fx in back.fix] == [fx is None for fx in fl.fix]
    # Continue both identically: same next step.
    fl.backfit(maxiter=2, extrapolate=False)
    back.backfit(maxiter=2, extrapolate=False)
    assert back.obj == pytest.approx(fl.obj, abs=1e-6)
    res = back.result()
    assert np.isnan(res.L_lfsr[:, :3]).all()  # fixed intercept loadings


def test_load_rejects_other_data(tmp_path):
    Y, groups = _stacked(seed=6)
    fl = Flash(Y, var_type=2, device="cpu", verbose=0).greedy(Kmax=1)
    ck = tmp_path / "fit.pt"
    fl.save(str(ck))
    with pytest.raises(ValueError):
        Flash.load(str(ck), Y[:-1], var_type=2, device="cpu", verbose=0)
    with pytest.raises(ValueError):
        Flash.load(str(ck), Y, var_type=0, device="cpu", verbose=0)


# ------------------------------------------------------------------ Kronecker noise
def _kron_data(seed=0, N=90, P=40, K=2, missing=0.1):
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(N, K)) * (rng.random((N, K)) < 0.4) * 2
    F = rng.normal(size=(P, K)) * (rng.random((P, K)) < 0.5)
    sd = np.outer(rng.uniform(0.5, 1.5, N), rng.uniform(0.3, 1.2, P))
    Y = L @ F.T + rng.normal(size=(N, P)) * sd
    Y[rng.random((N, P)) < missing] = np.nan
    return Y


def _kron_W(fl):
    """W recomputed from scratch: Z * (L2 F2' - L^2 F^2')."""
    W = fl.L2 @ fl.F2.T - fl.L.square() @ fl.F.square().T
    return W.masked_fill(~fl.Z, 0.0)


@pytest.mark.parametrize("var_type", [(1, 2), [2, 1], "kronecker"])
def test_kronecker_var_type_spellings(var_type):
    fl = Flash(_kron_data(), var_type=var_type, device="cpu", verbose=0)
    assert fl.noise.kind == "kronecker"
    assert fl.noise.tau.shape == (fl.N + fl.P,)


def test_kronecker_bookkeeping_and_fixed_point():
    """W tracks the factors through greedy, backfit (with extrapolation) and nullcheck, and the
    estimated tau satisfies the moment equations sum_j tau_ij E[R_ij^2] = n_i (and for columns)."""
    fl = Flash(_kron_data(seed=1), var_type=(1, 2), device="cpu", verbose=0)
    fl.add_intercept()
    fl.greedy(Kmax=4, ebnm="point_laplace")
    torch.testing.assert_close(fl.W, _kron_W(fl))
    fl.backfit().nullcheck()
    assert len(fl.W_rec[0].T) == fl.K
    torch.testing.assert_close(fl.W, _kron_W(fl))
    fl._update_tau_and_obj()
    t1, t2 = fl.noise.split()
    ER2 = (fl.R.square() + fl.W).masked_fill(~fl.Z, 0.0)
    n1, n2 = fl.noise.split(fl.noise.counts)
    torch.testing.assert_close(t1 * (ER2 @ t2), n1, rtol=1e-5, atol=0)
    torch.testing.assert_close(t2 * (ER2.T @ t1), n2, rtol=1e-5, atol=0)
    # The closed-form ELBO equals the direct expected log-likelihood at the fixed point.
    tau = torch.outer(t1, t2)
    direct = -0.5 * torch.where(fl.Z, math.log(2 * math.pi) - torch.log(tau) + tau * ER2, 0.0).sum()
    assert float(fl.KL.sum() + direct) == pytest.approx(fl.obj, abs=1e-4)
    rows, cols = fl.result().residuals_sd
    assert rows.shape == (fl.N,) and cols.shape == (fl.P,)


def test_kronecker_save_load(tmp_path):
    Y = _kron_data(seed=2)
    kw = {"var_type": (1, 2), "device": "cpu", "verbose": 0}
    fl = Flash(Y, **kw).greedy(Kmax=3)
    fl.backfit(maxiter=3)
    ck = tmp_path / "fit.pt"
    fl.save(str(ck))
    back = Flash.load(str(ck), Y, **kw)
    assert back.obj == pytest.approx(fl.obj, abs=1e-8)
    torch.testing.assert_close(back.W, fl.W)
    fl.backfit(maxiter=2, extrapolate=False)
    back.backfit(maxiter=2, extrapolate=False)
    assert back.obj == pytest.approx(fl.obj, abs=1e-6)


def test_kronecker_rejects_known_S():
    Y = _kron_data()
    with pytest.raises(NotImplementedError):
        Flash(Y, S=0.5, var_type=(1, 2), device="cpu", verbose=0)
    with pytest.raises(NotImplementedError):
        Flash(Y, S=np.full(Y.shape, 0.5), var_type=(1, 2), device="cpu", verbose=0)
    with pytest.raises(ValueError):
        Flash(Y, var_type=(0, 2), device="cpu", verbose=0)


# ------------------------------------------------------------- noisy / bounded noise
def _noisy_data(seed=0, N=80, P=50, K=2, missing=0.1):
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(N, K)) * (rng.random((N, K)) < 0.4) * 2
    F = rng.normal(size=(P, K)) * (rng.random((P, K)) < 0.5)
    S = rng.uniform(0.2, 0.8, size=(N, P))
    extra = rng.uniform(0.0, 0.6, size=P)
    Y = L @ F.T + rng.normal(size=(N, P)) * np.sqrt(S**2 + extra**2)
    Y[rng.random((N, P)) < missing] = np.nan
    return Y, S


@pytest.mark.parametrize(
    ("S_shape", "var_type", "kind"),
    [
        ("scalar", 1, "row"),  # SD >= S
        ("cols", 2, "column"),  # SD_j >= S_j
        ("rows", 1, "row"),
        ("cols", 1, "noisy"),  # S_j^2 + sigma_i^2
        ("rows", 2, "noisy"),
        ("rows", 0, "noisy"),
        ("matrix", 2, "noisy"),
        ("matrix", 0, "noisy"),
    ],
)
def test_S_with_var_type_follows_flashier(S_shape, var_type, kind):
    Y, S = _noisy_data()
    S_arg = {"scalar": 0.5, "rows": S[:, 0], "cols": S[0], "matrix": S}[S_shape]
    fl = Flash(Y, S=S_arg, var_type=var_type, device="cpu", verbose=0)
    assert fl.noise.kind == kind
    fl.greedy(Kmax=2)
    if kind != "noisy":
        sd = fl.result().residuals_sd
        assert (sd >= np.broadcast_to(np.asarray(S_arg), sd.shape) - 1e-9).all()


def test_noisy_estimate_is_the_cell_minimum():
    """sigma^2 per column minimises f(x) = sum log(S2 + x) + E[R^2] / (S2 + x) (checked on a grid)."""
    Y, S = _noisy_data(seed=3)
    fl = Flash(Y, S=S, var_type=2, device="cpu", verbose=0).greedy(Kmax=2)
    sig2 = fl.noise.tau.numpy()
    E = (fl.R.square() + fl.W).numpy()
    Z = fl.Z.numpy()
    S2 = S**2
    for j in range(fl.P):
        e, s2 = E[Z[:, j], j], S2[Z[:, j], j]

        def f(x, e=e, s2=s2):
            return np.sum(np.log(s2 + x) + e / (s2 + x))

        grid = np.linspace(0, max(np.max(e - s2), 1e-12), 2001)
        best = grid[np.argmin([f(x) for x in grid])]
        assert f(sig2[j]) <= f(best) + 1e-8


def test_noisy_with_tiny_S_matches_estimated_variance():
    Y, _ = _noisy_data(seed=4)
    a = Flash(Y, var_type=2, device="cpu", verbose=0).greedy(Kmax=2)
    b = Flash(Y, S=np.full(Y.shape, 1e-5), var_type=2, device="cpu", verbose=0).greedy(Kmax=2)
    assert b.noise.kind == "noisy"
    assert b.obj == pytest.approx(a.obj, rel=1e-6)
    np.testing.assert_allclose(b.result().extra_sd, a.result().residuals_sd, rtol=1e-4)


def test_noisy_group_column():
    """Noisy variance per (row group, column): one group equals per-column noisy variance, and the
    grouped fit gives every group its own sigma^2."""
    Y, groups = _stacked(seed=7)
    S = np.random.default_rng(7).uniform(0.1, 0.4, size=Y.shape)
    one = Flash(Y, S=S, var_type="group_column", row_groups=np.zeros(len(Y)), device="cpu", verbose=0)
    col = Flash(Y, S=S, var_type=2, device="cpu", verbose=0)
    one.greedy(Kmax=2)
    col.greedy(Kmax=2)
    assert one.obj == pytest.approx(col.obj, abs=1e-6)
    fl = Flash(Y, S=S, var_type="group_column", row_groups=groups, device="cpu", verbose=0)
    assert fl.noise.kind == "noisy" and fl.noise.cells == "group_column"
    fl.add_intercept(groups=True)
    fl.greedy(Kmax=3).backfit(maxiter=20)
    torch.testing.assert_close(fl.W, _kron_W(fl))
    res = fl.result()
    assert res.extra_sd.shape == (3, Y.shape[1])
    assert res.residuals_sd is None


def test_noisy_save_load(tmp_path):
    Y, S = _noisy_data(seed=5)
    kw = {"S": S, "var_type": 1, "device": "cpu", "verbose": 0}
    fl = Flash(Y, **kw).greedy(Kmax=2)
    fl.backfit(maxiter=3)
    ck = tmp_path / "fit.pt"
    fl.save(str(ck))
    back = Flash.load(str(ck), Y, **kw)
    assert back.obj == pytest.approx(fl.obj, abs=1e-8)
    with pytest.raises(ValueError):
        Flash.load(str(ck), Y, S=S, var_type=2, device="cpu", verbose=0)


def test_noisy_float32_matches_float64_with_small_S():
    """Regression: a few tiny S entries make f'(0) huge, so false-position steps from x = 0 are
    tiny; in float32 these were mistaken for convergence (sqrt(eps) step test)."""
    Y, groups = _stacked(seed=8, n=100, P=60)
    rng = np.random.default_rng(8)
    S = rng.uniform(0.1, 0.4, size=Y.shape)
    S[rng.random(Y.shape) < 0.02] = 1e-3
    fits = {}
    for dt in (torch.float64, torch.float32):
        fl = Flash(Y, S=S, var_type="group_column", row_groups=groups, dtype=dt, device="cpu", verbose=0)
        fl.add_intercept(groups=True)
        fits[dt] = fl
    a, b = fits[torch.float64], fits[torch.float32]
    np.testing.assert_allclose(b.noise.tau.double().numpy(), a.noise.tau.numpy(), atol=2e-3)
    assert b.obj == pytest.approx(a.obj, rel=1e-6)


@pytest.mark.parametrize("var_type", [2, "group_column", (1, 2)])
def test_cache_mask_does_not_change_the_fit(var_type):
    Y, groups = _stacked(seed=9)
    kw = {"var_type": var_type, "row_groups": groups, "device": "cpu", "verbose": 0}
    a = Flash(Y, **kw).greedy(Kmax=2).backfit(maxiter=3)
    b = Flash(Y, cache_mask=False, **kw).greedy(Kmax=2).backfit(maxiter=3)
    assert b.Zf is None and a.Zf is not None
    assert a.obj == pytest.approx(b.obj, abs=1e-8)
