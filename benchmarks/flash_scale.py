"""Speed and memory of cebmf_torch.flash on simulated stacked data.

Simulates G row groups (e.g. cell lines) stacked into an N x P matrix with a
residual SD per (group, column), group intercepts, sparse factors and missing
column blocks per group; fits group intercepts, then greedy factors and a
backfit, by default with ``var_type="group_column"`` (``--var-type`` selects
another noise model fitted to the same data, e.g. ``kronecker`` to time flashier's
``var_type = c(1, 2)``). Reports seconds per stage and per iteration and peak GPU
memory.

Usage:
    uv run python benchmarks/flash_scale.py --n-per-group 7700 --groups 15 --genes 8000 \
        --kmax 20 --backfit-maxiter 20 [--dtype float32] [--var-type kronecker] [--known-se]
"""

import argparse
import json
import time

import numpy as np
import torch

from cebmf_torch.flash import Flash, GroupPrior, get_prior


def simulate(G, n, P, K, missing, seed):
    rng = np.random.default_rng(seed)
    N = G * n
    groups = np.repeat(np.arange(G), n)
    L = (rng.standard_normal((N, K)) * (rng.random((N, K)) < 0.05)).astype(np.float32)
    F = (rng.standard_normal((P, K)) * (rng.random((P, K)) < 0.1)).astype(np.float32)
    sd = rng.uniform(0.2, 0.6, size=(G, P)).astype(np.float32)
    Y = L @ F.T
    Y += rng.standard_normal((N, P), dtype=np.float32) * sd[groups]
    Y += rng.standard_normal((G, P), dtype=np.float32)[groups] * 0.3
    for g in range(G):
        cols = rng.random(P) < missing
        Y[np.ix_(groups == g, cols)] = np.nan
    return Y, groups, sd


VAR_TYPES = {"group_column": "group_column", "column": 2, "row": 1, "constant": 0, "kronecker": (1, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=15)
    ap.add_argument("--n-per-group", type=int, default=7700)
    ap.add_argument("--genes", type=int, default=8000)
    ap.add_argument("--true-k", type=int, default=30)
    ap.add_argument("--missing", type=float, default=0.3)
    ap.add_argument("--kmax", type=int, default=20)
    ap.add_argument("--backfit-maxiter", type=int, default=20)
    ap.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    ap.add_argument("--prior", default="point_laplace")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--group-prior", action="store_true", help="separate prior per group on the loadings")
    ap.add_argument("--unbatched", action="store_true", help="fit group priors in a loop (for comparison)")
    ap.add_argument(
        "--known-se",
        action="store_true",
        help="pass an N x P matrix of known SEs (noisy variance: S^2 + estimated variance per cell)",
    )
    ap.add_argument(
        "--var-type",
        default="group_column",
        choices=list(VAR_TYPES),
        help="noise model to fit (the data always have one SD per (group, gene))",
    )
    ap.add_argument("--device", default="cuda", help="cuda (default; fails without a GPU) or cpu")
    a = ap.parse_args()

    t0 = time.perf_counter()
    Y, groups, sd = simulate(a.groups, a.n_per_group, a.genes, a.true_k, a.missing, a.seed)
    # Known SEs for the noisy model: half of the true residual SD of each entry.
    S = (0.5 * sd[groups]).astype(Y.dtype) if a.known_se else None
    del sd
    out = {"N": Y.shape[0], "P": Y.shape[1], "observed": float(np.isfinite(Y).mean()), **vars(a)}
    out["simulate_s"] = time.perf_counter() - t0
    dev = a.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise SystemExit("No usable GPU (torch.cuda.is_available() is False); use --device cpu to run on the CPU")
    out["device"] = torch.cuda.get_device_name() if dev == "cuda" else "cpu"
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)

    t0 = time.perf_counter()
    fl = Flash(
        Y, S=S, var_type=VAR_TYPES[a.var_type], row_groups=groups, dtype=getattr(torch, a.dtype), device=dev, verbose=1
    )
    del Y, S
    fl.add_intercept(groups=True)
    sync()
    out["init_intercept_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ebnm = a.prior
    if a.group_prior:
        lprior = GroupPrior(get_prior(a.prior), fl.row_groups.cpu(), batched=not a.unbatched)
        ebnm = (lprior, get_prior(a.prior))
    fl.greedy(Kmax=a.kmax, ebnm=ebnm)
    sync()
    out["greedy_s"] = time.perf_counter() - t0
    out["greedy_iterations"] = sum(h.get("iterations", 0) for h in fl.history if h["step"] == "greedy")
    out["greedy_s_per_iteration"] = out["greedy_s"] / max(out["greedy_iterations"], 1)

    t0 = time.perf_counter()
    fl.backfit(maxiter=a.backfit_maxiter)
    sync()
    out["backfit_s"] = time.perf_counter() - t0
    out["backfit_iterations"] = fl.history[-1]["iterations"]
    out["backfit_s_per_iteration"] = out["backfit_s"] / max(out["backfit_iterations"], 1)
    out["K"] = fl.K
    out["elbo"] = fl.obj
    if dev == "cuda":
        out["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
