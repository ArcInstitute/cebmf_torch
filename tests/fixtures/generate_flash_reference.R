# Reference fits from ebnm and flashier for tests/test_flash_*.py.
#
# Run from the repository root with flashier, ebnm and jsonlite installed, e.g.
#   pixi run --manifest-path ~/repositories/compbio-ccl-factorization/pixi.toml \
#     Rscript tests/fixtures/generate_flash_reference.R
# Writes tests/fixtures/ebnm_flash_reference.json and tests/fixtures/flash_reference.json.
# No R installation is needed to run the Python tests.
suppressPackageStartupMessages({
  library(ebnm)
  library(flashier)
  library(jsonlite)
})
stopifnot(packageVersion("ebnm") == package_version("1.1.42"))
stopifnot(packageVersion("flashier") == package_version("1.0.60"))

out_dir <- "tests/fixtures"

# ---------------------------------------------------------------------------------
# EBNM solvers: fitted prior, log-likelihood, posterior moments and lfsr
# ---------------------------------------------------------------------------------
set.seed(1)
n <- 400
theta <- c(rep(0, 250), rnorm(75, 0, 2), rexp(75, 0.5))
s <- runif(n, 0.4, 1.6)
x <- theta + rnorm(n, 0, s)

families <- list(
  point_normal = ebnm_point_normal,
  point_laplace = ebnm_point_laplace,
  point_exponential = ebnm_point_exponential,
  normal = ebnm_normal,
  normal_scale_mixture = ebnm_normal_scale_mixture
)
outputs <- c("posterior_mean", "posterior_second_moment", "lfsr",
             "fitted_g", "log_likelihood")

g_list <- function(g) lapply(unclass(g), as.numeric)

ebnm_cases <- list()
for (nm in names(families)) {
  for (variant in c("finite")) {
    ss <- s
    res <- families[[nm]](x, ss, output = outputs)
    ebnm_cases[[length(ebnm_cases) + 1]] <- list(
      family = nm, variant = variant, x = x, s = ss,
      log_lik = as.numeric(res$log_likelihood),
      mean = res$posterior$mean, mean2 = res$posterior$second_moment,
      lfsr = res$posterior$lfsr, g = g_list(res$fitted_g)
    )
  }
}
write_json(ebnm_cases, file.path(out_dir, "ebnm_flash_reference.json"),
           digits = NA, auto_unbox = TRUE)

# ---------------------------------------------------------------------------------
# flashier fits
# ---------------------------------------------------------------------------------
summarise_fit <- function(fl) {
  list(
    n_factors = fl$n_factors, elbo = fl$elbo, pve = as.numeric(fl$pve),
    residuals_sd = if (is.list(fl$residuals_sd)) NULL else as.numeric(fl$residuals_sd),
    # Kronecker variance: list(row SDs, column SDs), identified only up to a scale.
    residuals_sd_kron = if (is.list(fl$residuals_sd)) lapply(fl$residuals_sd, as.numeric) else NULL,
    L_pm = unname(fl$L_pm), F_pm = unname(fl$F_pm),
    L_psd = unname(fl$L_psd), F_psd = unname(fl$F_psd),
    L_lfsr = if (is.null(fl$L_lfsr)) NULL else unname(fl$L_lfsr),
    F_lfsr = if (is.null(fl$F_lfsr)) NULL else unname(fl$F_lfsr)
  )
}

simulate <- function(N, P, K, seed, missing = 0) {
  set.seed(seed)
  L <- matrix(rnorm(N * K) * (runif(N * K) < 0.3), N, K)
  F <- matrix(rnorm(P * K) * (runif(P * K) < 0.5), P, K)
  row_sd <- runif(N, 0.3, 0.8)
  col_sd <- runif(P, 0.3, 0.8)
  E <- matrix(rnorm(N * P), N, P) * outer(row_sd, rep(1, P)) * 0.6 +
       matrix(rnorm(N * P), N, P) * outer(rep(1, N), col_sd) * 0.6
  Y <- L %*% t(F) + E + outer(rep(1, N), rnorm(P, 0, 0.5))
  if (missing > 0) Y[runif(N * P) < missing] <- NA
  Y
}

# Kronecker noise: SD_ij = row_sd_i * col_sd_j. Factor strengths are well separated
# (loadings scaled by 2.5, 2, ...), so that the greedy order does not depend on the random
# start of the rank-one initialisation (flashier uses R's RNG, cebmf_torch torch's).
simulate_kron <- function(N, P, K, seed, missing = 0) {
  set.seed(seed)
  L <- matrix(rnorm(N * K) * (runif(N * K) < 0.3), N, K)
  L <- L %*% diag(seq(2.5, by = -0.5, length.out = K), K)
  F <- matrix(rnorm(P * K) * (runif(P * K) < 0.5), P, K)
  sd <- outer(runif(N, 0.5, 1.5), runif(P, 0.3, 1.2))
  Y <- L %*% t(F) + matrix(rnorm(N * P), N, P) * sd + outer(rep(1, N), rnorm(P, 0, 0.5))
  if (missing > 0) Y[runif(N * P) < missing] <- NA
  Y
}

run_case <- function(name, Y, S = NULL, var_type = 0L, prior = ebnm_point_normal,
                     intercept = FALSE, Kmax = 5, backfit = TRUE) {
  fl <- flash_init(Y, S = S, var_type = var_type) |> flash_set_verbose(0)
  if (intercept) {
    fl <- flash_add_intercept(fl, rowwise = TRUE, ebnm_fn = ebnm_normal)
  }
  elbo_init <- fl$elbo
  fl <- flash_greedy(fl, Kmax = Kmax, ebnm_fn = prior)
  elbo_greedy <- fl$elbo
  k_greedy <- fl$n_factors
  if (backfit) fl <- flash_backfit(fl)
  elbo_backfit <- fl$elbo
  fl <- flash_nullcheck(fl)
  c(list(name = name, Y = ifelse(is.na(Y), -999, Y), S = S,
         var_type = if (is.null(var_type)) "none" else var_type,
         intercept = intercept, Kmax = Kmax,
         elbo_init = elbo_init, elbo_greedy = elbo_greedy, k_greedy = k_greedy,
         elbo_backfit = elbo_backfit),
    summarise_fit(fl))
}

Y1 <- simulate(120, 60, 3, seed = 11)
Y2 <- simulate(150, 80, 4, seed = 12, missing = 0.15)
Y3 <- simulate(100, 70, 3, seed = 13, missing = 0.10)
S4 <- matrix(runif(100 * 70, 0.4, 0.9), 100, 70)
set.seed(14)
Y4 <- Y3
Y4[!is.na(Y4)] <- Y4[!is.na(Y4)] + rnorm(sum(!is.na(Y4)), 0, 0.1)

Y5 <- simulate_kron(120, 60, 3, seed = 15)
Y6 <- simulate_kron(150, 80, 4, seed = 16, missing = 0.15)

data(gtex)
gtex_sub <- gtex[1:300, ]

flash_cases <- list(
  run_case("dense_vt0_pn", Y1, var_type = 0L),
  run_case("missing_vt2_pl_intercept", Y2, var_type = 2L, prior = ebnm_point_laplace,
           intercept = TRUE),
  run_case("missing_vt1_pn", Y3, var_type = 1L),
  run_case("known_S_pn", Y4, S = S4, var_type = NULL),
  run_case("gtex_vt2_pn", gtex_sub, var_type = 2L, Kmax = 4),
  run_case("dense_kron_pn", Y5, var_type = c(1L, 2L)),
  run_case("missing_kron_pl_intercept", Y6, var_type = c(1L, 2L), prior = ebnm_point_laplace,
           intercept = TRUE)
)
write_json(flash_cases, file.path(out_dir, "flash_reference.json"),
           digits = NA, auto_unbox = TRUE, matrix = "rowmajor", null = "null")
cat("wrote", length(ebnm_cases), "EBNM cases and", length(flash_cases), "flash cases\n")
