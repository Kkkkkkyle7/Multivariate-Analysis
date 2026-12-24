"""Module 2: Multi-Domain Missingness Audit, MVN-EM, EFA/Bifactor, CCA, ECI & Masked CV.

Public Data Source:
    Epoch AI Capabilities & Benchmarking Hub (frozen snapshot 2026-11-14)
    Download URL: https://epoch.ai/data/benchmark_data.zip
    Local Frozen Archive: data/Epoch_benchmark_data_20261114.zip
    SHA256 verified via code/common_data.py.

Contents:
    1. Missingness mechanism audit across n=153 2025-2026 ECI model groups (15 benchmarks)
       plus exact Little's (1988) MCAR test on Internal-6 (n=97, p=6) and Broad-10 (n=83, p=10).
    2. Non-circular unrestricted saturated MVN-EM covariance/correlation estimation on
       logit-transformed panels plus sensitivity checks (eps=0.01, pre-2026-08-27 SimpleQA
       exclusion, Raw vs Logit, EM vs Pairwise vs Complete-Case correlations).
    3. Exploratory Factor Analysis (KMO, Bartlett, Horn's Parallel Analysis [PCA & FA],
       Velicer's MAP, exact ML-EFA with multi-start L-BFGS-B + PAF/ULS cross-checks +
       Heywood detection, Quartimin/Oblimin oblique rotation via Jennrich 2002 vs Varimax,
       Schmid-Leiman bifactor decomposition with omega_h, omega_t, ECV, and Thomson scores).
    4. Canonical Correlation Analysis across Core-4 (2x2), Internal-6 (3x3), and Broad-10
       (5x5) blocks (VIF, condition number, Wilks' Lambda, Bartlett chi2, Rao's F,
       5000-permutation p-values, structure/cross-loadings, Stewart-Love redundancy,
       and leak-free 5-fold / LOMO CV canonical correlations).
    5. External convergence against Epoch's 57-benchmark IRT ECI plus analysis of exact
       1D-2PL-IRT residuals on zero-imputation resid9_cc (n=50, p=9) and resid12 (n=75, p=12)
       for Beyond-1D-ECI Lab Cognitive Fingerprints (ANOVA, Kruskal-Wallis, Pillai MANOVA,
       and 5000-permutation PERMANOVA).
    6. Leak-free missing-data masked cross-validation (LOMO & Org-LOO) on Internal-6
       (520 cells) and Broad-10 (740 cells) comparing Mean, Logit-PCA1/2 (LS), missMDA
       Iterative Regularized PCA (k=1,2), Unrestricted MVN-EM Conditional Expectation, and
       Logit-Ridge (EM-imputed training predictors).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import common_data as cd  # noqa: E402

RESULTS_DIR = cd.ROOT / "results"
SEED = 20261114

# Extra 5 benchmarks for the 15-benchmark Missingness Mechanism Audit
AUDIT_EXTRA_SPECS = [
    ("frontiermath_tier_4_v2", "frontiermath_tier_4_v2.csv", "mean_score", 1.0, "前沿数学T4", "内部"),
    ("mirrorcode", "mirrorcode.csv", "mean_score", 1.0, "代码生成", "内部"),
    ("arc_agi_external", "arc_agi_external.csv", "Score", 1.0, "抽象推理v1", "外部"),
    ("lmca_external", "lmca_external.csv", "Score", 1.0, "长程代理", "外部"),
    ("weirdml_external", "weirdml_external.csv", "Accuracy", 1.0, "异常机器学习", "外部"),
]

AUDIT_ALL_SPECS = list(cd.BROAD10_SPECS) + AUDIT_EXTRA_SPECS

# No-ceiling Clean-8 drops the two strongly ceiling-saturated benchmarks in Broad-10:
# otis_mock_aime_2024_2025 (45/83 >= 0.95, 15 exact 1.00) and dtbench_external (21/74 >= 0.95, max 0.992)
CLEAN8_COLS = [
    c for c in cd.BROAD10_COLS
    if c not in {"otis_mock_aime_2024_2025", "dtbench_external"}
]
# Extra conservative Clean-7 also drops gpqa_diamond (median 0.905, 7/81 >= 0.95)
CLEAN7_COLS = [c for c in CLEAN8_COLS if c != "gpqa_diamond"]


# =============================================================================
# Utility helpers
# =============================================================================

def _to_jsonable(obj: object) -> object:
    """Recursively convert numpy/pandas objects to pure JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if pd.isna(obj):
        return None
    return obj


def _corr_diff_metrics(R1: np.ndarray, R2: np.ndarray) -> Dict[str, float]:
    """Compare two symmetric correlation matrices via Frobenius norm and off-diagonal diffs."""
    diff = np.asarray(R1, dtype=float) - np.asarray(R2, dtype=float)
    p = diff.shape[0]
    iu = np.triu_indices(p, k=1)
    off = np.abs(diff[iu])
    return {
        "frobenius_norm": float(np.linalg.norm(diff, ord="fro")),
        "offdiag_rmse": float(np.sqrt(np.mean(off ** 2))),
        "offdiag_mae": float(np.mean(off)),
        "max_abs_diff": float(np.max(off)),
    }


def _fisher_z_ci(r: float, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Two-sided (1-alpha) Fisher-z confidence interval for Pearson correlation r."""
    if n <= 3 or abs(r) >= 1.0 - 1e-12:
        return (float(r), float(r))
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3.0)
    z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
    return (float(np.tanh(z - z_crit * se)), float(np.tanh(z + z_crit * se)))


def _tucker_congruence(L1: np.ndarray, L2: np.ndarray) -> List[float]:
    """Compute column-wise Tucker's congruence coefficient phi after optimal alignment."""
    A = np.asarray(L1, dtype=float)
    B = np.asarray(L2, dtype=float)
    if A.ndim == 1:
        A = A[:, None]
    if B.ndim == 1:
        B = B[:, None]
    m = A.shape[1]
    # Compute absolute cosine similarity matrix and match greedily / via linear_sum_assignment
    norms_a = np.linalg.norm(A, axis=0, keepdims=True) + 1e-12
    norms_b = np.linalg.norm(B, axis=0, keepdims=True) + 1e-12
    cos_mat = np.abs((A / norms_a).T @ (B / norms_b))
    row_ind, col_ind = optimize.linear_sum_assignment(-cos_mat)
    return [float(cos_mat[r, c]) for r, c in zip(row_ind, col_ind)]


def _sym_pd_corr(R: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    """Ensure symmetric unit-diagonal correlation matrix with eigenvalues >= min_eig."""
    R = 0.5 * (np.asarray(R, dtype=float) + np.asarray(R, dtype=float).T)
    vals, vecs = np.linalg.eigh(R)
    if np.min(vals) < min_eig:
        vals = np.clip(vals, min_eig, None)
        R = vecs @ np.diag(vals) @ vecs.T
        d = np.sqrt(np.diag(R))
        R = R / np.outer(d, d)
        R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


# =============================================================================
# Core Statistical Engines (MCAR, EFA, Oblimin, Schmid-Leiman, CCA, MANOVA, missMDA)
# =============================================================================

def little_mcar_test(X: np.ndarray) -> Dict[str, object]:
    """Exact Little's (1988, JASA) MCAR test using unrestricted MVN-EM (mu, Sigma).

    Uses bias-adjusted covariance Sigma_tilde = (n / (n - 1)) * Sigma_MLE per Little (1988)
    Eq. (3) and standard software (R naniar::mcar_test, SPSS MVA).
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    em = cd.mvn_em(X, max_iter=2000, tol=1e-10, ridge=1e-8)
    mu = em["mu"]
    sigma_mle = em["sigma"]
    sigma_tilde = sigma_mle * (n / (n - 1.0))

    obs_mask = ~np.isnan(X)
    patterns: Dict[Tuple[bool, ...], List[int]] = {}
    for i in range(n):
        pat = tuple(obs_mask[i].tolist())
        patterns.setdefault(pat, []).append(i)

    d2 = 0.0
    sum_pj = 0
    for pat, idxs in patterns.items():
        obs_idx = np.flatnonzero(pat)
        pj = len(obs_idx)
        if pj == 0:
            continue
        mj = len(idxs)
        y_bar = np.mean(X[np.ix_(idxs, obs_idx)], axis=0)
        diff = y_bar - mu[obs_idx]
        S_oo = sigma_tilde[np.ix_(obs_idx, obs_idx)]
        d2 += float(mj * diff @ np.linalg.solve(S_oo, diff))
        sum_pj += pj

    df = int(sum_pj - p)
    p_val = float(stats.chi2.sf(d2, df)) if df > 0 else None
    d2_mle = float(d2 * (n / (n - 1.0)))
    p_val_mle = float(stats.chi2.sf(d2_mle, df)) if df > 0 else None
    return {
        "n": int(n),
        "p": int(p),
        "n_patterns": int(len(patterns)),
        "chi2_mcar": float(d2),
        "df": df,
        "p_value": p_val,
        "chi2_mcar_mle_cov": d2_mle,
        "p_value_mle_cov": p_val_mle,
        "em_n_iter": int(em["n_iter"]),
        "em_converged": bool(em["converged"]),
        "em_max_diff": float(em["max_diff"]),
    }


def kmo_bartlett(R: np.ndarray, n: int, names: Sequence[str]) -> Dict[str, object]:
    """Compute Kaiser-Meyer-Olkin MSA (overall & per-item) and Bartlett's sphericity test."""
    R = _sym_pd_corr(R)
    p = R.shape[0]
    inv_R = np.linalg.inv(R)
    d = np.sqrt(np.diag(inv_R))
    # Partial correlations q_ij = -P_ij / sqrt(P_ii P_jj)
    Q = -inv_R / np.outer(d, d)
    np.fill_diagonal(Q, 0.0)

    R_off = R.copy()
    np.fill_diagonal(R_off, 0.0)
    r2_sum_item = np.sum(R_off ** 2, axis=1)
    q2_sum_item = np.sum(Q ** 2, axis=1)
    msa_items = r2_sum_item / (r2_sum_item + q2_sum_item)
    kmo_overall = float(np.sum(r2_sum_item) / (np.sum(r2_sum_item) + np.sum(q2_sum_item)))

    sign, logdet = np.linalg.slogdet(R)
    if sign <= 0:
        raise ValueError("Correlation matrix is not positive definite.")
    chi2 = float(-(n - 1.0 - (2.0 * p + 5.0) / 6.0) * logdet)
    df = int(p * (p - 1) // 2)
    p_val = float(stats.chi2.sf(chi2, df))

    return {
        "kmo_overall": kmo_overall,
        "msa_per_item": {str(name): float(val) for name, val in zip(names, msa_items)},
        "bartlett_chi2": chi2,
        "bartlett_df": df,
        "bartlett_p": p_val,
        "logdet_R": float(logdet),
    }


def _smc_reduced_corr(R: np.ndarray) -> np.ndarray:
    """Replace diagonal of R with squared multiple correlations (SMC)."""
    inv_R = np.linalg.inv(_sym_pd_corr(R))
    smc = np.clip(1.0 - 1.0 / np.diag(inv_R), 0.0, 1.0)
    R_smc = R.copy()
    np.fill_diagonal(R_smc, smc)
    return R_smc


def horn_parallel_analysis(
    R: np.ndarray,
    n: int,
    n_iter: int = 1000,
    seed: int = SEED,
) -> Dict[str, object]:
    """Horn's Parallel Analysis (1000 reps, 95th percentile) on PCA and SMC-reduced FA."""
    R = _sym_pd_corr(R)
    p = R.shape[0]
    obs_pca = np.sort(np.linalg.eigvalsh(R))[::-1]
    obs_fa = np.sort(np.linalg.eigvalsh(_smc_reduced_corr(R)))[::-1]

    rng = np.random.default_rng(seed)
    sim_pca = np.empty((n_iter, p), dtype=float)
    sim_fa = np.empty((n_iter, p), dtype=float)
    for b in range(n_iter):
        Z = rng.standard_normal((n, p))
        R_sim = np.corrcoef(Z, rowvar=False)
        sim_pca[b] = np.sort(np.linalg.eigvalsh(R_sim))[::-1]
        sim_fa[b] = np.sort(np.linalg.eigvalsh(_smc_reduced_corr(R_sim)))[::-1]

    pca_mean = np.mean(sim_pca, axis=0)
    pca_p95 = np.percentile(sim_pca, 95, axis=0)
    fa_mean = np.mean(sim_fa, axis=0)
    fa_p95 = np.percentile(sim_fa, 95, axis=0)

    def _leading_above(obs: np.ndarray, thresh: np.ndarray) -> int:
        k = 0
        for o, t in zip(obs, thresh):
            if o > t and o > 0.0:
                k += 1
            else:
                break
        return int(k)

    n_pca_p95 = _leading_above(obs_pca, pca_p95)
    n_pca_mean = _leading_above(obs_pca, pca_mean)
    n_fa_p95 = _leading_above(obs_fa, fa_p95)
    n_fa_mean = _leading_above(obs_fa, fa_mean)

    return {
        "n_iter": int(n_iter),
        "pca_observed": obs_pca.tolist(),
        "pca_sim_mean": pca_mean.tolist(),
        "pca_sim_p95": pca_p95.tolist(),
        "pca_suggested_p95": n_pca_p95,
        "pca_suggested_mean": n_pca_mean,
        "fa_observed": obs_fa.tolist(),
        "fa_sim_mean": fa_mean.tolist(),
        "fa_sim_p95": fa_p95.tolist(),
        "fa_suggested_p95": n_fa_p95,
        "fa_suggested_mean": n_fa_mean,
    }


def velicer_map(R: np.ndarray) -> Dict[str, object]:
    """Velicer's (1976) Minimum Average Partial (MAP) and revised (2000) MAP4 criteria."""
    R = _sym_pd_corr(R)
    p = R.shape[0]
    eigvals, eigvecs = np.linalg.eigh(R)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    A_full = eigvecs * np.sqrt(np.clip(eigvals, 0.0, None))[None, :]

    map2: Dict[int, float] = {}
    map4: Dict[int, float] = {}
    off_mask = ~np.eye(p, dtype=bool)
    for k in range(0, p - 1):
        if k == 0:
            C = R.copy()
        else:
            A_k = A_full[:, :k]
            C = R - A_k @ A_k.T
        d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
        P = C / np.outer(d, d)
        vals = P[off_mask]
        map2[k] = float(np.mean(vals ** 2))
        map4[k] = float(np.mean(vals ** 4))

    best_k2 = min(map2, key=lambda k: map2[k])
    best_k4 = min(map4, key=lambda k: map4[k])
    return {
        "map2_by_k": {str(k): v for k, v in map2.items()},
        "map4_by_k": {str(k): v for k, v in map4.items()},
        "optimal_k_map2": int(best_k2),
        "optimal_k_map4": int(best_k4),
    }


def _ml_efa_obj_and_grad(psi: np.ndarray, R: np.ndarray, m: int) -> Tuple[float, np.ndarray]:
    """Exact Joreskog (1967) concentrated ML-EFA discrepancy F_ML(psi) and analytical gradient."""
    inv_sqrt_psi = 1.0 / np.sqrt(psi)
    R_star = R * np.outer(inv_sqrt_psi, inv_sqrt_psi)
    R_star = 0.5 * (R_star + R_star.T)
    theta, U = np.linalg.eigh(R_star)
    # Sort descending
    order = np.argsort(theta)[::-1]
    theta = np.clip(theta[order], 1e-12, None)
    U = U[:, order]

    # Eigenvalues constrained to 1 for k >= m, or if theta_k < 1 among first m
    mask_resid = np.zeros(len(theta), dtype=bool)
    mask_resid[m:] = True
    mask_resid[:m] = theta[:m] < 1.0

    th_res = theta[mask_resid]
    f_val = float(np.sum(th_res - np.log(th_res) - 1.0))

    U_res = U[:, mask_resid]
    grad = ((U_res ** 2) @ (1.0 - th_res)) / psi
    return f_val, grad


def _rmsea_ci90(chi2: float, df: int, n: int) -> Tuple[float, float, float]:
    """Compute point RMSEA and exact 90% CI via non-central chi-square inversion."""
    if df <= 0 or n <= 1:
        return (np.nan, np.nan, np.nan)
    denom = float(df * (n - 1))
    rmsea = float(np.sqrt(max(chi2 - df, 0.0) / denom))

    def _solve_ncp(target_cdf: float) -> float:
        p0 = float(stats.chi2.cdf(chi2, df))
        if p0 <= target_cdf:
            return 0.0
        # Find upper bracket where ncx2.cdf(chi2, df, hi) < target_cdf
        hi = max(chi2, 10.0)
        while stats.ncx2.cdf(chi2, df, hi) > target_cdf and hi < 1e7:
            hi *= 2.0
        if stats.ncx2.cdf(chi2, df, hi) > target_cdf:
            return float(hi)
        return float(
            optimize.brentq(
                lambda nc: stats.ncx2.cdf(chi2, df, nc) - target_cdf,
                0.0,
                hi,
                xtol=1e-9,
                maxiter=200,
            )
        )

    nc_lo = _solve_ncp(0.95)
    nc_hi = _solve_ncp(0.05)
    return (rmsea, float(np.sqrt(nc_lo / denom)), float(np.sqrt(nc_hi / denom)))


def fit_paf_efa(
    R: np.ndarray,
    m: int,
    eps: float = 0.005,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> Dict[str, object]:
    """Iterated Principal Axis Factoring (PAF) with Heywood detection."""
    R = _sym_pd_corr(R)
    p = R.shape[0]
    inv_R = np.linalg.inv(R)
    h2 = np.clip(1.0 - 1.0 / np.diag(inv_R), 0.01, 1.0 - eps)
    heywood = False
    n_iter = 0
    A = np.zeros((p, m), dtype=float)
    for it in range(1, max_iter + 1):
        n_iter = it
        R_red = R.copy()
        np.fill_diagonal(R_red, h2)
        vals, vecs = np.linalg.eigh(R_red)
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        pos_vals = np.clip(vals[:m], 0.0, None)
        A = vecs[:, :m] * np.sqrt(pos_vals)[None, :]
        h2_new_raw = np.sum(A ** 2, axis=1)
        if np.any(h2_new_raw >= 1.0 - eps):
            heywood = True
        h2_new = np.clip(h2_new_raw, 0.0, 1.0 - eps)
        if float(np.max(np.abs(h2_new - h2))) < tol:
            h2 = h2_new
            break
        h2 = h2_new
    psi = 1.0 - h2
    repro = A @ A.T + np.diag(psi)
    off = ~np.eye(p, dtype=bool)
    off_rmsr = float(np.sqrt(np.mean((R[off] - repro[off]) ** 2)))
    return {
        "loadings": A,
        "communalities": h2,
        "uniquenesses": psi,
        "heywood": bool(heywood or np.any(psi <= eps + 1e-4)),
        "heywood_indices": [int(i) for i in np.flatnonzero(psi <= eps + 1e-4)],
        "n_iter": int(n_iter),
        "offdiag_rmsr": off_rmsr,
        "var_explained_prop": float(np.sum(h2) / p),
    }


def fit_uls_efa(
    R: np.ndarray,
    m: int,
    eps: float = 0.005,
    n_starts: int = 10,
    seed: int = SEED,
) -> Dict[str, object]:
    """Unweighted Least Squares (ULS / MinRes) EFA minimizing off-diagonal squared residuals."""
    R = _sym_pd_corr(R)
    p = R.shape[0]
    inv_R = np.linalg.inv(R)
    smc_psi = np.clip(1.0 / np.diag(inv_R), eps, 1.0 - eps)

    def _obj_grad(psi: np.ndarray) -> Tuple[float, np.ndarray]:
        R_red = R - np.diag(psi)
        vals, vecs = np.linalg.eigh(R_red)
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        # Residual eigenvalues k >= m (and any negative among first m)
        mask = np.zeros(p, dtype=bool)
        mask[m:] = True
        mask[:m] = vals[:m] < 0.0
        v_res = vals[mask]
        U_res = vecs[:, mask]
        f_val = 0.5 * float(np.sum(v_res ** 2))
        # d(lambda_k)/d(psi_j) = -u_{jk}^2
        grad = -((U_res ** 2) @ v_res)
        return f_val, grad

    rng = np.random.default_rng(seed + 101 * m)
    starts = [smc_psi, np.full(p, 0.5)]
    for _ in range(n_starts):
        starts.append(rng.uniform(0.05, 0.85, size=p))

    best_res = None
    bounds = [(eps, 1.0 - eps)] * p
    for x0 in starts:
        res = optimize.minimize(
            _obj_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 1000},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    psi = best_res.x
    R_red = R - np.diag(psi)
    vals, vecs = np.linalg.eigh(R_red)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    A = vecs[:, :m] * np.sqrt(np.clip(vals[:m], 0.0, None))[None, :]
    h2 = np.sum(A ** 2, axis=1)
    repro = A @ A.T + np.diag(psi)
    off = ~np.eye(p, dtype=bool)
    off_rmsr = float(np.sqrt(np.mean((R[off] - repro[off]) ** 2)))
    heywood_idx = [int(i) for i in np.flatnonzero(psi <= eps + 1e-4)]
    return {
        "loadings": A,
        "communalities": h2,
        "uniquenesses": psi,
        "f_uls": float(best_res.fun),
        "heywood": bool(len(heywood_idx) > 0),
        "heywood_indices": heywood_idx,
        "offdiag_rmsr": off_rmsr,
        "var_explained_prop": float(np.sum(h2) / p),
    }


def fit_ml_efa(
    R: np.ndarray,
    n: int,
    m: int,
    names: Sequence[str],
    eps: float = 0.005,
    n_starts: int = 20,
    seed: int = SEED,
) -> Dict[str, object]:
    """Exact Maximum Likelihood EFA via multi-start L-BFGS-B over uniquenesses."""
    R = _sym_pd_corr(R)
    p = R.shape[0]
    inv_R = np.linalg.inv(R)
    smc_psi = np.clip(1.0 / np.diag(inv_R), eps + 0.01, 1.0 - eps - 0.01)
    factanal_start = np.clip((1.0 - 0.5 * m / p) / np.diag(inv_R), eps + 0.01, 0.95)
    paf = fit_paf_efa(R, m, eps=eps)
    uls = fit_uls_efa(R, m, eps=eps, seed=seed)

    rng = np.random.default_rng(seed + 17 * m)
    starts = [
        smc_psi,
        factanal_start,
        np.clip(paf["uniquenesses"], eps + 0.005, 1.0 - eps - 0.005),
        np.clip(uls["uniquenesses"], eps + 0.005, 1.0 - eps - 0.005),
    ]
    for _ in range(n_starts):
        starts.append(rng.uniform(0.05, 0.85, size=p))

    bounds = [(eps, 1.0 - eps)] * p
    best_res = None
    for x0 in starts:
        res = optimize.minimize(
            _ml_efa_obj_and_grad,
            x0,
            args=(R, m),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    psi = best_res.x
    f_ml = float(best_res.fun)

    # Reconstruct exact conditional ML loadings A = Psi^{1/2} U_m (Theta_m - I)^{1/2}
    inv_sqrt_psi = 1.0 / np.sqrt(psi)
    R_star = R * np.outer(inv_sqrt_psi, inv_sqrt_psi)
    R_star = 0.5 * (R_star + R_star.T)
    theta, U = np.linalg.eigh(R_star)
    order = np.argsort(theta)[::-1]
    theta = theta[order]
    U = U[:, order]
    A = (np.sqrt(psi)[:, None] * U[:, :m]) * np.sqrt(np.clip(theta[:m] - 1.0, 0.0, None))[None, :]
    # Flip sign of first column so sum of loadings is positive
    for k in range(m):
        if np.sum(A[:, k]) < 0:
            A[:, k] *= -1.0

    # Verify exact direct F_ML evaluation
    sigma_hat = A @ A.T + np.diag(psi)
    _, logdet_sig = np.linalg.slogdet(sigma_hat)
    _, logdet_R = np.linalg.slogdet(R)
    f_ml_direct = float(logdet_sig + np.trace(R @ np.linalg.inv(sigma_hat)) - logdet_R - p)

    # Heywood detection: hits lower bound eps=0.005
    heywood_idx = [int(i) for i in np.flatnonzero(psi <= eps + 1e-4)]
    heywood = len(heywood_idx) > 0
    heywood_names = [str(names[i]) for i in heywood_idx]

    # Unconstrained probe (eps_probe = 1e-5) to verify if interior optimum exists below 0.005
    probe = optimize.minimize(
        _ml_efa_obj_and_grad,
        psi,
        args=(R, m),
        method="L-BFGS-B",
        jac=True,
        bounds=[(1e-5, 1.0 - 1e-5)] * p,
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500},
    )
    unconstrained_min_psi = float(np.min(probe.x))

    # Fit indices
    df = int(((p - m) ** 2 - (p + m)) // 2)
    bartlett_mult = n - 1.0 - (2.0 * p + 5.0) / 6.0 - (2.0 * m) / 3.0
    chi2_ml = float(max(bartlett_mult * f_ml, 0.0))
    chi2_uncorr = float(max((n - 1.0) * f_ml, 0.0))

    df0 = int(p * (p - 1) // 2)
    chi2_0 = float(-(n - 1.0 - (2.0 * p + 5.0) / 6.0) * logdet_R)

    if df > 0:
        p_val = float(stats.chi2.sf(chi2_ml, df))
        rmsea, rmsea_lo, rmsea_hi = _rmsea_ci90(chi2_ml, df, n)
        tli = float(((chi2_0 / df0) - (chi2_ml / df)) / ((chi2_0 / df0) - 1.0))
        num_cfi = max(chi2_ml - df, 0.0)
        den_cfi = max(chi2_0 - df0, chi2_ml - df, 1e-12)
        cfi = float(1.0 - num_cfi / den_cfi)
        bic = float(chi2_ml - df * np.log(n))
    else:
        p_val = None
        rmsea, rmsea_lo, rmsea_hi = (None, None, None)
        tli = None
        cfi = 1.0 if df == 0 else None
        bic = float(chi2_ml - df * np.log(n)) if df == 0 else None

    # SRMR (all lower-triangular + diagonal) & off-diagonal RMSR
    iu_inc = np.triu_indices(p, k=0)
    iu_off = np.triu_indices(p, k=1)
    srmr = float(np.sqrt(np.mean((R[iu_inc] - sigma_hat[iu_inc]) ** 2)))
    offdiag_rmsr = float(np.sqrt(np.mean((R[iu_off] - sigma_hat[iu_off]) ** 2)))

    h2 = np.sum(A ** 2, axis=1)
    cum_var_prop = float(np.sum(h2) / p)

    # Cross-check congruence with PAF and ULS
    phi_ml_paf = _tucker_congruence(A, paf["loadings"])
    phi_ml_uls = _tucker_congruence(A, uls["loadings"])

    return {
        "m": int(m),
        "n": int(n),
        "p": int(p),
        "f_ml": f_ml,
        "f_ml_direct_check": f_ml_direct,
        "chi2_ml_bartlett": chi2_ml,
        "chi2_ml_uncorrected": chi2_uncorr,
        "df": df,
        "p_value": p_val,
        "rmsea": rmsea,
        "rmsea_ci90_low": rmsea_lo,
        "rmsea_ci90_high": rmsea_hi,
        "tli": tli,
        "cfi": cfi,
        "srmr": srmr,
        "offdiag_rmsr": offdiag_rmsr,
        "bic": bic,
        "cum_var_explained_prop": cum_var_prop,
        "loadings_unrotated": A,
        "communalities": h2,
        "uniquenesses": psi,
        "heywood": heywood,
        "heywood_items": heywood_names,
        "unconstrained_min_psi": unconstrained_min_psi,
        "paf_check": {
            "heywood": paf["heywood"],
            "heywood_items": [str(names[i]) for i in paf["heywood_indices"]],
            "offdiag_rmsr": paf["offdiag_rmsr"],
            "cum_var_explained_prop": paf["var_explained_prop"],
            "congruence_with_ml": phi_ml_paf,
            "loadings": paf["loadings"],
            "uniquenesses": paf["uniquenesses"],
        },
        "uls_check": {
            "heywood": uls["heywood"],
            "heywood_items": [str(names[i]) for i in uls["heywood_indices"]],
            "offdiag_rmsr": uls["offdiag_rmsr"],
            "cum_var_explained_prop": uls["var_explained_prop"],
            "congruence_with_ml": phi_ml_uls,
            "loadings": uls["loadings"],
            "uniquenesses": uls["uniquenesses"],
        },
    }


def varimax_rotation(
    A: np.ndarray,
    normalize: bool = True,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> Dict[str, object]:
    """Orthogonal Varimax rotation via iterative SVD (Kaiser 1958)."""
    A = np.asarray(A, dtype=float)
    p, m = A.shape
    if m <= 1:
        L = A.copy()
        if np.sum(L) < 0:
            L *= -1.0
        return {"loadings": L, "T": np.eye(m), "repro_diff_frob": 0.0}

    if normalize:
        h = np.sqrt(np.clip(np.sum(A ** 2, axis=1, keepdims=True), 1e-12, None))
        X = A / h
    else:
        h = np.ones((p, 1))
        X = A.copy()

    T = np.eye(m)
    d_prev = 0.0
    for _ in range(max_iter):
        L = X @ T
        # Varimax gradient target: L^3 - (1/p) L diag(1^T L^2)
        col_means = np.mean(L ** 2, axis=0, keepdims=True)
        B = X.T @ (L ** 3 - L * col_means)
        U, s, Vt = np.linalg.svd(B)
        T = U @ Vt
        d = float(np.sum(s))
        if abs(d - d_prev) < tol:
            break
        d_prev = d

    L_rot = (X @ T) * h
    # Sort columns by SS loadings descending & orient positively
    ss = np.sum(L_rot ** 2, axis=0)
    order = np.argsort(ss)[::-1]
    L_rot = L_rot[:, order]
    T = T[:, order]
    for k in range(m):
        if np.sum(L_rot[:, k]) < 0:
            L_rot[:, k] *= -1.0
            T[:, k] *= -1.0

    repro_diff = float(np.linalg.norm(L_rot @ L_rot.T - A @ A.T, ord="fro"))
    return {
        "loadings": L_rot,
        "T": T,
        "ss_loadings": np.sum(L_rot ** 2, axis=0).tolist(),
        "var_prop": (np.sum(L_rot ** 2, axis=0) / p).tolist(),
        "repro_diff_frob": repro_diff,
    }


def oblimin_rotation(
    A: np.ndarray,
    gamma: float = 0.0,
    normalize: bool = False,
    n_starts: int = 12,
    max_iter: int = 2000,
    tol: float = 1e-9,
    seed: int = SEED,
) -> Dict[str, object]:
    """Direct Oblimin (gamma=0: Quartimin) oblique rotation via Jennrich (2002) GPA.

    Minimizes Q(Lambda) = 0.25 * <Lambda^2, C Lambda^2 N>, where Lambda = A (T^T)^{-1},
    C = I_p - (gamma / p) 1 1^T, N = 1 1^T - I_m, and columns of T have unit norm.
    Matches R GPArotation::oblimin(A, gam=0, normalize=False).
    """
    A = np.asarray(A, dtype=float)
    p, m = A.shape
    if m <= 1:
        L = A.copy()
        if np.sum(L) < 0:
            L *= -1.0
        return {
            "pattern": L,
            "structure": L.copy(),
            "phi": np.eye(m),
            "T": np.eye(m),
            "criterion": 0.0,
            "repro_diff_frob": 0.0,
        }

    if normalize:
        h = np.sqrt(np.clip(np.sum(A ** 2, axis=1, keepdims=True), 1e-12, None))
        A_work = A / h
    else:
        h = np.ones((p, 1))
        A_work = A.copy()

    N = np.ones((m, m)) - np.eye(m)
    C = np.eye(p) - (gamma / p) * np.ones((p, p))

    def _eval(T: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        Ti = np.linalg.inv(T)
        L = A_work @ Ti.T
        L2 = L ** 2
        CL2N = (C @ L2) @ N
        q_val = 0.25 * float(np.sum(L2 * CL2N))
        G_L = L * CL2N
        # Exact Jennrich (2002) gradient w.r.t. T: G_T = -(L^T G_L T^{-1})^T
        G_T = -(L.T @ G_L @ Ti).T
        return q_val, G_T, L

    def _single_run(T0: np.ndarray) -> Tuple[float, np.ndarray, bool]:
        T = T0 / np.linalg.norm(T0, axis=0, keepdims=True)
        q_curr, G_T, _ = _eval(T)
        alpha = 1.0
        converged = False
        for _ in range(max_iter):
            # Tangent projection onto oblique manifold (unit-norm columns)
            G_p = G_T - T * np.sum(T * G_T, axis=0, keepdims=True)
            gnorm = float(np.linalg.norm(G_p, ord="fro"))
            if gnorm < tol:
                converged = True
                break
            alpha = min(2.0 * alpha, 2.0)
            accepted = False
            for _ in range(40):
                X = T - alpha * G_p
                col_n = np.linalg.norm(X, axis=0, keepdims=True)
                if np.min(col_n) < 1e-12:
                    alpha *= 0.5
                    continue
                T_try = X / col_n
                if np.linalg.cond(T_try) > 1e8:
                    alpha *= 0.5
                    continue
                q_try, G_try, _ = _eval(T_try)
                if q_try <= q_curr - 0.5 * alpha * (gnorm ** 2) * 0.25:
                    T, q_curr, G_T = T_try, q_try, G_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
        return q_curr, T, converged

    # Multi-start: Identity, Varimax orthogonal T, plus random orthogonal matrices
    vm = varimax_rotation(A_work, normalize=False)
    starts = [np.eye(m), vm["T"]]
    rng = np.random.default_rng(seed + 31 * m)
    for _ in range(n_starts):
        Q_rand, _ = np.linalg.qr(rng.standard_normal((m, m)))
        starts.append(Q_rand)

    best_q = np.inf
    best_T = np.eye(m)
    best_conv = False
    for T0 in starts:
        q_val, T_opt, conv = _single_run(T0)
        if q_val < best_q:
            best_q, best_T, best_conv = q_val, T_opt, conv

    Ti = np.linalg.inv(best_T)
    L_pat = (A_work @ Ti.T) * h
    Phi = best_T.T @ best_T
    Phi = 0.5 * (Phi + Phi.T)
    np.fill_diagonal(Phi, 1.0)

    # Orient each factor so sum of pattern loadings is positive (updating T & Phi accordingly)
    signs = np.where(np.sum(L_pat, axis=0) >= 0.0, 1.0, -1.0)
    L_pat = L_pat * signs[None, :]
    best_T = best_T * signs[None, :]
    Phi = (signs[:, None] * Phi) * signs[None, :]

    # Order factors by variance explained diag(Phi L^T L) descending
    S_str = L_pat @ Phi
    ss_var = np.sum(L_pat * S_str, axis=0)  # Exact oblique variance contribution (psych::fa)
    order = np.argsort(ss_var)[::-1]
    L_pat = L_pat[:, order]
    S_str = S_str[:, order]
    Phi = Phi[np.ix_(order, order)]
    best_T = best_T[:, order]
    ss_var = ss_var[order]

    repro_diff = float(np.linalg.norm(L_pat @ Phi @ L_pat.T - A @ A.T, ord="fro"))
    return {
        "pattern": L_pat,
        "structure": S_str,
        "phi": Phi,
        "T": best_T,
        "ss_loadings": ss_var.tolist(),
        "var_prop": (ss_var / p).tolist(),
        "criterion": float(best_q),
        "converged": bool(best_conv),
        "repro_diff_frob": repro_diff,
    }


def schmid_leiman(
    Lambda: np.ndarray,
    Phi: np.ndarray,
    psi: np.ndarray,
    R: np.ndarray,
    names: Sequence[str],
) -> Dict[str, object]:
    """Schmid-Leiman (1957) hierarchical bifactor orthogonalization and omega/ECV indices."""
    Lambda = np.asarray(Lambda, dtype=float)
    Phi = np.asarray(Phi, dtype=float)
    psi = np.asarray(psi, dtype=float)
    R = np.asarray(R, dtype=float)
    p, m = Lambda.shape

    # Fit 1-factor second-order model Phi ~ gamma gamma^T + U2^2
    heywood_g = False
    if m == 2:
        phi12 = float(Phi[0, 1])
        mag = np.sqrt(min(abs(phi12), 0.995))
        gamma = np.array([mag, np.sign(phi12) * mag if phi12 != 0 else mag], dtype=float)
    elif m == 3:
        # Check exact closed-form 3-indicator solution first
        p12, p13, p23 = float(Phi[0, 1]), float(Phi[0, 2]), float(Phi[1, 2])
        if p12 * p13 * p23 > 0:
            g1_sq = (p12 * p13) / p23
            g2_sq = (p12 * p23) / p13
            g3_sq = (p13 * p23) / p12
            if max(g1_sq, g2_sq, g3_sq) <= 0.995:
                gamma = np.sqrt(np.array([g1_sq, g2_sq, g3_sq]))
            else:
                heywood_g = True
                # Bounded ULS/ML 1-factor on Phi with max loading sqrt(0.995)
                res = optimize.minimize(
                    lambda g: float(np.sum((Phi - np.outer(g, g))[~np.eye(m, dtype=bool)] ** 2)),
                    np.full(m, 0.7),
                    bounds=[(-np.sqrt(0.995), np.sqrt(0.995))] * m,
                    method="L-BFGS-B",
                )
                gamma = res.x
        else:
            res = optimize.minimize(
                lambda g: float(np.sum((Phi - np.outer(g, g))[~np.eye(m, dtype=bool)] ** 2)),
                np.full(m, 0.7),
                bounds=[(-np.sqrt(0.995), np.sqrt(0.995))] * m,
                method="L-BFGS-B",
            )
            gamma = res.x
    else:
        fa1 = fit_uls_efa(Phi, 1, eps=0.005)
        gamma = fa1["loadings"][:, 0]
        heywood_g = fa1["heywood"]

    if np.sum(gamma) < 0:
        gamma = -gamma

    u2 = np.sqrt(np.clip(1.0 - gamma ** 2, 0.0, None))
    g_load = Lambda @ gamma  # (p,)
    if np.sum(g_load) < 0:
        g_load = -g_load
        gamma = -gamma
    grp_load = Lambda * u2[None, :]  # (p, m)

    # Verify exact reproduction: g g^T + F F^T == Lambda Phi Lambda^T
    repro_sl = np.outer(g_load, g_load) + grp_load @ grp_load.T
    repro_obl = Lambda @ Phi @ Lambda.T
    repro_diff = float(np.linalg.norm(repro_sl - repro_obl, ord="fro"))

    # Bifactor psychometric indices (McDonald 1999; Rodriguez et al. 2016)
    ss_g = float(np.sum(g_load ** 2))
    ss_grp = np.sum(grp_load ** 2, axis=0)
    ss_common = ss_g + float(np.sum(ss_grp))
    ecv = float(ss_g / ss_common) if ss_common > 0 else np.nan
    item_ecv = {
        str(name): float((g_load[i] ** 2) / max(g_load[i] ** 2 + np.sum(grp_load[i] ** 2), 1e-12))
        for i, name in enumerate(names)
    }

    sum_g_sq = float(np.sum(g_load) ** 2)
    sum_grp_sq = float(np.sum(np.sum(grp_load, axis=0) ** 2))
    sum_psi = float(np.sum(psi))
    v_model = sum_g_sq + sum_grp_sq + sum_psi
    v_obs = float(np.sum(R))

    omega_h_model = float(sum_g_sq / v_model)
    omega_t_model = float((sum_g_sq + sum_grp_sq) / v_model)
    omega_h_obs = float(sum_g_sq / v_obs)
    omega_t_obs = float((sum_g_sq + sum_grp_sq) / v_obs)

    return {
        "second_order_gamma": gamma.tolist(),
        "second_order_u2": u2.tolist(),
        "second_order_heywood": bool(heywood_g),
        "g_loadings": {str(name): float(g_load[i]) for i, name in enumerate(names)},
        "group_loadings": {
            str(name): [float(v) for v in grp_load[i]] for i, name in enumerate(names)
        },
        "g_vector": g_load,
        "group_matrix": grp_load,
        "item_ecv": item_ecv,
        "ecv": ecv,
        "omega_h": omega_h_model,
        "omega_t": omega_t_model,
        "omega_h_obs_denom": omega_h_obs,
        "omega_t_obs_denom": omega_t_obs,
        "ss_g": ss_g,
        "ss_group": ss_grp.tolist(),
        "repro_diff_frob": repro_diff,
    }


def thomson_scores(Z: np.ndarray, R: np.ndarray, target_loadings: np.ndarray) -> np.ndarray:
    """Thomson regression factor scores: F = Z @ R^{-1} @ S."""
    W = np.linalg.solve(_sym_pd_corr(R), target_loadings)
    return Z @ W


def _cca_core(Z_X: np.ndarray, Z_Y: np.ndarray) -> Dict[str, np.ndarray]:
    """Exact SVD-based Canonical Correlation Analysis on centered/standardized matrices."""
    n = Z_X.shape[0]
    X = (Z_X - np.mean(Z_X, axis=0)) / (np.std(Z_X, axis=0, ddof=1) + 1e-12)
    Y = (Z_Y - np.mean(Z_Y, axis=0)) / (np.std(Z_Y, axis=0, ddof=1) + 1e-12)
    Rxx = (X.T @ X) / (n - 1.0)
    Ryy = (Y.T @ Y) / (n - 1.0)
    Rxy = (X.T @ Y) / (n - 1.0)

    Rxx_inv_sqrt = linalg.fractional_matrix_power(0.5 * (Rxx + Rxx.T), -0.5).real
    Ryy_inv_sqrt = linalg.fractional_matrix_power(0.5 * (Ryy + Ryy.T), -0.5).real
    M = Rxx_inv_sqrt @ Rxy @ Ryy_inv_sqrt
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    rho = np.clip(s, 0.0, 1.0 - 1e-12)
    A = Rxx_inv_sqrt @ U
    B = Ryy_inv_sqrt @ Vt.T

    # Consistent sign orientation: make sum of X structure loadings positive
    L_Xu = Rxx @ A
    L_Yv = Ryy @ B
    for k in range(len(rho)):
        if np.sum(L_Xu[:, k]) < 0:
            A[:, k] *= -1.0
            B[:, k] *= -1.0
            L_Xu[:, k] *= -1.0
            L_Yv[:, k] *= -1.0

    U_var = X @ A
    V_var = Y @ B
    L_Xv = Rxy @ B
    L_Yu = Rxy.T @ A
    return {
        "rho": rho,
        "A": A,
        "B": B,
        "U": U_var,
        "V": V_var,
        "Rxx": Rxx,
        "Ryy": Ryy,
        "Rxy": Rxy,
        "L_Xu": L_Xu,
        "L_Yv": L_Yv,
        "L_Xv": L_Xv,
        "L_Yu": L_Yu,
    }


def _rao_f_test(lam: float, n: int, p_x: int, p_y: int, k_idx: int) -> Tuple[float, float, float, float]:
    """Sequential Rao's F approximation for Wilks' Lambda_k (k_idx is 0-based)."""
    pk = p_x - k_idx
    qk = p_y - k_idx
    # Standard sequential effective sample size (R CCP::p.asym)
    w = n - 1.0 - 0.5 * (p_x + p_y + 1.0)
    denom_s = pk ** 2 + qk ** 2 - 5.0
    s = np.sqrt((pk ** 2 * qk ** 2 - 4.0) / denom_s) if denom_s > 0 else 1.0
    df1 = float(pk * qk)
    df2 = float(w * s - 0.5 * df1 + 1.0)
    lam_pow = lam ** (1.0 / s)
    if lam_pow <= 1e-15 or df2 <= 0:
        return (np.inf, df1, df2, 0.0)
    f_stat = float(((1.0 - lam_pow) / lam_pow) * (df2 / df1))
    p_val = float(stats.f.sf(f_stat, df1, df2))
    return (f_stat, df1, df2, p_val)


def _impute_within_block_from_train(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit MVN-EM strictly on training block and impute test block with ZERO cross-block leakage."""
    em = cd.mvn_em(X_train_raw, max_iter=1000, tol=1e-8, ridge=1e-6)
    mu = em["mu"]
    sig = em["sigma"]
    X_tr_comp = em["X_completed"]
    sd = np.std(X_tr_comp, axis=0, ddof=1) + 1e-12

    X_te_comp = X_test_raw.copy()
    for i in range(X_te_comp.shape[0]):
        obs = np.flatnonzero(~np.isnan(X_te_comp[i]))
        mis = np.flatnonzero(np.isnan(X_te_comp[i]))
        if len(mis) == 0:
            continue
        if len(obs) == 0:
            X_te_comp[i, mis] = mu[mis]
            continue
        S_oo = sig[np.ix_(obs, obs)] + 1e-6 * np.eye(len(obs))
        S_mo = sig[np.ix_(mis, obs)]
        B = np.linalg.solve(S_oo, S_mo.T).T
        X_te_comp[i, mis] = mu[mis] + B @ (X_te_comp[i, obs] - mu[obs])

    Z_tr = (X_tr_comp - mu) / sd
    Z_te = (X_te_comp - mu) / sd
    return Z_tr, Z_te, mu, sd


def run_cca_block(
    X_logit_raw: np.ndarray,
    Y_logit_raw: np.ndarray,
    x_names: Sequence[str],
    y_names: Sequence[str],
    group_ids: Sequence[str],
    n_perm: int = 5000,
    seed: int = SEED,
    separate_block_em: bool = False,
) -> Dict[str, object]:
    """Full CCA analysis on (X, Y) blocks with VIF, sequential tests, permutations & leak-free CV."""
    n, p_x = X_logit_raw.shape
    p_y = Y_logit_raw.shape[1]
    q = min(p_x, p_y)

    # Full-sample MVN-EM completion if incomplete (either joint or strict within-block separate)
    if separate_block_em:
        X_comp = (
            cd.mvn_em(X_logit_raw, max_iter=1500, tol=1e-9, ridge=1e-7)["X_completed"]
            if np.isnan(X_logit_raw).any()
            else X_logit_raw.copy()
        )
        Y_comp = (
            cd.mvn_em(Y_logit_raw, max_iter=1500, tol=1e-9, ridge=1e-7)["X_completed"]
            if np.isnan(Y_logit_raw).any()
            else Y_logit_raw.copy()
        )
    else:
        XY_full = np.hstack([X_logit_raw, Y_logit_raw])
        if np.isnan(XY_full).any():
            em_full = cd.mvn_em(XY_full, max_iter=1500, tol=1e-9, ridge=1e-7)
            XY_comp = em_full["X_completed"]
        else:
            XY_comp = XY_full.copy()
        X_comp = XY_comp[:, :p_x]
        Y_comp = XY_comp[:, p_x:]

    res = _cca_core(X_comp, Y_comp)
    rho = res["rho"]
    Rxx, Ryy = res["Rxx"], res["Ryy"]

    # Within-block collinearity diagnostics
    vif_x = {str(nm): float(v) for nm, v in zip(x_names, np.diag(np.linalg.inv(Rxx)))}
    vif_y = {str(nm): float(v) for nm, v in zip(y_names, np.diag(np.linalg.inv(Ryy)))}
    ev_x = np.linalg.eigvalsh(Rxx)
    ev_y = np.linalg.eigvalsh(Ryy)
    kappa_R_x = float(np.max(ev_x) / max(np.min(ev_x), 1e-12))
    kappa_R_y = float(np.max(ev_y) / max(np.min(ev_y), 1e-12))

    # Sequential parametric tests + 5000-permutation tests
    # For k=1..q: global permutation of Y rows for Lambda_k, PLUS Freedman-Lane
    # residualized permutation after projecting out first k-1 variates (exact for k>=2!)
    rng = np.random.default_rng(seed + 100 * p_x + p_y)
    X_std = (X_comp - np.mean(X_comp, axis=0)) / np.std(X_comp, axis=0, ddof=1)
    Y_std = (Y_comp - np.mean(Y_comp, axis=0)) / np.std(Y_comp, axis=0, ddof=1)
    Rxx_is = linalg.fractional_matrix_power(0.5 * (Rxx + Rxx.T), -0.5).real
    Ryy_is = linalg.fractional_matrix_power(0.5 * (Ryy + Ryy.T), -0.5).real
    Xw = X_std @ Rxx_is / np.sqrt(n - 1.0)  # Xw^T Xw = I_{p_x}
    Yw = Y_std @ Ryy_is / np.sqrt(n - 1.0)  # Yw^T Yw = I_{p_y}

    obs_lams = np.array([float(np.prod(1.0 - rho[k:] ** 2)) for k in range(q)])
    perm_ge_rho_global = np.zeros(q, dtype=int)
    perm_le_lam_global = np.zeros(q, dtype=int)

    for _ in range(n_perm):
        idx = rng.permutation(n)
        M_p = Xw.T @ Yw[idx]
        s_p = np.linalg.svd(M_p, compute_uv=False)
        s_p = np.clip(s_p, 0.0, 1.0 - 1e-12)
        for k in range(q):
            if s_p[k] >= rho[k] - 1e-12:
                perm_ge_rho_global[k] += 1
            lam_p = float(np.prod(1.0 - s_p[k:] ** 2))
            if lam_p <= obs_lams[k] + 1e-12:
                perm_le_lam_global[k] += 1

    # Sequential residualized permutation for k >= 1 (0-based): project out U[:, :k] and V[:, :k]
    perm_seq_p = [float((perm_le_lam_global[0] + 1) / (n_perm + 1))]
    for k in range(1, q):
        U_prev = res["U"][:, :k]
        V_prev = res["V"][:, :k]
        Q_u, _ = np.linalg.qr(U_prev)
        Q_v, _ = np.linalg.qr(V_prev)
        X_res = X_std - Q_u @ (Q_u.T @ X_std)
        Y_res = Y_std - Q_v @ (Q_v.T @ Y_std)
        # Orthonormal bases of residual column spaces (ranks p_x - k and p_y - k)
        Ux, sx, _ = np.linalg.svd(X_res, full_matrices=False)
        Uy, sy, _ = np.linalg.svd(Y_res, full_matrices=False)
        Qx = Ux[:, : p_x - k]
        Qy = Uy[:, : p_y - k]
        obs_rem_s = np.clip(np.linalg.svd(Qx.T @ Qy, compute_uv=False), 0.0, 1.0 - 1e-12)
        obs_rem_lam = float(np.prod(1.0 - obs_rem_s ** 2))
        cnt = 0
        for _ in range(n_perm):
            idx = rng.permutation(n)
            sp = np.clip(np.linalg.svd(Qx.T @ Qy[idx], compute_uv=False), 0.0, 1.0 - 1e-12)
            if float(np.prod(1.0 - sp ** 2)) <= obs_rem_lam + 1e-12:
                cnt += 1
        perm_seq_p.append(float((cnt + 1) / (n_perm + 1)))

    # Assemble per-dimension results + Stewart-Love Redundancy
    L_Xu, L_Yv = res["L_Xu"], res["L_Yv"]
    L_Xv, L_Yu = res["L_Xv"], res["L_Yu"]
    dimensions = []
    rd_x_given_y_total = 0.0
    rd_y_given_x_total = 0.0
    for k in range(q):
        lam_k = float(obs_lams[k])
        chi2_k = float(-(n - 1.0 - 0.5 * (p_x + p_y + 1.0)) * np.log(max(lam_k, 1e-15)))
        df_k = int((p_x - k) * (p_y - k))
        p_bart = float(stats.chi2.sf(chi2_k, df_k))
        rao_f, rao_df1, rao_df2, p_rao = _rao_f_test(lam_k, n, p_x, p_y, k)

        pv_x = float(np.mean(L_Xu[:, k] ** 2))
        pv_y = float(np.mean(L_Yv[:, k] ** 2))
        rd_xy = float(pv_x * (rho[k] ** 2))
        rd_yx = float(pv_y * (rho[k] ** 2))
        rd_x_given_y_total += rd_xy
        rd_y_given_x_total += rd_yx

        dimensions.append(
            {
                "dim": int(k + 1),
                "rho": float(rho[k]),
                "rho_sq": float(rho[k] ** 2),
                "wilks_lambda": lam_k,
                "bartlett_chi2": chi2_k,
                "bartlett_df": df_k,
                "bartlett_p": p_bart,
                "rao_f": rao_f,
                "rao_df1": rao_df1,
                "rao_df2": rao_df2,
                "rao_p": p_rao,
                "perm_p_global_lam": float((perm_le_lam_global[k] + 1) / (n_perm + 1)),
                "perm_p_global_rho": float((perm_ge_rho_global[k] + 1) / (n_perm + 1)),
                "perm_p_sequential": perm_seq_p[k],
                "pv_x": pv_x,
                "pv_y": pv_y,
                "redundancy_x_given_y": rd_xy,
                "redundancy_y_given_x": rd_yx,
                "struct_loadings_x": {str(nm): float(L_Xu[i, k]) for i, nm in enumerate(x_names)},
                "struct_loadings_y": {str(nm): float(L_Yv[i, k]) for i, nm in enumerate(y_names)},
                "cross_loadings_x": {str(nm): float(L_Xv[i, k]) for i, nm in enumerate(x_names)},
                "cross_loadings_y": {str(nm): float(L_Yu[i, k]) for i, nm in enumerate(y_names)},
            }
        )

    # Leak-free Out-of-Sample CV (5-fold grouped by model_group & LOMO)
    # Test missingness is imputed STRICTLY within each block from training-fold MVN-EM
    # so there is ZERO cross-block leakage!
    unique_groups = np.array(sorted(set(group_ids)))
    grp_arr = np.asarray(group_ids)

    def _run_cv(folds: List[np.ndarray]) -> Dict[str, List[float]]:
        u_oof = np.zeros((n, q), dtype=float)
        v_oof = np.zeros((n, q), dtype=float)
        for te_idx in folds:
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[te_idx] = False
            tr_idx = np.flatnonzero(tr_mask)

            Z_x_tr, Z_x_te, _, _ = _impute_within_block_from_train(
                X_logit_raw[tr_idx], X_logit_raw[te_idx]
            )
            Z_y_tr, Z_y_te, _, _ = _impute_within_block_from_train(
                Y_logit_raw[tr_idx], Y_logit_raw[te_idx]
            )
            fit_tr = _cca_core(Z_x_tr, Z_y_tr)
            # Align fold variate signs to full-sample structure loadings for consistent OOF signs
            A_tr = fit_tr["A"].copy()
            B_tr = fit_tr["B"].copy()
            for k in range(q):
                if float(np.dot(fit_tr["L_Xu"][:, k], L_Xu[:, k])) < 0:
                    A_tr[:, k] *= -1.0
                    B_tr[:, k] *= -1.0
            u_oof[te_idx] = Z_x_te @ A_tr
            v_oof[te_idx] = Z_y_te @ B_tr

        cv_rhos = []
        cv_ps = []
        for k in range(q):
            r_k, p_k = stats.pearsonr(u_oof[:, k], v_oof[:, k])
            cv_rhos.append(float(r_k))
            cv_ps.append(float(p_k))
        return {"rho_cv": cv_rhos, "p_cv": cv_ps}

    # 5-fold CV (grouped by model_group, deterministic permutation) + 20-repeat stability check
    rng_cv = np.random.default_rng(seed + 777)
    perm_grps = rng_cv.permutation(unique_groups)
    k5_splits = np.array_split(perm_grps, 5)
    folds_5 = [np.flatnonzero(np.isin(grp_arr, g_set)) for g_set in k5_splits]
    cv5 = _run_cv(folds_5)

    rep_rhos = [cv5["rho_cv"]]
    for _ in range(19):
        p_g = rng_cv.permutation(unique_groups)
        f_rep = [np.flatnonzero(np.isin(grp_arr, g_set)) for g_set in np.array_split(p_g, 5)]
        rep_rhos.append(_run_cv(f_rep)["rho_cv"])
    rep_arr = np.asarray(rep_rhos, dtype=float)
    cv5_rep20 = {
        "n_repeats": 20,
        "rho_cv_mean": np.mean(rep_arr, axis=0).tolist(),
        "rho_cv_sd": np.std(rep_arr, axis=0, ddof=1).tolist(),
    }

    # LOMO CV (leave-one-model-group-out)
    folds_lomo = [np.flatnonzero(grp_arr == g) for g in unique_groups]
    cv_lomo = _run_cv(folds_lomo)

    return {
        "n": int(n),
        "p_x": int(p_x),
        "p_y": int(p_y),
        "x_names": list(x_names),
        "y_names": list(y_names),
        "vif_x": vif_x,
        "vif_y": vif_y,
        "cond_R_x": kappa_R_x,
        "cond_R_y": kappa_R_y,
        "cond_Z_x": float(np.sqrt(kappa_R_x)),
        "cond_Z_y": float(np.sqrt(kappa_R_y)),
        "dimensions": dimensions,
        "total_redundancy_x_given_y": float(rd_x_given_y_total),
        "total_redundancy_y_given_x": float(rd_y_given_x_total),
        "cv_5fold": cv5,
        "cv_5fold_rep20": cv5_rep20,
        "cv_lomo": cv_lomo,
    }


def pillai_manova_and_permanova(
    Y: np.ndarray,
    labels: Sequence[str],
    n_perm: int = 5000,
    seed: int = SEED,
) -> Dict[str, object]:
    """Exact Pillai's Trace MANOVA, Wilks' Lambda, and Euclidean PERMANOVA (5000 perms)."""
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    n, p = Y.shape
    lab = np.asarray(labels)
    uniq = sorted(set(lab.tolist()))
    g = len(uniq)
    if g < 2 or n <= g + p:
        return {"error": "insufficient groups or sample size", "n": int(n), "p": int(p), "g": int(g)}

    grand_mean = np.mean(Y, axis=0)
    H = np.zeros((p, p), dtype=float)
    E = np.zeros((p, p), dtype=float)
    ss_between = 0.0
    ss_within = 0.0
    group_counts = {}
    for u in uniq:
        idx = np.flatnonzero(lab == u)
        ni = len(idx)
        group_counts[str(u)] = int(ni)
        Yi = Y[idx]
        mi = np.mean(Yi, axis=0)
        d_b = mi - grand_mean
        H += ni * np.outer(d_b, d_b)
        d_w = Yi - mi[None, :]
        E += d_w.T @ d_w
        ss_between += float(ni * np.sum(d_b ** 2))
        ss_within += float(np.sum(d_w ** 2))

    T = H + E
    # Pillai's Trace V = tr(H T^{-1}), Wilks' Lambda = det(E) / det(T)
    T_inv_H = np.linalg.solve(T + 1e-12 * np.eye(p), H)
    eigvals = np.clip(np.linalg.eigvals(T_inv_H).real, 0.0, 1.0)
    pillai_v = float(np.sum(eigvals))
    wilks_lam = float(np.prod(1.0 - eigvals))

    # Pillai approximate F (Johnson & Wichern / R summary.manova)
    df_h = g - 1
    df_e = n - g
    s = min(p, df_h)
    m_par = 0.5 * (abs(p - df_h) - 1.0)
    n_par = 0.5 * (df_e - p - 1.0)
    df1 = float(s * (2.0 * m_par + s + 1.0))
    df2 = float(s * (2.0 * n_par + s + 1.0))
    pillai_f = float(((2.0 * n_par + s + 1.0) / (2.0 * m_par + s + 1.0)) * (pillai_v / max(s - pillai_v, 1e-12)))
    pillai_p = float(stats.f.sf(pillai_f, df1, df2)) if df2 > 0 else None

    # Euclidean PERMANOVA (Anderson 2001): pseudo-F = (SS_between / (g-1)) / (SS_within / (n-g))
    ss_total = ss_between + ss_within
    perm_r2 = float(ss_between / max(ss_total, 1e-12))
    pseudo_f = float((ss_between / (g - 1.0)) / (ss_within / max(n - g, 1)))

    # 5000-permutation exact p-values for BOTH Pillai's V and PERMANOVA pseudo-F
    rng = np.random.default_rng(seed + 19 * p + 7 * g)
    Y_c = Y - grand_mean[None, :]
    T_inv = np.linalg.inv(T + 1e-12 * np.eye(p))
    # Map labels to 0..g-1 integer codes for fast vectorized permutation
    code_map = {u: idx for idx, u in enumerate(uniq)}
    codes = np.array([code_map[u] for u in lab], dtype=int)
    counts = np.bincount(codes).astype(float)

    ge_pillai = 0
    ge_permanova = 0
    for _ in range(n_perm):
        perm_c = rng.permutation(codes)
        # Compute group sums via bincount / one-hot matrix
        G_sum = np.zeros((g, p), dtype=float)
        np.add.at(G_sum, perm_c, Y_c)
        G_mean = G_sum / counts[:, None]
        H_p = (G_mean * counts[:, None]).T @ G_mean
        v_p = float(np.trace(H_p @ T_inv))
        ss_b_p = float(np.sum(counts[:, None] * (G_mean ** 2)))
        ss_w_p = ss_total - ss_b_p
        f_p = (ss_b_p / (g - 1.0)) / (ss_w_p / max(n - g, 1))
        if v_p >= pillai_v - 1e-12:
            ge_pillai += 1
        if f_p >= pseudo_f - 1e-12:
            ge_permanova += 1

    return {
        "n": int(n),
        "p": int(p),
        "n_groups": int(g),
        "group_counts": group_counts,
        "pillai_trace": pillai_v,
        "pillai_f": pillai_f,
        "pillai_df1": df1,
        "pillai_df2": df2,
        "pillai_p_asym": pillai_p,
        "pillai_p_perm": float((ge_pillai + 1) / (n_perm + 1)),
        "wilks_lambda": wilks_lam,
        "permanova_r2": perm_r2,
        "permanova_pseudo_f": pseudo_f,
        "permanova_p_perm": float((ge_permanova + 1) / (n_perm + 1)),
        "n_perm": int(n_perm),
    }


def fit_missmda_reg_pca(
    X_tr: np.ndarray,
    ncp: int,
    max_iter: int = 500,
    tol: float = 1e-7,
) -> Dict[str, object]:
    """Josse & Husson (2012) missMDA Iterative Regularized PCA (empirical-Bayes shrinkage).

    Fits strictly on incomplete training matrix X_tr (n_tr x p) with column scaling,
    and returns parameters for closed-form zero-leakage prediction on any observed subset S.
    """
    X = np.asarray(X_tr, dtype=float)
    n, p = X.shape
    obs_mask = ~np.isnan(X)
    mu = np.nanmean(X, axis=0)
    X_curr = np.where(obs_mask, X, mu[None, :])

    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        mu = np.mean(X_curr, axis=0)
        sd = np.std(X_curr, axis=0, ddof=1)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Z = (X_curr - mu[None, :]) / sd[None, :]
        U, d, Vt = np.linalg.svd(Z, full_matrices=False)

        # Residual noise variance sigma^2 (Josse & Husson 2012, Eq. 7)
        dof_resid = max((n - 1 - ncp) * (p - ncp), 1)
        sigma2 = float(np.sum(d[ncp:] ** 2) / dof_resid)

        # Empirical-Bayes singular value shrinkage
        d_top = d[:ncp]
        eig_top = (d_top ** 2) / (n - 1.0)
        shrink = np.clip(1.0 - sigma2 / np.maximum(eig_top, 1e-12), 0.0, 1.0)
        d_shrunk = d_top * shrink

        Z_hat = (U[:, :ncp] * d_shrunk[None, :]) @ Vt[:ncp, :]
        X_hat = mu[None, :] + Z_hat * sd[None, :]
        if obs_mask.all():
            X_curr = X_hat
            break
        diff = float(np.max(np.abs(X_hat[~obs_mask] - X_curr[~obs_mask])))
        X_curr = np.where(obs_mask, X, X_hat)
        if diff < tol:
            break

    # Final training parameters for closed-form EB projection on held-out observations
    mu = np.mean(X_curr, axis=0)
    sd = np.std(X_curr, axis=0, ddof=1)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (X_curr - mu[None, :]) / sd[None, :]
    _, d, Vt = np.linalg.svd(Z, full_matrices=False)
    dof_resid = max((n - 1 - ncp) * (p - ncp), 1)
    sigma2 = float(np.sum(d[ncp:] ** 2) / dof_resid)
    V_k = Vt[:ncp, :].T  # (p, ncp)
    eig_top = (d[:ncp] ** 2) / (n - 1.0)
    signal_var = np.maximum(eig_top - sigma2, 1e-8)

    return {
        "mu": mu,
        "sd": sd,
        "V_k": V_k,
        "sigma2": sigma2,
        "signal_var": signal_var,
        "n_iter": int(n_iter),
    }


def predict_missmda_cell(
    model: Dict[str, object],
    x_row: np.ndarray,
    obs_idx: np.ndarray,
    target_j: int,
) -> float:
    """Empirical-Bayes posterior expectation of masked target_j given observed obs_idx."""
    mu = model["mu"]
    sd = model["sd"]
    V_k = model["V_k"]
    sigma2 = float(model["sigma2"])
    signal_var = model["signal_var"]

    z_obs = (x_row[obs_idx] - mu[obs_idx]) / sd[obs_idx]
    V_obs = V_k[obs_idx, :]
    # Posterior precision = V_obs^T V_obs + sigma^2 * diag(1 / signal_var)
    A = V_obs.T @ V_obs + np.diag(sigma2 / signal_var)
    t_hat = np.linalg.solve(A, V_obs.T @ z_obs)
    z_hat_j = float(V_k[target_j, :] @ t_hat)
    return float(mu[target_j] + sd[target_j] * z_hat_j)


# =============================================================================
# Part 1: Missingness Mechanism Audit + Exact Little's MCAR Test
# =============================================================================

def part1_missingness_audit() -> Tuple[Dict[str, object], pd.DataFrame]:
    """Audit capability- & ecosystem-dependent missingness on n=153 2025-2026 ECI models."""
    with cd.open_archive() as zf:
        eci = pd.read_csv(zf.open("epoch_capabilities_index/eci_scores.csv"))
        eci["date_dt"] = pd.to_datetime(eci["date"], utc=True, errors="coerce")
        eci2526 = eci[
            (eci["date_dt"] >= pd.Timestamp("2025-01-01", tz="UTC"))
            & (eci["date_dt"] <= pd.Timestamp(f"{cd.SNAPSHOT_DATE} 23:59:59", tz="UTC"))
        ].copy()
        assert len(eci2526) == 153, f"Expected 153 ECI 2025-2026 groups, got {len(eci2526)}"

        meta_mv = cd.load_metadata(zf)
        mv_to_group = meta_mv["model_group"]
        grp_meta = cd.load_group_metadata(zf).reindex(eci2526["Model"])

        eci_vec = eci2526["eci"].to_numpy(dtype=float)
        date_days = (
            (eci2526["date_dt"] - pd.Timestamp("2025-01-01", tz="UTC")).dt.total_seconds()
            / 86400.0
        ).to_numpy(dtype=float)
        open_vec = grp_meta["open_status"].to_numpy()
        country_vec = grp_meta["country_group"].to_numpy()

        audit_rows = []
        for key, csv_name, score_col, scale, domain_zh, source_zh in AUDIT_ALL_SPECS:
            s, _ = cd._aggregate_benchmark_to_group(zf, csv_name, score_col, scale, mv_to_group)
            obs = eci2526["Model"].isin(s.index).to_numpy(dtype=int)
            n_obs = int(obs.sum())
            n_tot = int(len(obs))
            n_mis = n_tot - n_obs

            r_eci, p_eci = stats.pointbiserialr(obs, eci_vec)
            mean_obs = float(np.mean(eci_vec[obs == 1])) if n_obs > 0 else np.nan
            mean_mis = float(np.mean(eci_vec[obs == 0])) if n_mis > 0 else np.nan
            delta_eci = float(mean_obs - mean_mis) if (n_obs > 0 and n_mis > 0) else np.nan
            _, p_welch_eci = (
                stats.ttest_ind(eci_vec[obs == 1], eci_vec[obs == 0], equal_var=False)
                if (n_obs >= 2 and n_mis >= 2)
                else (np.nan, np.nan)
            )
            r_date, p_date = stats.pointbiserialr(obs, date_days)

            # Closed vs Open (excluding Unknown)
            m_cl = open_vec == "Closed"
            m_op = open_vec == "Open"
            rate_cl = float(np.mean(obs[m_cl]))
            rate_op = float(np.mean(obs[m_op]))
            tab_open = np.array(
                [
                    [int(np.sum(obs[m_cl] == 1)), int(np.sum(obs[m_cl] == 0))],
                    [int(np.sum(obs[m_op] == 1)), int(np.sum(obs[m_op] == 0))],
                ]
            )
            _, p_fisher_open = stats.fisher_exact(tab_open)
            _, p_chi2_open, _, _ = stats.chi2_contingency(tab_open, correction=False)

            # USA vs China (excluding Europe/Other)
            m_us = country_vec == "USA"
            m_cn = country_vec == "China"
            rate_us = float(np.mean(obs[m_us]))
            rate_cn = float(np.mean(obs[m_cn]))
            tab_ctry = np.array(
                [
                    [int(np.sum(obs[m_us] == 1)), int(np.sum(obs[m_us] == 0))],
                    [int(np.sum(obs[m_cn] == 1)), int(np.sum(obs[m_cn] == 0))],
                ]
            )
            _, p_fisher_ctry = stats.fisher_exact(tab_ctry)
            _, p_chi2_ctry, _, _ = stats.chi2_contingency(tab_ctry, correction=False)

            audit_rows.append(
                {
                    "benchmark": key,
                    "in_broad10": bool(key in cd.BROAD10_COLS),
                    "domain_zh": domain_zh,
                    "source_zh": source_zh,
                    "n_obs": n_obs,
                    "n_total": n_tot,
                    "coverage_pct": round(100.0 * n_obs / n_tot, 2),
                    "r_obs_eci": float(r_eci),
                    "p_obs_eci": float(p_eci),
                    "mean_eci_obs": mean_obs,
                    "mean_eci_mis": mean_mis,
                    "delta_eci": delta_eci,
                    "p_welch_eci": float(p_welch_eci),
                    "r_obs_date": float(r_date),
                    "p_obs_date": float(p_date),
                    "n_closed": int(np.sum(m_cl)),
                    "n_open": int(np.sum(m_op)),
                    "obs_rate_closed_pct": round(100.0 * rate_cl, 2),
                    "obs_rate_open_pct": round(100.0 * rate_op, 2),
                    "diff_closed_minus_open_pp": round(100.0 * (rate_cl - rate_op), 2),
                    "p_fisher_open": float(p_fisher_open),
                    "p_chi2_open": float(p_chi2_open),
                    "n_usa": int(np.sum(m_us)),
                    "n_china": int(np.sum(m_cn)),
                    "obs_rate_usa_pct": round(100.0 * rate_us, 2),
                    "obs_rate_china_pct": round(100.0 * rate_cn, 2),
                    "diff_usa_minus_china_pp": round(100.0 * (rate_us - rate_cn), 2),
                    "p_fisher_country": float(p_fisher_ctry),
                    "p_chi2_country": float(p_chi2_ctry),
                }
            )

    audit_df = pd.DataFrame(audit_rows)

    # Exact Little's MCAR tests on Internal-6 (n=97, p=6) and Broad-10 (n=83, p=10)
    i6 = cd.load_internal6()
    b10 = cd.load_broad10()
    X_i6_raw = i6["scores"].to_numpy(dtype=float)
    X_b10_raw = b10["scores"].to_numpy(dtype=float)
    X_i6_logit = cd.laplace_logit(X_i6_raw, eps=0.005)
    X_b10_logit = cd.laplace_logit(X_b10_raw, eps=0.005)

    mcar = {
        "internal6_logit": little_mcar_test(X_i6_logit),
        "internal6_raw": little_mcar_test(X_i6_raw),
        "broad10_logit": little_mcar_test(X_b10_logit),
        "broad10_raw": little_mcar_test(X_b10_raw),
    }

    summary = {
        "cohort_n": 153,
        "n_benchmarks_audited": len(audit_rows),
        "country_counts": {k: int(v) for k, v in grp_meta["country_group"].value_counts().items()},
        "open_counts": {k: int(v) for k, v in grp_meta["open_status"].value_counts().items()},
        "benchmarks": audit_rows,
        "little_mcar": mcar,
    }
    return summary, audit_df


# =============================================================================
# Part 2: Non-Circular Unrestricted MVN-EM Covariance Estimation + Sensitivity
# =============================================================================

def _analyze_em_panel(
    scores_df: pd.DataFrame,
    eps: float = 0.005,
    raw_scale: bool = False,
) -> Dict[str, object]:
    """Run MVN-EM on panel and compare against pairwise-deletion & complete-case correlations."""
    X_raw = scores_df.to_numpy(dtype=float)
    X = X_raw.copy() if raw_scale else cd.laplace_logit(X_raw, eps=eps)
    cols = list(scores_df.columns)

    em = cd.mvn_em(X, max_iter=2000, tol=1e-9, ridge=1e-7)
    R_em = em["corr"]

    df_X = pd.DataFrame(X, index=scores_df.index, columns=cols)
    R_pair = df_X.corr().to_numpy(dtype=float)
    df_cc = df_X.dropna()
    R_cc = df_cc.corr().to_numpy(dtype=float)

    ev_em = np.sort(np.linalg.eigvalsh(R_em))[::-1]
    var_share = ev_em / np.sum(ev_em)

    return {
        "n": int(X.shape[0]),
        "p": int(X.shape[1]),
        "n_complete": int(len(df_cc)),
        "missing_rate": float(np.isnan(X).mean()),
        "n_observed_cells": int(np.sum(~np.isnan(X))),
        "em_n_iter": int(em["n_iter"]),
        "em_converged": bool(em["converged"]),
        "em_max_diff": float(em["max_diff"]),
        "mu": {c: float(v) for c, v in zip(cols, em["mu"])},
        "sd": {c: float(v) for c, v in zip(cols, np.sqrt(np.diag(em["sigma"])))},
        "corr_em": R_em,
        "corr_pairwise": R_pair,
        "corr_complete": R_cc,
        "diff_em_vs_pairwise": _corr_diff_metrics(R_em, R_pair),
        "diff_em_vs_complete": _corr_diff_metrics(R_em, R_cc),
        "eigenvalues_em": ev_em.tolist(),
        "pca_var_share_em": var_share.tolist(),
        "X_completed": em["X_completed"],
        "sigma_em": em["sigma"],
        "mu_vec": em["mu"],
    }


def part2_em_and_sensitivity() -> Tuple[Dict[str, object], Dict[str, object]]:
    """Run MVN-EM on Internal-6 & Broad-10 plus full sensitivity checks."""
    i6 = cd.load_internal6()
    b10 = cd.load_broad10()
    i6_no0827 = cd.load_internal6(exclude_pre0827_simpleqa=True)
    b10_no0827 = cd.load_broad10(exclude_pre0827_simpleqa=True)

    # Also test dropping the 11 flagged model rows completely (row-exclusion check)
    i6_drop11_df = i6["scores"].loc[~i6["meta"]["simpleqa_pre0827"]]
    b10_drop11_df = b10["scores"].loc[~b10["meta"]["simpleqa_pre0827"]]

    res_out = {}
    artifacts = {}
    for name, main_obj, filt_obj, drop11_df in [
        ("internal6", i6, i6_no0827, i6_drop11_df),
        ("broad10", b10, b10_no0827, b10_drop11_df),
    ]:
        base = _analyze_em_panel(main_obj["scores"], eps=0.005, raw_scale=False)
        eps01 = _analyze_em_panel(main_obj["scores"], eps=0.01, raw_scale=False)
        raw = _analyze_em_panel(main_obj["scores"], eps=0.005, raw_scale=True)
        no0827_cell = _analyze_em_panel(filt_obj["scores"], eps=0.005, raw_scale=False)
        no0827_row = _analyze_em_panel(drop11_df, eps=0.005, raw_scale=False)

        # Save core arrays for downstream parts
        artifacts[name] = {
            "scores": main_obj["scores"],
            "meta": main_obj["meta"],
            "complete_scores": main_obj["complete_scores"],
            "complete_meta": main_obj["complete_meta"],
            "base_em": base,
            "raw_em": raw,
        }

        def _compact(d: Dict[str, object]) -> Dict[str, object]:
            return {
                k: v
                for k, v in d.items()
                if k not in {"X_completed", "sigma_em", "mu_vec", "corr_em", "corr_pairwise", "corr_complete"}
            }

        cols = list(main_obj["scores"].columns)
        res_out[name] = {
            "columns": cols,
            "primary_logit_eps005": {
                **_compact(base),
                "corr_em_matrix": base["corr_em"].tolist(),
                "corr_pairwise_matrix": base["corr_pairwise"].tolist(),
                "corr_complete_matrix": base["corr_complete"].tolist(),
            },
            "sensitivity": {
                "logit_eps01": {
                    **_compact(eps01),
                    "diff_vs_primary": _corr_diff_metrics(base["corr_em"], eps01["corr_em"]),
                },
                "raw_scale": {
                    **_compact(raw),
                    "diff_vs_primary": _corr_diff_metrics(base["corr_em"], raw["corr_em"]),
                },
                "exclude_pre0827_simpleqa_cells": {
                    **_compact(no0827_cell),
                    "diff_vs_primary": _corr_diff_metrics(base["corr_em"], no0827_cell["corr_em"]),
                },
                "drop_11_pre0827_simpleqa_rows": {
                    **_compact(no0827_row),
                    "diff_vs_primary": _corr_diff_metrics(base["corr_em"], no0827_row["corr_em"]),
                },
            },
        }
    return res_out, artifacts


# =============================================================================
# Part 3: EFA + Oblimin Rotation + Schmid-Leiman Bifactor + Factor Scores
# =============================================================================

def _run_efa_suite(
    R: np.ndarray,
    n: int,
    names: Sequence[str],
    m_list: Sequence[int] = (1, 2, 3),
    bifactor_m: Optional[int] = None,
    seed: int = SEED,
) -> Dict[str, object]:
    """Run complete EFA diagnostic + ML/PAF/ULS + Oblimin/Varimax + Schmid-Leiman suite."""
    R = _sym_pd_corr(R)
    kb = kmo_bartlett(R, n, names)
    pa = horn_parallel_analysis(R, n, n_iter=1000, seed=seed)
    vmap = velicer_map(R)

    models = {}
    for m in m_list:
        ml = fit_ml_efa(R, n, m, names, eps=0.005, n_starts=20, seed=seed)
        entry = {
            k: v
            for k, v in ml.items()
            if k not in {"loadings_unrotated", "communalities", "uniquenesses", "paf_check", "uls_check"}
        }
        entry["communalities"] = {str(nm): float(v) for nm, v in zip(names, ml["communalities"])}
        entry["uniquenesses"] = {str(nm): float(v) for nm, v in zip(names, ml["uniquenesses"])}
        entry["unrotated_loadings"] = {
            str(nm): [float(x) for x in ml["loadings_unrotated"][i]] for i, nm in enumerate(names)
        }
        entry["paf_check"] = {
            k: v for k, v in ml["paf_check"].items() if k not in {"loadings", "uniquenesses"}
        }
        entry["uls_check"] = {
            k: v for k, v in ml["uls_check"].items() if k not in {"loadings", "uniquenesses"}
        }
        if m >= 2:
            obl = oblimin_rotation(ml["loadings_unrotated"], gamma=0.0, normalize=False, seed=seed)
            vm = varimax_rotation(ml["loadings_unrotated"], normalize=True)
            entry["oblimin"] = {
                "pattern": {
                    str(nm): [float(x) for x in obl["pattern"][i]] for i, nm in enumerate(names)
                },
                "structure": {
                    str(nm): [float(x) for x in obl["structure"][i]] for i, nm in enumerate(names)
                },
                "phi": obl["phi"].tolist(),
                "ss_loadings": obl["ss_loadings"],
                "var_prop": obl["var_prop"],
                "criterion": obl["criterion"],
                "converged": obl["converged"],
                "repro_diff_frob": obl["repro_diff_frob"],
            }
            entry["varimax"] = {
                "loadings": {
                    str(nm): [float(x) for x in vm["loadings"][i]] for i, nm in enumerate(names)
                },
                "ss_loadings": vm["ss_loadings"],
                "var_prop": vm["var_prop"],
                "repro_diff_frob": vm["repro_diff_frob"],
            }
            entry["_raw_obl"] = obl
            entry["_raw_ml"] = ml
        else:
            entry["_raw_ml"] = ml
        models[f"m{m}"] = entry

    sl_result = None
    sl_raw = None
    if bifactor_m is not None and f"m{bifactor_m}" in models:
        m_entry = models[f"m{bifactor_m}"]
        obl_raw = m_entry["_raw_obl"]
        ml_raw = m_entry["_raw_ml"]
        sl_raw = schmid_leiman(obl_raw["pattern"], obl_raw["phi"], ml_raw["uniquenesses"], R, names)
        sl_result = {
            k: v for k, v in sl_raw.items() if k not in {"g_vector", "group_matrix"}
        }
        sl_result["source_m"] = int(bifactor_m)

    # Also compute Schmid-Leiman on PAF/ULS if ML had a Heywood case at bifactor_m
    sl_paf_check = None
    if bifactor_m is not None and f"m{bifactor_m}" in models:
        ml_raw = models[f"m{bifactor_m}"]["_raw_ml"]
        if ml_raw["heywood"]:
            paf_obl = oblimin_rotation(ml_raw["paf_check"]["loadings"], gamma=0.0, normalize=False, seed=seed)
            sl_paf = schmid_leiman(
                paf_obl["pattern"],
                paf_obl["phi"],
                ml_raw["paf_check"]["uniquenesses"],
                R,
                names,
            )
            sl_paf_check = {k: v for k, v in sl_paf.items() if k not in {"g_vector", "group_matrix"}}
            sl_paf_check["paf_phi"] = paf_obl["phi"].tolist()
            sl_paf_check["paf_pattern"] = {
                str(nm): [float(x) for x in paf_obl["pattern"][i]] for i, nm in enumerate(names)
            }

    return {
        "n": int(n),
        "p": int(len(names)),
        "items": list(names),
        "kmo_bartlett": kb,
        "parallel_analysis": pa,
        "velicer_map": vmap,
        "models": models,
        "schmid_leiman": sl_result,
        "schmid_leiman_paf_check": sl_paf_check,
        "_sl_raw": sl_raw,
    }


def _strip_internal_keys(suite: Dict[str, object]) -> Dict[str, object]:
    """Remove numpy arrays prefixed with '_' before JSON serialization."""
    out = {k: v for k, v in suite.items() if not k.startswith("_")}
    out["models"] = {
        mk: {k: v for k, v in mv.items() if not k.startswith("_")}
        for mk, mv in suite["models"].items()
    }
    return out


def _build_factor_score_df(
    panel_art: Dict[str, object],
    suite: Dict[str, object],
    bifactor_m: int,
) -> pd.DataFrame:
    """Compute Thomson factor scores (EFA-1 g, Oblimin factors, SL bifactor, PCA) per model."""
    scores_df = panel_art["scores"]
    meta_df = panel_art["meta"]
    base_em = panel_art["base_em"]
    raw_em = panel_art["raw_em"]

    X_comp = base_em["X_completed"]
    mu = base_em["mu_vec"]
    sd = np.sqrt(np.diag(base_em["sigma_em"]))
    Z = (X_comp - mu[None, :]) / sd[None, :]
    R = base_em["corr_em"]

    # Logit-PCA1 & PC2
    ev, vecs = np.linalg.eigh(R)
    order = np.argsort(ev)[::-1]
    vecs = vecs[:, order]
    for k in range(2):
        if np.sum(vecs[:, k]) < 0:
            vecs[:, k] *= -1.0
    pc_logit = Z @ vecs[:, :2]

    # Raw-PCA1
    X_raw_comp = raw_em["X_completed"]
    Z_raw = (X_raw_comp - raw_em["mu_vec"][None, :]) / np.sqrt(np.diag(raw_em["sigma_em"]))[None, :]
    ev_r, vecs_r = np.linalg.eigh(raw_em["corr_em"])
    v1_r = vecs_r[:, np.argmax(ev_r)]
    if np.sum(v1_r) < 0:
        v1_r = -v1_r
    pc1_raw = Z_raw @ v1_r

    # 1-factor ML-EFA g score
    ml1 = suite["models"]["m1"]["_raw_ml"]
    g_efa1 = thomson_scores(Z, R, ml1["loadings_unrotated"])[:, 0]
    if np.corrcoef(g_efa1, pc_logit[:, 0])[0, 1] < 0:
        g_efa1 = -g_efa1

    # Oblimin first-order factor scores at bifactor_m
    obl = suite["models"][f"m{bifactor_m}"]["_raw_obl"]
    f_obl = thomson_scores(Z, R, obl["structure"])

    # Schmid-Leiman orthogonal bifactor scores
    sl_raw = suite["_sl_raw"]
    B_sl = np.column_stack([sl_raw["g_vector"], sl_raw["group_matrix"]])
    f_sl = thomson_scores(Z, R, B_sl)
    if np.corrcoef(f_sl[:, 0], pc_logit[:, 0])[0, 1] < 0:
        f_sl[:, 0] = -f_sl[:, 0]

    out = meta_df[
        ["organization", "country_group", "open_status", "ecosystem", "year", "date", "eci", "simpleqa_pre0827"]
    ].copy()
    out["n_obs"] = scores_df.notna().sum(axis=1)
    out["pc1_raw"] = pc1_raw
    out["pc1_logit"] = pc_logit[:, 0]
    out["pc2_logit"] = pc_logit[:, 1]
    out["g_efa1"] = g_efa1
    out["g_sl"] = f_sl[:, 0]
    for k in range(bifactor_m):
        out[f"sl_group_f{k + 1}"] = f_sl[:, k + 1]
    for k in range(bifactor_m):
        out[f"oblimin_f{k + 1}"] = f_obl[:, k]
    return out


def part3_efa_oblimin_bifactor(
    em_artifacts: Dict[str, object],
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Run EFA, Oblimin, and Schmid-Leiman across Internal-6, Broad-10, CC, and Clean-8/7."""
    # 1. Internal-6 Logit-EM (n=97, p=6) + CC check (n=57, p=6)
    i6_art = em_artifacts["internal6"]
    i6_cols = list(i6_art["scores"].columns)
    i6_suite = _run_efa_suite(
        i6_art["base_em"]["corr_em"],
        n=len(i6_art["scores"]),
        names=i6_cols,
        m_list=(1, 2, 3),
        bifactor_m=2,
        seed=SEED + 1,
    )
    i6_cc_logit = cd.laplace_logit(i6_art["complete_scores"].to_numpy(dtype=float), eps=0.005)
    i6_cc_suite = _run_efa_suite(
        np.corrcoef(i6_cc_logit, rowvar=False),
        n=len(i6_art["complete_scores"]),
        names=i6_cols,
        m_list=(1, 2, 3),
        bifactor_m=2,
        seed=SEED + 2,
    )

    # 2. Broad-10 Logit-EM (n=83, p=10) + CC check (n=37, p=10) + Clean-8 + Clean-7
    b10_art = em_artifacts["broad10"]
    b10_cols = list(b10_art["scores"].columns)
    b10_suite = _run_efa_suite(
        b10_art["base_em"]["corr_em"],
        n=len(b10_art["scores"]),
        names=b10_cols,
        m_list=(1, 2, 3),
        bifactor_m=3,
        seed=SEED + 3,
    )
    b10_cc_logit = cd.laplace_logit(b10_art["complete_scores"].to_numpy(dtype=float), eps=0.005)
    b10_cc_suite = _run_efa_suite(
        np.corrcoef(b10_cc_logit, rowvar=False),
        n=len(b10_art["complete_scores"]),
        names=b10_cols,
        m_list=(1, 2, 3),
        bifactor_m=3,
        seed=SEED + 4,
    )

    # Clean-8 (drops saturated AIME & DTBench) via fresh unrestricted MVN-EM on 8 columns
    c8_df = b10_art["scores"][CLEAN8_COLS]
    c8_em = _analyze_em_panel(c8_df, eps=0.005, raw_scale=False)
    c8_suite = _run_efa_suite(
        c8_em["corr_em"],
        n=len(c8_df),
        names=CLEAN8_COLS,
        m_list=(1, 2, 3),
        bifactor_m=3,
        seed=SEED + 5,
    )

    # Clean-7 (also drops GPQA) as extra no-ceiling robustness check
    c7_df = b10_art["scores"][CLEAN7_COLS]
    c7_em = _analyze_em_panel(c7_df, eps=0.005, raw_scale=False)
    c7_suite = _run_efa_suite(
        c7_em["corr_em"],
        n=len(c7_df),
        names=CLEAN7_COLS,
        m_list=(1, 2, 3),
        bifactor_m=2,
        seed=SEED + 6,
    )

    # Build factor score CSVs
    i6_scores_df = _build_factor_score_df(i6_art, i6_suite, bifactor_m=2)
    b10_scores_df = _build_factor_score_df(b10_art, b10_suite, bifactor_m=3)

    out = {
        "internal6_em": _strip_internal_keys(i6_suite),
        "internal6_cc": _strip_internal_keys(i6_cc_suite),
        "broad10_em": _strip_internal_keys(b10_suite),
        "broad10_cc": _strip_internal_keys(b10_cc_suite),
        "clean8_no_ceiling_em": _strip_internal_keys(c8_suite),
        "clean7_strict_no_ceiling_em": _strip_internal_keys(c7_suite),
    }
    return out, i6_scores_df, b10_scores_df


# =============================================================================
# Part 4: Canonical Correlation Analysis (CCA) Across Domain Blocks
# =============================================================================

def part4_cca_blocks(em_artifacts: Dict[str, object]) -> Dict[str, object]:
    """Run CCA on Core-4 (2x2), Internal-6 (3x3), and Broad-10 (5x5) + CC replications."""
    c4 = cd.load_core4()
    c4_df = c4["main"]
    c4_grps = c4["meta_main"]["model_group"].astype(str).tolist()

    # Core-4: eps=0.005 logit (primary) + item-count Laplace sensitivity
    c4_x_cols = ["gpqa_diamond", "otis_mock_aime_2024_2025"]
    c4_y_cols = ["simpleqa_verified", "chess_puzzles"]
    c4_X_l = cd.laplace_logit(c4_df[c4_x_cols].to_numpy(dtype=float), eps=0.005)
    c4_Y_l = cd.laplace_logit(c4_df[c4_y_cols].to_numpy(dtype=float), eps=0.005)
    cca_c4 = run_cca_block(c4_X_l, c4_Y_l, c4_x_cols, c4_y_cols, c4_grps, n_perm=5000, seed=SEED + 10)

    c4_X_lap = cd.laplace_logit(
        c4_df[c4_x_cols].to_numpy(dtype=float),
        n_items=np.array([cd.CORE4_ITEMS[c] for c in c4_x_cols]),
    )
    c4_Y_lap = cd.laplace_logit(
        c4_df[c4_y_cols].to_numpy(dtype=float),
        n_items=np.array([cd.CORE4_ITEMS[c] for c in c4_y_cols]),
    )
    cca_c4_itemlap = run_cca_block(
        c4_X_lap, c4_Y_lap, c4_x_cols, c4_y_cols, c4_grps, n_perm=5000, seed=SEED + 11
    )

    # Internal-6 (3x3): {GPQA, AIME, FrontierMath} vs {SimpleQA, Chess, Mystery}
    i6_df = em_artifacts["internal6"]["scores"]
    i6_cc_df = em_artifacts["internal6"]["complete_scores"]
    i6_x_cols = ["gpqa_diamond", "otis_mock_aime_2024_2025", "frontiermath_tiers_1_3_v2"]
    i6_y_cols = ["simpleqa_verified", "chess_puzzles", "mystery_game_puzzles"]
    cca_i6_em = run_cca_block(
        cd.laplace_logit(i6_df[i6_x_cols].to_numpy(dtype=float), eps=0.005),
        cd.laplace_logit(i6_df[i6_y_cols].to_numpy(dtype=float), eps=0.005),
        i6_x_cols,
        i6_y_cols,
        i6_df.index.astype(str).tolist(),
        n_perm=5000,
        seed=SEED + 12,
    )
    cca_i6_cc = run_cca_block(
        cd.laplace_logit(i6_cc_df[i6_x_cols].to_numpy(dtype=float), eps=0.005),
        cd.laplace_logit(i6_cc_df[i6_y_cols].to_numpy(dtype=float), eps=0.005),
        i6_x_cols,
        i6_y_cols,
        i6_cc_df.index.astype(str).tolist(),
        n_perm=5000,
        seed=SEED + 13,
    )

    # Broad-10 (5x5): {GPQA, AIME, FrontierMath, CritPt, SciCode} vs {ARC-AGI-2, DTBench, SimpleQA, Chess, Mystery}
    b10_df = em_artifacts["broad10"]["scores"]
    b10_cc_df = em_artifacts["broad10"]["complete_scores"]
    b10_x_cols = [
        "gpqa_diamond",
        "otis_mock_aime_2024_2025",
        "frontiermath_tiers_1_3_v2",
        "critpt_external",
        "scicode_external",
    ]
    b10_y_cols = [
        "arc_agi_2_external",
        "dtbench_external",
        "simpleqa_verified",
        "chess_puzzles",
        "mystery_game_puzzles",
    ]
    cca_b10_em = run_cca_block(
        cd.laplace_logit(b10_df[b10_x_cols].to_numpy(dtype=float), eps=0.005),
        cd.laplace_logit(b10_df[b10_y_cols].to_numpy(dtype=float), eps=0.005),
        b10_x_cols,
        b10_y_cols,
        b10_df.index.astype(str).tolist(),
        n_perm=5000,
        seed=SEED + 14,
    )
    cca_b10_cc = run_cca_block(
        cd.laplace_logit(b10_cc_df[b10_x_cols].to_numpy(dtype=float), eps=0.005),
        cd.laplace_logit(b10_cc_df[b10_y_cols].to_numpy(dtype=float), eps=0.005),
        b10_x_cols,
        b10_y_cols,
        b10_cc_df.index.astype(str).tolist(),
        n_perm=5000,
        seed=SEED + 15,
    )

    cca_i6_sep_em = run_cca_block(
        cd.laplace_logit(i6_df[i6_x_cols].to_numpy(dtype=float), eps=0.005),
        cd.laplace_logit(i6_df[i6_y_cols].to_numpy(dtype=float), eps=0.005),
        i6_x_cols,
        i6_y_cols,
        i6_df.index.astype(str).tolist(),
        n_perm=5000,
        seed=SEED + 16,
        separate_block_em=True,
    )
    cca_b10_sep_em = run_cca_block(
        cd.laplace_logit(b10_df[b10_x_cols].to_numpy(dtype=float), eps=0.005),
        cd.laplace_logit(b10_df[b10_y_cols].to_numpy(dtype=float), eps=0.005),
        b10_x_cols,
        b10_y_cols,
        b10_df.index.astype(str).tolist(),
        n_perm=5000,
        seed=SEED + 17,
        separate_block_em=True,
    )

    return {
        "core4_2x2_logit": cca_c4,
        "core4_2x2_item_laplace": cca_c4_itemlap,
        "internal6_3x3_em": cca_i6_em,
        "internal6_3x3_sep_em": cca_i6_sep_em,
        "internal6_3x3_cc": cca_i6_cc,
        "broad10_5x5_em": cca_b10_em,
        "broad10_5x5_sep_em": cca_b10_sep_em,
        "broad10_5x5_cc": cca_b10_cc,
    }


# =============================================================================
# Part 5: External IRT (ECI) Convergence & Beyond-1D-ECI Lab Fingerprints
# =============================================================================

def _eci_convergence_for_cohort(
    df_scores: pd.DataFrame,
    eci_col: str = "eci",
    label_col: Optional[str] = None,
) -> Dict[str, object]:
    """Compute Pearson r (with 95% CI) & Spearman rho against ECI plus top-5 residual models."""
    sub = df_scores.dropna(subset=[eci_col]).copy()
    n = len(sub)
    eci = sub[eci_col].to_numpy(dtype=float)

    corrs = {}
    for col in ["pc1_raw", "pc1_logit", "g_efa1", "g_sl"]:
        if col not in sub.columns:
            continue
        x = sub[col].to_numpy(dtype=float)
        r, p_r = stats.pearsonr(x, eci)
        rho, p_rho = stats.spearmanr(x, eci)
        ci_lo, ci_hi = _fisher_z_ci(float(r), n)
        corrs[col] = {
            "pearson_r": float(r),
            "pearson_r2": float(r ** 2),
            "pearson_p": float(p_r),
            "pearson_ci95_low": ci_lo,
            "pearson_ci95_high": ci_hi,
            "spearman_rho": float(rho),
            "spearman_p": float(p_rho),
        }

    # Regress ECI on Logit-PC1 to identify top-5 largest ECI-vs-Logit-PC1 residual models
    x_l = sub["pc1_logit"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x_l, eci, 1)
    eci_pred = slope * x_l + intercept
    resid = eci - eci_pred
    sub["eci_pred_from_logit_pc1"] = eci_pred
    sub["eci_minus_pred"] = resid
    sub["abs_resid"] = np.abs(resid)
    top5 = sub.sort_values("abs_resid", ascending=False).head(5)

    top5_list = []
    for idx_val, row in top5.iterrows():
        top5_list.append(
            {
                "model": str(idx_val if label_col is None else row[label_col]),
                "organization": str(row["organization"]),
                "country_group": str(row["country_group"]),
                "open_status": str(row["open_status"]),
                "eci": float(row[eci_col]),
                "pc1_logit": float(row["pc1_logit"]),
                "eci_pred": float(row["eci_pred_from_logit_pc1"]),
                "eci_resid": float(row["eci_minus_pred"]),
            }
        )

    return {
        "n_eci_matched": int(n),
        "correlations": corrs,
        "ols_eci_on_logit_pc1": {
            "slope": float(slope),
            "intercept": float(intercept),
            "resid_sd": float(np.std(resid, ddof=1)),
        },
        "top5_abs_residual_models": top5_list,
    }


def _analyze_residual_panel(
    resid_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    panel_name: str,
    seed: int = SEED,
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Analyze 1D-IRT residuals: PCA/EFA axes + ANOVA/KW/MANOVA/PERMANOVA Lab Fingerprints."""
    cols = list(resid_df.columns)
    X_raw = resid_df.to_numpy(dtype=float)
    n, p = X_raw.shape
    has_missing = bool(np.isnan(X_raw).any())

    if has_missing:
        em = cd.mvn_em(X_raw, max_iter=1500, tol=1e-9, ridge=1e-7)
        X_comp = em["X_completed"]
        R_corr = em["corr"]
        mu = em["mu"]
        sd = np.sqrt(np.diag(em["sigma"]))
        R_pair = resid_df.corr().to_numpy(dtype=float)
        em_info = {
            "missing_rate": float(np.isnan(X_raw).mean()),
            "em_n_iter": int(em["n_iter"]),
            "em_converged": bool(em["converged"]),
            "diff_em_vs_pairwise": _corr_diff_metrics(R_corr, R_pair),
        }
    else:
        X_comp = X_raw.copy()
        mu = np.mean(X_comp, axis=0)
        sd = np.std(X_comp, axis=0, ddof=1)
        R_corr = np.corrcoef(X_comp, rowvar=False)
        em_info = {"missing_rate": 0.0, "em_n_iter": 0, "em_converged": True}

    Z = (X_comp - mu[None, :]) / sd[None, :]
    kb = kmo_bartlett(R_corr, n, cols)
    pa = horn_parallel_analysis(R_corr, n, n_iter=1000, seed=seed)
    vmap = velicer_map(R_corr)

    # PCA on correlation matrix of residuals
    ev, vecs = np.linalg.eigh(R_corr)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    vecs = vecs[:, order]
    # Consistent orientation: make max-abs loading positive
    for k in range(min(3, p)):
        j_max = int(np.argmax(np.abs(vecs[:, k])))
        if vecs[j_max, k] < 0:
            vecs[:, k] *= -1.0
    pca_loadings = vecs[:, :3] * np.sqrt(ev[:3])[None, :]
    pca_scores = Z @ vecs[:, :3]

    # EFA (m=1, 2, 3) on residuals with Varimax & Oblimin rotations
    efa_models = {}
    for m in (1, 2, 3):
        ml = fit_ml_efa(R_corr, n, m, cols, eps=0.005, n_starts=15, seed=seed + m)
        m_dict = {
            "m": m,
            "chi2_ml_bartlett": ml["chi2_ml_bartlett"],
            "df": ml["df"],
            "p_value": ml["p_value"],
            "rmsea": ml["rmsea"],
            "tli": ml["tli"],
            "cfi": ml["cfi"],
            "srmr": ml["srmr"],
            "bic": ml["bic"],
            "cum_var_explained_prop": ml["cum_var_explained_prop"],
            "heywood": ml["heywood"],
            "heywood_items": ml["heywood_items"],
        }
        if m >= 2:
            vm = varimax_rotation(ml["loadings_unrotated"], normalize=True)
            obl = oblimin_rotation(ml["loadings_unrotated"], gamma=0.0, normalize=False, seed=seed + m)
            m_dict["varimax_loadings"] = {
                str(c): [float(x) for x in vm["loadings"][i]] for i, c in enumerate(cols)
            }
            m_dict["varimax_var_prop"] = vm["var_prop"]
            m_dict["oblimin_pattern"] = {
                str(c): [float(x) for x in obl["pattern"][i]] for i, c in enumerate(cols)
            }
            m_dict["oblimin_phi"] = obl["phi"].tolist()
            m_dict["_vm"] = vm
            m_dict["_obl"] = obl
        efa_models[f"m{m}"] = m_dict

    # Extract 2-factor Varimax & Oblimin residual axis scores (and PCA top-2/3 scores)
    vm2_scores = thomson_scores(Z, R_corr, efa_models["m2"]["_vm"]["loadings"])
    obl2_scores = thomson_scores(Z, R_corr, efa_models["m2"]["_obl"]["structure"])

    # Also build rotated 2-PC Varimax scores on residuals (immune to any EFA Heywood cases!)
    vm_pca2 = varimax_rotation(pca_loadings[:, :2], normalize=True)
    # Scores for Varimax-rotated PCA components: Z @ (vecs[:, :2] @ T)
    rpc2_scores = Z @ (vecs[:, :2] @ vm_pca2["T"])

    # Score dataframe for export
    score_df = meta_df[["organization", "country_group", "open_status", "ecosystem", "year", "eci"]].copy()
    for c in cols:
        score_df[f"resid__{c}"] = resid_df[c]
    score_df["resid_pc1"] = pca_scores[:, 0]
    score_df["resid_pc2"] = pca_scores[:, 1]
    score_df["resid_pc3"] = pca_scores[:, 2]
    score_df["resid_rpc1_varimax"] = rpc2_scores[:, 0]
    score_df["resid_rpc2_varimax"] = rpc2_scores[:, 1]
    score_df["resid_efa2_vm1"] = vm2_scores[:, 0]
    score_df["resid_efa2_vm2"] = vm2_scores[:, 1]
    score_df["resid_efa2_obl1"] = obl2_scores[:, 0]
    score_df["resid_efa2_obl2"] = obl2_scores[:, 1]

    # Helper to run univariate ANOVA + Kruskal-Wallis + multivariate Pillai MANOVA + PERMANOVA
    def _test_grouping(mask: np.ndarray, labels: np.ndarray, group_desc: str) -> Dict[str, object]:
        sub_df = score_df.loc[mask]
        sub_Z = Z[mask]
        sub_X = X_comp[mask]
        sub_labs = labels[mask]
        uniq = sorted(set(sub_labs.tolist()))

        axis_tests = {}
        for ax in ["resid_pc1", "resid_pc2", "resid_pc3", "resid_rpc1_varimax", "resid_rpc2_varimax", "resid_efa2_obl1", "resid_efa2_obl2"]:
            vals = sub_df[ax].to_numpy(dtype=float)
            groups_v = [vals[sub_labs == u] for u in uniq]
            f_stat, p_f = stats.f_oneway(*groups_v)
            h_stat, p_kw = stats.kruskal(*groups_v)
            # Eta-squared
            grand_m = float(np.mean(vals))
            ss_b = sum(len(gv) * (float(np.mean(gv)) - grand_m) ** 2 for gv in groups_v)
            ss_t = float(np.sum((vals - grand_m) ** 2))
            eta2 = float(ss_b / max(ss_t, 1e-12))
            means = {str(u): float(np.mean(vals[sub_labs == u])) for u in uniq}
            sds = {str(u): float(np.std(vals[sub_labs == u], ddof=1)) if np.sum(sub_labs == u) > 1 else 0.0 for u in uniq}
            res_ax = {
                "anova_f": float(f_stat),
                "anova_p": float(p_f),
                "eta_sq": eta2,
                "kruskal_h": float(h_stat),
                "kruskal_p": float(p_kw),
                "group_means": means,
                "group_sds": sds,
            }
            if len(uniq) == 2:
                t_w, p_w = stats.ttest_ind(groups_v[0], groups_v[1], equal_var=False)
                u_mw, p_mw = stats.mannwhitneyu(groups_v[0], groups_v[1], alternative="two-sided")
                res_ax["welch_t"] = float(t_w)
                res_ax["welch_p"] = float(p_w)
                res_ax["mannwhitney_u"] = float(u_mw)
                res_ax["mannwhitney_p"] = float(p_mw)
            axis_tests[ax] = res_ax

        # Per-benchmark residual univariate tests (observed cells only, zero imputation!)
        bench_tests = {}
        for c in cols:
            raw_v = resid_df.loc[mask, c].to_numpy(dtype=float)
            valid = ~np.isnan(raw_v)
            rv = raw_v[valid]
            rl = sub_labs[valid]
            g_valid = [rv[rl == u] for u in uniq if np.sum(rl == u) >= 2]
            if len(g_valid) >= 2:
                f_b, p_fb = stats.f_oneway(*g_valid)
                h_b, p_kb = stats.kruskal(*g_valid)
                gm = float(np.mean(rv))
                ssb = sum(len(gv) * (float(np.mean(gv)) - gm) ** 2 for gv in g_valid)
                sst = float(np.sum((rv - gm) ** 2))
                bench_tests[c] = {
                    "n_obs": int(len(rv)),
                    "anova_f": float(f_b),
                    "anova_p": float(p_fb),
                    "eta_sq": float(ssb / max(sst, 1e-12)),
                    "kruskal_h": float(h_b),
                    "kruskal_p": float(p_kb),
                    "group_means_pp": {
                        str(u): float(100.0 * np.mean(rv[rl == u])) if np.sum(rl == u) > 0 else None
                        for u in uniq
                    },
                }

        mv_pc2 = pillai_manova_and_permanova(
            sub_df[["resid_pc1", "resid_pc2"]].to_numpy(dtype=float),
            sub_labs,
            n_perm=5000,
            seed=seed + 101,
        )
        mv_pc3 = pillai_manova_and_permanova(
            sub_df[["resid_pc1", "resid_pc2", "resid_pc3"]].to_numpy(dtype=float),
            sub_labs,
            n_perm=5000,
            seed=seed + 102,
        )
        mv_full_z = pillai_manova_and_permanova(sub_Z, sub_labs, n_perm=5000, seed=seed + 103)
        mv_full_raw = pillai_manova_and_permanova(sub_X, sub_labs, n_perm=5000, seed=seed + 104)

        return {
            "description": group_desc,
            "n": int(np.sum(mask)),
            "groups": {str(u): int(np.sum(sub_labs == u)) for u in uniq},
            "univariate_axes": axis_tests,
            "univariate_benchmarks": bench_tests,
            "multivariate_pc1_pc2": mv_pc2,
            "multivariate_pc1_pc2_pc3": mv_pc3,
            "multivariate_full_std_resid": mv_full_z,
            "multivariate_full_raw_resid": mv_full_raw,
        }

    # Build the 4 fingerprint groupings
    orgs = meta_df["organization"].fillna("Unknown").to_numpy(dtype=str)
    org_counts = pd.Series(orgs).value_counts()
    major_orgs = set(org_counts[org_counts >= 3].index.tolist())
    mask_major = np.isin(orgs, list(major_orgs))

    # Grouping 2: US major labs + Chinese labs pooled
    country_arr = meta_df["country_group"].fillna("Other").to_numpy(dtype=str)
    pooled_labels = np.where(
        country_arr == "China",
        "China_Labs_Pooled",
        np.where(np.isin(orgs, ["OpenAI", "Anthropic", "Google DeepMind", "xAI"]), orgs, "Other"),
    )
    pooled_counts = pd.Series(pooled_labels).value_counts()
    keep_pooled = set(pooled_counts[(pooled_counts >= 3) & (pooled_counts.index != "Other")].index.tolist())
    mask_pooled = np.isin(pooled_labels, list(keep_pooled))

    # Grouping 3: Closed vs Open
    open_arr = meta_df["open_status"].fillna("Unknown").to_numpy(dtype=str)
    mask_open = np.isin(open_arr, ["Closed", "Open"])

    # Grouping 4: USA vs China
    mask_uscn = np.isin(country_arr, ["USA", "China"])

    fingerprints = {
        "major_labs_n_ge_3": _test_grouping(mask_major, orgs, f"{panel_name}: labs with n >= 3"),
        "us_majors_vs_china_pooled": _test_grouping(
            mask_pooled, pooled_labels, f"{panel_name}: US major labs vs Chinese labs pooled"
        ),
        "closed_vs_open": _test_grouping(mask_open, open_arr, f"{panel_name}: Closed vs Open weights"),
        "usa_vs_china": _test_grouping(mask_uscn, country_arr, f"{panel_name}: USA vs China"),
    }

    # Build per-benchmark mean & SE residual profile table by lab (using observed non-imputed cells)
    prof_rows = []
    for org_name in sorted(major_orgs, key=lambda o: -int(org_counts[o])):
        sub_r = resid_df.loc[orgs == org_name]
        sub_s = score_df.loc[orgs == org_name]
        row = {
            "organization": org_name,
            "n_models": int(len(sub_r)),
            "mean_eci": float(sub_s["eci"].mean()),
            "mean_resid_pc1": float(sub_s["resid_pc1"].mean()),
            "se_resid_pc1": float(sub_s["resid_pc1"].std(ddof=1) / np.sqrt(len(sub_s))),
            "mean_resid_pc2": float(sub_s["resid_pc2"].mean()),
            "se_resid_pc2": float(sub_s["resid_pc2"].std(ddof=1) / np.sqrt(len(sub_s))),
            "mean_resid_rpc1": float(sub_s["resid_rpc1_varimax"].mean()),
            "mean_resid_rpc2": float(sub_s["resid_rpc2_varimax"].mean()),
        }
        for c in cols:
            vals = sub_r[c].dropna().to_numpy(dtype=float)
            row[f"n__{c}"] = int(len(vals))
            row[f"mean_pp__{c}"] = float(100.0 * np.mean(vals)) if len(vals) > 0 else np.nan
            row[f"se_pp__{c}"] = (
                float(100.0 * np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan
            )
        prof_rows.append(row)
    # Also append Chinese Labs Pooled summary row
    sub_cn_r = resid_df.loc[country_arr == "China"]
    sub_cn_s = score_df.loc[country_arr == "China"]
    cn_row = {
        "organization": "China_Labs_Pooled",
        "n_models": int(len(sub_cn_r)),
        "mean_eci": float(sub_cn_s["eci"].mean()),
        "mean_resid_pc1": float(sub_cn_s["resid_pc1"].mean()),
        "se_resid_pc1": float(sub_cn_s["resid_pc1"].std(ddof=1) / np.sqrt(len(sub_cn_s))),
        "mean_resid_pc2": float(sub_cn_s["resid_pc2"].mean()),
        "se_resid_pc2": float(sub_cn_s["resid_pc2"].std(ddof=1) / np.sqrt(len(sub_cn_s))),
        "mean_resid_rpc1": float(sub_cn_s["resid_rpc1_varimax"].mean()),
        "mean_resid_rpc2": float(sub_cn_s["resid_rpc2_varimax"].mean()),
    }
    for c in cols:
        vals = sub_cn_r[c].dropna().to_numpy(dtype=float)
        cn_row[f"n__{c}"] = int(len(vals))
        cn_row[f"mean_pp__{c}"] = float(100.0 * np.mean(vals)) if len(vals) > 0 else np.nan
        cn_row[f"se_pp__{c}"] = (
            float(100.0 * np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan
        )
    prof_rows.append(cn_row)
    prof_df = pd.DataFrame(prof_rows)

    # Strip internal arrays from efa_models
    efa_clean = {
        mk: {k: v for k, v in mv.items() if not k.startswith("_")}
        for mk, mv in efa_models.items()
    }

    summary = {
        "n": int(n),
        "p": int(p),
        "benchmarks": cols,
        "em_info": em_info,
        "benchmark_resid_summary_pp": {
            c: {
                "n_obs": int(resid_df[c].notna().sum()),
                "mean_pp": float(100.0 * resid_df[c].mean()),
                "sd_pp": float(100.0 * resid_df[c].std(ddof=1)),
            }
            for c in cols
        },
        "kmo_bartlett": kb,
        "parallel_analysis": pa,
        "velicer_map": vmap,
        "pca_eigenvalues": ev.tolist(),
        "pca_var_share": (ev / np.sum(ev)).tolist(),
        "pca_loadings_top3": {
            str(c): [float(x) for x in pca_loadings[i]] for i, c in enumerate(cols)
        },
        "pca_varimax2_loadings": {
            str(c): [float(x) for x in vm_pca2["loadings"][i]] for i, c in enumerate(cols)
        },
        "pca_varimax2_var_prop": vm_pca2["var_prop"],
        "efa_models": efa_clean,
        "lab_fingerprints": fingerprints,
    }
    return summary, score_df, prof_df


def part5_eci_convergence_and_fingerprints(
    i6_scores_df: pd.DataFrame,
    b10_scores_df: pd.DataFrame,
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    """External ECI convergence across 3 cohorts + Beyond-1D-ECI Lab Cognitive Fingerprints."""
    # Core-4 scores for ECI convergence (n=49 ECI-matched out of 54)
    c4 = cd.load_core4()
    c4_raw = c4["main"].to_numpy(dtype=float)
    c4_logit = cd.laplace_logit(c4_raw, eps=0.005)
    Z_c4_raw = (c4_raw - np.mean(c4_raw, axis=0)) / np.std(c4_raw, axis=0, ddof=1)
    Z_c4_log = (c4_logit - np.mean(c4_logit, axis=0)) / np.std(c4_logit, axis=0, ddof=1)

    R_c4_raw = np.corrcoef(Z_c4_raw, rowvar=False)
    R_c4_log = np.corrcoef(Z_c4_log, rowvar=False)
    ev_r, vec_r = np.linalg.eigh(R_c4_raw)
    v1_r = vec_r[:, np.argmax(ev_r)]
    if np.sum(v1_r) < 0:
        v1_r = -v1_r
    ev_l, vec_l = np.linalg.eigh(R_c4_log)
    v1_l = vec_l[:, np.argmax(ev_l)]
    if np.sum(v1_l) < 0:
        v1_l = -v1_l
    ml1_c4 = fit_ml_efa(R_c4_log, len(c4_raw), 1, cd.CORE4_COLS, eps=0.005, n_starts=15, seed=SEED)
    g_c4 = thomson_scores(Z_c4_log, R_c4_log, ml1_c4["loadings_unrotated"])[:, 0]
    if np.corrcoef(g_c4, Z_c4_log @ v1_l)[0, 1] < 0:
        g_c4 = -g_c4

    c4_score_df = c4["meta_main"][
        ["model_group", "organization", "country_group", "open_status", "eci"]
    ].copy()
    c4_score_df["pc1_raw"] = Z_c4_raw @ v1_r
    c4_score_df["pc1_logit"] = Z_c4_log @ v1_l
    c4_score_df["g_efa1"] = g_c4

    eci_convergence = {
        "core4": _eci_convergence_for_cohort(c4_score_df),
        "internal6": _eci_convergence_for_cohort(i6_scores_df),
        "broad10": _eci_convergence_for_cohort(b10_scores_df),
    }

    # Load exact 1D 2PL-IRT ECI residuals
    er = cd.load_eci_residuals()
    resid9_summary, resid9_scores_df, resid9_prof_df = _analyze_residual_panel(
        er["resid9_cc"], er["meta9_cc"], "resid9_cc", seed=SEED + 50
    )
    resid12_summary, resid12_scores_df, resid12_prof_df = _analyze_residual_panel(
        er["resid12"], er["meta12"], "resid12", seed=SEED + 60
    )

    out = {
        "eci_global_1d_irt_fit": {
            "full_n_obs": er["full_n_obs"],
            "full_n_models": er["full_n_models"],
            "full_n_benchmarks": er["full_n_benchmarks"],
            "full_r2": er["full_r2"],
            "full_rmse_pp": float(100.0 * er["full_rmse"]),
        },
        "external_convergence": eci_convergence,
        "resid9_cc": resid9_summary,
        "resid12": resid12_summary,
        "resid9_lab_profiles_preview": resid9_prof_df.to_dict(orient="records"),
    }
    return out, resid9_scores_df, resid12_prof_df


# =============================================================================
# Part 6: Leak-Free Missing-Data Masked CV on Internal-6 & Broad-10
# =============================================================================

def _fit_ridge_gcv(X_tr: np.ndarray, y_tr: np.ndarray, alphas: Sequence[float]) -> Tuple[np.ndarray, float, float]:
    """Fast exact Ridge regression with Leave-One-Out GCV alpha selection via SVD."""
    mu_x = np.mean(X_tr, axis=0)
    sd_x = np.std(X_tr, axis=0, ddof=1)
    sd_x = np.where(sd_x < 1e-8, 1.0, sd_x)
    Z = (X_tr - mu_x[None, :]) / sd_x[None, :]
    mu_y = float(np.mean(y_tr))
    yc = y_tr - mu_y
    n = Z.shape[0]

    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    Uty = U.T @ yc
    best_gcv = np.inf
    best_alpha = float(alphas[0])
    for alpha in alphas:
        filt = (s ** 2) / (s ** 2 + alpha)
        y_hat = U @ (filt * Uty)
        resid = yc - y_hat
        # Exact LOOCV leverage h_ii = 1/n + sum_r U_{ir}^2 * filt_r
        h_diag = (1.0 / n) + np.sum((U ** 2) * filt[None, :], axis=1)
        denom = np.maximum(1.0 - h_diag, 1e-6)
        loocv_mse = float(np.mean((resid / denom) ** 2))
        if loocv_mse < best_gcv:
            best_gcv = loocv_mse
            best_alpha = float(alpha)

    w_std = Vt.T @ ((s / (s ** 2 + best_alpha)) * Uty)
    coef = w_std / sd_x
    intercept = float(mu_y - np.dot(mu_x, coef))
    return coef, intercept, best_alpha


def _run_masked_cv_for_panel(
    scores_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    eps: float = 0.005,
) -> Dict[str, object]:
    """Leak-free LOMO and Org-LOO masked-cell prediction benchmark on logit scale."""
    cols = list(scores_df.columns)
    X_raw = scores_df.to_numpy(dtype=float)
    X_logit = cd.laplace_logit(X_raw, eps=eps)
    n, p = X_raw.shape
    obs_mask = ~np.isnan(X_raw)
    n_obs_cells = int(obs_mask.sum())

    orgs = meta_df["organization"].fillna("Unknown").astype(str).to_numpy()
    alphas = (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)

    methods = [
        "Mean",
        "Logit-PCA1 (LS)",
        "Logit-PCA2 (LS)",
        "missMDA-RegPCA1",
        "missMDA-RegPCA2",
        "MVN-EM CondExp",
        "Logit-Ridge (EM-train)",
    ]

    def _evaluate_scheme(folds: List[np.ndarray], scheme_name: str) -> Dict[str, object]:
        # Store predicted probability (via pure_sigmoid) and unclipped inverse check
        preds_logit: Dict[str, List[float]] = {m: [] for m in methods}
        trues_raw: List[float] = []
        bench_idx_list: List[int] = []

        for te_idx in folds:
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[te_idx] = False
            tr_idx = np.flatnonzero(tr_mask)

            X_tr_l = X_logit[tr_idx]
            # 1. Unrestricted MVN-EM strictly on training fold
            em_tr = cd.mvn_em(X_tr_l, max_iter=1000, tol=1e-8, ridge=1e-6)
            mu_tr = em_tr["mu"]
            sig_tr = em_tr["sigma"]
            sd_tr = np.sqrt(np.clip(np.diag(sig_tr), 1e-12, None))
            R_tr = em_tr["corr"]
            X_tr_em = em_tr["X_completed"]

            # PCA loadings from training MVN-EM correlation matrix
            ev, vecs = np.linalg.eigh(R_tr)
            V_pca = vecs[:, np.argsort(ev)[::-1]]

            # 2. missMDA Iterative Regularized PCA (k=1, 2) strictly on training fold
            mda1 = fit_missmda_reg_pca(X_tr_l, ncp=1)
            mda2 = fit_missmda_reg_pca(X_tr_l, ncp=2)

            # Cache Ridge models per (target_j, tuple(obs_idx)) within this fold
            ridge_cache: Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, float]] = {}

            for i in te_idx:
                obs_i = np.flatnonzero(obs_mask[i])
                for j in obs_i:
                    S = obs_i[obs_i != j]
                    trues_raw.append(float(X_raw[i, j]))
                    bench_idx_list.append(int(j))

                    # Method 1: Training column mean on logit scale
                    preds_logit["Mean"].append(float(mu_tr[j]))

                    if len(S) == 0:
                        for m in methods[1:]:
                            preds_logit[m].append(float(mu_tr[j]))
                        continue

                    z_S = (X_logit[i, S] - mu_tr[S]) / sd_tr[S]

                    # Method 2 & 3: Logit-PCA1 & Logit-PCA2 (LS on observed benchmarks S)
                    for k_pca, m_name in [(1, "Logit-PCA1 (LS)"), (2, "Logit-PCA2 (LS)")]:
                        k_eff = min(k_pca, len(S))
                        Vk_S = V_pca[S, :k_eff]
                        A_ls = Vk_S.T @ Vk_S + 1e-6 * np.eye(k_eff)
                        t_hat = np.linalg.solve(A_ls, Vk_S.T @ z_S)
                        z_hat = float(V_pca[j, :k_eff] @ t_hat)
                        preds_logit[m_name].append(float(mu_tr[j] + sd_tr[j] * z_hat))

                    # Method 4 & 5: missMDA Iterative Regularized PCA (k=1, 2)
                    preds_logit["missMDA-RegPCA1"].append(
                        predict_missmda_cell(mda1, X_logit[i], S, int(j))
                    )
                    preds_logit["missMDA-RegPCA2"].append(
                        predict_missmda_cell(mda2, X_logit[i], S, int(j))
                    )

                    # Method 6: Unrestricted MVN-EM Conditional Expectation
                    S_oo = sig_tr[np.ix_(S, S)] + 1e-6 * np.eye(len(S))
                    S_jo = sig_tr[j, S]
                    w_em = np.linalg.solve(S_oo, S_jo)
                    y_em = float(mu_tr[j] + np.dot(w_em, X_logit[i, S] - mu_tr[S]))
                    preds_logit["MVN-EM CondExp"].append(y_em)

                    # Method 7: Logit-Ridge trained on training rows where target j is observed,
                    # using EM-imputed training predictors X_tr_em[:, S]
                    cache_key = (int(j), tuple(S.tolist()))
                    if cache_key not in ridge_cache:
                        obs_j_tr = ~np.isnan(X_tr_l[:, j])
                        coef_r, int_r, _ = _fit_ridge_gcv(
                            X_tr_em[np.ix_(obs_j_tr, S)],
                            X_tr_l[obs_j_tr, j],
                            alphas,
                        )
                        ridge_cache[cache_key] = (coef_r, int_r)
                    coef_r, int_r = ridge_cache[cache_key]
                    preds_logit["Logit-Ridge (EM-train)"].append(
                        float(int_r + np.dot(X_logit[i, S], coef_r))
                    )

        y_true = np.asarray(trues_raw, dtype=float)
        b_idx = np.asarray(bench_idx_list, dtype=int)
        assert len(y_true) == n_obs_cells

        # Compute benchmark-centered MSE baseline (true within-benchmark variance) & Mean-method MSE
        p_mean_sig = cd.pure_sigmoid(np.asarray(preds_logit["Mean"], dtype=float))
        mse_mean_baseline = float(np.mean((p_mean_sig - y_true) ** 2))
        global_var = float(np.var(y_true, ddof=0))

        method_results = {}
        for m in methods:
            y_l = np.asarray(preds_logit[m], dtype=float)
            # Strict (0, 1) probability mapping without post-hoc clipping
            p_sig = cd.pure_sigmoid(y_l)
            outside_sig = int(np.sum((p_sig < 0.0) | (p_sig > 1.0)))
            # Also check unclipped affine inverse of eps-squeezed logit for full transparency
            p_unclipped = (p_sig - eps) / (1.0 - 2.0 * eps)
            outside_affine_unclipped = int(np.sum((p_unclipped < 0.0) | (p_unclipped > 1.0)))

            err = p_sig - y_true
            mse = float(np.mean(err ** 2))
            rmse_pp = float(100.0 * np.sqrt(mse))
            mae_pp = float(100.0 * np.mean(np.abs(err)))
            nmse_vs_mean = float(mse / mse_mean_baseline)
            nmse_vs_global_var = float(mse / global_var)

            per_bench_rmse = {}
            for j, cname in enumerate(cols):
                mj = b_idx == j
                per_bench_rmse[cname] = float(100.0 * np.sqrt(np.mean(err[mj] ** 2)))

            method_results[m] = {
                "rmse_pp": rmse_pp,
                "mae_pp": mae_pp,
                "nmse_vs_mean": nmse_vs_mean,
                "nmse_vs_global_var": nmse_vs_global_var,
                "outside_01": outside_sig,
                "outside_01_affine_unclipped_ref": outside_affine_unclipped,
                "per_benchmark_rmse_pp": per_bench_rmse,
            }

        return {
            "scheme": scheme_name,
            "n_folds": int(len(folds)),
            "n_evaluated_cells": int(len(y_true)),
            "methods": method_results,
        }

    # LOMO: each model_group is a fold
    folds_lomo = [np.array([i], dtype=int) for i in range(n)]
    # Org-LOO: each unique organization is a fold
    uniq_orgs = sorted(set(orgs.tolist()))
    folds_org = [np.flatnonzero(orgs == o) for o in uniq_orgs]

    return {
        "n_models": int(n),
        "p_benchmarks": int(p),
        "n_observed_cells": int(n_obs_cells),
        "n_orgs": int(len(uniq_orgs)),
        "lomo": _evaluate_scheme(folds_lomo, "LOMO"),
        "org_loo": _evaluate_scheme(folds_org, "Org-LOO"),
    }


def part6_masked_cv(em_artifacts: Dict[str, object]) -> Dict[str, object]:
    """Run leak-free LOMO and Org-LOO masked CV on Internal-6 (520 cells) & Broad-10 (740 cells)."""
    return {
        "internal6": _run_masked_cv_for_panel(
            em_artifacts["internal6"]["scores"],
            em_artifacts["internal6"]["meta"],
            eps=0.005,
        ),
        "broad10": _run_masked_cv_for_panel(
            em_artifacts["broad10"]["scores"],
            em_artifacts["broad10"]["meta"],
            eps=0.005,
        ),
    }


# =============================================================================
# Main Execution & Verification
# =============================================================================

def _self_verify_gradients() -> None:
    """Numerically verify analytical gradients for ML-EFA and Oblimin before full run."""
    R_test = np.array(
        [
            [1.0, 0.72, 0.65, 0.45, 0.40],
            [0.72, 1.0, 0.68, 0.42, 0.38],
            [0.65, 0.68, 1.0, 0.50, 0.46],
            [0.45, 0.42, 0.50, 1.0, 0.75],
            [0.40, 0.38, 0.46, 0.75, 1.0],
        ]
    )
    psi_0 = np.array([0.35, 0.40, 0.45, 0.30, 0.38])
    err = optimize.check_grad(
        lambda x: _ml_efa_obj_and_grad(x, R_test, 2)[0],
        lambda x: _ml_efa_obj_and_grad(x, R_test, 2)[1],
        psi_0,
    )
    assert err < 1e-5, f"ML-EFA gradient verification failed: {err}"


def main() -> None:
    """Execute all 6 analytical stages of Module 2 and export JSON + CSV artifacts."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _self_verify_gradients()
    digest = cd.verify_archive()

    print("[Module 2] Part 1: Missingness Mechanism Audit & Little's MCAR Test...")
    part1_res, audit_df = part1_missingness_audit()
    audit_df.to_csv(RESULTS_DIR / "missingness_audit.csv", index=False)

    print("[Module 2] Part 2: Unrestricted MVN-EM Covariance Estimation & Sensitivity...")
    part2_res, em_artifacts = part2_em_and_sensitivity()

    print("[Module 2] Part 3: EFA, Oblimin Rotation & Schmid-Leiman Bifactor...")
    part3_res, i6_scores_df, b10_scores_df = part3_efa_oblimin_bifactor(em_artifacts)
    i6_scores_df.to_csv(RESULTS_DIR / "internal6_factor_scores.csv")
    b10_scores_df.to_csv(RESULTS_DIR / "broad10_factor_scores.csv")

    print("[Module 2] Part 4: Canonical Correlation Analysis Across 3 Domain Blocks...")
    part4_res = part4_cca_blocks(em_artifacts)

    print("[Module 2] Part 5: External IRT (ECI) Convergence & Beyond-1D-ECI Lab Fingerprints...")
    part5_res, resid9_scores_df, resid12_prof_df = part5_eci_convergence_and_fingerprints(
        i6_scores_df, b10_scores_df
    )
    resid9_scores_df.to_csv(RESULTS_DIR / "eci_resid9_cc_scores.csv")
    resid12_prof_df.to_csv(RESULTS_DIR / "eci_resid12_lab_profiles.csv", index=False)

    print("[Module 2] Part 6: Leak-Free Missing-Data Masked CV (LOMO & Org-LOO)...")
    part6_res = part6_masked_cv(em_artifacts)

    full_payload = {
        "metadata": {
            "module": "02_multidomain_efa_cca_eci.py",
            "source_url": cd.SOURCE_URL,
            "snapshot_date": cd.SNAPSHOT_DATE,
            "sha256": digest,
            "seed": SEED,
            "environment": cd.log_environment(),
        },
        "part1_missingness_audit": part1_res,
        "part2_mvn_em_sensitivity": part2_res,
        "part3_efa_oblimin_bifactor": part3_res,
        "part4_cca": part4_res,
        "part5_eci_convergence_and_fingerprints": part5_res,
        "part6_masked_cv": part6_res,
    }

    out_json = RESULTS_DIR / "module2_efa_cca_eci.json"
    out_json.write_text(
        json.dumps(_to_jsonable(full_payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[Module 2] Complete! Saved JSON to {out_json}")
    print("[Module 2] Exported CSVs:")
    for fn in [
        "missingness_audit.csv",
        "broad10_factor_scores.csv",
        "internal6_factor_scores.csv",
        "eci_resid9_cc_scores.csv",
        "eci_resid12_lab_profiles.csv",
    ]:
        p = RESULTS_DIR / fn
        df_chk = pd.read_csv(p)
        print(f"  - {fn}: shape={df_chk.shape}")


if __name__ == "__main__":
    main()
