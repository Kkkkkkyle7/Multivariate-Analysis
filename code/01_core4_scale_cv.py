"""Module 1: Core-4 Scale Diagnostics, Parity Verification, Measurement Noise,
Outlier Influence, and Leak-Free Grouped Masked Cross-Validation.

Public Data Source:
    Epoch AI Capabilities & Benchmarking Hub (frozen snapshot 2026-11-14)
    Download URL: https://epoch.ai/data/benchmark_data.zip
    Local Frozen Archive: data/Epoch_benchmark_data_20261114.zip
    SHA256: 2c3df4dba84e0259e16dc02d77d66567bcdb606959b5b8faa288c38fa8368bc4

Analysis Blocks:
    1. Exact numerical parity check against baseline Core-4 PCA & Linear CV.
    2. Scale diagnostics & ceiling-artifact analysis (Raw vs Laplace-Logit vs
       fixed-epsilon Logit: descriptive stats, Shapiro-Wilk, Mardia MVN,
       Henze-Zirkler MVN, KMO, Bartlett, Horn's Parallel Analysis, 1-factor
       ML-EFA, and B=2000 model-group cluster bootstrap).
    3. Measurement-error propagation using Epoch's benchmark stderr (M=1000).
    4. Outlier & influence diagnostics (Hotelling T^2, SPE Q-statistic,
       drop-top-3 refit, and OLS VIF / Breusch-Pagan / Shapiro / Cook's D).
    5. Leak-free grouped masked CV (52 model-group LOMO folds & 11 organization
       LOO folds) comparing Linear vs Bounded Logit (exact unclipped inverse
       and pure interior sigmoid) across Mean, PCA1, PCA2, OLS, Ridge, PLS1,
       and PLS2 with paired fold-level significance tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.cross_decomposition import PLSRegression

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from common_data import (  # noqa: E402
    CORE4_COLS,
    CORE4_ITEMS,
    CORE4_LABELS_EN,
    CORE4_LABELS_ZH,
    ROOT,
    SNAPSHOT_DATE,
    SOURCE_URL,
    inv_laplace_logit,
    laplace_logit,
    load_core4,
    log_environment,
    pure_sigmoid,
    verify_archive,
)

BASELINE_RESULTS_PATH = ROOT / "data" / "baseline_reference" / "results.json"
N_ITEMS_VEC = np.array([CORE4_ITEMS[c] for c in CORE4_COLS], dtype=float)
SEED_MAIN = 20261114
SEED_NOISE = 20261115
SEED_PA = 20261116
SEED_CV_BOOT = 20261117


# ---------------------------------------------------------------------------
# 1. Core PCA, Panel Summary & Rank Agreement Utilities (Exact Parity)
# ---------------------------------------------------------------------------

def fit_pca(
    x: np.ndarray,
    weights: Optional[np.ndarray] = None,
    standardize: bool = True,
) -> Dict[str, np.ndarray]:
    """Fit weighted population PCA (ddof=0) with deterministic sign convention.

    Matches baseline analyze.py exactly: eigenvectors are oriented so the
    entry with maximum absolute value in each component is positive.
    """
    arr = np.asarray(x, dtype=float)
    w = np.ones(len(arr), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    mu = w @ arr
    sd = np.sqrt(w @ ((arr - mu) ** 2)) if standardize else np.ones(arr.shape[1], dtype=float)
    if not np.all(sd > 0):
        raise ValueError("Zero-variance column encountered in fit_pca.")
    z = (arr - mu) / sd
    cov = (z * w[:, None]).T @ z
    ev, v = np.linalg.eigh(cov)
    ev = ev[::-1]
    v = v[:, ::-1]
    for j in range(v.shape[1]):
        if v[np.argmax(np.abs(v[:, j])), j] < 0:
            v[:, j] *= -1.0
    t = z @ v
    res1 = z - t[:, :1] @ v[:, :1].T
    if not np.allclose(v.T @ v, np.eye(arr.shape[1]), atol=1e-10):
        raise AssertionError("Eigenvectors are not orthonormal.")
    if not np.isclose(np.sum(w[:, None] * (res1 ** 2)), ev[1:].sum(), atol=1e-10):
        raise AssertionError("Residual variance identity failed.")
    return {"mu": mu, "sd": sd, "z": z, "cov": cov, "ev": ev, "v": v, "t": t, "w": w}


def summarize_panel(
    df: pd.DataFrame,
    weights: Optional[np.ndarray] = None,
    standardize: bool = True,
    scale_factor: float = 100.0,
) -> Dict[str, object]:
    """Summarize PCA eigenvalues, eigenvectors, loadings, and 1/2-PC residuals."""
    arr = df.to_numpy(dtype=float)
    pca = fit_pca(arr, weights=weights, standardize=standardize)
    residuals = {}
    for k in (1, 2):
        ez = pca["z"] - pca["t"][:, :k] @ pca["v"][:, :k].T
        mse = pca["w"] @ (ez ** 2)
        denom = pca["w"] @ (pca["z"] ** 2)
        residuals[str(k)] = {
            "unexplained_fraction": (mse / denom).tolist(),
            "rmse_pp": (scale_factor * np.sqrt(mse) * pca["sd"]).tolist(),
            "mae_pp": (scale_factor * (pca["w"] @ np.abs(ez)) * pca["sd"]).tolist(),
        }
    corr_loadings = pca["v"] * np.sqrt(np.clip(pca["ev"], 0.0, None))[None, :]
    return {
        "n": int(len(df)),
        "ratios": (pca["ev"] / pca["ev"].sum()).tolist(),
        "eigenvalues": pca["ev"].tolist(),
        "coefficients": pca["v"].tolist(),
        "correlation_loadings": corr_loadings.tolist(),
        "mean": pca["mu"].tolist(),
        "sd": pca["sd"].tolist(),
        "residuals": residuals,
        "correlation": df.corr().to_numpy().tolist(),
    }


def compare_scores(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Compute Spearman rho, Kendall tau-b, discordant pair counts, and max rank shift."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    da = np.subtract.outer(arr_a, arr_a)
    db = np.subtract.outer(arr_b, arr_b)
    ii = np.triu_indices(len(arr_a), 1)
    sa = np.sign(da[ii])
    sb = np.sign(db[ii])
    both = (sa != 0) & (sb != 0)
    rank_a = pd.Series(arr_a).rank(ascending=False, method="average")
    rank_b = pd.Series(arr_b).rank(ascending=False, method="average")
    return {
        "spearman": float(stats.spearmanr(arr_a, arr_b).statistic),
        "kendall_tau_b": float(stats.kendalltau(arr_a, arr_b).statistic),
        "strict_discordant_pairs": int(np.sum(sa * sb < 0)),
        "strict_comparable_pairs": int(both.sum()),
        "total_pairs": int(len(sa)),
        "pairs_tied_in_either": int((~both).sum()),
        "max_rank_shift": float(np.max(np.abs(rank_a - rank_b))),
    }


# ---------------------------------------------------------------------------
# 2. Scale Transformations, Normality, Sampling Adequacy & 1-Factor ML-EFA
# ---------------------------------------------------------------------------

def inv_logit_unclipped(
    y: np.ndarray,
    n_items: Optional[np.ndarray] = None,
    eps: float = 0.005,
) -> np.ndarray:
    """Exact algebraic inverse of laplace_logit WITHOUT post-hoc [0, 1] clipping.

    Allows honest auditing of whether inverse-transformed predictions ever cross
    the [0, 1] boundary before any clipping is applied.
    """
    p_star = pure_sigmoid(y)
    if n_items is not None:
        n_vec = np.asarray(n_items, dtype=float)
        return (p_star * (n_vec + 1.0) - 0.5) / n_vec
    return (p_star - eps) / (1.0 - 2.0 * eps)


def compute_descriptives(df: pd.DataFrame, is_proportion: bool = True) -> Dict[str, Dict[str, float]]:
    """Compute descriptive stats with both ddof=0 and ddof=1 explicitly documented."""
    out: Dict[str, Dict[str, float]] = {}
    for col in df.columns:
        vals = df[col].to_numpy(dtype=float)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        entry = {
            "count": int(len(vals)),
            "mean": float(np.mean(vals)),
            "sd_ddof0": float(np.std(vals, ddof=0)),
            "sd_ddof1": float(np.std(vals, ddof=1)),
            "min": float(np.min(vals)),
            "q25": float(q25),
            "median": float(q50),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "max": float(np.max(vals)),
        }
        if is_proportion:
            entry["mean_pp"] = float(100.0 * np.mean(vals))
            entry["sd_ddof0_pp"] = float(100.0 * np.std(vals, ddof=0))
            entry["sd_ddof1_pp"] = float(100.0 * np.std(vals, ddof=1))
            entry["median_pp"] = float(100.0 * q50)
            entry["iqr_pp"] = float(100.0 * (q75 - q25))
            entry["min_pp"] = float(100.0 * np.min(vals))
            entry["max_pp"] = float(100.0 * np.max(vals))
            entry["n_ge_095"] = int(np.sum(vals >= 0.95))
            entry["pct_ge_095"] = float(100.0 * np.mean(vals >= 0.95))
            entry["n_eq_100"] = int(np.sum(np.isclose(vals, 1.0, atol=1e-12)))
            entry["pct_eq_100"] = float(100.0 * np.mean(np.isclose(vals, 1.0, atol=1e-12)))
        out[col] = entry
    return out


def univariate_normality(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Shapiro-Wilk W/p, unbiased skewness (G1), and unbiased excess kurtosis (G2)."""
    res: Dict[str, Dict[str, float]] = {}
    for col in df.columns:
        vals = df[col].to_numpy(dtype=float)
        sw = stats.shapiro(vals)
        res[col] = {
            "shapiro_W": float(sw.statistic),
            "shapiro_p": float(sw.pvalue),
            "skewness_unbiased": float(stats.skew(vals, bias=False)),
            "skewness_pop": float(stats.skew(vals, bias=True)),
            "excess_kurtosis_unbiased": float(stats.kurtosis(vals, fisher=True, bias=False)),
            "excess_kurtosis_pop": float(stats.kurtosis(vals, fisher=True, bias=True)),
        }
    return res


def mardia_mvn_test(x: np.ndarray) -> Dict[str, float]:
    """Exact Mardia (1970, 1974) multivariate skewness and kurtosis tests.

    Uses MLE covariance S = (1/n) X_c^T X_c per Mardia (1970), and reports both
    asymptotic and Mardia (1974) small-sample corrected test statistics.
    """
    arr = np.asarray(x, dtype=float)
    n, p = arr.shape
    xc = arr - arr.mean(axis=0)
    s_mle = (xc.T @ xc) / n
    s_inv = np.linalg.inv(s_mle)
    g_mat = xc @ s_inv @ xc.T
    d_ii = np.diag(g_mat)

    # Skewness
    b1p = float(np.sum(g_mat ** 3) / (n ** 2))
    df_skew = int(p * (p + 1) * (p + 2) // 6)
    chi2_skew_asymp = float((n / 6.0) * b1p)
    p_skew_asymp = float(stats.chi2.sf(chi2_skew_asymp, df_skew))
    k_small = float(((p + 1) * (n + 1) * (n + 3)) / (n * ((n + 1) * (p + 1) - 6)))
    chi2_skew_small = float((n * k_small / 6.0) * b1p)
    p_skew_small = float(stats.chi2.sf(chi2_skew_small, df_skew))

    # Kurtosis
    b2p = float(np.mean(d_ii ** 2))
    exp_asymp = float(p * (p + 2))
    exp_finite = float(p * (p + 2) * (n - 1) / (n + 1))
    sd_kurt = float(np.sqrt(8.0 * p * (p + 2) / n))
    z_kurt_asymp = float((b2p - exp_asymp) / sd_kurt)
    p_kurt_asymp = float(2.0 * stats.norm.sf(abs(z_kurt_asymp)))
    z_kurt_finite = float((b2p - exp_finite) / sd_kurt)
    p_kurt_finite = float(2.0 * stats.norm.sf(abs(z_kurt_finite)))

    return {
        "n": int(n),
        "p": int(p),
        "b1p_skewness": b1p,
        "skew_df": df_skew,
        "skew_chi2_asymp": chi2_skew_asymp,
        "skew_p_asymp": p_skew_asymp,
        "skew_small_sample_k": k_small,
        "skew_chi2_small": chi2_skew_small,
        "skew_p_small": p_skew_small,
        "b2p_kurtosis": b2p,
        "kurt_expected_asymp": exp_asymp,
        "kurt_expected_finite": exp_finite,
        "kurt_z_asymp": z_kurt_asymp,
        "kurt_p_asymp": p_kurt_asymp,
        "kurt_z_finite": z_kurt_finite,
        "kurt_p_finite": p_kurt_finite,
    }


def henze_zirkler_mvn_test(x: np.ndarray) -> Dict[str, float]:
    """Exact Henze & Zirkler (1990) affine-invariant MVN test with lognormal p-value."""
    arr = np.asarray(x, dtype=float)
    n, p = arr.shape
    xc = arr - arr.mean(axis=0)
    s_mle = (xc.T @ xc) / n
    s_inv = np.linalg.inv(s_mle)
    beta = float((1.0 / np.sqrt(2.0)) * ((n * (2 * p + 1)) / 4.0) ** (1.0 / (p + 4.0)))

    g_mat = xc @ s_inv @ xc.T
    d_ii = np.diag(g_mat)
    d_jk = np.maximum(d_ii[:, None] + d_ii[None, :] - 2.0 * g_mat, 0.0)

    term1 = float(np.sum(np.exp(-0.5 * (beta ** 2) * d_jk)) / n)
    term2 = float(
        -2.0
        * ((1.0 + beta ** 2) ** (-p / 2.0))
        * np.sum(np.exp(-0.5 * (beta ** 2 / (1.0 + beta ** 2)) * d_ii))
    )
    term3 = float(n * ((1.0 + 2.0 * beta ** 2) ** (-p / 2.0)))
    hz = term1 + term2 + term3

    a = 1.0 + 2.0 * (beta ** 2)
    wb = (1.0 + beta ** 2) * (1.0 + 3.0 * beta ** 2)
    mu_hz = float(
        1.0
        - (a ** (-p / 2.0))
        * (1.0 + p * (beta ** 2) / a + p * (p + 2) * (beta ** 4) / (2.0 * a ** 2))
    )
    var_hz = float(
        2.0 * ((1.0 + 4.0 * beta ** 2) ** (-p / 2.0))
        + 2.0
        * (a ** (-p))
        * (1.0 + 2.0 * p * (beta ** 4) / (a ** 2) + 3.0 * p * (p + 2) * (beta ** 8) / (4.0 * a ** 4))
        - 4.0
        * (wb ** (-p / 2.0))
        * (1.0 + 3.0 * p * (beta ** 4) / (2.0 * wb) + p * (p + 2) * (beta ** 8) / (2.0 * wb ** 2))
    )
    sigma_ln = float(np.sqrt(np.log(1.0 + var_hz / (mu_hz ** 2))))
    mu_ln = float(np.log(mu_hz) - 0.5 * (sigma_ln ** 2))
    pval = float(stats.norm.sf((np.log(hz) - mu_ln) / sigma_ln))
    return {
        "hz_stat": float(hz),
        "p_value": pval,
        "beta": beta,
        "null_mean": mu_hz,
        "null_var": var_hz,
    }


def kmo_and_bartlett(df: pd.DataFrame) -> Dict[str, object]:
    """Compute Kaiser-Meyer-Olkin MSA (overall & per-item) and Bartlett's sphericity test."""
    n, p = df.shape
    r_mat = df.corr().to_numpy(dtype=float)
    r_inv = np.linalg.inv(r_mat)
    d_inv = np.sqrt(np.diag(r_inv))
    p_corr = -r_inv / np.outer(d_inv, d_inv)
    np.fill_diagonal(p_corr, 0.0)

    r_off = r_mat.copy()
    np.fill_diagonal(r_off, 0.0)
    r_sq_sum = float(np.sum(r_off ** 2))
    p_sq_sum = float(np.sum(p_corr ** 2))
    kmo_overall = r_sq_sum / (r_sq_sum + p_sq_sum)

    item_msa = {}
    for j, col in enumerate(df.columns):
        r_j = float(np.sum(r_off[j] ** 2))
        p_j = float(np.sum(p_corr[j] ** 2))
        item_msa[col] = r_j / (r_j + p_j)

    sign, logdet = np.linalg.slogdet(r_mat)
    if sign <= 0:
        raise ValueError("Correlation matrix is not positive definite.")
    bartlett_chi2 = float(-(n - 1.0 - (2.0 * p + 5.0) / 6.0) * logdet)
    bartlett_df = int(p * (p - 1) // 2)
    bartlett_p = float(stats.chi2.sf(bartlett_chi2, bartlett_df))

    return {
        "kmo_overall": float(kmo_overall),
        "kmo_per_item": item_msa,
        "bartlett_chi2": bartlett_chi2,
        "bartlett_df": bartlett_df,
        "bartlett_p": bartlett_p,
        "logdet_R": float(logdet),
    }


def horn_parallel_analysis(
    n: int,
    p: int,
    n_iter: int = 1000,
    seed: int = SEED_PA,
) -> Dict[str, object]:
    """Horn's Parallel Analysis via Monte Carlo standard normal draws."""
    rng = np.random.default_rng(seed)
    eigs = np.empty((n_iter, p), dtype=float)
    for b in range(n_iter):
        z = rng.standard_normal((n, p))
        r_sim = np.corrcoef(z, rowvar=False)
        ev = np.linalg.eigvalsh(r_sim)[::-1]
        eigs[b] = ev
    return {
        "n": int(n),
        "p": int(p),
        "n_iter": int(n_iter),
        "seed": int(seed),
        "mean_eigenvalues": np.mean(eigs, axis=0).tolist(),
        "p95_eigenvalues": np.percentile(eigs, 95, axis=0).tolist(),
        "sd_eigenvalues": np.std(eigs, axis=0, ddof=1).tolist(),
    }


def fit_ml_efa_1f(
    r_mat: np.ndarray,
    n: int,
    cols: List[str],
    psi_lower: float = 1e-4,
) -> Dict[str, object]:
    """Exact 1-factor Maximum Likelihood EFA on a correlation matrix via Joreskog concentration.

    Minimizes F(Psi) = sum_{j=2..p} (theta_j - log(theta_j) - 1), where theta_1 >= ... >= theta_p
    are eigenvalues of Psi^{-1/2} R Psi^{-1/2}, using multi-start L-BFGS-B.
    Verifies concentrated F_min matches direct discrepancy ln|Sigma| + tr(R Sigma^-1) - ln|R| - p.
    """
    r_mat = np.asarray(r_mat, dtype=float)
    p = r_mat.shape[0]
    m = 1
    df_model = int(((p - m) ** 2 - p - m) // 2)
    df_null = int(p * (p - 1) // 2)
    _, logdet_r = np.linalg.slogdet(r_mat)

    def concentrated_obj_and_grad(psi: np.ndarray) -> Tuple[float, np.ndarray]:
        inv_sqrt = 1.0 / np.sqrt(psi)
        r_star = r_mat * np.outer(inv_sqrt, inv_sqrt)
        r_star = 0.5 * (r_star + r_star.T)
        thetas, u_vecs = np.linalg.eigh(r_star)
        thetas = thetas[::-1]
        u_vecs = u_vecs[:, ::-1]
        if np.any(thetas <= 1e-12):
            return 1e6, np.zeros_like(psi)
        # Exact Joreskog (1967) concentrated ML objective & analytical gradient:
        # dF/d(psi_j) = (1 / psi_j) * sum_{r=m+1..p} (1 - theta_r) * u_{jr}^2
        if thetas[0] > 1.0:
            rem_th = thetas[1:]
            rem_u = u_vecs[:, 1:]
        else:
            rem_th = thetas
            rem_u = u_vecs
        val = float(np.sum(rem_th - np.log(rem_th) - 1.0))
        grad = ((rem_u ** 2) @ (1.0 - rem_th)) / psi
        return val, grad

    # Multi-start initializations (including exact SMC uniquenesses 1 / diag(R^{-1}))
    smc_psi = np.clip(1.0 / np.diag(np.linalg.inv(r_mat)), psi_lower * 10, 0.95)
    ev_r, v_r = np.linalg.eigh(r_mat)
    pca1_psi = np.clip(1.0 - ev_r[-1] * (v_r[:, -1] ** 2), psi_lower * 10, 0.95)
    starts = [
        smc_psi,
        pca1_psi,
        np.full(p, 0.25),
        np.full(p, 0.50),
        np.clip(smc_psi * 0.6, psi_lower * 10, 0.95),
    ]
    bounds = [(psi_lower, 0.9999)] * p

    best_res = None
    for x0 in starts:
        res = optimize.minimize(
            concentrated_obj_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 1000},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    psi_hat = best_res.x.copy()
    inv_sqrt = 1.0 / np.sqrt(psi_hat)
    r_star = r_mat * np.outer(inv_sqrt, inv_sqrt)
    r_star = 0.5 * (r_star + r_star.T)
    thetas, u_vecs = np.linalg.eigh(r_star)
    thetas = thetas[::-1]
    u_vecs = u_vecs[:, ::-1]

    lam = np.sqrt(psi_hat) * u_vecs[:, 0] * np.sqrt(max(float(thetas[0]) - 1.0, 0.0))
    if np.sum(lam) < 0:
        lam = -lam

    sigma_hat = np.outer(lam, lam) + np.diag(psi_hat)
    _, logdet_sig = np.linalg.slogdet(sigma_hat)
    f_direct = float(logdet_sig + np.trace(r_mat @ np.linalg.inv(sigma_hat)) - logdet_r - p)
    f_min = float(best_res.fun)
    if abs(f_direct - f_min) > 1e-8:
        raise AssertionError(
            f"ML-EFA concentrated vs direct F mismatch: {f_min:.3e} vs {f_direct:.3e}"
        )

    heywood = bool(np.any(psi_hat <= psi_lower * 1.05))
    diag_err = float(np.max(np.abs(np.diag(sigma_hat) - 1.0)))

    # Bartlett-corrected chi-square (exact Lawley/Bartlett formula used in R factanal)
    bartlett_mult = n - 1.0 - (2.0 * p + 5.0) / 6.0 - (2.0 * m) / 3.0
    chi2_bartlett = float(bartlett_mult * f_min)
    p_bartlett = float(stats.chi2.sf(chi2_bartlett, df_model))

    chi2_unadj = float((n - 1.0) * f_min)
    p_unadj = float(stats.chi2.sf(chi2_unadj, df_model))

    # Null (independence) chi-square for TLI
    chi2_null_bartlett = float(-(n - 1.0 - (2.0 * p + 5.0) / 6.0) * logdet_r)
    tli = float(
        ((chi2_null_bartlett / df_null) - (chi2_bartlett / df_model))
        / ((chi2_null_bartlett / df_null) - 1.0)
    )
    rmsea = float(np.sqrt(max(0.0, (chi2_bartlett - df_model) / (df_model * (n - 1.0)))))
    rmsea_unadj = float(np.sqrt(max(0.0, (chi2_unadj - df_model) / (df_model * (n - 1.0)))))

    resid_corr = r_mat - sigma_hat
    tril_all = resid_corr[np.tril_indices(p, k=0)]
    tril_off = resid_corr[np.tril_indices(p, k=-1)]
    srmr_bentler = float(np.sqrt(np.mean(tril_all ** 2)))
    rmsr_offdiag = float(np.sqrt(np.mean(tril_off ** 2)))

    communalities = lam ** 2
    return {
        "n": int(n),
        "p": int(p),
        "n_factors": 1,
        "df": df_model,
        "converged": bool(best_res.success),
        "heywood": heywood,
        "max_diag_sigma_err": diag_err,
        "F_min": f_min,
        "chi2_bartlett": chi2_bartlett,
        "p_bartlett": p_bartlett,
        "chi2_unadjusted": chi2_unadj,
        "p_unadjusted": p_unadj,
        "tli": tli,
        "rmsea": rmsea,
        "rmsea_unadjusted": rmsea_unadj,
        "srmr": srmr_bentler,
        "rmsr_offdiag": rmsr_offdiag,
        "variance_explained_ratio": float(np.sum(communalities) / p),
        "loadings": {cols[j]: float(lam[j]) for j in range(p)},
        "communalities": {cols[j]: float(communalities[j]) for j in range(p)},
        "uniquenesses": {cols[j]: float(psi_hat[j]) for j in range(p)},
        "residual_corr_matrix": resid_corr.tolist(),
    }


def model_group_cluster_bootstrap(
    x_raw: np.ndarray,
    x_logit: np.ndarray,
    model_groups: np.ndarray,
    base_raw_pca: Dict[str, np.ndarray],
    base_logit_pca: Dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = SEED_MAIN,
) -> Dict[str, object]:
    """Cluster bootstrap resampling the 52 model_groups with replacement.

    Keeps multi-configuration model groups intact in every draw and aligns
    eigenvector signs via inner product with the full-sample eigenvectors.
    """
    rng = np.random.default_rng(seed)
    unique_groups = sorted(set(model_groups))
    group_to_idx = {
        g: np.flatnonzero(model_groups == g) for g in unique_groups
    }
    n_groups = len(unique_groups)
    p = x_raw.shape[1]

    v_raw_full = base_raw_pca["v"]
    v_logit_full = base_logit_pca["v"]

    raw_pc1_ratio = np.empty(n_boot)
    raw_pc2_ratio = np.empty(n_boot)
    raw_v1 = np.empty((n_boot, p))
    raw_v2 = np.empty((n_boot, p))
    raw_load1 = np.empty((n_boot, p))
    raw_load2 = np.empty((n_boot, p))

    logit_pc1_ratio = np.empty(n_boot)
    logit_pc2_ratio = np.empty(n_boot)
    logit_v1 = np.empty((n_boot, p))
    logit_v2 = np.empty((n_boot, p))
    logit_load1 = np.empty((n_boot, p))
    logit_load2 = np.empty((n_boot, p))

    pair_keys = [
        "z_mean_vs_pc1",
        "raw_mean_vs_pc1",
        "raw_pc1_vs_std_pc1",
        "raw_pc1_std_vs_logit_pc1",
    ]
    pair_spearman = {k: np.empty(n_boot) for k in pair_keys}
    pair_kendall = {k: np.empty(n_boot) for k in pair_keys}

    for b in range(n_boot):
        drawn = rng.choice(n_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_to_idx[unique_groups[g_idx]] for g_idx in drawn])

        xr = x_raw[idx]
        xl = x_logit[idx]

        pr = fit_pca(xr, standardize=True)
        pru = fit_pca(xr, standardize=False)
        pl = fit_pca(xl, standardize=True)

        # Sign-align PC1 & PC2 eigenvectors via inner product with full-sample eigenvectors
        vr = pr["v"].copy()
        tr = pr["t"].copy()
        for k in (0, 1):
            if np.dot(vr[:, k], v_raw_full[:, k]) < 0:
                vr[:, k] *= -1.0
                tr[:, k] *= -1.0

        vl = pl["v"].copy()
        tl = pl["t"].copy()
        for k in (0, 1):
            if np.dot(vl[:, k], v_logit_full[:, k]) < 0:
                vl[:, k] *= -1.0
                tl[:, k] *= -1.0

        # Align unstandardized Raw PC1 positively with standardized Raw PC1
        tu1 = pru["t"][:, 0].copy()
        if np.corrcoef(tr[:, 0], tu1)[0, 1] < 0:
            tu1 = -tu1

        raw_pc1_ratio[b] = pr["ev"][0] / pr["ev"].sum()
        raw_pc2_ratio[b] = pr["ev"][1] / pr["ev"].sum()
        raw_v1[b] = vr[:, 0]
        raw_v2[b] = vr[:, 1]
        raw_load1[b] = vr[:, 0] * np.sqrt(pr["ev"][0])
        raw_load2[b] = vr[:, 1] * np.sqrt(pr["ev"][1])

        logit_pc1_ratio[b] = pl["ev"][0] / pl["ev"].sum()
        logit_pc2_ratio[b] = pl["ev"][1] / pl["ev"].sum()
        logit_v1[b] = vl[:, 0]
        logit_v2[b] = vl[:, 1]
        logit_load1[b] = vl[:, 0] * np.sqrt(pl["ev"][0])
        logit_load2[b] = vl[:, 1] * np.sqrt(pl["ev"][1])

        z_mean_b = pr["z"].mean(axis=1)
        raw_mean_b = xr.mean(axis=1)
        pairs_b = {
            "z_mean_vs_pc1": (z_mean_b, tr[:, 0]),
            "raw_mean_vs_pc1": (raw_mean_b, tr[:, 0]),
            "raw_pc1_vs_std_pc1": (tu1, tr[:, 0]),
            "raw_pc1_std_vs_logit_pc1": (tr[:, 0], tl[:, 0]),
        }
        for k, (u_vec, w_vec) in pairs_b.items():
            pair_spearman[k][b] = float(stats.spearmanr(u_vec, w_vec).statistic)
            pair_kendall[k][b] = float(stats.kendalltau(u_vec, w_vec).statistic)

    def summarize_dist(arr: np.ndarray) -> Dict[str, float]:
        q025, q50, q975 = np.percentile(arr, [2.5, 50.0, 97.5])
        return {
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)),
            "median": float(q50),
            "ci95_low": float(q025),
            "ci95_high": float(q975),
        }

    def summarize_vec(mat: np.ndarray) -> Dict[str, Dict[str, float]]:
        return {CORE4_COLS[j]: summarize_dist(mat[:, j]) for j in range(p)}

    return {
        "n_boot": int(n_boot),
        "n_groups": int(n_groups),
        "seed": int(seed),
        "raw": {
            "pc1_ratio": summarize_dist(raw_pc1_ratio),
            "pc2_ratio": summarize_dist(raw_pc2_ratio),
            "pc1_coefficients": summarize_vec(raw_v1),
            "pc2_coefficients": summarize_vec(raw_v2),
            "pc1_corr_loadings": summarize_vec(raw_load1),
            "pc2_corr_loadings": summarize_vec(raw_load2),
        },
        "laplace_logit": {
            "pc1_ratio": summarize_dist(logit_pc1_ratio),
            "pc2_ratio": summarize_dist(logit_pc2_ratio),
            "pc1_coefficients": summarize_vec(logit_v1),
            "pc2_coefficients": summarize_vec(logit_v2),
            "pc1_corr_loadings": summarize_vec(logit_load1),
            "pc2_corr_loadings": summarize_vec(logit_load2),
        },
        "rank_correlations": {
            k: {
                "spearman": summarize_dist(pair_spearman[k]),
                "kendall_tau_b": summarize_dist(pair_kendall[k]),
            }
            for k in pair_keys
        },
    }


# ---------------------------------------------------------------------------
# 3. Measurement-Error Propagation (Epoch Benchmark stderr)
# ---------------------------------------------------------------------------

def run_measurement_error_propagation(
    main_df: pd.DataFrame,
    stderr_df: pd.DataFrame,
    base_raw_pc1: np.ndarray,
    base_logit_pc1: np.ndarray,
    aggregation_comparisons: Dict[str, Dict[str, float]],
    n_mc: int = 1000,
    seed: int = SEED_NOISE,
) -> Dict[str, object]:
    """Propagate Epoch's published per-cell stderr through Raw and Logit PCA."""
    missing_per_col = {c: int(stderr_df[c].isna().sum()) for c in CORE4_COLS}
    total_missing = int(sum(missing_per_col.values()))
    stderr_filled = stderr_df[CORE4_COLS].copy()
    for c in CORE4_COLS:
        if stderr_filled[c].isna().any():
            stderr_filled[c] = stderr_filled[c].fillna(stderr_filled[c].median())

    x_base = main_df[CORE4_COLS].to_numpy(dtype=float)
    se_mat = stderr_filled.to_numpy(dtype=float)

    # Benchmark-level noise vs signal summary
    stderr_summary = {}
    for j, col in enumerate(CORE4_COLS):
        var_signal = float(np.var(x_base[:, j], ddof=1))
        mean_se2 = float(np.mean(se_mat[:, j] ** 2))
        noise_ratio = mean_se2 / var_signal
        stderr_summary[col] = {
            "mean_pp": float(100.0 * np.mean(se_mat[:, j])),
            "median_pp": float(100.0 * np.median(se_mat[:, j])),
            "min_pp": float(100.0 * np.min(se_mat[:, j])),
            "max_pp": float(100.0 * np.max(se_mat[:, j])),
            "rms_stderr_pp": float(100.0 * np.sqrt(mean_se2)),
            "sample_sd_pp": float(100.0 * np.sqrt(var_signal)),
            "noise_to_total_var_ratio": float(noise_ratio),
            "implied_reliability": float(1.0 - noise_ratio),
        }

    rng = np.random.default_rng(seed)
    metrics_keys = [
        "pc1_ratio",
        "pc2_ratio",
        "spearman",
        "kendall_tau_b",
        "strict_discordant_pairs",
        "max_rank_shift",
    ]
    rec = {
        "raw": {k: np.empty(n_mc, dtype=float) for k in metrics_keys},
        "laplace_logit": {k: np.empty(n_mc, dtype=float) for k in metrics_keys},
    }

    for m in range(n_mc):
        noise = rng.normal(loc=0.0, scale=se_mat)
        x_pert = np.clip(x_base + noise, 0.0, 1.0)

        # Raw PCA on perturbed scores
        pr = fit_pca(x_pert, standardize=True)
        sc_r = pr["t"][:, 0].copy()
        if np.corrcoef(base_raw_pc1, sc_r)[0, 1] < 0:
            sc_r = -sc_r
        cmp_r = compare_scores(base_raw_pc1, sc_r)
        rec["raw"]["pc1_ratio"][m] = pr["ev"][0] / pr["ev"].sum()
        rec["raw"]["pc2_ratio"][m] = pr["ev"][1] / pr["ev"].sum()
        for k in ("spearman", "kendall_tau_b", "strict_discordant_pairs", "max_rank_shift"):
            rec["raw"][k][m] = cmp_r[k]

        # Laplace-Logit PCA on perturbed scores
        xl_pert = laplace_logit(x_pert, n_items=N_ITEMS_VEC)
        pl = fit_pca(xl_pert, standardize=True)
        sc_l = pl["t"][:, 0].copy()
        if np.corrcoef(base_logit_pc1, sc_l)[0, 1] < 0:
            sc_l = -sc_l
        cmp_l = compare_scores(base_logit_pc1, sc_l)
        rec["laplace_logit"]["pc1_ratio"][m] = pl["ev"][0] / pl["ev"].sum()
        rec["laplace_logit"]["pc2_ratio"][m] = pl["ev"][1] / pl["ev"].sum()
        for k in ("spearman", "kendall_tau_b", "strict_discordant_pairs", "max_rank_shift"):
            rec["laplace_logit"][k][m] = cmp_l[k]

    def summarize_arr(arr: np.ndarray) -> Dict[str, float]:
        q025, q50, q975 = np.percentile(arr, [2.5, 50.0, 97.5])
        return {
            "mean": float(np.mean(arr)),
            "median": float(q50),
            "sd": float(np.std(arr, ddof=1)),
            "p2_5": float(q025),
            "p97_5": float(q975),
        }

    raw_summary = {k: summarize_arr(rec["raw"][k]) for k in metrics_keys}
    logit_summary = {k: summarize_arr(rec["laplace_logit"][k]) for k in metrics_keys}

    return {
        "n_mc": int(n_mc),
        "seed": int(seed),
        "missing_stderr_total": total_missing,
        "missing_stderr_per_col": missing_per_col,
        "stderr_summary": stderr_summary,
        "raw_pca": raw_summary,
        "laplace_logit_pca": logit_summary,
        "comparison_vs_aggregation_choices": {
            "noise_raw_pc1_median": {
                "spearman": raw_summary["spearman"]["median"],
                "kendall_tau_b": raw_summary["kendall_tau_b"]["median"],
                "strict_discordant_pairs": raw_summary["strict_discordant_pairs"]["median"],
                "max_rank_shift": raw_summary["max_rank_shift"]["median"],
            },
            "noise_logit_pc1_median": {
                "spearman": logit_summary["spearman"]["median"],
                "kendall_tau_b": logit_summary["kendall_tau_b"]["median"],
                "strict_discordant_pairs": logit_summary["strict_discordant_pairs"]["median"],
                "max_rank_shift": logit_summary["max_rank_shift"]["median"],
            },
            **aggregation_comparisons,
        },
    }


# ---------------------------------------------------------------------------
# 4. Outlier & Influence Diagnostics (T^2, Q/SPE, Drop-Top-3, OLS Diagnostics)
# ---------------------------------------------------------------------------

def compute_pca_t2_q(
    pca: Dict[str, np.ndarray],
    index: pd.Index,
) -> Dict[str, object]:
    """Compute Hotelling T^2 leverage and Q-statistic (SPE) for 1-PC and 2-PC models.

    Uses unbiased score variances s_r^2 = (n/(n-1)) * lambda_r for Hotelling T^2
    so the textbook F critical limit T^2_0.95 = k(n-1)/(n-k) * F_{k, n-k; 0.95}
    and Jackson-Mudholkar (1979) 95% Q limit apply cleanly.
    """
    n, p = pca["z"].shape
    ev_sample = pca["ev"] * (n / (n - 1.0))
    t_mat = pca["t"]
    z_mat = pca["z"]
    v_mat = pca["v"]

    out: Dict[str, object] = {}
    per_obs = {}
    for k in (1, 2):
        t2 = np.sum((t_mat[:, :k] ** 2) / ev_sample[:k][None, :], axis=1)
        ez = z_mat - t_mat[:, :k] @ v_mat[:, :k].T
        q_stat = np.sum(ez ** 2, axis=1)

        # 95% Hotelling T^2 critical value
        t2_crit95 = float(
            (k * (n - 1.0) / (n - k)) * stats.f.ppf(0.95, dfn=k, dfd=n - k)
        )
        # Jackson-Mudholkar (1979) 95% Q critical value
        rem_ev = ev_sample[k:]
        th1 = float(np.sum(rem_ev))
        th2 = float(np.sum(rem_ev ** 2))
        th3 = float(np.sum(rem_ev ** 3))
        h0 = 1.0 - (2.0 * th1 * th3) / (3.0 * (th2 ** 2))
        c_alpha = float(stats.norm.ppf(0.95))
        q_crit95 = float(
            th1
            * (
                (c_alpha * np.sqrt(2.0 * th2 * (h0 ** 2)) / th1)
                + 1.0
                + (th2 * h0 * (h0 - 1.0) / (th1 ** 2))
            )
            ** (1.0 / h0)
        )

        top5_t2_idx = np.argsort(t2)[::-1][:5]
        top5_q_idx = np.argsort(q_stat)[::-1][:5]
        out[f"k{k}"] = {
            "t2_crit95": t2_crit95,
            "n_t2_gt_crit95": int(np.sum(t2 > t2_crit95)),
            "q_crit95": q_crit95,
            "n_q_gt_crit95": int(np.sum(q_stat > q_crit95)),
            "top5_t2": [
                {
                    "configuration": str(index[i]),
                    "t2": float(t2[i]),
                    "q": float(q_stat[i]),
                    "residual_norm": float(np.sqrt(q_stat[i])),
                    "pc1": float(t_mat[i, 0]),
                    "pc2": float(t_mat[i, 1]),
                }
                for i in top5_t2_idx
            ],
            "top5_q": [
                {
                    "configuration": str(index[i]),
                    "q": float(q_stat[i]),
                    "residual_norm": float(np.sqrt(q_stat[i])),
                    "t2": float(t2[i]),
                    "pc1": float(t_mat[i, 0]),
                    "pc2": float(t_mat[i, 1]),
                }
                for i in top5_q_idx
            ],
        }
        per_obs[f"t2_k{k}"] = t2
        per_obs[f"q_k{k}"] = q_stat

    return {"summary": out, "per_obs": per_obs}


def compute_ols_diagnostics(
    df: pd.DataFrame,
    is_proportion: bool = True,
) -> Dict[str, Dict[str, object]]:
    """Run OLS diagnostics for each of the 4 target equations on the other 3 benchmarks.

    Reports R^2, adjusted R^2, VIF per predictor, Koenker-studentized and classic
    Breusch-Pagan heteroscedasticity tests, Shapiro-Wilk on residuals, and Cook's D.
    """
    x_all = df[CORE4_COLS].to_numpy(dtype=float)
    names = list(df.index)
    n, p = x_all.shape
    results: Dict[str, Dict[str, object]] = {}

    for j, target in enumerate(CORE4_COLS):
        pred_idx = [c_i for c_i in range(p) if c_i != j]
        pred_names = [CORE4_COLS[c_i] for c_i in pred_idx]
        y = x_all[:, j]
        x_pred = x_all[:, pred_idx]
        x_des = np.column_stack([np.ones(n), x_pred])
        k_pred = x_pred.shape[1]  # 3
        p_reg = x_des.shape[1]  # 4 (with intercept)

        # OLS fit
        xtx_inv = np.linalg.inv(x_des.T @ x_des)
        beta = xtx_inv @ (x_des.T @ y)
        y_hat = x_des @ beta
        resid = y - y_hat

        sse = float(np.sum(resid ** 2))
        sst = float(np.sum((y - y.mean()) ** 2))
        r2 = float(1.0 - sse / sst)
        adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - p_reg))
        rmse = float(np.sqrt(sse / n))
        s2 = sse / (n - p_reg)

        # VIFs from correlation matrix of predictors
        r_x = np.corrcoef(x_pred, rowvar=False)
        vif_vals = np.diag(np.linalg.inv(r_x))
        vifs = {pred_names[idx]: float(vif_vals[idx]) for idx in range(k_pred)}

        # Koenker-studentized Breusch-Pagan test: LM = n * R^2_aux ~ chi2(k_pred)
        e2 = resid ** 2
        beta_bp = xtx_inv @ (x_des.T @ e2)
        e2_hat = x_des @ beta_bp
        sst_e2 = float(np.sum((e2 - e2.mean()) ** 2))
        ssr_e2 = float(np.sum((e2_hat - e2.mean()) ** 2))
        r2_aux = ssr_e2 / sst_e2 if sst_e2 > 0 else 0.0
        bp_lm_koenker = float(n * r2_aux)
        bp_p_koenker = float(stats.chi2.sf(bp_lm_koenker, k_pred))

        # Classic Gaussian BP: 0.5 * ESS(e^2 / (sse/n))
        u_bp = e2 / (sse / n)
        beta_u = xtx_inv @ (x_des.T @ u_bp)
        u_hat = x_des @ beta_u
        bp_lm_classic = float(0.5 * np.sum((u_hat - u_hat.mean()) ** 2))
        bp_p_classic = float(stats.chi2.sf(bp_lm_classic, k_pred))

        # Shapiro-Wilk on residuals
        sw = stats.shapiro(resid)

        # Leverage h_ii and Cook's D
        h_diag = np.einsum("ij,jk,ik->i", x_des, xtx_inv, x_des)
        cooks_d = (resid ** 2 / (p_reg * s2)) * (h_diag / ((1.0 - h_diag) ** 2))
        top3_idx = np.argsort(cooks_d)[::-1][:3]

        results[target] = {
            "r2": r2,
            "adj_r2": adj_r2,
            "rmse_in_sample": rmse * (100.0 if is_proportion else 1.0),
            "rmse_unit": "pp" if is_proportion else "logit",
            "vifs": vifs,
            "max_vif": float(np.max(vif_vals)),
            "bp_koenker_lm": bp_lm_koenker,
            "bp_df": int(k_pred),
            "bp_koenker_p": bp_p_koenker,
            "bp_classic_lm": bp_lm_classic,
            "bp_classic_p": bp_p_classic,
            "resid_shapiro_W": float(sw.statistic),
            "resid_shapiro_p": float(sw.pvalue),
            "max_cooks_d": float(cooks_d[top3_idx[0]]),
            "max_cooks_model": str(names[top3_idx[0]]),
            "cooks_threshold_4_over_n": float(4.0 / n),
            "n_cooks_gt_4_over_n": int(np.sum(cooks_d > 4.0 / n)),
            "top3_cooks": [
                {
                    "configuration": str(names[idx]),
                    "cooks_d": float(cooks_d[idx]),
                    "leverage": float(h_diag[idx]),
                    "residual": float(resid[idx] * (100.0 if is_proportion else 1.0)),
                }
                for idx in top3_idx
            ],
        }
    return results


# ---------------------------------------------------------------------------
# 5. Leak-Free Grouped Masked Cross-Validation (Linear vs Bounded Logit)
# ---------------------------------------------------------------------------

def _fit_predict_fold_target(
    y_train_all: np.ndarray,
    y_test_all: np.ndarray,
    pca_train: Dict[str, np.ndarray],
    target_j: int,
    ridge_alpha: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Fit all 7 models on training fold and predict masked target_j on test fold.

    Strictly masks column target_j in test observations before any computation.
    """
    obs = np.arange(y_train_all.shape[1]) != target_j
    n_train = y_train_all.shape[0]
    n_test = y_test_all.shape[0]

    # Mask target column in test matrix before forming predictors
    observed_test = y_test_all.copy()
    observed_test[:, target_j] = np.nan
    z_test_obs = (observed_test[:, obs] - pca_train["mu"][obs]) / pca_train["sd"][obs]
    if not np.isfinite(z_test_obs).all():
        raise AssertionError("Non-finite standardized predictors in test fold.")

    z_train_obs = pca_train["z"][:, obs]
    y_train_j = y_train_all[:, target_j]

    preds: Dict[str, np.ndarray] = {
        "Mean": np.repeat(pca_train["mu"][target_j], n_test),
    }
    gram_cond: Dict[str, float] = {}

    # PCA1 & PCA2 latent projection
    for k in (1, 2):
        vo = pca_train["v"][obs, :k]
        gram = vo.T @ vo
        gram_cond[f"PCA{k}"] = float(np.linalg.cond(gram))
        latent = np.linalg.lstsq(vo, z_test_obs.T, rcond=None)[0].T
        preds[f"PCA{k}"] = (latent @ pca_train["v"][target_j, :k]) * pca_train["sd"][target_j] + pca_train["mu"][target_j]

    # OLS on standardized training predictors
    design_train = np.column_stack([np.ones(n_train), z_train_obs])
    design_test = np.column_stack([np.ones(n_test), z_test_obs])
    beta_ols = np.linalg.lstsq(design_train, y_train_j, rcond=None)[0]
    preds["OLS"] = design_test @ beta_ols

    # Ridge (fixed alpha=1.0 on standardized predictors, unpenalized intercept)
    y_bar = float(np.mean(y_train_j))
    k_obs = z_train_obs.shape[1]
    beta_ridge = np.linalg.solve(
        z_train_obs.T @ z_train_obs + ridge_alpha * np.eye(k_obs),
        z_train_obs.T @ (y_train_j - y_bar),
    )
    preds["Ridge"] = y_bar + z_test_obs @ beta_ridge

    # PLS1 & PLS2 on standardized training predictors (scale=False since already train-standardized)
    for n_comp in (1, 2):
        pls = PLSRegression(n_components=n_comp, scale=False)
        pls.fit(z_train_obs, y_train_j)
        preds[f"PLS{n_comp}"] = np.asarray(pls.predict(z_test_obs), dtype=float).ravel()

    return preds, gram_cond


def run_grouped_masked_cv(
    df: pd.DataFrame,
    groups: np.ndarray,
    scheme_name: str,
) -> pd.DataFrame:
    """Leak-free grouped masked CV across Linear, Laplace-Logit, and eps=0.005/0.01."""
    x_raw = df[CORE4_COLS].to_numpy(dtype=float)
    groups_arr = np.asarray(groups)

    # Fixed elementwise monotonic transforms (use zero dataset statistics -> zero leakage)
    y_laplace = laplace_logit(x_raw, n_items=N_ITEMS_VEC)
    y_eps005 = laplace_logit(x_raw, n_items=None, eps=0.005)
    y_eps01 = laplace_logit(x_raw, n_items=None, eps=0.01)

    scale_configs = [
        ("linear", x_raw, None, None),
        ("laplace_logit", y_laplace, N_ITEMS_VEC, None),
        ("logit_eps005", y_eps005, None, 0.005),
        ("logit_eps01", y_eps01, None, 0.01),
    ]

    records: List[Dict[str, object]] = []
    for g in sorted(set(groups_arr)):
        test_mask = groups_arr == g
        train_mask = ~test_mask
        if set(groups_arr[train_mask]) & set(groups_arr[test_mask]):
            raise AssertionError(f"Group leakage detected for fold {g}.")

        # Always compute raw training SD for apples-to-apples NMSE across all scales
        raw_pca_train = fit_pca(x_raw[train_mask], standardize=True)
        train_sd_raw = raw_pca_train["sd"]
        test_indices = np.flatnonzero(test_mask)

        for scale_name, y_mat, n_vec, eps_val in scale_configs:
            pca_train = raw_pca_train if scale_name == "linear" else fit_pca(y_mat[train_mask], standardize=True)
            for j, col in enumerate(CORE4_COLS):
                raw_preds, gram_cond = _fit_predict_fold_target(
                    y_mat[train_mask],
                    y_mat[test_mask],
                    pca_train,
                    target_j=j,
                    ridge_alpha=1.0,
                )

                for base_method, pred_work in raw_preds.items():
                    if scale_name == "linear":
                        variants = [("linear", "identity", f"Linear_{base_method}", pred_work)]
                    else:
                        if n_vec is not None:
                            pred_inv_unclipped = inv_logit_unclipped(pred_work, n_items=n_vec[j])
                            pred_inv_clipped = inv_laplace_logit(pred_work, n_items=n_vec[j])
                        else:
                            pred_inv_unclipped = inv_logit_unclipped(pred_work, n_items=None, eps=eps_val)
                            pred_inv_clipped = inv_laplace_logit(pred_work, n_items=None, eps=eps_val)
                        pred_sigmoid = pure_sigmoid(pred_work)

                        prefix = {
                            "laplace_logit": "Logit",
                            "logit_eps005": "LogitEps005",
                            "logit_eps01": "LogitEps01",
                        }[scale_name]
                        variants = [
                            (scale_name, "inv_unclipped", f"{prefix}_{base_method}_inv", pred_inv_unclipped),
                            (scale_name, "pure_sigmoid", f"{prefix}_{base_method}_sigmoid", pred_sigmoid),
                            (scale_name, "inv_clipped", f"{prefix}_{base_method}_inv_clipped", pred_inv_clipped),
                        ]

                    for sc_label, inv_mode, method_id, pred_prob in variants:
                        for h, idx in enumerate(test_indices):
                            records.append(
                                {
                                    "scheme": scheme_name,
                                    "fold": str(g),
                                    "configuration": str(df.index[idx]),
                                    "benchmark": col,
                                    "scale": sc_label,
                                    "inverse_mode": inv_mode,
                                    "base_method": base_method,
                                    "method_id": method_id,
                                    "actual": float(x_raw[idx, j]),
                                    "prediction": float(pred_prob[h]),
                                    "train_sd_raw": float(train_sd_raw[j]),
                                    "gram_condition": float(gram_cond.get(base_method, np.nan)),
                                }
                            )

    return pd.DataFrame(records)


def aggregate_cv_results(cv_df: pd.DataFrame) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Aggregate overall and per-benchmark RMSE (pp), MAE (pp), NMSE, and outside_[0,1]."""
    overall_rows = []
    for method_id, grp in cv_df.groupby("method_id", sort=True):
        err = grp["prediction"].to_numpy() - grp["actual"].to_numpy()
        pred = grp["prediction"].to_numpy()
        sd_raw = grp["train_sd_raw"].to_numpy()
        overall_rows.append(
            {
                "method_id": str(method_id),
                "scale": str(grp["scale"].iloc[0]),
                "inverse_mode": str(grp["inverse_mode"].iloc[0]),
                "base_method": str(grp["base_method"].iloc[0]),
                "rmse_pp": float(100.0 * np.sqrt(np.mean(err ** 2))),
                "mae_pp": float(100.0 * np.mean(np.abs(err))),
                "normalized_mse": float(np.mean((err / sd_raw) ** 2)),
                "outside_01": int(np.sum((pred < 0.0) | (pred > 1.0))),
                "n_below_0": int(np.sum(pred < 0.0)),
                "n_above_1": int(np.sum(pred > 1.0)),
                "min_pred": float(np.min(pred)),
                "max_pred": float(np.max(pred)),
                "n_cells": int(len(grp)),
            }
        )

    per_task_rows = []
    for (method_id, bench), grp in cv_df.groupby(["method_id", "benchmark"], sort=True):
        err = grp["prediction"].to_numpy() - grp["actual"].to_numpy()
        pred = grp["prediction"].to_numpy()
        per_task_rows.append(
            {
                "method_id": str(method_id),
                "scale": str(grp["scale"].iloc[0]),
                "inverse_mode": str(grp["inverse_mode"].iloc[0]),
                "base_method": str(grp["base_method"].iloc[0]),
                "benchmark": str(bench),
                "rmse_pp": float(100.0 * np.sqrt(np.mean(err ** 2))),
                "mae_pp": float(100.0 * np.mean(np.abs(err))),
                "outside_01": int(np.sum((pred < 0.0) | (pred > 1.0))),
            }
        )

    return overall_rows, per_task_rows


def paired_fold_significance(
    cv_df: pd.DataFrame,
    pairs: List[Tuple[str, str]],
    n_boot: int = 10000,
    seed: int = SEED_CV_BOOT,
) -> List[Dict[str, object]]:
    """Paired fold-level Wilcoxon signed-rank & bootstrap 95% CI on RMSE differences.

    Negative delta (method_a - method_b < 0) means method_a has lower (better) RMSE.
    """
    folds = sorted(cv_df["fold"].unique())
    n_folds = len(folds)
    rng = np.random.default_rng(seed)

    # Pre-index per-fold squared errors & cell counts for exact fold and pooled bootstrap
    fold_stats: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    needed_methods = sorted(set([m for pair in pairs for m in pair]))
    for m_id in needed_methods:
        sub = cv_df[cv_df["method_id"] == m_id]
        fold_rmse = np.empty(n_folds, dtype=float)
        fold_sse = np.empty(n_folds, dtype=float)
        fold_n = np.empty(n_folds, dtype=float)
        for i, f_name in enumerate(folds):
            g = sub[sub["fold"] == f_name]
            err = g["prediction"].to_numpy() - g["actual"].to_numpy()
            fold_sse[i] = float(np.sum(err ** 2))
            fold_n[i] = float(len(err))
            fold_rmse[i] = float(100.0 * np.sqrt(np.mean(err ** 2)))
        fold_stats[m_id] = (fold_rmse, fold_sse, fold_n)

    # Draw shared bootstrap fold indices so all pairs use identical resamples
    boot_idx = rng.integers(0, n_folds, size=(n_boot, n_folds))

    results = []
    for method_a, method_b in pairs:
        rmse_a, sse_a, n_a = fold_stats[method_a]
        rmse_b, sse_b, n_b = fold_stats[method_b]
        diff = rmse_a - rmse_b

        pooled_a = float(100.0 * np.sqrt(np.sum(sse_a) / np.sum(n_a)))
        pooled_b = float(100.0 * np.sqrt(np.sum(sse_b) / np.sum(n_b)))
        pooled_diff = pooled_a - pooled_b

        # Wilcoxon signed-rank test (exact when n_folds <= 25 and no zeros)
        nonzero_diff = diff[~np.isclose(diff, 0.0, atol=1e-15)]
        if len(nonzero_diff) == 0:
            w_stat, w_p = 0.0, 1.0
        else:
            w_res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)

        # Paired fold-cluster bootstrap for mean fold RMSE diff AND pooled RMSE diff
        boot_mean_diff = np.mean(diff[boot_idx], axis=1)
        boot_pooled_a = 100.0 * np.sqrt(
            np.sum(sse_a[boot_idx], axis=1) / np.sum(n_a[boot_idx], axis=1)
        )
        boot_pooled_b = 100.0 * np.sqrt(
            np.sum(sse_b[boot_idx], axis=1) / np.sum(n_b[boot_idx], axis=1)
        )
        boot_pooled_diff = boot_pooled_a - boot_pooled_b

        ci_mean = np.percentile(boot_mean_diff, [2.5, 97.5])
        ci_pooled = np.percentile(boot_pooled_diff, [2.5, 97.5])

        results.append(
            {
                "comparison": f"{method_a} vs {method_b}",
                "method_a": method_a,
                "method_b": method_b,
                "n_folds": int(n_folds),
                "pooled_rmse_a_pp": pooled_a,
                "pooled_rmse_b_pp": pooled_b,
                "pooled_rmse_diff_pp": float(pooled_diff),
                "pooled_diff_boot_ci95": [float(ci_pooled[0]), float(ci_pooled[1])],
                "mean_fold_rmse_diff_pp": float(np.mean(diff)),
                "median_fold_rmse_diff_pp": float(np.median(diff)),
                "mean_fold_diff_boot_ci95": [float(ci_mean[0]), float(ci_mean[1])],
                "wilcoxon_W": w_stat,
                "wilcoxon_p": w_p,
                "n_folds_a_better": int(np.sum(diff < -1e-12)),
                "n_folds_b_better": int(np.sum(diff > 1e-12)),
                "win_rate_a": float(np.mean(diff < -1e-12)),
            }
        )
    return results


# ---------------------------------------------------------------------------
# 6. Parity Assertion Against Teammate's Original results.json
# ---------------------------------------------------------------------------

def verify_parity(
    reproduced: Dict[str, object],
    baseline_path: Path = BASELINE_RESULTS_PATH,
    tol: float = 1e-11,
) -> Dict[str, object]:
    """Assert exact numerical parity (max abs diff < 1e-11) with baseline results.json."""
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline results.json not found at {baseline_path}")
    base = json.loads(baseline_path.read_text(encoding="utf-8"))

    diffs: Dict[str, float] = {}

    def max_diff_arr(a, b) -> float:
        return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))

    # 1) main54 panel
    m_new = reproduced["panels"]["main54"]
    m_old = base["panels"]["main54"]
    for key in ("ratios", "eigenvalues", "coefficients", "mean", "sd", "correlation"):
        diffs[f"main54.{key}"] = max_diff_arr(m_new[key], m_old[key])
    for k_str in ("1", "2"):
        for r_key in ("unexplained_fraction", "rmse_pp", "mae_pp"):
            diffs[f"main54.residuals.{k_str}.{r_key}"] = max_diff_arr(
                m_new["residuals"][k_str][r_key], m_old["residuals"][k_str][r_key]
            )

    # 2) Other panels (comparison61, raw54, group_equal54)
    for panel_name in ("comparison61", "raw54", "group_equal54"):
        for key in ("ratios", "eigenvalues", "coefficients"):
            diffs[f"{panel_name}.{key}"] = max_diff_arr(
                reproduced["panels"][panel_name][key], base["panels"][panel_name][key]
            )

    # 3) Score comparisons
    for pair_key, old_vals in base["score_comparisons"].items():
        new_vals = reproduced["score_comparisons"][pair_key]
        for metric in ("spearman", "kendall_tau_b", "strict_discordant_pairs", "max_rank_shift"):
            diffs[f"score_comparisons.{pair_key}.{metric}"] = abs(
                float(new_vals[metric]) - float(old_vals[metric])
            )

    # 4) Sensitivity & organization sensitivity
    sens_new_map = {r["scenario"]: r for r in reproduced["sensitivity"]}
    for old_r in base["sensitivity"]:
        new_r = sens_new_map[old_r["scenario"]]
        for metric in ("pc1_ratio", "spearman", "kendall_tau_b", "strict_discordant_pairs", "max_rank_shift"):
            diffs[f"sensitivity.{old_r['scenario']}.{metric}"] = abs(
                float(new_r[metric]) - float(old_r[metric])
            )

    org_new_map = {r["removed"]: r for r in reproduced["organization_sensitivity"]}
    for old_r in base["organization_sensitivity"]:
        new_r = org_new_map[old_r["removed"]]
        for metric in ("pc1_ratio", "spearman", "kendall_tau_b", "strict_discordant_pairs", "max_rank_shift"):
            diffs[f"org_sensitivity.{old_r['removed']}.{metric}"] = abs(
                float(new_r[metric]) - float(old_r[metric])
            )

    # 5) Top residual cases
    for i, old_c in enumerate(base["top_residual_cases"]):
        new_c = reproduced["top_residual_cases"][i]
        assert new_c["Model version"] == old_c["Model version"], "Top residual case order mismatch!"
        for metric in ("pc1", "pc2", "residual_norm"):
            diffs[f"top_residual_{i}.{metric}"] = abs(float(new_c[metric]) - float(old_c[metric]))

    # 6) CV group & CV organization (overall and per-task)
    for cv_key, per_key in (
        ("cv_group", "cv_group_per_task"),
        ("cv_organization", "cv_organization_per_task"),
    ):
        new_map = {r["method"]: r for r in reproduced[cv_key]}
        for old_r in base[cv_key]:
            new_r = new_map[old_r["method"]]
            for metric in ("rmse_pp", "mae_pp", "normalized_mse", "outside_01"):
                diffs[f"{cv_key}.{old_r['method']}.{metric}"] = abs(
                    float(new_r[metric]) - float(old_r[metric])
                )
        new_per_map = {(r["method"], r["benchmark"]): r for r in reproduced[per_key]}
        for old_r in base[per_key]:
            new_r = new_per_map[(old_r["method"], old_r["benchmark"])]
            for metric in ("rmse_pp", "mae_pp"):
                diffs[f"{per_key}.{old_r['method']}.{old_r['benchmark']}.{metric}"] = abs(
                    float(new_r[metric]) - float(old_r[metric])
                )

    diffs["cv_max_gram_condition"] = abs(
        float(reproduced["cv_max_gram_condition"]) - float(base["cv_max_gram_condition"])
    )

    overall_max_diff = float(max(diffs.values()))
    worst_key = max(diffs, key=diffs.get)
    if overall_max_diff >= tol:
        raise AssertionError(
            f"Parity check FAILED: max abs diff = {overall_max_diff:.3e} at {worst_key} (tol={tol:.1e})"
        )

    # Group max diffs for concise audit reporting
    block_max = {
        "main54_all": max(v for k, v in diffs.items() if k.startswith("main54.")),
        "other_panels": max(
            v for k, v in diffs.items() if k.startswith(("comparison61.", "raw54.", "group_equal54."))
        ),
        "score_comparisons": max(v for k, v in diffs.items() if k.startswith("score_comparisons.")),
        "sensitivity": max(v for k, v in diffs.items() if k.startswith("sensitivity.")),
        "organization_sensitivity": max(v for k, v in diffs.items() if k.startswith("org_sensitivity.")),
        "top_residual_cases": max(v for k, v in diffs.items() if k.startswith("top_residual_")),
        "cv_group_all": max(v for k, v in diffs.items() if k.startswith("cv_group")),
        "cv_organization_all": max(v for k, v in diffs.items() if k.startswith("cv_organization")),
        "cv_max_gram_condition": diffs["cv_max_gram_condition"],
    }

    return {
        "passed": True,
        "tolerance": tol,
        "overall_max_abs_diff": overall_max_diff,
        "worst_key": worst_key,
        "n_checks": int(len(diffs)),
        "block_max_abs_diff": block_max,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all 5 Module 1 analysis blocks, assert parity, and save outputs."""
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    sha256_digest = verify_archive()
    core4 = load_core4()
    main_df: pd.DataFrame = core4["main"]
    recent_df: pd.DataFrame = core4["recent"]
    meta_main: pd.DataFrame = core4["meta_main"]
    stderr_main: pd.DataFrame = core4["stderr_main"]

    x_raw = main_df[CORE4_COLS].to_numpy(dtype=float)
    assert np.isfinite(x_raw).all() and ((x_raw >= 0.0) & (x_raw <= 1.0)).all()
    assert len(main_df) == 54 and len(recent_df) == 61

    # -----------------------------------------------------------------------
    # BLOCK 1: Exact Baseline Reproduction & Parity Check
    # -----------------------------------------------------------------------
    group_counts = meta_main["model_group"].map(meta_main["model_group"].value_counts()).to_numpy(dtype=float)
    group_weights = 1.0 / group_counts
    multi_config_groups = {
        str(g): list(meta_main.index[meta_main["model_group"] == g])
        for g, cnt in meta_main["model_group"].value_counts().items()
        if cnt > 1
    }

    pca_main = fit_pca(x_raw, standardize=True)
    base_raw_pc1 = pca_main["t"][:, 0]

    panels = {
        "main54": summarize_panel(main_df, standardize=True),
        "comparison61": summarize_panel(recent_df, standardize=True),
        "raw54": summarize_panel(main_df, standardize=False),
        "group_equal54": summarize_panel(main_df, weights=group_weights, standardize=True),
    }

    models_df = pd.DataFrame(
        {
            "raw_mean": x_raw.mean(axis=1),
            "z_mean": pca_main["z"].mean(axis=1),
            "pc1": base_raw_pc1,
            "pc2": pca_main["t"][:, 1],
        },
        index=main_df.index,
    )
    for col_name in ("raw_mean", "z_mean", "pc1", "pc2"):
        models_df[f"{col_name}_rank"] = models_df[col_name].rank(ascending=False, method="average")

    ez_raw = pca_main["z"] - pca_main["t"][:, :1] @ pca_main["v"][:, :1].T
    for j, col in enumerate(CORE4_COLS):
        models_df[col] = x_raw[:, j]
        models_df[f"{col}_residual_z"] = ez_raw[:, j]
    models_df["residual_norm"] = np.linalg.norm(ez_raw, axis=1)

    score_comparisons = {
        f"{u}_vs_{v}": compare_scores(models_df[u].to_numpy(), models_df[v].to_numpy())
        for u, v in (("raw_mean", "pc1"), ("z_mean", "pc1"), ("raw_mean", "z_mean"))
    }

    sensitivity = []
    variants = [
        ("main54", main_df, None, True),
        ("include_flagged61", recent_df, None, True),
        ("raw_scale54", main_df, None, False),
        ("group_equal54", main_df, group_weights, True),
    ]
    for label, d_var, w_var, st_var in variants:
        aa = fit_pca(d_var[CORE4_COLS].to_numpy(dtype=float), weights=w_var, standardize=st_var)
        ds = aa["t"][d_var.index.get_indexer(main_df.index), 0].copy()
        if np.corrcoef(base_raw_pc1, ds)[0, 1] < 0:
            ds = -ds
        sensitivity.append(
            {
                "scenario": label,
                "n": int(len(d_var)),
                "pc1_ratio": float(aa["ev"][0] / aa["ev"].sum()),
                **compare_scores(base_raw_pc1, ds),
            }
        )
    for col in CORE4_COLS:
        d_drop = main_df.drop(columns=[col])
        aa = fit_pca(d_drop.to_numpy(dtype=float), standardize=True)
        sc = aa["t"][:, 0].copy()
        if np.corrcoef(base_raw_pc1, sc)[0, 1] < 0:
            sc = -sc
        sensitivity.append(
            {
                "scenario": f"drop_{col}",
                "n": int(len(d_drop)),
                "pc1_ratio": float(aa["ev"][0] / aa["ev"].sum()),
                **compare_scores(base_raw_pc1, sc),
            }
        )

    organization_sensitivity = []
    for org in sorted(meta_main["organization"].unique()):
        keep = meta_main["organization"].ne(org).to_numpy()
        d_sub = main_df.loc[keep]
        aa = fit_pca(d_sub[CORE4_COLS].to_numpy(dtype=float), standardize=True)
        proj = ((x_raw - aa["mu"]) / aa["sd"]) @ aa["v"][:, 0]
        if np.corrcoef(base_raw_pc1, proj)[0, 1] < 0:
            proj = -proj
        organization_sensitivity.append(
            {
                "removed": str(org),
                "n_train": int(len(d_sub)),
                "pc1_ratio": float(aa["ev"][0] / aa["ev"].sum()),
                **compare_scores(base_raw_pc1, proj),
            }
        )

    top_residual_cases = (
        models_df.nlargest(3, "residual_norm").reset_index().to_dict(orient="records")
    )

    # -----------------------------------------------------------------------
    # BLOCK 5 (run before parity check so linear CV is also verified!)
    # -----------------------------------------------------------------------
    cv_group_df = run_grouped_masked_cv(
        main_df, meta_main["model_group"].to_numpy(), scheme_name="model_group_lomo"
    )
    cv_org_df = run_grouped_masked_cv(
        main_df, meta_main["organization"].to_numpy(), scheme_name="organization_loo"
    )

    cv_group_overall, cv_group_per_task = aggregate_cv_results(cv_group_df)
    cv_org_overall, cv_org_per_task = aggregate_cv_results(cv_org_df)

    # Extract baseline linear 4-method slices for exact parity assertion
    def _extract_baseline_cv(overall_rows, per_task_rows):
        base_set = {"Mean", "PCA1", "PCA2", "OLS"}
        ov = [
            {
                "method": r["base_method"],
                "rmse_pp": r["rmse_pp"],
                "mae_pp": r["mae_pp"],
                "normalized_mse": r["normalized_mse"],
                "outside_01": r["outside_01"],
                "n_cells": r["n_cells"],
            }
            for r in overall_rows
            if r["scale"] == "linear" and r["base_method"] in base_set
        ]
        pt = [
            {
                "method": r["base_method"],
                "benchmark": r["benchmark"],
                "rmse_pp": r["rmse_pp"],
                "mae_pp": r["mae_pp"],
            }
            for r in per_task_rows
            if r["scale"] == "linear" and r["base_method"] in base_set
        ]
        return ov, pt

    base_cv_group, base_cv_group_per = _extract_baseline_cv(cv_group_overall, cv_group_per_task)
    base_cv_org, base_cv_org_per = _extract_baseline_cv(cv_org_overall, cv_org_per_task)

    linear_group_slice = cv_group_df[
        (cv_group_df["scale"] == "linear") & (cv_group_df["base_method"].isin(["PCA1", "PCA2"]))
    ]
    cv_max_gram_cond = float(linear_group_slice["gram_condition"].max())

    reproduced_baseline = {
        "panels": panels,
        "score_comparisons": score_comparisons,
        "sensitivity": sensitivity,
        "organization_sensitivity": organization_sensitivity,
        "top_residual_cases": top_residual_cases,
        "cv_group": base_cv_group,
        "cv_group_per_task": base_cv_group_per,
        "cv_organization": base_cv_org,
        "cv_organization_per_task": base_cv_org_per,
        "cv_max_gram_condition": cv_max_gram_cond,
    }
    parity_report = verify_parity(reproduced_baseline, BASELINE_RESULTS_PATH, tol=1e-11)

    # -----------------------------------------------------------------------
    # BLOCK 2: Scale Diagnostics & Ceiling-Artifact Analysis
    # -----------------------------------------------------------------------
    df_laplace = pd.DataFrame(
        laplace_logit(x_raw, n_items=N_ITEMS_VEC), index=main_df.index, columns=CORE4_COLS
    )
    df_eps005 = pd.DataFrame(
        laplace_logit(x_raw, n_items=None, eps=0.005), index=main_df.index, columns=CORE4_COLS
    )
    df_eps01 = pd.DataFrame(
        laplace_logit(x_raw, n_items=None, eps=0.01), index=main_df.index, columns=CORE4_COLS
    )

    scale_dfs = {
        "raw": main_df[CORE4_COLS],
        "laplace_logit": df_laplace,
        "logit_eps005": df_eps005,
        "logit_eps01": df_eps01,
    }

    pca_logit = fit_pca(df_laplace.to_numpy(dtype=float), standardize=True)
    # Orient Laplace-Logit PC1 & PC2 consistently with Raw PC1 & PC2
    v_logit = pca_logit["v"].copy()
    t_logit = pca_logit["t"].copy()
    for k in (0, 1):
        if np.dot(v_logit[:, k], pca_main["v"][:, k]) < 0:
            v_logit[:, k] *= -1.0
            t_logit[:, k] *= -1.0
    pca_logit["v"] = v_logit
    pca_logit["t"] = t_logit
    base_logit_pc1 = pca_logit["t"][:, 0]

    # Parallel analysis (depends only on n=54, p=4)
    pa_res = horn_parallel_analysis(n=len(main_df), p=len(CORE4_COLS), n_iter=1000, seed=SEED_PA)
    pa_mean = np.asarray(pa_res["mean_eigenvalues"])
    pa_p95 = np.asarray(pa_res["p95_eigenvalues"])

    scale_diagnostics: Dict[str, object] = {
        "n_items": CORE4_ITEMS,
        "variance_convention_note": (
            "Descriptive PCA panels use population covariance (ddof=0) for exact parity with "
            "the baseline study; formal inference tests (univariate Shapiro/skew/kurtosis, "
            "Bartlett, ML-EFA, OLS diagnostics, Hotelling T^2) use canonical unbiased/textbook "
            "formulas. Correlation matrices R are invariant to ddof=0 vs ddof=1."
        ),
        "horn_parallel_analysis": pa_res,
        "scales": {},
    }

    logit_scale_pc1_scores: Dict[str, np.ndarray] = {}
    for sc_name, sc_df in scale_dfs.items():
        sc_arr = sc_df.to_numpy(dtype=float)
        r_mat = sc_df.corr().to_numpy(dtype=float)
        obs_eigs = np.linalg.eigvalsh(r_mat)[::-1]
        pca_sc = fit_pca(sc_arr, standardize=True)
        sc_pc1 = pca_sc["t"][:, 0].copy()
        if np.corrcoef(base_raw_pc1, sc_pc1)[0, 1] < 0:
            sc_pc1 = -sc_pc1
        logit_scale_pc1_scores[sc_name] = sc_pc1

        sc_entry = {
            "descriptives": compute_descriptives(sc_df, is_proportion=(sc_name == "raw")),
            "pca_standardized": summarize_panel(
                sc_df, standardize=True, scale_factor=(100.0 if sc_name == "raw" else 1.0)
            ),
            "pca_unstandardized": summarize_panel(
                sc_df, standardize=False, scale_factor=(100.0 if sc_name == "raw" else 1.0)
            ),
            "univariate_normality": univariate_normality(sc_df),
            "mardia_mvn": mardia_mvn_test(sc_arr),
            "henze_zirkler_mvn": henze_zirkler_mvn_test(sc_arr),
            "sampling_adequacy": kmo_and_bartlett(sc_df),
            "parallel_analysis_retention": {
                "observed_eigenvalues": obs_eigs.tolist(),
                "n_retain_gt_mean": int(np.sum(obs_eigs > pa_mean)),
                "n_retain_gt_p95": int(np.sum(obs_eigs > pa_p95)),
                "n_retain_kaiser_gt_1": int(np.sum(obs_eigs > 1.0)),
            },
            "ml_efa_1factor": fit_ml_efa_1f(r_mat, n=len(sc_df), cols=CORE4_COLS),
        }
        scale_diagnostics["scales"][sc_name] = sc_entry

    # Cross-scale PC1 rank comparisons
    pca_raw_unstd = fit_pca(x_raw, standardize=False)
    raw_unstd_pc1 = pca_raw_unstd["t"][:, 0].copy()
    if np.corrcoef(base_raw_pc1, raw_unstd_pc1)[0, 1] < 0:
        raw_unstd_pc1 = -raw_unstd_pc1

    pca_logit_unstd = fit_pca(df_laplace.to_numpy(dtype=float), standardize=False)
    logit_unstd_pc1 = pca_logit_unstd["t"][:, 0].copy()
    if np.corrcoef(base_logit_pc1, logit_unstd_pc1)[0, 1] < 0:
        logit_unstd_pc1 = -logit_unstd_pc1

    cross_scale_rank_comparisons = {
        "std_raw_pc1_vs_laplace_logit_pc1": compare_scores(base_raw_pc1, base_logit_pc1),
        "std_raw_pc1_vs_logit_eps005_pc1": compare_scores(
            base_raw_pc1, logit_scale_pc1_scores["logit_eps005"]
        ),
        "std_raw_pc1_vs_logit_eps01_pc1": compare_scores(
            base_raw_pc1, logit_scale_pc1_scores["logit_eps01"]
        ),
        "laplace_logit_pc1_vs_logit_eps005_pc1": compare_scores(
            base_logit_pc1, logit_scale_pc1_scores["logit_eps005"]
        ),
        "laplace_logit_pc1_vs_logit_eps01_pc1": compare_scores(
            base_logit_pc1, logit_scale_pc1_scores["logit_eps01"]
        ),
        "raw_unstd_pc1_vs_std_raw_pc1": compare_scores(raw_unstd_pc1, base_raw_pc1),
        "logit_unstd_pc1_vs_logit_std_pc1": compare_scores(logit_unstd_pc1, base_logit_pc1),
        "raw_pc1_vs_eci_matched": (
            compare_scores(
                base_raw_pc1[meta_main["eci"].notna().to_numpy()],
                meta_main.loc[meta_main["eci"].notna(), "eci"].to_numpy(dtype=float),
            )
            if meta_main["eci"].notna().sum() >= 3
            else {}
        ),
        "logit_pc1_vs_eci_matched": (
            compare_scores(
                base_logit_pc1[meta_main["eci"].notna().to_numpy()],
                meta_main.loc[meta_main["eci"].notna(), "eci"].to_numpy(dtype=float),
            )
            if meta_main["eci"].notna().sum() >= 3
            else {}
        ),
    }
    scale_diagnostics["cross_scale_rank_comparisons"] = cross_scale_rank_comparisons

    # Model-group cluster bootstrap (B=2000, seed=20261114)
    cluster_boot = model_group_cluster_bootstrap(
        x_raw=x_raw,
        x_logit=df_laplace.to_numpy(dtype=float),
        model_groups=meta_main["model_group"].to_numpy(),
        base_raw_pca=pca_main,
        base_logit_pca=pca_logit,
        n_boot=2000,
        seed=SEED_MAIN,
    )

    # -----------------------------------------------------------------------
    # BLOCK 3: Measurement-Error Propagation (M=1000)
    # -----------------------------------------------------------------------
    agg_ref = {
        "z_mean_vs_pc1": score_comparisons["z_mean_vs_pc1"],
        "raw_mean_vs_pc1": score_comparisons["raw_mean_vs_pc1"],
        "raw_unstd_pc1_vs_std_raw_pc1": cross_scale_rank_comparisons["raw_unstd_pc1_vs_std_raw_pc1"],
        "std_raw_pc1_vs_laplace_logit_pc1": cross_scale_rank_comparisons["std_raw_pc1_vs_laplace_logit_pc1"],
    }
    measurement_error = run_measurement_error_propagation(
        main_df=main_df,
        stderr_df=stderr_main,
        base_raw_pc1=base_raw_pc1,
        base_logit_pc1=base_logit_pc1,
        aggregation_comparisons=agg_ref,
        n_mc=1000,
        seed=SEED_NOISE,
    )

    # -----------------------------------------------------------------------
    # BLOCK 4: Outlier & Influence Diagnostics
    # -----------------------------------------------------------------------
    raw_t2q = compute_pca_t2_q(pca_main, main_df.index)
    logit_t2q = compute_pca_t2_q(pca_logit, main_df.index)

    drop3_names = [r["Model version"] for r in top_residual_cases]
    keep51_mask = ~main_df.index.isin(drop3_names)
    df_raw51 = main_df.loc[keep51_mask, CORE4_COLS]
    df_logit51 = df_laplace.loc[keep51_mask, CORE4_COLS]

    pca_raw51 = fit_pca(df_raw51.to_numpy(dtype=float), standardize=True)
    sc_raw51 = pca_raw51["t"][:, 0].copy()
    if np.corrcoef(base_raw_pc1[keep51_mask], sc_raw51)[0, 1] < 0:
        sc_raw51 = -sc_raw51
    proj_raw54 = ((x_raw - pca_raw51["mu"]) / pca_raw51["sd"]) @ pca_raw51["v"][:, 0]
    if np.corrcoef(base_raw_pc1, proj_raw54)[0, 1] < 0:
        proj_raw54 = -proj_raw54

    pca_logit51 = fit_pca(df_logit51.to_numpy(dtype=float), standardize=True)
    sc_logit51 = pca_logit51["t"][:, 0].copy()
    if np.corrcoef(base_logit_pc1[keep51_mask], sc_logit51)[0, 1] < 0:
        sc_logit51 = -sc_logit51
    proj_logit54 = (
        (df_laplace.to_numpy(dtype=float) - pca_logit51["mu"]) / pca_logit51["sd"]
    ) @ pca_logit51["v"][:, 0]
    if np.corrcoef(base_logit_pc1, proj_logit54)[0, 1] < 0:
        proj_logit54 = -proj_logit54

    drop_top3_refit = {
        "dropped_configs": drop3_names,
        "n_remaining": int(keep51_mask.sum()),
        "raw": {
            "pc1_ratio": float(pca_raw51["ev"][0] / pca_raw51["ev"].sum()),
            "pc2_ratio": float(pca_raw51["ev"][1] / pca_raw51["ev"].sum()),
            "delta_pc1_ratio": float(
                pca_raw51["ev"][0] / pca_raw51["ev"].sum()
                - pca_main["ev"][0] / pca_main["ev"].sum()
            ),
            "rank_vs_full54_on_51": compare_scores(base_raw_pc1[keep51_mask], sc_raw51),
            "rank_vs_full54_projected_54": compare_scores(base_raw_pc1, proj_raw54),
            "ml_efa_1factor": fit_ml_efa_1f(df_raw51.corr().to_numpy(), n=len(df_raw51), cols=CORE4_COLS),
        },
        "laplace_logit": {
            "pc1_ratio": float(pca_logit51["ev"][0] / pca_logit51["ev"].sum()),
            "pc2_ratio": float(pca_logit51["ev"][1] / pca_logit51["ev"].sum()),
            "delta_pc1_ratio": float(
                pca_logit51["ev"][0] / pca_logit51["ev"].sum()
                - pca_logit["ev"][0] / pca_logit["ev"].sum()
            ),
            "rank_vs_full54_on_51": compare_scores(base_logit_pc1[keep51_mask], sc_logit51),
            "rank_vs_full54_projected_54": compare_scores(base_logit_pc1, proj_logit54),
            "ml_efa_1factor": fit_ml_efa_1f(
                df_logit51.corr().to_numpy(), n=len(df_logit51), cols=CORE4_COLS
            ),
        },
    }

    ols_diagnostics = {
        "raw": compute_ols_diagnostics(main_df[CORE4_COLS], is_proportion=True),
        "laplace_logit": compute_ols_diagnostics(df_laplace, is_proportion=False),
    }

    outlier_influence = {
        "pca_t2_q_raw": raw_t2q["summary"],
        "pca_t2_q_laplace_logit": logit_t2q["summary"],
        "drop_top3_refit": drop_top3_refit,
        "ols_diagnostics": ols_diagnostics,
    }

    # -----------------------------------------------------------------------
    # BLOCK 5 (continued): Paired Fold-Level Significance Tests
    # -----------------------------------------------------------------------
    sig_pairs = [
        ("Logit_PCA1_inv", "Linear_PCA1"),
        ("Logit_PCA1_sigmoid", "Linear_PCA1"),
        ("Logit_PCA1_inv", "Linear_OLS"),
        ("Logit_PCA1_sigmoid", "Linear_OLS"),
        ("Logit_OLS_inv", "Linear_OLS"),
        ("Logit_OLS_sigmoid", "Linear_OLS"),
        ("Logit_Ridge_inv", "Linear_OLS"),
        ("Logit_Ridge_sigmoid", "Linear_OLS"),
        ("Logit_Ridge_inv", "Linear_Ridge"),
        ("Logit_PCA1_inv", "Logit_PCA2_inv"),
        ("Logit_PCA1_sigmoid", "Logit_PCA2_sigmoid"),
        ("Logit_Ridge_inv", "Logit_PCA1_inv"),
        ("Logit_PLS1_inv", "Linear_PLS1"),
    ]
    cv_group_sig = paired_fold_significance(cv_group_df, sig_pairs, n_boot=10000, seed=SEED_CV_BOOT)
    cv_org_sig = paired_fold_significance(cv_org_df, sig_pairs, n_boot=10000, seed=SEED_CV_BOOT + 1)

    # -----------------------------------------------------------------------
    # Export CSVs: core4_scores_residuals.csv & core4_masked_cv_all.csv
    # -----------------------------------------------------------------------
    ez_logit = pca_logit["z"] - pca_logit["t"][:, :1] @ pca_logit["v"][:, :1].T
    scores_out = models_df.copy()
    scores_out["raw_t2_k1"] = raw_t2q["per_obs"]["t2_k1"]
    scores_out["raw_t2_k2"] = raw_t2q["per_obs"]["t2_k2"]
    scores_out["raw_q_k1"] = raw_t2q["per_obs"]["q_k1"]
    scores_out["raw_q_k2"] = raw_t2q["per_obs"]["q_k2"]

    scores_out["logit_pc1"] = pca_logit["t"][:, 0]
    scores_out["logit_pc2"] = pca_logit["t"][:, 1]
    scores_out["logit_pc1_rank"] = scores_out["logit_pc1"].rank(ascending=False, method="average")
    scores_out["logit_pc2_rank"] = scores_out["logit_pc2"].rank(ascending=False, method="average")
    for j, col in enumerate(CORE4_COLS):
        scores_out[f"{col}_logit"] = df_laplace[col].to_numpy()
        scores_out[f"{col}_logit_residual_z"] = ez_logit[:, j]
    scores_out["logit_residual_norm"] = np.linalg.norm(ez_logit, axis=1)
    scores_out["logit_t2_k1"] = logit_t2q["per_obs"]["t2_k1"]
    scores_out["logit_t2_k2"] = logit_t2q["per_obs"]["t2_k2"]
    scores_out["logit_q_k1"] = logit_t2q["per_obs"]["q_k1"]
    scores_out["logit_q_k2"] = logit_t2q["per_obs"]["q_k2"]

    for meta_col in ("model_group", "organization", "country_group", "open_status", "date", "eci"):
        scores_out[meta_col] = meta_main[meta_col]

    scores_out.index.name = "Model version"
    scores_csv_path = out_dir / "core4_scores_residuals.csv"
    scores_out.to_csv(scores_csv_path)

    cv_all_df = pd.concat([cv_group_df, cv_org_df], ignore_index=True)
    cv_csv_path = out_dir / "core4_masked_cv_all.csv"
    cv_all_df.to_csv(cv_csv_path, index=False)

    # -----------------------------------------------------------------------
    # Export Master JSON: results/module1_core4_scale_cv.json
    # -----------------------------------------------------------------------
    full_result = {
        "metadata": {
            "source_url": SOURCE_URL,
            "snapshot_date": SNAPSHOT_DATE,
            "source_sha256": sha256_digest,
            "environment": log_environment(),
            "core4_cols": CORE4_COLS,
            "core4_labels_en": CORE4_LABELS_EN,
            "core4_labels_zh": CORE4_LABELS_ZH,
            "core4_items": CORE4_ITEMS,
            "main_n": int(len(main_df)),
            "main_groups": int(meta_main["model_group"].nunique()),
            "multi_config_groups": multi_config_groups,
            "organizations": {k: int(v) for k, v in meta_main["organization"].value_counts().items()},
            "country_groups": {k: int(v) for k, v in meta_main["country_group"].value_counts().items()},
            "open_status": {k: int(v) for k, v in meta_main["open_status"].value_counts().items()},
            "eci_matched_n": int(meta_main["eci"].notna().sum()),
            "all4_n": int(core4["all4_n"]),
            "recent_n": int(len(recent_df)),
            "flagged": list(core4["flagged"]),
            "coverage_recent_union": int(len(core4["coverage_df"])),
            "run_dates": core4["run_dates"],
        },
        "parity_verification": parity_report,
        "baseline_reproduction": {
            "panels": panels,
            "score_comparisons": score_comparisons,
            "sensitivity": sensitivity,
            "organization_sensitivity": organization_sensitivity,
            "top_residual_cases": top_residual_cases,
            "cv_group_linear4": base_cv_group,
            "cv_group_linear4_per_task": base_cv_group_per,
            "cv_organization_linear4": base_cv_org,
            "cv_organization_linear4_per_task": base_cv_org_per,
            "cv_max_gram_condition": cv_max_gram_cond,
        },
        "scale_diagnostics": scale_diagnostics,
        "cluster_bootstrap": cluster_boot,
        "measurement_error": measurement_error,
        "outlier_influence": outlier_influence,
        "grouped_masked_cv": {
            "note_inverse_modes": (
                "inv_unclipped = exact algebraic inverse (sigma(y_hat)*(N_j+1)-0.5)/N_j without "
                "clipping (honest unclipped out-of-[0,1] audit); pure_sigmoid = sigma(y_hat) "
                "strictly inside (0,1) with mathematically guaranteed 0 boundary violations; "
                "inv_clipped = inv_laplace_logit clipped to [0,1]. All NMSE values use the "
                "training-fold RAW-scale SD in the denominator for apples-to-apples comparison."
            ),
            "model_group_lomo": {
                "n_folds": int(meta_main["model_group"].nunique()),
                "n_cells_per_method": int(len(main_df) * len(CORE4_COLS)),
                "overall": cv_group_overall,
                "per_task": cv_group_per_task,
                "paired_significance": cv_group_sig,
            },
            "organization_loo": {
                "n_folds": int(meta_main["organization"].nunique()),
                "n_cells_per_method": int(len(main_df) * len(CORE4_COLS)),
                "overall": cv_org_overall,
                "per_task": cv_org_per_task,
                "paired_significance": cv_org_sig,
            },
        },
        "output_files": {
            "json": (out_dir / "module1_core4_scale_cv.json").relative_to(ROOT).as_posix(),
            "scores_residuals_csv": scores_csv_path.relative_to(ROOT).as_posix(),
            "masked_cv_all_csv": cv_csv_path.relative_to(ROOT).as_posix(),
        },
    }

    json_path = out_dir / "module1_core4_scale_cv.json"
    json_path.write_text(
        json.dumps(full_result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # Concise stdout verification summary
    print("=" * 76)
    print("MODULE 1 (Core-4 Scale Diagnostics & Leak-Free CV) COMPLETED SUCCESSFULLY")
    print("=" * 76)
    print(
        f"[1] Parity Check: PASSED ({parity_report['n_checks']} checks, "
        f"overall max abs diff = {parity_report['overall_max_abs_diff']:.3e} "
        f"at {parity_report['worst_key']})"
    )
    print("\n[2] Scale Diagnostics (MVN, KMO, Bartlett, 1-Factor ML-EFA):")
    for sc_name in ("raw", "laplace_logit", "logit_eps005", "logit_eps01"):
        sc = scale_diagnostics["scales"][sc_name]
        efa = sc["ml_efa_1factor"]
        md = sc["mardia_mvn"]
        hz = sc["henze_zirkler_mvn"]
        kmo = sc["sampling_adequacy"]
        print(
            f"  - {sc_name:14s}: PC1={sc['pca_standardized']['ratios'][0]*100:5.2f}%, "
            f"MardiaSkew p={md['skew_p_small']:.4g}, MardiaKurt p={md['kurt_p_asymp']:.4g}, "
            f"HZ={hz['hz_stat']:.3f} (p={hz['p_value']:.4g}), KMO={kmo['kmo_overall']:.3f}, "
            f"EFA chi2={efa['chi2_bartlett']:.3f} (p={efa['p_bartlett']:.4g}), "
            f"TLI={efa['tli']:.3f}, RMSEA={efa['rmsea']:.3f}, SRMR={efa['srmr']:.4f}"
        )

    print("\n[3] Measurement-Error Propagation (M=1000, missing stderr=0):")
    for sc_key in ("raw_pca", "laplace_logit_pca"):
        me = measurement_error[sc_key]
        print(
            f"  - {sc_key:18s}: PC1={me['pc1_ratio']['mean']*100:.2f}% "
            f"[{me['pc1_ratio']['p2_5']*100:.2f}%, {me['pc1_ratio']['p97_5']*100:.2f}%], "
            f"rho={me['spearman']['median']:.4f} [{me['spearman']['p2_5']:.4f}, {me['spearman']['p97_5']:.4f}], "
            f"discordant={me['strict_discordant_pairs']['median']:.1f} "
            f"[{me['strict_discordant_pairs']['p2_5']:.0f}, {me['strict_discordant_pairs']['p97_5']:.0f}], "
            f"max_shift={me['max_rank_shift']['median']:.1f}"
        )

    print("\n[4] Drop Top-3 Residuals Refit (n=51):")
    print(
        f"  - Raw PC1: {drop_top3_refit['raw']['pc1_ratio']*100:.2f}% "
        f"(rho_51={drop_top3_refit['raw']['rank_vs_full54_on_51']['spearman']:.5f}), "
        f"Logit PC1: {drop_top3_refit['laplace_logit']['pc1_ratio']*100:.2f}% "
        f"(rho_51={drop_top3_refit['laplace_logit']['rank_vs_full54_on_51']['spearman']:.5f})"
    )

    print("\n[5] Leak-Free Grouped Masked CV (Overall RMSE pp & outside_[0,1]):")
    for label, rows in (("LOMO-52", cv_group_overall), ("LOO-Org-11", cv_org_overall)):
        print(f"  [{label}]")
        key_methods = [
            "Linear_Mean", "Linear_PCA1", "Linear_PCA2", "Linear_OLS", "Linear_Ridge", "Linear_PLS1", "Linear_PLS2",
            "Logit_Mean_inv", "Logit_PCA1_inv", "Logit_PCA2_inv", "Logit_OLS_inv", "Logit_Ridge_inv", "Logit_PLS1_inv", "Logit_PLS2_inv",
            "Logit_PCA1_sigmoid", "Logit_PCA2_sigmoid", "Logit_OLS_sigmoid", "Logit_Ridge_sigmoid",
            "LogitEps005_PCA1_inv", "LogitEps005_OLS_inv", "LogitEps01_PCA1_inv", "LogitEps01_OLS_inv",
        ]
        rmap = {r["method_id"]: r for r in rows}
        for mid in key_methods:
            r = rmap[mid]
            print(
                f"    {mid:24s}: RMSE={r['rmse_pp']:6.3f} pp, MAE={r['mae_pp']:6.3f} pp, "
                f"NMSE={r['normalized_mse']:.4f}, out01={r['outside_01']:2d} "
                f"[{r['min_pred']:.4f}, {r['max_pred']:.4f}]"
            )

    print(f"\nSaved: {json_path}")
    print(f"Saved: {scores_csv_path}")
    print(f"Saved: {cv_csv_path}")


if __name__ == "__main__":
    main()
