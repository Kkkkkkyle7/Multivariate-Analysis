"""Module 3: MDS, Three-Layer Clustering, MANOVA/PERMANOVA, and Discriminant Analysis.

Public Data Source:
    Epoch AI Capabilities & Benchmarking Hub (frozen snapshot 2026-11-14)
    Download URL: https://epoch.ai/data/benchmark_data.zip
    Local Frozen Archive: data/Epoch_benchmark_data_20261114.zip

Implements three core multivariate analysis blocks:
    1. Classical & Non-metric SMACOF MDS, Three-Layer Clustering Tendency (Hopkins
       on Level vs PC1-Residual vs ECI-Residual spaces), Ward Hierarchical Clustering
       (Cophenetic r, Silhouette, CH, DB, Tibshirani Gap 1-SE), GMM (BIC & ICL grid),
       Bootstrap Cluster Stability (200 resamples ARI & Hennig Jaccard), Cross-Method
       Agreement, Z-Score Cluster Profiling, and Correspondence Analysis (CA).
    2. Multivariate Group Inference & Confounding Decomposition across Core-4 (n=54
       and deduplicated n=52, Raw & Logit), Internal-6 (n=97 EM & n=57 CC), and
       Broad-10 (n=83 EM): Box's M, Hotelling's T^2 / MANOVA (Pillai, Wilks,
       Lawley-Hotelling, Roy) + Two-Way MANOVA (Country + Accessibility), PERMANOVA,
       PERMDISP, exact organization-level permutation sensitivity checks, and
       univariate post-hoc tests with Benjamini-Hochberg FDR q-values.
    3. Strict Leave-One-Model-Group-Out (LOMO) Cross-Validated Discriminant Analysis
       (LDA, QDA, Friedman's RDA grid, L2 Logistic Regression standard & balanced)
       with fold-internal MVN-EM imputation and scaling, plus canonical discriminant
       weights and structure correlations, and 70/30 stratified holdout validation
       for discovered capability tiers.
"""

from __future__ import annotations

import itertools
import json
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, stats
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import MDS
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    roc_auc_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

import common_data as cd

ROOT = cd.ROOT
RESULTS_DIR = ROOT / "results"
SEED = 20261114


# ---------------------------------------------------------------------------
# General Helpers & Serialization
# ---------------------------------------------------------------------------

def add_ecosystem_column(meta: pd.DataFrame) -> pd.DataFrame:
    """Ensure consistent ecosystem label matching common_data.load_group_metadata."""
    df = meta.copy()
    if "ecosystem" in df.columns:
        return df

    def _tier(row: pd.Series) -> str:
        c, o = row["country_group"], row["open_status"]
        if c == "USA" and o == "Closed":
            return "US-Closed"
        if c == "China" and o == "Closed":
            return "China-Closed"
        if c == "China" and o == "Open":
            return "China-Open"
        if c == "USA" and o == "Open":
            return "US-Open"
        return "Other"

    df["ecosystem"] = df.apply(_tier, axis=1)
    return df


def zscore_df(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize DataFrame columns to zero mean and unit sample SD (ddof=1)."""
    X = df.to_numpy(dtype=float)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0, ddof=1)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd, mu, sd


def to_json_safe(obj: object, path: str = "root") -> object:
    """Recursively convert numpy/pandas objects to strict JSON-safe primitives."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float at {path}: {val}")
        return val
    if isinstance(obj, np.ndarray):
        return [to_json_safe(v, f"{path}[{i}]") for i, v in enumerate(obj.tolist())]
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    return obj


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg step-up FDR q-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1, dtype=float)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out


def relabel_by_capability(
    labels: np.ndarray,
    Z: np.ndarray,
    mode: str = "mean_z",
) -> np.ndarray:
    """Relabel cluster IDs deterministically as 1..K.

    mode='mean_z': descending mean Z-score across all features (Tier 1 = highest).
    mode='size_then_pc1': descending cluster size, breaking ties by mean PC1 score.
    """
    uniq = np.unique(labels)
    if mode == "mean_z":
        score_vec = np.mean(Z, axis=1)
        order = sorted(uniq, key=lambda c: -float(np.mean(score_vec[labels == c])))
    else:
        _, _, vt = np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)
        pc1 = (Z - Z.mean(axis=0)) @ vt[0]
        if pc1[np.argmax(np.abs(pc1))] < 0:
            pc1 = -pc1
        order = sorted(
            uniq,
            key=lambda c: (-int(np.sum(labels == c)), -float(np.mean(pc1[labels == c]))),
        )
    mapping = {old: idx + 1 for idx, old in enumerate(order)}
    return np.array([mapping[v] for v in labels], dtype=int)


def compute_pc1_residual(Z: np.ndarray) -> Dict[str, object]:
    """Compute PC1 projection and exact orthogonal PC1-residualized coordinates."""
    Zc = Z - np.mean(Z, axis=0)
    u, s, vt = np.linalg.svd(Zc, full_matrices=False)
    v1 = vt[0].copy()
    # Deterministic orientation: align v1 positively with average Z-score direction
    if np.sum(v1) < 0:
        v1 = -v1
        u[:, 0] = -u[:, 0]
    pc1_scores = Zc @ v1
    E_full = Zc - np.outer(pc1_scores, v1)  # n x p, rank p-1
    V_orth = vt[1:].T  # p x (p-1) orthonormal basis of orthogonal complement
    E_orth = Zc @ V_orth  # n x (p-1) isometric intrinsic coordinates
    eigvals = (s ** 2) / (len(Z) - 1)
    pc1_var_ratio = float(eigvals[0] / np.sum(eigvals))
    return {
        "v1": v1,
        "pc1_scores": pc1_scores,
        "pc2_scores": (Zc @ vt[1]) if Z.shape[1] >= 2 else np.zeros(len(Z)),
        "pc1_var_ratio": pc1_var_ratio,
        "E_full": E_full,
        "E_orth": E_orth,
    }


# ---------------------------------------------------------------------------
# Block 1: MDS, Hopkins, Ward + Gap, GMM (BIC/ICL), Stability, Profiling & CA
# ---------------------------------------------------------------------------

def classical_torgerson_mds(Z: np.ndarray) -> Dict[str, object]:
    """Exact Classical Torgerson MDS on pairwise Euclidean distances."""
    n = Z.shape[0]
    D = squareform(pdist(Z, metric="euclidean"))
    D2 = D ** 2
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * (H @ D2 @ H)
    B = 0.5 * (B + B.T)
    eigvals, eigvecs = linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    pos_mask = eigvals > 1e-10
    pos_sum = float(np.sum(eigvals[pos_mask]))
    lam1, lam2 = float(max(eigvals[0], 0.0)), float(max(eigvals[1], 0.0))
    coords = np.column_stack(
        [np.sqrt(lam1) * eigvecs[:, 0], np.sqrt(lam2) * eigvecs[:, 1]]
    )
    # Deterministic orientation: Dim1 aligns positively with mean Z-score
    mean_z = np.mean(Z, axis=1)
    if np.std(mean_z) > 1e-10 and np.corrcoef(coords[:, 0], mean_z)[0, 1] < 0:
        coords[:, 0] = -coords[:, 0]
    elif coords[np.argmax(np.abs(coords[:, 0])), 0] < 0:
        coords[:, 0] = -coords[:, 0]
    if coords[np.argmax(np.abs(coords[:, 1])), 1] < 0:
        coords[:, 1] = -coords[:, 1]

    d_orig = pdist(Z, metric="euclidean")
    d_cmd = pdist(coords, metric="euclidean")
    shepard_r2_lin = float(np.corrcoef(d_orig, d_cmd)[0, 1] ** 2)

    return {
        "coords": coords,
        "eigval_1": lam1,
        "eigval_2": lam2,
        "var_ratio_dim1": float(lam1 / pos_sum),
        "var_ratio_dim2": float(lam2 / pos_sum),
        "var_ratio_2d": float((lam1 + lam2) / pos_sum),
        "shepard_linear_r2": shepard_r2_lin,
    }


def kruskal_stress1_and_shepard(
    d_orig: np.ndarray,
    d_emb: np.ndarray,
) -> Dict[str, float]:
    """Compute exact Kruskal Stress-1 and Shepard R^2 via isotonic regression."""
    iso = IsotonicRegression(increasing=True)
    d_hat = iso.fit_transform(d_orig, d_emb)
    ss_resid = float(np.sum((d_emb - d_hat) ** 2))
    ss_norm = float(np.sum(d_emb ** 2))
    ss_tot = float(np.sum((d_emb - np.mean(d_emb)) ** 2))
    stress1 = float(np.sqrt(ss_resid / max(ss_norm, 1e-15)))
    shepard_mono_r2 = float(1.0 - ss_resid / max(ss_tot, 1e-15))
    shepard_nonmetric_r2 = float(1.0 - stress1 ** 2)
    shepard_linear_r2 = float(np.corrcoef(d_orig, d_emb)[0, 1] ** 2)
    spearman_rho = float(stats.spearmanr(d_orig, d_emb).statistic)
    return {
        "kruskal_stress1": stress1,
        "shepard_monotone_r2": shepard_mono_r2,
        "shepard_1_minus_stress2": shepard_nonmetric_r2,
        "shepard_linear_r2": shepard_linear_r2,
        "shepard_spearman_rho": spearman_rho,
    }


def nonmetric_smacof_mds(
    Z: np.ndarray,
    cmd_coords: np.ndarray,
    seed: int = SEED,
) -> Dict[str, object]:
    """Fit non-metric SMACOF MDS (best of classical init & 20 random inits)."""
    d_orig = pdist(Z, metric="euclidean")
    best_emb = None
    best_metrics = None
    best_init_type = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Candidate 1: classical MDS initialization
        mds_cls = MDS(
            n_components=2,
            metric_mds=False,
            metric="euclidean",
            init="classical_mds",
            n_init=1,
            max_iter=1000,
            eps=1e-7,
            normalized_stress=True,
            random_state=seed,
        )
        emb_cls = mds_cls.fit_transform(Z)
        met_cls = kruskal_stress1_and_shepard(d_orig, pdist(emb_cls, metric="euclidean"))
        best_emb = emb_cls
        best_metrics = met_cls
        best_init_type = "classical_mds"

        # Candidate 2: 20 random initializations
        mds_rnd = MDS(
            n_components=2,
            metric_mds=False,
            metric="euclidean",
            init="random",
            n_init=20,
            max_iter=1000,
            eps=1e-7,
            normalized_stress=True,
            random_state=seed + 17,
        )
        emb_rnd = mds_rnd.fit_transform(Z)
        met_rnd = kruskal_stress1_and_shepard(d_orig, pdist(emb_rnd, metric="euclidean"))
        if met_rnd["kruskal_stress1"] < best_metrics["kruskal_stress1"]:
            best_emb = emb_rnd
            best_metrics = met_rnd
            best_init_type = "random_20"

    # Orthogonal Procrustes alignment to Classical MDS (strictly distance-preserving)
    emb_c = best_emb - np.mean(best_emb, axis=0)
    cmd_c = cmd_coords - np.mean(cmd_coords, axis=0)
    R_orth, _ = linalg.orthogonal_procrustes(emb_c, cmd_c)
    emb_aligned = emb_c @ R_orth

    return {
        "coords": emb_aligned,
        "best_init": best_init_type,
        **best_metrics,
    }


def _hopkins_single(
    X: np.ndarray,
    m: int,
    rng: np.random.Generator,
    pca_box: bool = False,
) -> float:
    """Compute a single Hopkins statistic H in [0, 1] (0.5=uniform, >0.7=clustered)."""
    n, d = X.shape
    if pca_box:
        Xc = X - np.mean(X, axis=0)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        X_use = Xc @ vt.T
    else:
        X_use = X

    lo = np.min(X_use, axis=0)
    hi = np.max(X_use, axis=0)
    U_pts = rng.uniform(lo, hi, size=(m, d))
    idx = rng.choice(n, size=m, replace=False)
    W_pts = X_use[idx]

    # Nearest neighbor distance from uniform points to data
    d_u = np.min(cdist(U_pts, X_use, metric="euclidean"), axis=1)
    # Nearest neighbor distance from sampled data points to OTHER data points
    D_w = cdist(W_pts, X_use, metric="euclidean")
    for row_i, orig_i in enumerate(idx):
        D_w[row_i, orig_i] = np.inf
    d_w = np.min(D_w, axis=1)

    denom = float(np.sum(d_u) + np.sum(d_w))
    return float(np.sum(d_u) / denom) if denom > 0 else 0.5


def hopkins_analysis(
    X: np.ndarray,
    n_seeds: int = 100,
    seed: int = SEED,
) -> Dict[str, object]:
    """Compute Hopkins clustering tendency across 100 seeds (axis-box, PCA-box, MVN null)."""
    n, d = X.shape
    m = max(5, min(int(round(0.2 * n)), n - 2))
    h_axis = np.empty(n_seeds, dtype=float)
    h_pca = np.empty(n_seeds, dtype=float)
    h_mvn_axis = np.empty(n_seeds, dtype=float)
    h_mvn_pca = np.empty(n_seeds, dtype=float)

    mu = np.mean(X, axis=0)
    cov = np.cov(X, rowvar=False, ddof=1)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov = 0.5 * (cov + cov.T) + 1e-8 * np.eye(d)

    for s in range(n_seeds):
        rng = np.random.default_rng(seed + s * 101)
        h_axis[s] = _hopkins_single(X, m, rng, pca_box=False)
        h_pca[s] = _hopkins_single(X, m, rng, pca_box=True)
        X_null = rng.multivariate_normal(mu, cov, size=n)
        h_mvn_axis[s] = _hopkins_single(X_null, m, rng, pca_box=False)
        h_mvn_pca[s] = _hopkins_single(X_null, m, rng, pca_box=True)

    return {
        "n": int(n),
        "intrinsic_dim": int(d),
        "sample_m": int(m),
        "n_seeds": int(n_seeds),
        "axis_box_mean": float(np.mean(h_axis)),
        "axis_box_sd": float(np.std(h_axis, ddof=1)),
        "pca_box_mean": float(np.mean(h_pca)),
        "pca_box_sd": float(np.std(h_pca, ddof=1)),
        "mvn_null_axis_mean": float(np.mean(h_mvn_axis)),
        "mvn_null_axis_sd": float(np.std(h_mvn_axis, ddof=1)),
        "mvn_null_pca_mean": float(np.mean(h_mvn_pca)),
        "mvn_null_pca_sd": float(np.std(h_mvn_pca, ddof=1)),
        "excess_over_mvn_pca": float(np.mean(h_pca) - np.mean(h_mvn_pca)),
    }


def _within_cluster_ss(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute total within-cluster squared Euclidean dispersion W_K."""
    total = 0.0
    for c in np.unique(labels):
        pts = X[labels == c]
        centroid = np.mean(pts, axis=0)
        total += float(np.sum((pts - centroid) ** 2))
    return total


def gap_statistic_ward(
    Z: np.ndarray,
    k_range: Sequence[int] = (1, 2, 3, 4, 5, 6),
    n_refs: int = 50,
    seed: int = SEED,
) -> Dict[str, object]:
    """Tibshirani et al. (2001) Gap Statistic using PCA-box uniform references & Ward."""
    n, p = Z.shape
    Zc = Z - np.mean(Z, axis=0)
    _, _, vt = np.linalg.svd(Zc, full_matrices=False)
    Z_pca = Zc @ vt.T
    lo_pca = np.min(Z_pca, axis=0)
    hi_pca = np.max(Z_pca, axis=0)

    # Observed log(W_K)
    link_obs = linkage(Z, method="ward", metric="euclidean")
    log_w_obs = {}
    for k in k_range:
        if k == 1:
            labels = np.ones(n, dtype=int)
        else:
            labels = fcluster(link_obs, t=k, criterion="maxclust")
        log_w_obs[k] = float(np.log(max(_within_cluster_ss(Z, labels), 1e-15)))

    # Reference log(W*_Kb) over PCA-aligned bounding box (Tibshirani method b)
    rng = np.random.default_rng(seed + 777)
    ref_log_w = {k: np.empty(n_refs, dtype=float) for k in k_range}
    for b in range(n_refs):
        U_pca = rng.uniform(lo_pca, hi_pca, size=(n, p))
        U_ref = U_pca @ vt
        link_ref = linkage(U_ref, method="ward", metric="euclidean")
        for k in k_range:
            if k == 1:
                lab_ref = np.ones(n, dtype=int)
            else:
                lab_ref = fcluster(link_ref, t=k, criterion="maxclust")
            ref_log_w[k][b] = float(
                np.log(max(_within_cluster_ss(U_ref, lab_ref), 1e-15))
            )

    gap_rows = []
    gaps = {}
    sks = {}
    for k in k_range:
        e_log_w = float(np.mean(ref_log_w[k]))
        sd_k = float(np.std(ref_log_w[k], ddof=0))
        s_k = float(sd_k * np.sqrt(1.0 + 1.0 / n_refs))
        gap_k = float(e_log_w - log_w_obs[k])
        gaps[k] = gap_k
        sks[k] = s_k
        gap_rows.append(
            {
                "k": int(k),
                "log_w_obs": log_w_obs[k],
                "e_log_w_ref": e_log_w,
                "gap": gap_k,
                "s_k": s_k,
            }
        )

    # 1-SE rule: smallest k where Gap(k) >= Gap(k+1) - s_{k+1}
    ks_sorted = sorted(k_range)
    k_1se = ks_sorted[-1]
    for idx in range(len(ks_sorted) - 1):
        k_cur, k_nxt = ks_sorted[idx], ks_sorted[idx + 1]
        if gaps[k_cur] >= gaps[k_nxt] - sks[k_nxt]:
            k_1se = k_cur
            break
    k_max = int(max(ks_sorted, key=lambda k: gaps[k]))
    k_1se_ge2 = ks_sorted[-1]
    for idx in range(1, len(ks_sorted) - 1):
        k_cur, k_nxt = ks_sorted[idx], ks_sorted[idx + 1]
        if gaps[k_cur] >= gaps[k_nxt] - sks[k_nxt]:
            k_1se_ge2 = k_cur
            break

    return {
        "n_refs": int(n_refs),
        "reference_box": "pca_aligned_uniform",
        "by_k": gap_rows,
        "best_k_1se": int(k_1se),
        "best_k_1se_ge2": int(k_1se_ge2),
        "best_k_max": int(k_max),
    }


def ward_clustering_suite(
    Z: np.ndarray,
    relabel_mode: str = "mean_z",
    seed: int = SEED,
) -> Dict[str, object]:
    """Run Ward hierarchical clustering for K=2..6 with validity & Gap metrics."""
    link = linkage(Z, method="ward", metric="euclidean")
    coph_r, _ = cophenet(link, pdist(Z, metric="euclidean"))
    gap_res = gap_statistic_ward(Z, k_range=range(1, 7), n_refs=50, seed=seed)

    by_k = []
    labels_map: Dict[int, np.ndarray] = {}
    for k in range(2, 7):
        raw_lab = fcluster(link, t=k, criterion="maxclust")
        lab = relabel_by_capability(raw_lab, Z, mode=relabel_mode)
        labels_map[k] = lab
        sil = float(silhouette_score(Z, lab))
        ch = float(calinski_harabasz_score(Z, lab))
        db = float(davies_bouldin_score(Z, lab))
        sizes = [int(np.sum(lab == c)) for c in range(1, k + 1)]
        by_k.append(
            {
                "k": int(k),
                "silhouette": sil,
                "calinski_harabasz": ch,
                "davies_bouldin": db,
                "within_ss": _within_cluster_ss(Z, lab),
                "cluster_sizes": sizes,
                "min_cluster_size": int(min(sizes)),
            }
        )

    best_sil_k = int(max(by_k, key=lambda r: r["silhouette"])["k"])
    best_ch_k = int(max(by_k, key=lambda r: r["calinski_harabasz"])["k"])
    best_db_k = int(min(by_k, key=lambda r: r["davies_bouldin"])["k"])

    return {
        "cophenetic_r": float(coph_r),
        "by_k": by_k,
        "gap": gap_res,
        "best_k_silhouette": best_sil_k,
        "best_k_ch": best_ch_k,
        "best_k_db": best_db_k,
        "labels_map": labels_map,
    }


def gmm_grid_suite(
    Z: np.ndarray,
    relabel_mode: str = "mean_z",
    seed: int = SEED,
    reg_covar: float = 1e-2,
    min_nondeg_size: int = 3,
) -> Dict[str, object]:
    """Fit GMM across covariance_types x K=1..6 computing BIC and ICL (lower-is-better).

    Uses reg_covar=1e-2 on unit-variance Z-scores to prevent point-mass singleton
    likelihood singularities, and reports both non-degenerate (min cluster size >= 3
    for K >= 2) and unconstrained grid optima transparently.
    """
    cov_types = ["spherical", "diag", "tied", "full"]
    rows = []
    fitted: Dict[Tuple[str, int], Tuple[GaussianMixture, np.ndarray, np.ndarray]] = {}

    for cov in cov_types:
        for k in range(1, 7):
            gm = GaussianMixture(
                n_components=k,
                covariance_type=cov,
                n_init=20,
                reg_covar=reg_covar,
                max_iter=500,
                random_state=seed,
            )
            gm.fit(Z)
            bic_val = float(gm.bic(Z))
            aic_val = float(gm.aic(Z))
            logl = float(gm.score(Z) * len(Z))
            resp = gm.predict_proba(Z)
            # Shannon entropy H(Gamma) = -sum_{i,k} gamma_{ik} ln(gamma_{ik}) >= 0
            entropy = float(-np.sum(resp * np.log(np.clip(resp, 1e-15, 1.0))))
            # Lower-is-better ICL = BIC_lower + 2 * H(Gamma)
            icl_val = float(bic_val + 2.0 * entropy)
            raw_lab = gm.predict(Z)
            lab = (
                np.ones(len(Z), dtype=int)
                if k == 1
                else relabel_by_capability(raw_lab, Z, mode=relabel_mode)
            )
            sil = (
                float(silhouette_score(Z, lab))
                if (k >= 2 and len(np.unique(lab)) >= 2)
                else None
            )
            sizes = [int(np.sum(lab == c)) for c in sorted(np.unique(lab))]
            nondeg = (k == 1) or (len(sizes) == k and min(sizes) >= min_nondeg_size)
            row = {
                "covariance_type": cov,
                "k": int(k),
                "n_active_components": int(len(sizes)),
                "non_degenerate": bool(nondeg),
                "log_likelihood": logl,
                "aic_lower": aic_val,
                "bic_lower": bic_val,
                "entropy": entropy,
                "icl_lower": icl_val,
                "mean_max_posterior": float(np.mean(np.max(resp, axis=1))),
                "silhouette": sil,
                "cluster_sizes": sizes,
                "converged": bool(gm.converged_),
            }
            rows.append(row)
            fitted[(cov, k)] = (gm, lab, resp)

    rows_clean = [r for r in rows if r["non_degenerate"]]
    rows_clean_ge2 = [r for r in rows_clean if r["k"] >= 2]
    rows_ge2 = [r for r in rows if r["k"] >= 2 and r["n_active_components"] >= 2]

    best_bic = min(rows_clean, key=lambda r: r["bic_lower"])
    best_icl = min(rows_clean, key=lambda r: r["icl_lower"])
    best_bic_ge2 = (
        min(rows_clean_ge2, key=lambda r: r["bic_lower"])
        if rows_clean_ge2
        else min(rows_ge2, key=lambda r: r["bic_lower"])
    )
    best_icl_ge2 = (
        min(rows_clean_ge2, key=lambda r: r["icl_lower"])
        if rows_clean_ge2
        else min(rows_ge2, key=lambda r: r["icl_lower"])
    )
    best_bic_unconstrained = min(rows, key=lambda r: r["bic_lower"])
    best_icl_unconstrained = min(rows, key=lambda r: r["icl_lower"])

    return {
        "criterion_convention": "lower_is_better: BIC = -2*logL + nu*log(n); ICL = BIC + 2*H(Gamma), H(Gamma) = -sum_{i,k} gamma_ik*ln(gamma_ik) >= 0",
        "reg_covar": float(reg_covar),
        "min_nondeg_cluster_size": int(min_nondeg_size),
        "grid": rows,
        "best_bic": best_bic,
        "best_icl": best_icl,
        "best_bic_ge2": best_bic_ge2,
        "best_icl_ge2": best_icl_ge2,
        "best_bic_unconstrained": best_bic_unconstrained,
        "best_icl_unconstrained": best_icl_unconstrained,
        "fitted": fitted,
    }


def bootstrap_cluster_stability(
    Z: np.ndarray,
    orig_labels: np.ndarray,
    method: str,
    k: int,
    cov_type: str = "diag",
    n_boot: int = 200,
    seed: int = SEED,
) -> Dict[str, object]:
    """Hennig (2007) bootstrap cluster stability: mean ARI and per-cluster Jaccard."""
    n = Z.shape[0]
    rng = np.random.default_rng(seed + 404)
    uniq_orig = sorted(np.unique(orig_labels))
    aris = []
    jaccards = {int(c): [] for c in uniq_orig}

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        Zb = Z[idx]
        if method == "ward":
            link_b = linkage(Zb, method="ward", metric="euclidean")
            lab_b = fcluster(link_b, t=k, criterion="maxclust")
        elif method == "gmm":
            gm_b = GaussianMixture(
                n_components=k,
                covariance_type=cov_type,
                n_init=5,
                reg_covar=1e-2,
                max_iter=300,
                random_state=int(seed + b),
            )
            gm_b.fit(Zb)
            lab_b = gm_b.predict(Zb)
        else:
            km_b = KMeans(n_clusters=k, n_init=10, random_state=int(seed + b))
            lab_b = km_b.fit_predict(Zb)

        # Evaluate on unique original indices appearing in bootstrap sample
        uniq_idx, first_pos = np.unique(idx, return_index=True)
        o_sub = orig_labels[uniq_idx]
        b_sub = lab_b[first_pos]
        aris.append(float(adjusted_rand_score(o_sub, b_sub)))

        boot_clusters = np.unique(b_sub)
        for c in uniq_orig:
            set_a = set(np.flatnonzero(o_sub == c).tolist())
            if not set_a:
                continue
            best_j = 0.0
            for bc in boot_clusters:
                set_b = set(np.flatnonzero(b_sub == bc).tolist())
                union_len = len(set_a | set_b)
                if union_len > 0:
                    j_val = len(set_a & set_b) / union_len
                    if j_val > best_j:
                        best_j = j_val
            jaccards[int(c)].append(best_j)

    per_cluster_jaccard = {
        str(c): {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
        }
        for c, vals in jaccards.items()
    }
    overall_jaccard = float(
        np.mean([per_cluster_jaccard[str(c)]["mean"] for c in uniq_orig])
    )
    return {
        "method": method,
        "k": int(k),
        "covariance_type": cov_type if method == "gmm" else None,
        "n_boot": int(n_boot),
        "ari_mean": float(np.mean(aris)),
        "ari_sd": float(np.std(aris, ddof=1)),
        "overall_jaccard_mean": overall_jaccard,
        "per_cluster_jaccard": per_cluster_jaccard,
    }


def exact_contingency_and_ca(
    row_series: pd.Series,
    col_series: pd.Series,
    n_mc: int = 10000,
    seed: int = SEED,
    min_col_count: int = 1,
) -> Dict[str, object]:
    """Cross-tabulation with Chi2, Cramér's V, Monte Carlo exact p, and exact SVD CA."""
    valid = row_series.notna() & col_series.notna()
    r_s = row_series.loc[valid].astype(str).copy()
    c_s = col_series.loc[valid].astype(str).copy()

    if min_col_count > 1:
        vc = c_s.value_counts()
        rare = set(vc[vc < min_col_count].index)
        if rare:
            c_s = c_s.apply(lambda v: "Other" if v in rare else v)

    ct = pd.crosstab(r_s, c_s)
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    O = ct.to_numpy(dtype=float)
    n = int(np.sum(O))
    r_dim, c_dim = O.shape
    if r_dim < 2 or c_dim < 2:
        return {
            "skipped": True,
            "reason": f"Degenerate contingency shape ({r_dim}x{c_dim})",
            "table": ct.to_dict(),
        }

    chi2_stat, p_asymp, dof, expected = stats.chi2_contingency(O, correction=False)
    min_dim = min(r_dim - 1, c_dim - 1)
    cramers_v = float(np.sqrt(chi2_stat / (n * min_dim))) if (n * min_dim) > 0 else 0.0

    # Exact Monte Carlo permutation test (fixed row & column marginals!)
    rng = np.random.default_rng(seed + 909)
    r_codes = pd.Categorical(r_s, categories=ct.index).codes
    c_codes = pd.Categorical(c_s, categories=ct.columns).codes
    ge_count = 0
    for _ in range(n_mc):
        perm_c = rng.permutation(c_codes)
        O_p = np.zeros((r_dim, c_dim), dtype=float)
        np.add.at(O_p, (r_codes, perm_c), 1.0)
        chi2_p = float(np.sum(((O_p - expected) ** 2) / np.maximum(expected, 1e-12)))
        if chi2_p >= chi2_stat - 1e-12:
            ge_count += 1
    p_mc = float((ge_count + 1) / (n_mc + 1))

    fisher_exact_2x2 = None
    if r_dim == 2 and c_dim == 2:
        _, f_p = stats.fisher_exact(O.astype(int))
        fisher_exact_2x2 = float(f_p)

    # Exact Correspondence Analysis via SVD of standardized Pearson residuals
    P = O / n
    r_mass = np.sum(P, axis=1)
    c_mass = np.sum(P, axis=0)
    E_mat = np.outer(r_mass, c_mass)
    S = (P - E_mat) / np.sqrt(np.outer(r_mass, c_mass))
    U, sv, Vt = np.linalg.svd(S, full_matrices=False)
    V = Vt.T
    max_dims = min(r_dim, c_dim) - 1
    sv = sv[:max_dims]
    U = U[:, :max_dims]
    V = V[:, :max_dims]
    inertias = sv ** 2
    total_inertia = float(np.sum(inertias))
    explained_ratio = (
        (inertias / total_inertia).tolist()
        if total_inertia > 1e-15
        else [0.0] * max_dims
    )

    # Principal coordinates F (rows) and G (columns)
    F_coords = (U * sv[None, :]) / np.sqrt(r_mass)[:, None]
    G_coords = (V * sv[None, :]) / np.sqrt(c_mass)[:, None]
    # Keep up to 2 leading CA dimensions
    n_keep = min(2, max_dims)
    row_coords = {
        str(lbl): [float(F_coords[i, d]) for d in range(n_keep)]
        for i, lbl in enumerate(ct.index)
    }
    col_coords = {
        str(lbl): [float(G_coords[j, d]) for d in range(n_keep)]
        for j, lbl in enumerate(ct.columns)
    }

    return {
        "skipped": False,
        "shape": [int(r_dim), int(c_dim)],
        "n": int(n),
        "table": {
            str(r_lbl): {str(c_lbl): int(ct.loc[r_lbl, c_lbl]) for c_lbl in ct.columns}
            for r_lbl in ct.index
        },
        "chi2": float(chi2_stat),
        "df": int(dof),
        "p_asymptotic": float(p_asymp),
        "p_mc_exact": p_mc,
        "n_mc": int(n_mc),
        "fisher_exact_2x2_p": fisher_exact_2x2,
        "cramers_v": cramers_v,
        "total_inertia": total_inertia,
        "ca_singular_values": [float(v) for v in sv],
        "ca_inertias": [float(v) for v in inertias],
        "ca_explained_ratio": [float(v) for v in explained_ratio],
        "ca_row_coords": row_coords,
        "ca_col_coords": col_coords,
    }


def profile_clusters(
    labels: np.ndarray,
    Z: np.ndarray,
    raw_df: pd.DataFrame,
    completed_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    col_names: Sequence[str],
    is_residual: bool = False,
) -> Dict[str, object]:
    """Compute Z-score profiles, raw/logit means, representatives, and boundary models."""
    sil_vals = (
        silhouette_samples(Z, labels)
        if len(np.unique(labels)) >= 2
        else np.zeros(len(Z))
    )
    index_names = list(completed_df.index)
    profiles = []

    for c in sorted(np.unique(labels)):
        mask = labels == c
        idxs = np.flatnonzero(mask)
        Zc = Z[mask]
        centroid = np.mean(Zc, axis=0)
        dists = np.linalg.norm(Zc - centroid[None, :], axis=1)
        order_near = np.argsort(dists)
        order_far = np.argsort(dists)[::-1]
        order_sil_low = np.argsort(sil_vals[mask])

        rep_models = [
            {
                "model": str(index_names[idxs[j]]),
                "organization": str(meta_df.iloc[idxs[j]]["organization"]),
                "country": str(meta_df.iloc[idxs[j]]["country_group"]),
                "open_status": str(meta_df.iloc[idxs[j]]["open_status"]),
                "dist_to_centroid": float(dists[j]),
                "silhouette": float(sil_vals[idxs[j]]),
            }
            for j in order_near[:3]
        ]
        boundary_models = [
            {
                "model": str(index_names[idxs[j]]),
                "organization": str(meta_df.iloc[idxs[j]]["organization"]),
                "dist_to_centroid": float(dists[j]),
                "silhouette": float(sil_vals[idxs[j]]),
            }
            for j in order_sil_low[:2]
        ]
        farthest_model = {
            "model": str(index_names[idxs[order_far[0]]]),
            "dist_to_centroid": float(dists[order_far[0]]),
        }

        eci_sub = meta_df.iloc[idxs]["eci"].dropna()
        raw_sub = raw_df.iloc[idxs]
        comp_sub = completed_df.iloc[idxs]

        z_means = {col: float(centroid[j]) for j, col in enumerate(col_names)}
        comp_means = {col: float(comp_sub[col].mean()) for col in col_names}
        raw_means_pp = {
            col: (round(float(raw_sub[col].mean()) * 100.0, 2) if raw_sub[col].notna().any() else None)
            for col in col_names
        }

        profiles.append(
            {
                "cluster": int(c),
                "n": int(len(idxs)),
                "mean_z_overall": float(np.mean(centroid)),
                "mean_silhouette": float(np.mean(sil_vals[mask])),
                "eci_n": int(len(eci_sub)),
                "eci_mean": float(eci_sub.mean()) if len(eci_sub) > 0 else None,
                "eci_sd": float(eci_sub.std(ddof=1)) if len(eci_sub) > 1 else None,
                "mean_z_by_benchmark": z_means,
                "mean_analysis_scale_by_benchmark": comp_means,
                "mean_raw_pp_by_benchmark": raw_means_pp,
                "country_counts": {
                    str(k): int(v)
                    for k, v in meta_df.iloc[idxs]["country_group"].value_counts().items()
                },
                "open_counts": {
                    str(k): int(v)
                    for k, v in meta_df.iloc[idxs]["open_status"].value_counts().items()
                },
                "ecosystem_counts": {
                    str(k): int(v)
                    for k, v in meta_df.iloc[idxs]["ecosystem"].value_counts().items()
                },
                "year_counts": {
                    str(int(k)): int(v)
                    for k, v in meta_df.iloc[idxs]["year"].dropna().value_counts().items()
                },
                "top_organizations": {
                    str(k): int(v)
                    for k, v in meta_df.iloc[idxs]["organization"].value_counts().head(5).items()
                },
                "representative_models": rep_models,
                "boundary_models": boundary_models,
                "farthest_model": farthest_model,
            }
        )

    return {"n_clusters": int(len(profiles)), "clusters": profiles}


def run_mds_and_clustering_panel(
    panel_name: str,
    raw_df: pd.DataFrame,
    analysis_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    is_residual: bool = False,
    seed: int = SEED,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Execute full Block 1 pipeline on a single standardized panel."""
    col_names = list(analysis_df.columns)
    Z, _, _ = zscore_df(analysis_df)
    relabel_mode = "size_then_pc1" if is_residual else "mean_z"

    # 1. Classical & Non-metric SMACOF MDS
    cmd = classical_torgerson_mds(Z)
    nmds = nonmetric_smacof_mds(Z, cmd["coords"], seed=seed)

    # 2. PC1-residualized subspace & Hopkins clustering tendency
    pc1_info = compute_pc1_residual(Z)
    hopkins_level = hopkins_analysis(Z, n_seeds=100, seed=seed)
    hopkins_pc1_resid = (
        None
        if is_residual
        else hopkins_analysis(pc1_info["E_orth"], n_seeds=100, seed=seed + 5000)
    )

    # 3. Ward clustering (Level / Main space) + Gap
    ward = ward_clustering_suite(Z, relabel_mode=relabel_mode, seed=seed)
    best_ward_k = ward["best_k_silhouette"]
    best_ward_labels = ward["labels_map"][best_ward_k]

    # Also run Ward on PC1-Residualized space (Layer 2) for non-residual panels
    pc1_resid_ward = None
    pc1_resid_labels = None
    if not is_residual:
        pc1_resid_ward = ward_clustering_suite(
            pc1_info["E_orth"], relabel_mode="size_then_pc1", seed=seed + 6000
        )
        pc1_resid_labels = pc1_resid_ward["labels_map"][
            pc1_resid_ward["best_k_silhouette"]
        ]

    # 4. GMM grid (BIC & ICL)
    gmm = gmm_grid_suite(Z, relabel_mode=relabel_mode, seed=seed)
    bic_key = (gmm["best_bic"]["covariance_type"], gmm["best_bic"]["k"])
    icl_key = (gmm["best_icl"]["covariance_type"], gmm["best_icl"]["k"])
    ge2_key = (gmm["best_bic_ge2"]["covariance_type"], gmm["best_bic_ge2"]["k"])
    gmm_bic_labels = gmm["fitted"][bic_key][1]
    gmm_icl_labels = gmm["fitted"][icl_key][1]
    gmm_ge2_labels = gmm["fitted"][ge2_key][1]
    gmm_ge2_probs = np.max(gmm["fitted"][ge2_key][2], axis=1)

    # Also get non-degenerate GMM matched to Ward's best K and to K=3
    gmm_ward_cands = [r for r in gmm["grid"] if r["k"] == best_ward_k and r["non_degenerate"]]
    if not gmm_ward_cands:
        gmm_ward_cands = [r for r in gmm["grid"] if r["k"] == best_ward_k]
    gmm_at_ward_k = min(gmm_ward_cands, key=lambda r: r["bic_lower"])
    gmm_matched_labels = gmm["fitted"][
        (gmm_at_ward_k["covariance_type"], best_ward_k)
    ][1]

    gmm_k3_cands = [r for r in gmm["grid"] if r["k"] == 3 and r["non_degenerate"]]
    if not gmm_k3_cands:
        gmm_k3_cands = [r for r in gmm["grid"] if r["k"] == 3]
    gmm_at_k3 = min(gmm_k3_cands, key=lambda r: r["bic_lower"])
    gmm_k3_labels = gmm["fitted"][(gmm_at_k3["covariance_type"], 3)][1]

    # KMeans at best_ward_k and at k=3
    km_best = KMeans(n_clusters=best_ward_k, n_init=50, random_state=seed)
    km_best_labels = relabel_by_capability(
        km_best.fit_predict(Z), Z, mode=relabel_mode
    )

    # 5. Bootstrap stability (200 resamples) for best Ward, Ward K=3 (if != best), and best GMM (K>=2)
    boot_ward_best = bootstrap_cluster_stability(
        Z, best_ward_labels, method="ward", k=best_ward_k, n_boot=200, seed=seed
    )
    boot_ward_k3 = (
        boot_ward_best
        if best_ward_k == 3
        else bootstrap_cluster_stability(
            Z, ward["labels_map"][3], method="ward", k=3, n_boot=200, seed=seed + 11
        )
    )
    boot_gmm_ge2 = bootstrap_cluster_stability(
        Z,
        gmm_ge2_labels,
        method="gmm",
        k=ge2_key[1],
        cov_type=ge2_key[0],
        n_boot=200,
        seed=seed + 23,
    )

    # Cross-method agreement
    cross_agreement = {
        "ward_best_k": int(best_ward_k),
        "gmm_best_bic_ge2_k": int(ge2_key[1]),
        "gmm_best_bic_ge2_cov": ge2_key[0],
        "ari_ward_vs_gmm_best_ge2": float(
            adjusted_rand_score(best_ward_labels, gmm_ge2_labels)
        ),
        "ari_ward_vs_gmm_matched_k": float(
            adjusted_rand_score(best_ward_labels, gmm_matched_labels)
        ),
        "ari_ward_vs_kmeans_matched_k": float(
            adjusted_rand_score(best_ward_labels, km_best_labels)
        ),
        "ari_gmm_matched_vs_kmeans_matched": float(
            adjusted_rand_score(gmm_matched_labels, km_best_labels)
        ),
        "ari_ward_k3_vs_gmm_k3": float(
            adjusted_rand_score(ward["labels_map"][3], gmm_k3_labels)
        ),
        "gmm_k3_cov": gmm_at_k3["covariance_type"],
        "ari_ward_k3_vs_kmeans_k3": float(
            adjusted_rand_score(
                ward["labels_map"][3],
                relabel_by_capability(
                    KMeans(n_clusters=3, n_init=50, random_state=seed).fit_predict(Z),
                    Z,
                    mode=relabel_mode,
                ),
            )
        ),
    }

    # 6. Cluster Z-score profiling (best Ward K and also Ward K=3 for 3-tier interpretability)
    profile_ward_best = profile_clusters(
        best_ward_labels, Z, raw_df, analysis_df, meta_df, col_names, is_residual=is_residual
    )
    profile_ward_k3 = (
        profile_ward_best
        if best_ward_k == 3
        else profile_clusters(
            ward["labels_map"][3],
            Z,
            raw_df,
            analysis_df,
            meta_df,
            col_names,
            is_residual=is_residual,
        )
    )
    profile_ward_k4 = (
        profile_ward_best
        if best_ward_k == 4
        else profile_clusters(
            ward["labels_map"][4],
            Z,
            raw_df,
            analysis_df,
            meta_df,
            col_names,
            is_residual=is_residual,
        )
    )

    # 7. Contingency tests & Correspondence Analysis (on best Ward AND Ward K=3)
    def _build_crosstabs(cl_labels: np.ndarray, seed_offset: int) -> Dict[str, object]:
        cl_s = pd.Series([f"C{c}" for c in cl_labels], index=meta_df.index)
        open_clean_mask = meta_df["open_status"].isin(["Closed", "Open"])
        ct_year = None
        if meta_df["year"].dropna().nunique() >= 2:
            ct_year = exact_contingency_and_ca(
                cl_s,
                meta_df["year"].dropna().astype(int).astype(str).reindex(meta_df.index),
                n_mc=10000,
                seed=seed + seed_offset + 4,
            )
        return {
            "organization_full": exact_contingency_and_ca(
                cl_s, meta_df["organization"], n_mc=10000, seed=seed + seed_offset
            ),
            "organization_major_ge3": exact_contingency_and_ca(
                cl_s,
                meta_df["organization"],
                n_mc=10000,
                seed=seed + seed_offset + 1,
                min_col_count=3,
            ),
            "country": exact_contingency_and_ca(
                cl_s, meta_df["country_group"], n_mc=10000, seed=seed + seed_offset + 2
            ),
            "accessibility_all": exact_contingency_and_ca(
                cl_s, meta_df["open_status"], n_mc=10000, seed=seed + seed_offset + 3
            ),
            "accessibility_closed_vs_open": exact_contingency_and_ca(
                cl_s.loc[open_clean_mask],
                meta_df.loc[open_clean_mask, "open_status"],
                n_mc=10000,
                seed=seed + seed_offset + 5,
            ),
            "ecosystem": exact_contingency_and_ca(
                cl_s, meta_df["ecosystem"], n_mc=10000, seed=seed + seed_offset + 6
            ),
            "release_year": ct_year,
        }

    crosstabs_best = _build_crosstabs(best_ward_labels, seed_offset=100)
    crosstabs_k3 = (
        crosstabs_best
        if best_ward_k == 3
        else _build_crosstabs(ward["labels_map"][3], seed_offset=200)
    )

    # Assemble export DataFrame for this panel
    export_df = pd.DataFrame(index=analysis_df.index)
    export_df.index.name = "model_id"
    for meta_col in ["organization", "country_group", "open_status", "ecosystem", "year", "eci"]:
        if meta_col in meta_df.columns:
            export_df[meta_col] = meta_df[meta_col].values
    export_df["n_obs_benchmarks"] = raw_df.notna().sum(axis=1).to_numpy(dtype=int)
    export_df["cmd_dim1"] = cmd["coords"][:, 0]
    export_df["cmd_dim2"] = cmd["coords"][:, 1]
    export_df["nmds_dim1"] = nmds["coords"][:, 0]
    export_df["nmds_dim2"] = nmds["coords"][:, 1]
    export_df["mean_z"] = np.mean(Z, axis=1)
    export_df["pc1_score"] = pc1_info["pc1_scores"]
    export_df["pc2_score"] = pc1_info["pc2_scores"]
    export_df["ward_best"] = best_ward_labels
    export_df["ward_best_sil"] = silhouette_samples(Z, best_ward_labels)
    export_df["ward_k2"] = ward["labels_map"][2]
    export_df["ward_k3"] = ward["labels_map"][3]
    export_df["ward_k4"] = ward["labels_map"][4]
    export_df["gmm_bic_best"] = gmm_bic_labels
    export_df["gmm_icl_best"] = gmm_icl_labels
    export_df["gmm_ge2_best"] = gmm_ge2_labels
    export_df["gmm_ge2_max_prob"] = gmm_ge2_probs
    export_df["kmeans_matched"] = km_best_labels
    if pc1_resid_labels is not None:
        export_df["pc1_resid_ward_best"] = pc1_resid_labels
    for j, col in enumerate(col_names):
        export_df[f"z_{col}"] = Z[:, j]

    summary = {
        "panel": panel_name,
        "n": int(Z.shape[0]),
        "p": int(Z.shape[1]),
        "benchmarks": col_names,
        "is_residual_space": bool(is_residual),
        "pc1_var_ratio": pc1_info["pc1_var_ratio"],
        "mds": {
            "classical": {k: v for k, v in cmd.items() if k != "coords"},
            "nonmetric_smacof": {k: v for k, v in nmds.items() if k != "coords"},
        },
        "hopkins": {
            "primary_space": hopkins_level,
            "pc1_residual_space": hopkins_pc1_resid,
        },
        "ward": {k: v for k, v in ward.items() if k != "labels_map"},
        "pc1_residual_ward": (
            None
            if pc1_resid_ward is None
            else {k: v for k, v in pc1_resid_ward.items() if k != "labels_map"}
        ),
        "gmm": {k: v for k, v in gmm.items() if k != "fitted"},
        "stability_bootstrap_200": {
            "ward_best": boot_ward_best,
            "ward_k3": boot_ward_k3,
            "gmm_best_bic_ge2": boot_gmm_ge2,
        },
        "cross_method_agreement": cross_agreement,
        "profiles": {
            "ward_best": profile_ward_best,
            "ward_k3": profile_ward_k3,
            "ward_k4": profile_ward_k4,
        },
        "crosstabs_and_ca": {
            "ward_best": crosstabs_best,
            "ward_k3": crosstabs_k3,
        },
    }
    return summary, export_df


# ---------------------------------------------------------------------------
# Block 2: Box's M, Hotelling T^2, MANOVA, PERMANOVA, PERMDISP, Org-Level, Post-Hoc
# ---------------------------------------------------------------------------

def box_m_test(X: np.ndarray, groups: np.ndarray) -> Dict[str, object]:
    """Exact Box's M test for homogeneity of covariance matrices (chi2 & F approx)."""
    uniq = np.unique(groups)
    g = len(uniq)
    n, p = X.shape
    ns = [int(np.sum(groups == u)) for u in uniq]
    if g < 2 or min(ns) <= p:
        return {
            "skipped": True,
            "reason": f"At least one group has n_g <= p (min n_g={min(ns)}, p={p})",
            "group_ns": {str(u): int(np.sum(groups == u)) for u in uniq},
            "p": int(p),
        }

    nu_e = n - g
    S_pool = np.zeros((p, p), dtype=float)
    log_dets = []
    nus = []
    for u in uniq:
        Xg = X[groups == u]
        ng = len(Xg)
        nu_g = ng - 1
        Sg = np.cov(Xg, rowvar=False, ddof=1)
        if Sg.ndim == 0:
            Sg = np.array([[float(Sg)]])
        sign, logdet = np.linalg.slogdet(Sg)
        if sign <= 0 or not np.isfinite(logdet):
            return {
                "skipped": True,
                "reason": f"Singular covariance matrix in group {u}",
                "group_ns": {str(uu): int(np.sum(groups == uu)) for uu in uniq},
                "p": int(p),
            }
        S_pool += nu_g * Sg
        log_dets.append(float(logdet))
        nus.append(nu_g)

    S_pool /= nu_e
    sign_p, logdet_p = np.linalg.slogdet(S_pool)
    if sign_p <= 0 or not np.isfinite(logdet_p):
        return {"skipped": True, "reason": "Singular pooled covariance matrix"}

    M = float(nu_e * logdet_p - sum(nu * ld for nu, ld in zip(nus, log_dets)))
    M = max(M, 0.0)
    sum_inv_nu = sum(1.0 / nu for nu in nus) - 1.0 / nu_e
    sum_inv_nu2 = sum(1.0 / (nu ** 2) for nu in nus) - 1.0 / (nu_e ** 2)

    c1 = sum_inv_nu * (2 * p * p + 3 * p - 1) / (6.0 * (p + 1) * (g - 1))
    c2 = sum_inv_nu2 * (p - 1) * (p + 2) / (6.0 * (g - 1))

    df_chi2 = int(p * (p + 1) * (g - 1) // 2)
    chi2_val = float((1.0 - c1) * M)
    p_chi2 = float(stats.chi2.sf(max(chi2_val, 0.0), df_chi2))

    a1 = float(df_chi2)
    if c2 > c1 * c1:
        a2 = (a1 + 2.0) / (c2 - c1 * c1)
        b1 = (1.0 - c1 - a1 / a2) / a1
        f_val = float(max(b1 * M, 0.0))
        p_f = float(stats.f.sf(f_val, a1, a2))
    elif c1 * c1 > c2:
        a2 = (a1 + 2.0) / (c1 * c1 - c2)
        b2 = (1.0 - c1 + 2.0 / a2) / a2
        denom = max(1.0 - b2 * M, 1e-12)
        f_val = float(max(a2 * b2 * M / (a1 * denom), 0.0))
        p_f = float(stats.f.sf(f_val, a1, a2))
    else:
        a2 = float("inf")
        f_val = float(chi2_val / a1)
        p_f = p_chi2

    return {
        "skipped": False,
        "M": M,
        "c1": float(c1),
        "c2": float(c2),
        "chi2": chi2_val,
        "df": df_chi2,
        "p_chi2": p_chi2,
        "F": f_val,
        "df1": float(a1),
        "df2": float(a2) if np.isfinite(a2) else 1e9,
        "p_F": p_f,
    }


def manova_from_sscp(
    H: np.ndarray,
    E: np.ndarray,
    df_h: int,
    df_e: int,
) -> Dict[str, object]:
    """Compute Pillai, Wilks, Lawley-Hotelling, and Roy MANOVA tests from (H, E)."""
    p = H.shape[0]
    if df_e <= p:
        return {
            "skipped": True,
            "reason": f"Error df ({df_e}) <= p ({p})",
            "df_h": int(df_h),
            "df_e": int(df_e),
        }

    E_sym = 0.5 * (E + E.T)
    H_sym = 0.5 * (H + H.T)
    evals_e, evecs_e = linalg.eigh(E_sym)
    if np.min(evals_e) <= 1e-12:
        return {"skipped": True, "reason": "Error SSCP matrix E is singular"}

    E_inv_half = evecs_e @ np.diag(1.0 / np.sqrt(evals_e)) @ evecs_e.T
    M_mat = E_inv_half @ H_sym @ E_inv_half
    M_mat = 0.5 * (M_mat + M_mat.T)
    all_eigs = np.sort(linalg.eigvalsh(M_mat))[::-1]
    s = min(p, df_h)
    thetas = np.clip(all_eigs[:s], 0.0, None)

    m_par = (abs(p - df_h) - 1.0) / 2.0
    n_par = (df_e - p - 1.0) / 2.0

    # 1. Pillai's Trace (primary robust statistic)
    pillai_v = float(np.sum(thetas / (1.0 + thetas)))
    p_df1 = float(s * (2.0 * m_par + s + 1.0))
    p_df2 = float(s * (2.0 * n_par + s + 1.0))
    pillai_f = float(
        (2.0 * n_par + s + 1.0) * pillai_v / max((2.0 * m_par + s + 1.0) * (s - pillai_v), 1e-15)
    )
    pillai_p = float(stats.f.sf(pillai_f, p_df1, p_df2))

    # 2. Wilks' Lambda (Rao's F approximation; exact when s <= 2 or p <= 2)
    wilks_lam = float(np.prod(1.0 / (1.0 + thetas)))
    w_val = df_e + df_h - (p + df_h + 1.0) / 2.0
    denom_t = p * p + df_h * df_h - 5.0
    t_val = float(np.sqrt((p * p * df_h * df_h - 4.0) / denom_t)) if denom_t > 0 else 1.0
    w_df1 = float(p * df_h)
    w_df2 = float(w_val * t_val - (p * df_h - 2.0) / 2.0)
    lam_root = wilks_lam ** (1.0 / t_val)
    wilks_f = float(((1.0 - lam_root) / max(lam_root, 1e-15)) * (w_df2 / w_df1))
    wilks_p = float(stats.f.sf(wilks_f, w_df1, w_df2))

    # 3. Lawley-Hotelling Trace
    lh_u = float(np.sum(thetas))
    lh_df1 = float(s * (2.0 * m_par + s + 1.0))
    lh_df2 = float(2.0 * (s * n_par + 1.0))
    lh_f = float((2.0 * (s * n_par + 1.0) * lh_u) / max(s * s * (2.0 * m_par + s + 1.0), 1e-15))
    lh_p = float(stats.f.sf(lh_f, lh_df1, lh_df2))

    # 4. Roy's Largest Root (upper bound on F when s > 1)
    roy_theta = float(thetas[0])
    r_par = float(max(p, df_h))
    roy_df1 = r_par
    roy_df2 = float(df_e - r_par + df_h)
    roy_f = float(roy_theta * (roy_df2 / roy_df1))
    roy_p = float(stats.f.sf(roy_f, roy_df1, roy_df2))

    return {
        "skipped": False,
        "df_h": int(df_h),
        "df_e": int(df_e),
        "p": int(p),
        "s": int(s),
        "eigenvalues": [float(v) for v in thetas],
        "pillai": {
            "stat": pillai_v,
            "F": pillai_f,
            "df1": p_df1,
            "df2": p_df2,
            "p": pillai_p,
        },
        "wilks": {
            "stat": wilks_lam,
            "F": wilks_f,
            "df1": w_df1,
            "df2": w_df2,
            "p": wilks_p,
        },
        "lawley_hotelling": {
            "stat": lh_u,
            "F": lh_f,
            "df1": lh_df1,
            "df2": lh_df2,
            "p": lh_p,
        },
        "roy": {
            "stat": roy_theta,
            "F": roy_f,
            "df1": roy_df1,
            "df2": roy_df2,
            "p_upper_bound": roy_p,
        },
    }


def oneway_manova_and_hotelling(
    X: np.ndarray,
    groups: np.ndarray,
) -> Dict[str, object]:
    """One-way MANOVA (+ exact Hotelling's T^2 and Mahalanobis D when g=2)."""
    uniq = sorted(np.unique(groups))
    g = len(uniq)
    n, p = X.shape
    grand_mean = np.mean(X, axis=0)

    H = np.zeros((p, p), dtype=float)
    E = np.zeros((p, p), dtype=float)
    for u in uniq:
        Xg = X[groups == u]
        ng = len(Xg)
        mg = np.mean(Xg, axis=0)
        diff = mg - grand_mean
        H += ng * np.outer(diff, diff)
        Xc = Xg - mg
        E += Xc.T @ Xc

    manova_res = manova_from_sscp(H, E, df_h=g - 1, df_e=n - g)
    hotelling = None
    if g == 2 and (n - p - 1) > 0:
        X1 = X[groups == uniq[0]]
        X2 = X[groups == uniq[1]]
        n1, n2 = len(X1), len(X2)
        diff = np.mean(X1, axis=0) - np.mean(X2, axis=0)
        S_p = E / (n1 + n2 - 2)
        d2 = float(diff @ linalg.solve(S_p, diff))
        t2 = float((n1 * n2 / (n1 + n2)) * d2)
        df1 = float(p)
        df2 = float(n1 + n2 - p - 1)
        f_val = float(((n1 + n2 - p - 1) / (p * (n1 + n2 - 2))) * t2)
        p_val = float(stats.f.sf(f_val, df1, df2))
        hotelling = {
            "groups": [str(uniq[0]), str(uniq[1])],
            "T2": t2,
            "mahalanobis_D": float(np.sqrt(max(d2, 0.0))),
            "F": f_val,
            "df1": df1,
            "df2": df2,
            "p": p_val,
        }

    return {"manova": manova_res, "hotelling_t2": hotelling}


def twoway_manova_country_accessibility(
    X: np.ndarray,
    country: np.ndarray,
    accessibility: np.ndarray,
) -> Dict[str, object]:
    """Type-II partial Two-Way MANOVA: Country | Accessibility & Accessibility | Country."""
    mask = np.isin(country, ["USA", "China"]) & np.isin(accessibility, ["Closed", "Open"])
    Y = X[mask]
    c_ind = (country[mask] == "China").astype(float)
    o_ind = (accessibility[mask] == "Open").astype(float)
    n = len(Y)
    ones = np.ones(n, dtype=float)

    cell_counts = {
        "US-Closed": int(np.sum((c_ind == 0) & (o_ind == 0))),
        "US-Open": int(np.sum((c_ind == 0) & (o_ind == 1))),
        "China-Closed": int(np.sum((c_ind == 1) & (o_ind == 0))),
        "China-Open": int(np.sum((c_ind == 1) & (o_ind == 1))),
    }

    def _resid_sscp(design: np.ndarray) -> Tuple[np.ndarray, int]:
        beta, _, rank, _ = linalg.lstsq(design, Y)
        R = Y - design @ beta
        return R.T @ R, int(n - rank)

    X_ab = np.column_stack([ones, c_ind, o_ind])
    X_a = np.column_stack([ones, c_ind])
    X_b = np.column_stack([ones, o_ind])

    E_ab, df_e_ab = _resid_sscp(X_ab)
    E_a, _ = _resid_sscp(X_a)
    E_b, _ = _resid_sscp(X_b)

    H_country_given_open = E_b - E_ab
    H_open_given_country = E_a - E_ab

    res = {
        "n": int(n),
        "cell_counts": cell_counts,
        "country_controlling_accessibility": manova_from_sscp(
            H_country_given_open, E_ab, df_h=1, df_e=df_e_ab
        ),
        "accessibility_controlling_country": manova_from_sscp(
            H_open_given_country, E_ab, df_h=1, df_e=df_e_ab
        ),
        "interaction_test": None,
    }
    if min(cell_counts.values()) >= 1:
        X_int = np.column_stack([ones, c_ind, o_ind, c_ind * o_ind])
        E_int, df_e_int = _resid_sscp(X_int)
        H_int = E_ab - E_int
        res["interaction_test"] = manova_from_sscp(
            H_int, E_int, df_h=1, df_e=df_e_int
        )
    return res


def spatial_median(X: np.ndarray, max_iter: int = 300, tol: float = 1e-7) -> np.ndarray:
    """Weiszfeld algorithm for exact L1 geometric / spatial median."""
    if len(X) == 1:
        return X[0].copy()
    m = np.median(X, axis=0)
    for _ in range(max_iter):
        dists = np.linalg.norm(X - m[None, :], axis=1)
        if np.any(dists < 1e-12):
            # Check subgradient optimality at coincident data point
            nz = dists >= 1e-12
            if not np.any(nz):
                return m
            w = 1.0 / dists[nz]
            R_vec = np.sum((X[nz] - m[None, :]) * w[:, None], axis=0)
            if np.linalg.norm(R_vec) <= np.sum(~nz):
                return m
        w = 1.0 / np.maximum(dists, 1e-10)
        m_new = np.sum(X * w[:, None], axis=0) / np.sum(w)
        if np.linalg.norm(m_new - m) < tol:
            return m_new
        m = m_new
    return m


def permanova_and_permdisp(
    X: np.ndarray,
    groups: np.ndarray,
    n_perm: int = 5000,
    seed: int = SEED,
) -> Dict[str, object]:
    """Anderson PERMANOVA & PERMDISP (Euclidean on standardized profiles, 5000 perms)."""
    # Standardize features over comparison cohort for equal Euclidean weighting
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0, ddof=1)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (X - mu) / sd

    uniq = sorted(np.unique(groups))
    g = len(uniq)
    n = len(Z)
    g_codes = np.array([uniq.index(v) for v in groups], dtype=int)
    ns = np.array([np.sum(g_codes == k) for k in range(g)], dtype=float)

    # PERMANOVA (exact Euclidean decomposition: SS_T = SS_A + SS_W)
    Z_centered = Z - np.mean(Z, axis=0)
    ss_total = float(np.sum(Z_centered ** 2))

    def _calc_ss_between(codes: np.ndarray) -> float:
        ss_b = 0.0
        for k in range(g):
            pts = Z_centered[codes == k]
            s_vec = np.sum(pts, axis=0)
            ss_b += float(np.dot(s_vec, s_vec) / ns[k])
        return ss_b

    ss_a_obs = _calc_ss_between(g_codes)
    ss_w_obs = max(ss_total - ss_a_obs, 1e-15)
    f_obs = float((ss_a_obs / (g - 1)) / (ss_w_obs / (n - g)))
    r2_obs = float(ss_a_obs / max(ss_total, 1e-15))

    rng = np.random.default_rng(seed + 131)
    ge_perm = 0
    for _ in range(n_perm):
        p_codes = rng.permutation(g_codes)
        ss_a_p = _calc_ss_between(p_codes)
        ss_w_p = max(ss_total - ss_a_p, 1e-15)
        f_p = (ss_a_p / (g - 1)) / (ss_w_p / (n - g))
        if f_p >= f_obs - 1e-12:
            ge_perm += 1
    p_permanova = float((ge_perm + 1) / (n_perm + 1))

    # PERMDISP: distances to group spatial medians + bias-adjusted version
    d_med = np.empty(n, dtype=float)
    d_med_adj = np.empty(n, dtype=float)
    group_disp = {}
    for k, u in enumerate(uniq):
        mask = g_codes == k
        Zk = Z[mask]
        med_k = spatial_median(Zk)
        dk = np.linalg.norm(Zk - med_k[None, :], axis=1)
        d_med[mask] = dk
        adj_factor = np.sqrt(len(Zk) / max(len(Zk) - 1, 1)) if len(Zk) > 1 else 1.0
        d_med_adj[mask] = dk * adj_factor
        group_disp[str(u)] = {
            "n": int(len(Zk)),
            "mean_dist_to_median": float(np.mean(dk)),
            "sd_dist_to_median": float(np.std(dk, ddof=1)) if len(Zk) > 1 else 0.0,
            "mean_dist_bias_adjusted": float(np.mean(dk * adj_factor)),
        }

    def _oneway_f_1d(vals: np.ndarray, codes: np.ndarray) -> float:
        vc = vals - np.mean(vals)
        sst = float(np.sum(vc ** 2))
        ssb = 0.0
        for k in range(g):
            s_v = float(np.sum(vc[codes == k]))
            ssb += (s_v * s_v) / ns[k]
        ssw = max(sst - ssb, 1e-15)
        return float((ssb / (g - 1)) / (ssw / (n - g)))

    f_disp_obs = _oneway_f_1d(d_med, g_codes)
    p_disp_anova = float(stats.f.sf(f_disp_obs, g - 1, n - g))
    ge_disp = 0
    for _ in range(n_perm):
        p_codes = rng.permutation(g_codes)
        if _oneway_f_1d(d_med, p_codes) >= f_disp_obs - 1e-12:
            ge_disp += 1
    p_disp_perm = float((ge_disp + 1) / (n_perm + 1))

    f_disp_adj = _oneway_f_1d(d_med_adj, g_codes)
    ge_disp_adj = 0
    for _ in range(n_perm):
        p_codes = rng.permutation(g_codes)
        if _oneway_f_1d(d_med_adj, p_codes) >= f_disp_adj - 1e-12:
            ge_disp_adj += 1
    p_disp_adj_perm = float((ge_disp_adj + 1) / (n_perm + 1))

    return {
        "permanova": {
            "pseudo_F": f_obs,
            "R2": r2_obs,
            "p_perm": p_permanova,
            "n_perm": int(n_perm),
        },
        "permdisp": {
            "F": f_disp_obs,
            "p_anova": p_disp_anova,
            "p_perm": p_disp_perm,
            "F_bias_adjusted": f_disp_adj,
            "p_perm_bias_adjusted": p_disp_adj_perm,
            "group_dispersions": group_disp,
            "n_perm": int(n_perm),
        },
    }


def welch_oneway_anova(samples: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Exact Welch (1951) heteroscedastic one-way ANOVA F and p-value."""
    k = len(samples)
    ns = np.array([len(s) for s in samples], dtype=float)
    means = np.array([np.mean(s) for s in samples], dtype=float)
    variances = np.array([max(np.var(s, ddof=1), 1e-12) for s in samples], dtype=float)
    w = ns / variances
    w_sum = np.sum(w)
    m_star = np.sum(w * means) / w_sum
    num = np.sum(w * (means - m_star) ** 2) / (k - 1)
    lam_term = np.sum(((1.0 - w / w_sum) ** 2) / np.maximum(ns - 1.0, 1.0))
    denom = 1.0 + (2.0 * (k - 2) / (k * k - 1.0)) * lam_term
    f_val = float(num / max(denom, 1e-15))
    df1 = float(k - 1)
    df2 = float((k * k - 1.0) / max(3.0 * lam_term, 1e-15))
    p_val = float(stats.f.sf(f_val, df1, df2))
    return f_val, p_val


def univariate_posthoc(
    analysis_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    groups: np.ndarray,
) -> List[Dict[str, object]]:
    """Univariate post-hoc tests with raw pp means/SDs, Welch, nonparametric, FDR, effect sizes."""
    uniq = sorted(np.unique(groups))
    g = len(uniq)
    cols = list(analysis_df.columns)
    rows = []

    p_param_list = []
    p_nonparam_list = []
    for col in cols:
        x_an = analysis_df[col].to_numpy(dtype=float)
        x_raw = raw_df[col].to_numpy(dtype=float)

        grp_stats = {}
        an_samples = []
        raw_samples = []
        for u in uniq:
            m = groups == u
            an_u = x_an[m]
            raw_u = x_raw[m]
            raw_obs = raw_u[~np.isnan(raw_u)]
            an_samples.append(an_u)
            raw_samples.append(raw_obs)
            grp_stats[str(u)] = {
                "n": int(len(an_u)),
                "n_obs_raw": int(len(raw_obs)),
                "raw_mean_pp": float(np.mean(raw_obs) * 100.0) if len(raw_obs) > 0 else None,
                "raw_sd_pp": float(np.std(raw_obs, ddof=1) * 100.0) if len(raw_obs) > 1 else None,
                "analysis_mean": float(np.mean(an_u)),
                "analysis_sd": float(np.std(an_u, ddof=1)) if len(an_u) > 1 else 0.0,
            }

        if g == 2:
            s1, s2 = an_samples[0], an_samples[1]
            t_res = stats.ttest_ind(s1, s2, equal_var=False)
            mw_res = stats.mannwhitneyu(s1, s2, alternative="two-sided")
            # Pooled Cohen's d (group 0 minus group 1, plus raw pp difference)
            n1, n2 = len(s1), len(s2)
            sp = np.sqrt(
                ((n1 - 1) * np.var(s1, ddof=1) + (n2 - 1) * np.var(s2, ddof=1))
                / max(n1 + n2 - 2, 1)
            )
            cohen_d = float((np.mean(s1) - np.mean(s2)) / max(sp, 1e-12))

            r1, r2 = raw_samples[0], raw_samples[1]
            diff_pp = (
                float((np.mean(r1) - np.mean(r2)) * 100.0)
                if (len(r1) > 0 and len(r2) > 0)
                else None
            )
            p_param = float(t_res.pvalue)
            p_nonparam = float(mw_res.pvalue)
            p_param_list.append(p_param)
            p_nonparam_list.append(p_nonparam)
            rows.append(
                {
                    "benchmark": col,
                    "group_order": [str(uniq[0]), str(uniq[1])],
                    "groups": grp_stats,
                    "diff_raw_pp_g0_minus_g1": diff_pp,
                    "welch_t": float(t_res.statistic),
                    "welch_p": p_param,
                    "mannwhitney_U": float(mw_res.statistic),
                    "mannwhitney_p": p_nonparam,
                    "cohen_d": cohen_d,
                }
            )
        else:
            wf, wp = welch_oneway_anova(an_samples)
            kw_res = stats.kruskal(*an_samples)
            grand = np.mean(x_an)
            ss_tot = float(np.sum((x_an - grand) ** 2))
            ss_bet = float(sum(len(s) * (np.mean(s) - grand) ** 2 for s in an_samples))
            eta2 = float(ss_bet / max(ss_tot, 1e-15))
            p_param = float(wp)
            p_nonparam = float(kw_res.pvalue)
            p_param_list.append(p_param)
            p_nonparam_list.append(p_nonparam)
            rows.append(
                {
                    "benchmark": col,
                    "group_order": [str(u) for u in uniq],
                    "groups": grp_stats,
                    "welch_anova_F": wf,
                    "welch_anova_p": p_param,
                    "kruskal_H": float(kw_res.statistic),
                    "kruskal_p": p_nonparam,
                    "eta_squared": eta2,
                }
            )

    q_param = bh_fdr(p_param_list)
    q_nonparam = bh_fdr(p_nonparam_list)
    for i, r in enumerate(rows):
        if g == 2:
            r["welch_fdr_q"] = float(q_param[i])
            r["mannwhitney_fdr_q"] = float(q_nonparam[i])
        else:
            r["welch_anova_fdr_q"] = float(q_param[i])
            r["kruskal_fdr_q"] = float(q_nonparam[i])
    return rows


def org_level_exact_sensitivity(
    analysis_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> Dict[str, object]:
    """Exact enumeration permutation test on USA vs China organization-mean profiles."""
    mask = meta_df["country_group"].isin(["USA", "China"])
    sub_an = analysis_df.loc[mask].copy()
    sub_raw = raw_df.loc[mask].copy()
    sub_meta = meta_df.loc[mask].copy()

    sub_an["organization"] = sub_meta["organization"].values
    sub_an["country_group"] = sub_meta["country_group"].values
    org_an = sub_an.groupby(["country_group", "organization"]).mean()
    sub_raw["organization"] = sub_meta["organization"].values
    sub_raw["country_group"] = sub_meta["country_group"].values
    org_raw = sub_raw.groupby(["country_group", "organization"]).mean()

    countries = org_an.index.get_level_values("country_group").to_numpy()
    orgs = org_an.index.get_level_values("organization").to_numpy()
    X_org = org_an.to_numpy(dtype=float)
    Z_org, _, _ = zscore_df(org_an)

    n_total = len(X_org)
    usa_mask = countries == "USA"
    n_usa = int(np.sum(usa_mask))
    n_china = int(n_total - n_usa)

    # Exact Euclidean PERMANOVA pseudo-F enumeration across all C(n_total, n_china) splits
    Zc = Z_org - np.mean(Z_org, axis=0)
    ss_total = float(np.sum(Zc ** 2))

    def _pseudo_f(cn_indices: Tuple[int, ...]) -> float:
        m_cn = np.zeros(n_total, dtype=bool)
        m_cn[list(cn_indices)] = True
        s1 = np.sum(Zc[m_cn], axis=0)
        s0 = np.sum(Zc[~m_cn], axis=0)
        ss_b = float(np.dot(s1, s1) / n_china + np.dot(s0, s0) / n_usa)
        ss_w = max(ss_total - ss_b, 1e-15)
        return float((ss_b / 1.0) / (ss_w / (n_total - 2)))

    obs_cn_idx = tuple(np.flatnonzero(~usa_mask).tolist())
    f_obs = _pseudo_f(obs_cn_idx)
    r2_obs = float(
        (f_obs / (f_obs + (n_total - 2)))
    )

    all_combos = list(itertools.combinations(range(n_total), n_china))
    ge_f = sum(1 for comb in all_combos if _pseudo_f(comb) >= f_obs - 1e-12)
    p_exact_permanova = float(ge_f / len(all_combos))

    # Also exact two-sided permutation test for mean Z-score difference & per-benchmark means
    mean_z_org = np.mean(Z_org, axis=1)
    obs_diff_z = float(np.mean(mean_z_org[usa_mask]) - np.mean(mean_z_org[~usa_mask]))
    ge_z = 0
    for comb in all_combos:
        m_cn = np.zeros(n_total, dtype=bool)
        m_cn[list(comb)] = True
        d_c = float(np.mean(mean_z_org[~m_cn]) - np.mean(mean_z_org[m_cn]))
        if abs(d_c) >= abs(obs_diff_z) - 1e-12:
            ge_z += 1
    p_exact_mean_z = float(ge_z / len(all_combos))

    bench_exact = []
    for j, col in enumerate(analysis_df.columns):
        v_an = X_org[:, j]
        v_raw = org_raw[col].to_numpy(dtype=float)
        diff_an = float(np.mean(v_an[usa_mask]) - np.mean(v_an[~usa_mask]))
        ge_b = 0
        for comb in all_combos:
            m_cn = np.zeros(n_total, dtype=bool)
            m_cn[list(comb)] = True
            if abs(float(np.mean(v_an[~m_cn]) - np.mean(v_an[m_cn]))) >= abs(diff_an) - 1e-12:
                ge_b += 1
        usa_r = v_raw[usa_mask]
        cn_r = v_raw[~usa_mask]
        usa_r_obs = usa_r[~np.isnan(usa_r)]
        cn_r_obs = cn_r[~np.isnan(cn_r)]
        usa_pp = float(np.mean(usa_r_obs) * 100.0) if len(usa_r_obs) > 0 else None
        cn_pp = float(np.mean(cn_r_obs) * 100.0) if len(cn_r_obs) > 0 else None
        bench_exact.append(
            {
                "benchmark": col,
                "usa_lab_mean_pp": usa_pp,
                "china_lab_mean_pp": cn_pp,
                "diff_pp_usa_minus_china": (
                    float(usa_pp - cn_pp) if (usa_pp is not None and cn_pp is not None) else None
                ),
                "exact_perm_p": float(ge_b / len(all_combos)),
            }
        )

    return {
        "n_usa_labs": n_usa,
        "n_china_labs": n_china,
        "usa_labs": sorted(orgs[usa_mask].tolist()),
        "china_labs": sorted(orgs[~usa_mask].tolist()),
        "n_exact_combinations": int(len(all_combos)),
        "lab_permanova_pseudo_F": f_obs,
        "lab_permanova_R2": r2_obs,
        "lab_permanova_exact_p": p_exact_permanova,
        "lab_mean_z_diff_usa_minus_china": obs_diff_z,
        "lab_mean_z_exact_p": p_exact_mean_z,
        "per_benchmark_exact": bench_exact,
    }


def run_group_comparison(
    name: str,
    analysis_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    group_series: pd.Series,
    valid_groups: Sequence[str],
    seed: int = SEED,
) -> Dict[str, object]:
    """Run full 5-step diagnostic-to-remedy chain for one grouping contrast."""
    mask = group_series.isin(valid_groups)
    sub_an = analysis_df.loc[mask]
    sub_raw = raw_df.loc[mask]
    g_arr = group_series.loc[mask].astype(str).to_numpy()
    X = sub_an.to_numpy(dtype=float)

    counts = {str(u): int(np.sum(g_arr == u)) for u in valid_groups if np.sum(g_arr == u) > 0}
    box_m = box_m_test(X, g_arr)
    manova_hot = oneway_manova_and_hotelling(X, g_arr)
    perm = permanova_and_permdisp(X, g_arr, n_perm=5000, seed=seed)
    posthoc = univariate_posthoc(sub_an, sub_raw, g_arr)

    return {
        "comparison": name,
        "n": int(len(X)),
        "p": int(X.shape[1]),
        "group_counts": counts,
        "box_m": box_m,
        "hotelling_t2": manova_hot["hotelling_t2"],
        "manova": manova_hot["manova"],
        "permanova": perm["permanova"],
        "permdisp": perm["permdisp"],
        "univariate_posthoc": posthoc,
    }


def run_panel_group_inference(
    panel_label: str,
    analysis_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    include_year: bool = False,
    include_org_check: bool = True,
    seed: int = SEED,
) -> Dict[str, object]:
    """Execute USA vs China, Closed vs Open (+ Unknown sensitivity), 3-Tier, Two-Way, Year."""
    out: Dict[str, object] = {
        "panel": panel_label,
        "n_total": int(len(analysis_df)),
        "p": int(analysis_df.shape[1]),
    }

    # (a) USA vs China
    out["usa_vs_china"] = run_group_comparison(
        f"{panel_label}: USA vs China",
        analysis_df,
        raw_df,
        meta_df["country_group"],
        ["USA", "China"],
        seed=seed + 1,
    )

    # (b) Closed vs Open + Unknown sensitivity
    out["closed_vs_open"] = run_group_comparison(
        f"{panel_label}: Closed vs Open",
        analysis_df,
        raw_df,
        meta_df["open_status"],
        ["Closed", "Open"],
        seed=seed + 2,
    )
    n_unk = int((meta_df["open_status"] == "Unknown").sum())
    if n_unk > 0:
        s_as_closed = meta_df["open_status"].replace({"Unknown": "Closed"})
        s_as_open = meta_df["open_status"].replace({"Unknown": "Open"})
        out["closed_vs_open_sensitivity"] = {
            "n_unknown": n_unk,
            "unknown_models": meta_df.index[meta_df["open_status"] == "Unknown"].tolist(),
            "unknown_as_closed": run_group_comparison(
                f"{panel_label}: Closed(+Unknown) vs Open",
                analysis_df,
                raw_df,
                s_as_closed,
                ["Closed", "Open"],
                seed=seed + 3,
            ),
            "unknown_as_open": run_group_comparison(
                f"{panel_label}: Closed vs Open(+Unknown)",
                analysis_df,
                raw_df,
                s_as_open,
                ["Closed", "Open"],
                seed=seed + 4,
            ),
        }

    # (c) 3-Tier Ecosystem + pairwise + Two-Way MANOVA
    tiers = ["US-Closed", "China-Closed", "China-Open"]
    eco_counts = meta_df["ecosystem"].value_counts()
    if all(eco_counts.get(t, 0) >= 2 for t in tiers):
        out["ecosystem_3tier"] = run_group_comparison(
            f"{panel_label}: 3-Tier Ecosystem",
            analysis_df,
            raw_df,
            meta_df["ecosystem"],
            tiers,
            seed=seed + 5,
        )
        out["ecosystem_pairwise"] = {
            "us_closed_vs_china_closed": run_group_comparison(
                f"{panel_label}: US-Closed vs China-Closed",
                analysis_df,
                raw_df,
                meta_df["ecosystem"],
                ["US-Closed", "China-Closed"],
                seed=seed + 6,
            ),
            "china_closed_vs_china_open": run_group_comparison(
                f"{panel_label}: China-Closed vs China-Open",
                analysis_df,
                raw_df,
                meta_df["ecosystem"],
                ["China-Closed", "China-Open"],
                seed=seed + 7,
            ),
            "us_closed_vs_china_open": run_group_comparison(
                f"{panel_label}: US-Closed vs China-Open",
                analysis_df,
                raw_df,
                meta_df["ecosystem"],
                ["US-Closed", "China-Open"],
                seed=seed + 8,
            ),
        }

    out["twoway_manova_country_accessibility"] = twoway_manova_country_accessibility(
        analysis_df.to_numpy(dtype=float),
        meta_df["country_group"].to_numpy(),
        meta_df["open_status"].to_numpy(),
    )

    # (d) Release Era 2025 vs 2026
    if include_year and "year" in meta_df.columns:
        yr_s = meta_df["year"].dropna().astype(int).astype(str).reindex(meta_df.index)
        if (yr_s == "2025").sum() >= 2 and (yr_s == "2026").sum() >= 2:
            out["year_2025_vs_2026"] = run_group_comparison(
                f"{panel_label}: 2025 vs 2026",
                analysis_df,
                raw_df,
                yr_s,
                ["2025", "2026"],
                seed=seed + 9,
            )

    # (e) Organization-level sensitivity check (USA vs China lab means)
    if include_org_check:
        out["org_level_usa_vs_china"] = org_level_exact_sensitivity(
            analysis_df, raw_df, meta_df
        )

    return out


# ---------------------------------------------------------------------------
# Block 3: Supervised Discriminant Analysis (Strict LOMO CV + RDA + Canonical)
# ---------------------------------------------------------------------------

def _impute_test_with_train_em(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    ridge: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit saturated MVN-EM strictly on training fold and impute missing test cells."""
    if not np.isnan(X_train_raw).any() and not np.isnan(X_test_raw).any():
        return X_train_raw.copy(), X_test_raw.copy()

    em = cd.mvn_em(X_train_raw, max_iter=300, tol=1e-7, ridge=ridge)
    X_tr_comp = em["X_completed"]
    mu = em["mu"]
    sigma = em["sigma"]

    X_te_comp = X_test_raw.copy()
    for i in range(len(X_te_comp)):
        row = X_te_comp[i]
        obs = np.flatnonzero(~np.isnan(row))
        mis = np.flatnonzero(np.isnan(row))
        if len(mis) == 0:
            continue
        if len(obs) == 0:
            X_te_comp[i, mis] = mu[mis]
            continue
        S_oo = sigma[np.ix_(obs, obs)]
        S_mo = sigma[np.ix_(mis, obs)]
        B = linalg.solve(S_oo + ridge * np.eye(len(obs)), S_mo.T).T
        X_te_comp[i, mis] = mu[mis] + (row[obs] - mu[obs]) @ B.T
    return X_tr_comp, X_te_comp


class FriedmanRDA:
    """Friedman (1989) Regularized Discriminant Analysis (unifies QDA, RDA, LDA)."""

    def __init__(self, lam: float = 1.0, gamma: float = 0.0, jitter: float = 1e-6):
        self.lam = float(lam)
        self.gamma = float(gamma)
        self.jitter = float(jitter)
        self.classes_: Optional[np.ndarray] = None
        self.means_: Dict[object, np.ndarray] = {}
        self.priors_: Dict[object, float] = {}
        self.cov_inv_: Dict[object, np.ndarray] = {}
        self.logdet_: Dict[object, float] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FriedmanRDA":
        n, p = X.shape
        classes = np.unique(y)
        self.classes_ = classes
        g = len(classes)

        covs = {}
        S_pool = np.zeros((p, p), dtype=float)
        denom_pool = max(n - g, 1)
        for c in classes:
            Xc = X[y == c]
            nc = len(Xc)
            self.means_[c] = np.mean(Xc, axis=0)
            self.priors_[c] = float(nc / n)
            if nc > 1:
                Sc = np.cov(Xc, rowvar=False, ddof=1)
                if Sc.ndim == 0:
                    Sc = np.array([[float(Sc)]])
            else:
                Sc = np.eye(p) * 1e-3
            covs[c] = Sc
            S_pool += (nc - 1) * Sc
        S_pool /= denom_pool

        for c in classes:
            S_blend = (1.0 - self.lam) * covs[c] + self.lam * S_pool
            tr_avg = float(np.trace(S_blend) / p)
            S_reg = (1.0 - self.gamma) * S_blend + self.gamma * tr_avg * np.eye(p)
            S_reg = 0.5 * (S_reg + S_reg.T)
            min_eig = float(np.min(linalg.eigvalsh(S_reg)))
            if min_eig < self.jitter:
                S_reg = S_reg + (self.jitter - min_eig + self.jitter) * np.eye(p)
            _, ld = np.linalg.slogdet(S_reg)
            self.logdet_[c] = float(ld)
            self.cov_inv_[c] = linalg.inv(S_reg)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        scores = np.empty((len(X), len(self.classes_)), dtype=float)
        for j, c in enumerate(self.classes_):
            diff = X - self.means_[c][None, :]
            quad = np.einsum("ij,jk,ik->i", diff, self.cov_inv_[c], diff)
            scores[:, j] = -0.5 * self.logdet_[c] - 0.5 * quad + np.log(self.priors_[c])
        scores -= np.max(scores, axis=1, keepdims=True)
        exps = np.exp(scores)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def canonical_discriminant_analysis(
    X_completed: np.ndarray,
    y: np.ndarray,
    col_names: Sequence[str],
) -> Dict[str, object]:
    """Compute standardized canonical weights and structure correlations on full task."""
    classes = sorted(np.unique(y).tolist())
    g = len(classes)
    n, p = X_completed.shape
    mu = np.mean(X_completed, axis=0)
    sd = np.std(X_completed, axis=0, ddof=1)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (X_completed - mu) / sd

    H = np.zeros((p, p), dtype=float)
    E = np.zeros((p, p), dtype=float)
    for c in classes:
        Zc = Z[y == c]
        mc = np.mean(Zc, axis=0)
        H += len(Zc) * np.outer(mc, mc)
        E += (Zc - mc).T @ (Zc - mc)

    W = E / max(n - g, 1)
    evals_w, evecs_w = linalg.eigh(0.5 * (W + W.T))
    evals_w = np.clip(evals_w, 1e-10, None)
    W_inv_half = evecs_w @ np.diag(1.0 / np.sqrt(evals_w)) @ evecs_w.T
    # Solve (W^{-1/2} H W^{-1/2}) u = l u -> eigenvectors of E^{-1} H are W^{-1/2} u
    M = W_inv_half @ (0.5 * (H + H.T)) @ W_inv_half
    M = 0.5 * (M + M.T)
    eigvals, eigvecs = linalg.eigh(M)
    idx = np.argsort(eigvals)[::-1]
    n_can = min(p, g - 1)
    eigvals_wh = np.clip(eigvals[idx[:n_can]], 0.0, None)
    # Eigenvalues of E^{-1} H = eigvals_wh / (n - g)
    eigvals_eh = eigvals_wh / max(n - g, 1)
    tot_eh = float(np.sum(eigvals_eh))

    functions = []
    for d in range(n_can):
        u_d = eigvecs[:, idx[d]]
        w_d = W_inv_half @ u_d  # normalized so w_d^T W w_d == 1
        scores = Z @ w_d
        # Deterministic orientation: highest-sorted class (or class 1) has positive mean
        if np.mean(scores[y == classes[-1]]) < np.mean(scores[y == classes[0]]):
            w_d = -w_d
            scores = -scores
        struct_corr = {
            col: float(np.corrcoef(Z[:, j], scores)[0, 1])
            for j, col in enumerate(col_names)
        }
        std_weights = {col: float(w_d[j]) for j, col in enumerate(col_names)}
        group_centroids = {
            str(c): float(np.mean(scores[y == c])) for c in classes
        }
        lam_eh = float(eigvals_eh[d])
        can_r = float(np.sqrt(lam_eh / (1.0 + lam_eh)))
        functions.append(
            {
                "function": f"LD{d + 1}",
                "eigenvalue_EinvH": lam_eh,
                "canonical_corr": can_r,
                "prop_variance": float(lam_eh / tot_eh) if tot_eh > 1e-15 else 1.0,
                "standardized_weights": std_weights,
                "structure_correlations": struct_corr,
                "group_centroids": group_centroids,
            }
        )

    return {"classes": [str(c) for c in classes], "n_canonical": n_can, "functions": functions}


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    classes: List[str],
) -> Dict[str, object]:
    """Compute Accuracy, Balanced Accuracy, Macro-F1, ROC-AUC, and Confusion Matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()

    if len(classes) == 2:
        y_bin = (y_true == classes[1]).astype(int)
        auc = float(roc_auc_score(y_bin, probs[:, 1]))
    else:
        y_idx = np.array([classes.index(v) for v in y_true], dtype=int)
        auc = float(roc_auc_score(y_idx, probs, multi_class="ovr", average="macro"))

    return {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "macro_f1": macro_f1,
        "roc_auc": auc,
        "classes": classes,
        "confusion_matrix": cm,
    }


def _build_classifiers(p: int, min_train_group_n: int) -> List[Tuple[str, object]]:
    """Construct LDA, QDA, Friedman RDA grid, and L2 Logistic Regression suite."""
    gamma_rda = 0.05 if (p >= 10 or min_train_group_n <= p) else 0.0
    qda_gamma = 0.05 if min_train_group_n <= p else 0.0
    clfs: List[Tuple[str, object]] = [
        ("LDA", FriedmanRDA(lam=1.0, gamma=0.0, jitter=1e-6)),
        ("QDA", FriedmanRDA(lam=0.0, gamma=qda_gamma, jitter=1e-6)),
    ]
    for lam in [0.0, 0.25, 0.50, 0.75, 1.0]:
        clfs.append(
            (
                f"RDA(lam={lam:.2f},gam={gamma_rda:.2f})",
                FriedmanRDA(lam=lam, gamma=gamma_rda, jitter=1e-6),
            )
        )
    clfs.append(
        (
            "LogReg_L2_Standard",
            LogisticRegression(C=1.0, l1_ratio=0.0, max_iter=1000, random_state=SEED),
        )
    )
    clfs.append(
        (
            "LogReg_L2_Balanced",
            LogisticRegression(
                C=1.0,
                l1_ratio=0.0,
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
            ),
        )
    )
    return clfs


def run_da_task(
    task_name: str,
    panel_name: str,
    X_raw_df: pd.DataFrame,
    X_full_completed_df: pd.DataFrame,
    y_series: pd.Series,
    group_id_series: pd.Series,
    include_holdout_70_30: bool = False,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Run strict LOMO CV (+ optional 70/30 stratified holdout) and canonical DA."""
    X_raw = X_raw_df.to_numpy(dtype=float)
    X_full = X_full_completed_df.to_numpy(dtype=float)
    y = y_series.astype(str).to_numpy()
    grp_ids = group_id_series.astype(str).to_numpy()
    sample_ids = [str(s) for s in X_raw_df.index]
    col_names = list(X_raw_df.columns)
    classes = sorted(np.unique(y).tolist())
    n, p = X_raw.shape
    uniq_groups = sorted(np.unique(grp_ids).tolist())

    # Minimum class size in any training fold
    class_counts = {c: int(np.sum(y == c)) for c in classes}
    min_train_n = min(class_counts.values()) - 1
    clf_specs = _build_classifiers(p, min_train_n)

    lomo_results = {}
    pred_rows: List[Dict[str, object]] = []

    # Pre-compute leak-free fold-internal EM + StandardScaler splits once per unique group
    fold_cache = []
    for g_id in uniq_groups:
        te_mask = grp_ids == g_id
        tr_mask = ~te_mask
        X_tr_imp, X_te_imp = _impute_test_with_train_em(X_raw[tr_mask], X_raw[te_mask])
        scaler = StandardScaler()
        X_tr_z = scaler.fit_transform(X_tr_imp)
        X_te_z = scaler.transform(X_te_imp)
        fold_cache.append((np.flatnonzero(tr_mask), np.flatnonzero(te_mask), X_tr_z, X_te_z))

    for clf_name, clf_template in clf_specs:
        y_pred_oof = np.empty(n, dtype=object)
        probs_oof = np.empty((n, len(classes)), dtype=float)

        for tr_idx, te_idx, X_tr_z, X_te_z in fold_cache:
            y_tr = y[tr_idx]
            if isinstance(clf_template, FriedmanRDA):
                model = FriedmanRDA(
                    lam=clf_template.lam,
                    gamma=clf_template.gamma,
                    jitter=clf_template.jitter,
                )
            else:
                model = LogisticRegression(
                    C=clf_template.C,
                    l1_ratio=0.0,
                    class_weight=clf_template.class_weight,
                    max_iter=1000,
                    random_state=SEED,
                )
            model.fit(X_tr_z, y_tr)
            p_raw = model.predict_proba(X_te_z)
            # Align columns cleanly to sorted `classes`
            model_cls = [str(c) for c in model.classes_]
            p_aligned = np.zeros((len(te_idx), len(classes)), dtype=float)
            for j_m, cls_m in enumerate(model_cls):
                p_aligned[:, classes.index(cls_m)] = p_raw[:, j_m]
            probs_oof[te_idx] = p_aligned
            y_pred_oof[te_idx] = [classes[k] for k in np.argmax(p_aligned, axis=1)]

        metrics = evaluate_predictions(y, y_pred_oof, probs_oof, classes)
        lomo_results[clf_name] = metrics

        for i in range(n):
            true_idx = classes.index(y[i])
            pred_idx = classes.index(y_pred_oof[i])
            pred_rows.append(
                {
                    "task": task_name,
                    "panel": panel_name,
                    "cv_scheme": "LOMO",
                    "classifier": clf_name,
                    "sample_id": sample_ids[i],
                    "model_group": grp_ids[i],
                    "y_true": str(y[i]),
                    "y_pred": str(y_pred_oof[i]),
                    "correct": int(y[i] == y_pred_oof[i]),
                    "prob_pred": float(probs_oof[i, pred_idx]),
                    "prob_true": float(probs_oof[i, true_idx]),
                }
            )

    # Optional 70/30 stratified holdout (strictly on unique model_groups)
    holdout_results = None
    if include_holdout_70_30 and min(class_counts.values()) >= 4:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
        tr_idx, te_idx = next(sss.split(X_raw, y))
        X_tr_imp, X_te_imp = _impute_test_with_train_em(X_raw[tr_idx], X_raw[te_idx])
        scaler = StandardScaler()
        X_tr_z = scaler.fit_transform(X_tr_imp)
        X_te_z = scaler.transform(X_te_imp)
        holdout_results = {
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "test_class_counts": {c: int(np.sum(y[te_idx] == c)) for c in classes},
            "classifiers": {},
        }
        for clf_name, clf_template in clf_specs:
            if isinstance(clf_template, FriedmanRDA):
                model = FriedmanRDA(
                    lam=clf_template.lam,
                    gamma=clf_template.gamma,
                    jitter=clf_template.jitter,
                )
            else:
                model = LogisticRegression(
                    C=clf_template.C,
                    l1_ratio=0.0,
                    class_weight=clf_template.class_weight,
                    max_iter=1000,
                    random_state=SEED,
                )
            model.fit(X_tr_z, y[tr_idx])
            p_raw = model.predict_proba(X_te_z)
            model_cls = [str(c) for c in model.classes_]
            p_aligned = np.zeros((len(te_idx), len(classes)), dtype=float)
            for j_m, cls_m in enumerate(model_cls):
                p_aligned[:, classes.index(cls_m)] = p_raw[:, j_m]
            y_pred_te = np.array([classes[k] for k in np.argmax(p_aligned, axis=1)], dtype=object)
            holdout_results["classifiers"][clf_name] = evaluate_predictions(
                y[te_idx], y_pred_te, p_aligned, classes
            )
            for local_i, global_i in enumerate(te_idx):
                true_idx = classes.index(y[global_i])
                pred_idx = classes.index(y_pred_te[local_i])
                pred_rows.append(
                    {
                        "task": task_name,
                        "panel": panel_name,
                        "cv_scheme": "holdout_70_30",
                        "classifier": clf_name,
                        "sample_id": sample_ids[global_i],
                        "model_group": grp_ids[global_i],
                        "y_true": str(y[global_i]),
                        "y_pred": str(y_pred_te[local_i]),
                        "correct": int(y[global_i] == y_pred_te[local_i]),
                        "prob_pred": float(p_aligned[local_i, pred_idx]),
                        "prob_true": float(p_aligned[local_i, true_idx]),
                    }
                )

    canonical = canonical_discriminant_analysis(X_full, y, col_names)
    best_clf_bacc = max(lomo_results.items(), key=lambda kv: kv[1]["balanced_accuracy"])
    best_clf_auc = max(lomo_results.items(), key=lambda kv: kv[1]["roc_auc"])

    task_summary = {
        "task": task_name,
        "panel": panel_name,
        "n": int(n),
        "p": int(p),
        "n_unique_groups": int(len(uniq_groups)),
        "class_counts": class_counts,
        "fold_internal_imputation": bool(np.isnan(X_raw).any()),
        "lomo_cv": lomo_results,
        "best_by_balanced_accuracy": {
            "classifier": best_clf_bacc[0],
            "balanced_accuracy": best_clf_bacc[1]["balanced_accuracy"],
            "accuracy": best_clf_bacc[1]["accuracy"],
            "roc_auc": best_clf_bacc[1]["roc_auc"],
        },
        "best_by_roc_auc": {
            "classifier": best_clf_auc[0],
            "roc_auc": best_clf_auc[1]["roc_auc"],
            "balanced_accuracy": best_clf_auc[1]["balanced_accuracy"],
            "accuracy": best_clf_auc[1]["accuracy"],
        },
        "holdout_70_30": holdout_results,
        "canonical_discriminant": canonical,
    }
    return task_summary, pred_rows


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("Module 3: MDS, Three-Layer Clustering, MANOVA/PERMANOVA & Discriminant Analysis")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Load & prepare all canonical panels
    # ------------------------------------------------------------------
    c4 = cd.load_core4()
    c4_raw = c4["main"].copy()
    c4_items = np.array([cd.CORE4_ITEMS[c] for c in cd.CORE4_COLS], dtype=float)
    c4_logit = pd.DataFrame(
        cd.laplace_logit(c4_raw.to_numpy(dtype=float), n_items=c4_items),
        index=c4_raw.index,
        columns=cd.CORE4_COLS,
    )
    c4_meta = add_ecosystem_column(c4["meta_main"])

    # Deduplicated Core-4 (n=52 unique model_groups): max PC1 & group mean
    c4_z, _, _ = zscore_df(c4_logit)
    c4_pc1 = compute_pc1_residual(c4_z)["pc1_scores"]
    c4_meta_tmp = c4_meta.copy()
    c4_meta_tmp["_pc1"] = c4_pc1
    idx_max_pc1 = c4_meta_tmp.groupby("model_group")["_pc1"].idxmax().sort_values()
    c4_u52_raw_pc1 = c4_raw.loc[idx_max_pc1].copy()
    c4_u52_logit_pc1 = c4_logit.loc[idx_max_pc1].copy()
    c4_u52_meta_pc1 = c4_meta.loc[idx_max_pc1].copy()

    c4_u52_raw_mean = c4_raw.groupby(c4_meta["model_group"]).mean().sort_index()
    c4_u52_logit_mean = c4_logit.groupby(c4_meta["model_group"]).mean().sort_index()
    c4_u52_meta_mean = (
        c4_meta.reset_index()
        .drop_duplicates(subset=["model_group"], keep="first")
        .set_index("model_group")
        .reindex(c4_u52_logit_mean.index)
    )

    # Internal-6 (n=97 Logit MVN-EM & complete-case n=57 Logit)
    i6 = cd.load_internal6(min_obs=4)
    i6_raw = i6["scores"].copy()
    i6_meta = add_ecosystem_column(i6["meta"])
    i6_logit_incomplete = pd.DataFrame(
        cd.laplace_logit(i6_raw.to_numpy(dtype=float), eps=0.005),
        index=i6_raw.index,
        columns=cd.INTERNAL6_COLS,
    )
    i6_em = cd.mvn_em(i6_logit_incomplete.to_numpy(dtype=float))
    i6_logit_em = pd.DataFrame(
        i6_em["X_completed"], index=i6_raw.index, columns=cd.INTERNAL6_COLS
    )

    i6_cc_raw = i6["complete_scores"].copy()
    i6_cc_meta = add_ecosystem_column(i6["complete_meta"])
    i6_cc_logit = pd.DataFrame(
        cd.laplace_logit(i6_cc_raw.to_numpy(dtype=float), eps=0.005),
        index=i6_cc_raw.index,
        columns=cd.INTERNAL6_COLS,
    )

    # Broad-10 (n=83 Logit MVN-EM)
    b10 = cd.load_broad10(min_obs=7)
    b10_raw = b10["scores"].copy()
    b10_meta = add_ecosystem_column(b10["meta"])
    b10_logit_incomplete = pd.DataFrame(
        cd.laplace_logit(b10_raw.to_numpy(dtype=float), eps=0.005),
        index=b10_raw.index,
        columns=cd.BROAD10_COLS,
    )
    b10_em = cd.mvn_em(b10_logit_incomplete.to_numpy(dtype=float))
    b10_logit_em = pd.DataFrame(
        b10_em["X_completed"], index=b10_raw.index, columns=cd.BROAD10_COLS
    )

    # ECI-Residual complete-case 9-benchmark space (n=50, p=9, zero imputation)
    er = cd.load_eci_residuals()
    er9 = er["resid9_cc"].copy()
    er9_meta = add_ecosystem_column(er["meta9_cc"])

    print(
        f"Loaded panels: Core-4 (n={len(c4_raw)}, u={len(c4_u52_raw_pc1)}), "
        f"Internal-6 (n={len(i6_raw)}, cc={len(i6_cc_raw)}), "
        f"Broad-10 (n={len(b10_raw)}), ECI-Resid9-CC (n={len(er9)})"
    )

    # ------------------------------------------------------------------
    # Block 1: MDS & Three-Layer Clustering
    # ------------------------------------------------------------------
    print("\n[Block 1] Running MDS, Hopkins, Ward+Gap, GMM (BIC/ICL), Bootstrap & CA...")
    c4_clust, _ = run_mds_and_clustering_panel(
        "Core-4 (Logit, n=54, p=4)", c4_raw, c4_logit, c4_meta, is_residual=False, seed=SEED
    )
    i6_clust, i6_export = run_mds_and_clustering_panel(
        "Internal-6 (Logit MVN-EM, n=97, p=6)",
        i6_raw,
        i6_logit_em,
        i6_meta,
        is_residual=False,
        seed=SEED + 1000,
    )
    b10_clust, b10_export = run_mds_and_clustering_panel(
        "Broad-10 (Logit MVN-EM, n=83, p=10)",
        b10_raw,
        b10_logit_em,
        b10_meta,
        is_residual=False,
        seed=SEED + 2000,
    )
    er9_clust, er9_export = run_mds_and_clustering_panel(
        "ECI-Residual-9 Complete-Case (n=50, p=9)",
        er9,
        er9,
        er9_meta,
        is_residual=True,
        seed=SEED + 3000,
    )

    # Export MDS + Cluster CSVs
    i6_export.to_csv(RESULTS_DIR / "internal6_mds_clusters.csv")
    b10_export.to_csv(RESULTS_DIR / "broad10_mds_clusters.csv")
    er9_export.to_csv(RESULTS_DIR / "eci_resid9_mds_clusters.csv")

    # ------------------------------------------------------------------
    # Block 2: Multivariate Group Inference & Confounding Decomposition
    # ------------------------------------------------------------------
    print("\n[Block 2] Running Box's M, Hotelling T^2, MANOVA, PERMANOVA/PERMDISP & Post-hoc...")
    manova_results = {
        "core4_n54_raw": run_panel_group_inference(
            "Core-4 Raw (n=54)", c4_raw, c4_raw, c4_meta, include_year=False, seed=SEED + 10
        ),
        "core4_n54_logit": run_panel_group_inference(
            "Core-4 Logit (n=54)", c4_logit, c4_raw, c4_meta, include_year=False, seed=SEED + 20
        ),
        "core4_u52_maxpc1_raw": run_panel_group_inference(
            "Core-4 Unique-52 MaxPC1 Raw",
            c4_u52_raw_pc1,
            c4_u52_raw_pc1,
            c4_u52_meta_pc1,
            include_year=False,
            seed=SEED + 30,
        ),
        "core4_u52_maxpc1_logit": run_panel_group_inference(
            "Core-4 Unique-52 MaxPC1 Logit",
            c4_u52_logit_pc1,
            c4_u52_raw_pc1,
            c4_u52_meta_pc1,
            include_year=False,
            seed=SEED + 40,
        ),
        "core4_u52_mean_logit": run_panel_group_inference(
            "Core-4 Unique-52 GroupMean Logit",
            c4_u52_logit_mean,
            c4_u52_raw_mean,
            c4_u52_meta_mean,
            include_year=False,
            seed=SEED + 50,
        ),
        "internal6_n97_logit_em": run_panel_group_inference(
            "Internal-6 Logit MVN-EM (n=97)",
            i6_logit_em,
            i6_raw,
            i6_meta,
            include_year=True,
            seed=SEED + 60,
        ),
        "internal6_cc57_logit": run_panel_group_inference(
            "Internal-6 Complete-Case Logit (n=57)",
            i6_cc_logit,
            i6_cc_raw,
            i6_cc_meta,
            include_year=True,
            seed=SEED + 70,
        ),
        "broad10_n83_logit_em": run_panel_group_inference(
            "Broad-10 Logit MVN-EM (n=83)",
            b10_logit_em,
            b10_raw,
            b10_meta,
            include_year=True,
            seed=SEED + 80,
        ),
    }

    # ------------------------------------------------------------------
    # Block 3: Supervised Discriminant Analysis (Strict LOMO CV)
    # ------------------------------------------------------------------
    print("\n[Block 3] Running Strict LOMO-CV Discriminant Analysis (LDA/QDA/RDA/LogReg)...")
    da_results: Dict[str, object] = {}
    all_pred_rows: List[Dict[str, object]] = []

    # Task A: USA vs China
    c4_uc_mask = c4_meta["country_group"].isin(["USA", "China"])
    for key, df_use, label in [
        ("taskA_core4_raw_usa_china", c4_raw, "Core-4 Raw"),
        ("taskA_core4_logit_usa_china", c4_logit, "Core-4 Logit"),
    ]:
        res, rows = run_da_task(
            key,
            label,
            df_use.loc[c4_uc_mask],
            df_use.loc[c4_uc_mask],
            c4_meta.loc[c4_uc_mask, "country_group"],
            c4_meta.loc[c4_uc_mask, "model_group"],
        )
        da_results[key] = res
        all_pred_rows.extend(rows)

    i6_uc_mask = i6_meta["country_group"].isin(["USA", "China"])
    res, rows = run_da_task(
        "taskA_internal6_logit_usa_china",
        "Internal-6 Logit",
        i6_logit_incomplete.loc[i6_uc_mask],
        i6_logit_em.loc[i6_uc_mask],
        i6_meta.loc[i6_uc_mask, "country_group"],
        pd.Series(i6_meta.index[i6_uc_mask], index=i6_meta.index[i6_uc_mask]),
    )
    da_results["taskA_internal6_logit_usa_china"] = res
    all_pred_rows.extend(rows)

    b10_uc_mask = b10_meta["country_group"].isin(["USA", "China"])
    res, rows = run_da_task(
        "taskA_broad10_logit_usa_china",
        "Broad-10 Logit",
        b10_logit_incomplete.loc[b10_uc_mask],
        b10_logit_em.loc[b10_uc_mask],
        b10_meta.loc[b10_uc_mask, "country_group"],
        pd.Series(b10_meta.index[b10_uc_mask], index=b10_meta.index[b10_uc_mask]),
    )
    da_results["taskA_broad10_logit_usa_china"] = res
    all_pred_rows.extend(rows)

    # Task B: 3-Tier Ecosystem on Internal-6 (n=88)
    i6_eco_mask = i6_meta["ecosystem"].isin(["US-Closed", "China-Closed", "China-Open"])
    res, rows = run_da_task(
        "taskB_internal6_logit_ecosystem3",
        "Internal-6 Logit",
        i6_logit_incomplete.loc[i6_eco_mask],
        i6_logit_em.loc[i6_eco_mask],
        i6_meta.loc[i6_eco_mask, "ecosystem"],
        pd.Series(i6_meta.index[i6_eco_mask], index=i6_meta.index[i6_eco_mask]),
    )
    da_results["taskB_internal6_logit_ecosystem3"] = res
    all_pred_rows.extend(rows)

    # Task C: Release Era 2025 vs 2026 on Internal-6 (n=97) and Broad-10 (n=83)
    i6_yr = i6_meta["year"].astype(int).astype(str)
    res, rows = run_da_task(
        "taskC_internal6_logit_year",
        "Internal-6 Logit",
        i6_logit_incomplete,
        i6_logit_em,
        i6_yr,
        pd.Series(i6_meta.index, index=i6_meta.index),
    )
    da_results["taskC_internal6_logit_year"] = res
    all_pred_rows.extend(rows)

    b10_yr = b10_meta["year"].astype(int).astype(str)
    res, rows = run_da_task(
        "taskC_broad10_logit_year",
        "Broad-10 Logit",
        b10_logit_incomplete,
        b10_logit_em,
        b10_yr,
        pd.Series(b10_meta.index, index=b10_meta.index),
    )
    da_results["taskC_broad10_logit_year"] = res
    all_pred_rows.extend(rows)

    # Task D: Cluster Validation LDA/RDA (LOMO CV + 70/30 Stratified Holdout)
    # Run on both Ward-best and Ward-K=3 (for multi-tier validation) plus GMM-ge2
    for task_key, panel_lbl, X_inc, X_cmp, cl_col, export_df in [
        (
            "taskD_internal6_ward_best",
            "Internal-6 Logit",
            i6_logit_incomplete,
            i6_logit_em,
            "ward_best",
            i6_export,
        ),
        (
            "taskD_internal6_ward_k3",
            "Internal-6 Logit",
            i6_logit_incomplete,
            i6_logit_em,
            "ward_k3",
            i6_export,
        ),
        (
            "taskD_internal6_gmm_ge2",
            "Internal-6 Logit",
            i6_logit_incomplete,
            i6_logit_em,
            "gmm_ge2_best",
            i6_export,
        ),
        (
            "taskD_broad10_ward_best",
            "Broad-10 Logit",
            b10_logit_incomplete,
            b10_logit_em,
            "ward_best",
            b10_export,
        ),
        (
            "taskD_broad10_ward_k3",
            "Broad-10 Logit",
            b10_logit_incomplete,
            b10_logit_em,
            "ward_k3",
            b10_export,
        ),
        (
            "taskD_broad10_gmm_ge2",
            "Broad-10 Logit",
            b10_logit_incomplete,
            b10_logit_em,
            "gmm_ge2_best",
            b10_export,
        ),
    ]:
        cl_y = pd.Series(
            [f"Tier_{v}" for v in export_df[cl_col].to_numpy()], index=X_inc.index
        )
        if cl_y.value_counts().min() < 3:
            continue
        res, rows = run_da_task(
            task_key,
            panel_lbl,
            X_inc,
            X_cmp,
            cl_y,
            pd.Series(X_inc.index, index=X_inc.index),
            include_holdout_70_30=True,
        )
        da_results[task_key] = res
        all_pred_rows.extend(rows)

    pred_df = pd.DataFrame(all_pred_rows)
    assert not pred_df.isna().any().any(), "Unexpected NaNs in da_cv_predictions.csv!"
    pred_df.to_csv(RESULTS_DIR / "da_cv_predictions.csv", index=False)

    # ------------------------------------------------------------------
    # Assemble & write strict JSON summary
    # ------------------------------------------------------------------
    payload = {
        "metadata": {
            "module": "03_cluster_manova_da",
            "source_url": cd.SOURCE_URL,
            "snapshot_date": cd.SNAPSHOT_DATE,
            "seed": SEED,
            "environment": cd.log_environment(),
            "mvn_em_convergence": {
                "internal6": {
                    "n_iter": int(i6_em["n_iter"]),
                    "converged": bool(i6_em["converged"]),
                    "max_diff": float(i6_em["max_diff"]),
                },
                "broad10": {
                    "n_iter": int(b10_em["n_iter"]),
                    "converged": bool(b10_em["converged"]),
                    "max_diff": float(b10_em["max_diff"]),
                },
            },
        },
        "block1_mds_and_clustering": {
            "core4": c4_clust,
            "internal6": i6_clust,
            "broad10": b10_clust,
            "eci_resid9_cc": er9_clust,
        },
        "block2_group_inference": manova_results,
        "block3_discriminant_analysis": da_results,
    }

    safe_payload = to_json_safe(payload)
    json_path = RESULTS_DIR / "module3_cluster_manova_da.json"
    json_path.write_text(
        json.dumps(safe_payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nSaved outputs:")
    for p_out in [
        json_path,
        RESULTS_DIR / "internal6_mds_clusters.csv",
        RESULTS_DIR / "broad10_mds_clusters.csv",
        RESULTS_DIR / "eci_resid9_mds_clusters.csv",
        RESULTS_DIR / "da_cv_predictions.csv",
    ]:
        print(f"  - {p_out} ({p_out.stat().st_size:,} bytes)")
    print("Done cleanly with zero NaNs/Inf in JSON & CV predictions!")


if __name__ == "__main__":
    main()
