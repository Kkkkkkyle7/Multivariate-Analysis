"""Independent Dual-Implementation Numerical Verification (Module 4).

Public Data Source:
    Epoch AI Capabilities & Benchmarking Hub (frozen snapshot 2026-11-14)
    Download URL: https://epoch.ai/data/benchmark_data.zip
    Local Frozen Archive: data/Epoch_benchmark_data_20261114.zip
    Expected SHA256: 2c3df4dba84e0259e16dc02d77d66567bcdb606959b5b8faa288c38fa8368bc4

Runtime & Architectural Independence:
    - Executed under an independent Python 3.13 + statsmodels 0.14.6 runtime
      without importing scikit-learn or any primary pipeline module.
    - Imports ZERO code from common_data.py, 01_core4_scale_cv.py,
      02_multidomain_efa_cca_eci.py, or 03_cluster_manova_da.py.
    - Re-reads the frozen ZIP archive directly from scratch using only numpy,
      pandas, scipy.linalg (svd, qr, cholesky, cho_factor, cho_solve,
      solve_triangular), scipy.stats, and statsmodels 0.14.6.
    - Cross-checks all 7 verification pillars against saved Modules 1-3 JSON/CSV
      outputs AND against the archived baseline reference in data/baseline_reference/.

Outputs:
    - checks/dual_verification_report.json
    - checks/dual_verification_table.csv
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy
from scipy import linalg, stats
import statsmodels
import statsmodels.api as sm
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import (
    OLSInfluence,
    variance_inflation_factor,
)

# ---------------------------------------------------------------------------
# Constants & Paths (Strictly Self-Contained)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_ZIP = ROOT / "data" / "Epoch_benchmark_data_20261114.zip"
RESULTS_DIR = ROOT / "results"
DATASETS_DIR = RESULTS_DIR / "datasets"
CHECKS_DIR = ROOT / "checks"
BASELINE_RESULTS_DIR = ROOT / "data" / "baseline_reference"

SOURCE_URL = "https://epoch.ai/data/benchmark_data.zip"
SNAPSHOT_DATE = "2026-11-14"
EXPECTED_SHA256 = (
    "2c3df4dba84e0259e16dc02d77d66567bcdb606959b5b8faa288c38fa8368bc4"
)

TOL_DATA = 1e-12
TOL_CV = 1e-11
TOL_GLOBAL = 1e-10

CORE4_COLS = [
    "gpqa_diamond",
    "otis_mock_aime_2024_2025",
    "simpleqa_verified",
    "chess_puzzles",
]
CORE4_ITEMS = np.array([198.0, 45.0, 1000.0, 100.0], dtype=float)

INTERNAL6_COLS = [
    "gpqa_diamond",
    "otis_mock_aime_2024_2025",
    "frontiermath_tiers_1_3_v2",
    "simpleqa_verified",
    "chess_puzzles",
    "mystery_game_puzzles",
]

BROAD10_SPECS: List[Tuple[str, str, str, float]] = [
    ("gpqa_diamond", "gpqa_diamond.csv", "mean_score", 1.0),
    ("otis_mock_aime_2024_2025", "otis_mock_aime_2024_2025.csv", "mean_score", 1.0),
    ("frontiermath_tiers_1_3_v2", "frontiermath_tiers_1_3_v2.csv", "mean_score", 1.0),
    ("critpt_external", "critpt_external.csv", "Accuracy", 1.0),
    ("scicode_external", "scicode_external.csv", "Score", 1.0),
    ("arc_agi_2_external", "arc_agi_2_external.csv", "Score", 1.0),
    ("dtbench_external", "dtbench_external.csv", "Accuracy", 1.0),
    ("simpleqa_verified", "simpleqa_verified.csv", "mean_score", 1.0),
    ("chess_puzzles", "chess_puzzles.csv", "mean_score", 1.0),
    ("mystery_game_puzzles", "mystery_game_puzzles.csv", "mean_score", 1.0),
]
BROAD10_COLS = [spec[0] for spec in BROAD10_SPECS]

ECI_CLEAN9_NAMES = [
    "GPQA diamond",
    "OTIS Mock AIME 2024-2025",
    "DTBench",
    "LMCA",
    "FrontierMath-Tiers-1-3-v2-Private",
    "SimpleQA Verified",
    "Chess Puzzles",
    "Mystery Game Puzzles",
    "FrontierMath-Tier-4-v2-Private",
]


# ---------------------------------------------------------------------------
# Verification Recorder
# ---------------------------------------------------------------------------


class VerificationTracker:
    """Collects verification checks, computes diffs, and enforces tolerances."""

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def record_numeric(
        self,
        category: str,
        metric: str,
        primary: float,
        verify: float,
        tol: float = TOL_GLOBAL,
    ) -> float:
        p_val = float(primary)
        v_val = float(verify)
        diff = abs(p_val - v_val)
        status = "PASS" if (np.isfinite(diff) and diff < tol) else "FAIL"
        self.rows.append(
            {
                "Check_Category": category,
                "Metric": metric,
                "Primary_Py311": p_val,
                "Verify_Py313_SM": v_val,
                "Abs_Diff": diff,
                "Status": status,
                "_tol": tol,
            }
        )
        return diff

    def record_exact_match(
        self,
        category: str,
        metric: str,
        primary: Any,
        verify: Any,
    ) -> None:
        matched = primary == verify
        self.rows.append(
            {
                "Check_Category": category,
                "Metric": metric,
                "Primary_Py311": str(primary),
                "Verify_Py313_SM": str(verify),
                "Abs_Diff": 0.0 if matched else float("nan"),
                "Status": "PASS" if matched else "FAIL",
                "_tol": 0.0,
            }
        )

    def record_sequence_match(
        self,
        category: str,
        metric: str,
        primary_seq: Sequence[Any],
        verify_seq: Sequence[Any],
    ) -> None:
        """Verify exact elementwise sequence equality with compact digest summary."""
        p_list = [str(x) for x in primary_seq]
        v_list = [str(x) for x in verify_seq]
        matched = p_list == v_list
        p_hash = hashlib.sha256("\n".join(p_list).encode("utf-8")).hexdigest()[:16]
        v_hash = hashlib.sha256("\n".join(v_list).encode("utf-8")).hexdigest()[:16]
        n_mismatch = (
            sum(1 for a, b in zip(p_list, v_list) if a != b)
            + abs(len(p_list) - len(v_list))
        )
        self.rows.append(
            {
                "Check_Category": category,
                "Metric": metric,
                "Primary_Py311": f"n={len(p_list)};sha256={p_hash}",
                "Verify_Py313_SM": f"n={len(v_list)};sha256={v_hash}",
                "Abs_Diff": float(n_mismatch),
                "Status": "PASS" if matched else "FAIL",
                "_tol": 0.0,
            }
        )

    def to_dataframe(self) -> pd.DataFrame:
        cols = [
            "Check_Category",
            "Metric",
            "Primary_Py311",
            "Verify_Py313_SM",
            "Abs_Diff",
            "Status",
        ]
        return pd.DataFrame([{c: r[c] for c in cols} for r in self.rows])

    def summarize(self) -> Dict[str, Any]:
        total = len(self.rows)
        passed = sum(1 for r in self.rows if r["Status"] == "PASS")
        failed = total - passed
        numeric_diffs = [
            (r["Abs_Diff"], r["Check_Category"], r["Metric"])
            for r in self.rows
            if isinstance(r["Abs_Diff"], float) and np.isfinite(r["Abs_Diff"])
        ]
        if numeric_diffs:
            worst_diff, worst_cat, worst_met = max(numeric_diffs, key=lambda x: x[0])
        else:
            worst_diff, worst_cat, worst_met = 0.0, "", ""

        by_cat: Dict[str, Dict[str, Any]] = {}
        for r in self.rows:
            cat = r["Check_Category"]
            entry = by_cat.setdefault(
                cat,
                {"n_checks": 0, "n_passed": 0, "n_failed": 0, "max_abs_diff": 0.0},
            )
            entry["n_checks"] += 1
            if r["Status"] == "PASS":
                entry["n_passed"] += 1
            else:
                entry["n_failed"] += 1
            if np.isfinite(r["Abs_Diff"]) and r["Abs_Diff"] > entry["max_abs_diff"]:
                entry["max_abs_diff"] = float(r["Abs_Diff"])

        return {
            "total_checks": total,
            "passed_checks": passed,
            "failed_checks": failed,
            "all_passed": failed == 0,
            "overall_max_abs_diff": float(worst_diff),
            "worst_check": f"{worst_cat} :: {worst_met}",
            "category_summary": by_cat,
        }


# ---------------------------------------------------------------------------
# Independent Raw Archive Parsing & Cohort Reconstruction
# ---------------------------------------------------------------------------


def compute_sha256(path: Path) -> str:
    """Compute SHA256 digest of a file using streaming chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def map_country_group(val: object) -> str:
    """Map raw organization country string to canonical analytical group."""
    if pd.isna(val):
        return "Other/Unknown"
    text = str(val).strip()
    if text == "United States of America":
        return "USA"
    if text == "China":
        return "China"
    if "China" in text and "United States" in text:
        return "USA-China"
    if text in {"France", "United Kingdom", "Germany"} or "France" in text:
        return "Europe"
    return "Other"


def map_open_status(val: object) -> str:
    """Map raw accessibility label to Open / Closed / Unknown."""
    if pd.isna(val):
        return "Unknown"
    text = str(val).strip()
    if text.startswith("Open weights"):
        return "Open"
    if text in {"API access", "Hosted access (no API)", "Limited access", "Unreleased"}:
        return "Closed"
    return "Unknown"


def map_ecosystem(country_group: str, open_status: str) -> str:
    """Map (country_group, open_status) to ecosystem stratum."""
    if country_group == "USA" and open_status == "Closed":
        return "US-Closed"
    if country_group == "China" and open_status == "Closed":
        return "China-Closed"
    if country_group == "China" and open_status == "Open":
        return "China-Open"
    if country_group == "USA" and open_status == "Open":
        return "US-Open"
    return "Other"


def read_version_metadata(zf: zipfile.ZipFile) -> pd.DataFrame:
    """Load deduplicated model_metadata.csv indexed by model_version."""
    with zf.open("model_metadata.csv") as fh:
        meta = pd.read_csv(fh)
    meta = meta.dropna(subset=["model_version"]).copy()
    meta = meta.sort_values(["model_version", "date"], na_position="last")
    meta = meta.drop_duplicates(subset=["model_version"], keep="first")
    meta["date_dt"] = pd.to_datetime(meta["date"], utc=True, errors="coerce")
    meta["year"] = meta["date_dt"].dt.year
    meta["country_group"] = meta["country"].map(map_country_group)
    meta["open_status"] = meta["accessibility"].map(map_open_status)
    return meta.set_index("model_version")


def read_group_metadata(zf: zipfile.ZipFile) -> pd.DataFrame:
    """Aggregate model metadata to model_group level and join official ECI."""
    meta = read_version_metadata(zf).reset_index()
    meta = meta.dropna(subset=["model_group"]).copy()

    def _first_valid(s: pd.Series) -> Any:
        valid = s.dropna()
        return valid.iloc[0] if len(valid) > 0 else np.nan

    def _mode_valid(s: pd.Series) -> Any:
        valid = s.dropna()
        if len(valid) == 0:
            return np.nan
        modes = valid.mode()
        return modes.iloc[0] if len(modes) > 0 else valid.iloc[0]

    grp = (
        meta.sort_values(["model_group", "date_dt"], na_position="last")
        .groupby("model_group", as_index=False)
        .agg(
            date=("date", _first_valid),
            date_dt=("date_dt", "min"),
            organization=("organization", _mode_valid),
            country=("country", _mode_valid),
            accessibility=("accessibility", _mode_valid),
            n_versions=("model_version", "nunique"),
        )
    )
    grp["year"] = grp["date_dt"].dt.year
    grp["country_group"] = grp["country"].map(map_country_group)
    grp["open_status"] = grp["accessibility"].map(map_open_status)

    with zf.open("epoch_capabilities_index/eci_scores.csv") as fh:
        eci = pd.read_csv(fh)
    eci_cols = [
        "Model",
        "eci",
        "eci_ci_low",
        "eci_ci_high",
        "Organization",
        "Country (of organization)",
        "Accessibility group",
    ]
    grp = grp.merge(
        eci[eci_cols].rename(columns={"Model": "model_group"}),
        on="model_group",
        how="left",
    )

    fill_c = grp["country"].isna() & grp["Country (of organization)"].notna()
    grp.loc[fill_c, "country"] = grp.loc[fill_c, "Country (of organization)"]
    grp["country_group"] = grp["country"].map(map_country_group)

    fill_a = grp["open_status"].eq("Unknown") & grp["Accessibility group"].notna()
    grp.loc[fill_a & grp["Accessibility group"].eq("Open weights"), "open_status"] = "Open"
    grp.loc[fill_a & grp["Accessibility group"].eq("Closed weights"), "open_status"] = "Closed"

    grp["ecosystem"] = [
        map_ecosystem(c, o)
        for c, o in zip(grp["country_group"], grp["open_status"])
    ]
    return grp.set_index("model_group")


def rebuild_all_cohorts(zip_path: Path) -> Dict[str, Any]:
    """Independently reconstruct Core-4, Internal-6, Broad-10, and ECI-Resid9-CC."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        meta_mv = read_version_metadata(zf)
        grp_meta = read_group_metadata(zf)
        mv_to_grp = meta_mv["model_group"]

        # --- Core-4 ---
        c4_tables: Dict[str, pd.DataFrame] = {}
        for col in CORE4_COLS:
            with zf.open(f"{col}.csv") as fh:
                df = pd.read_csv(fh)
            df = df.dropna(subset=["Model version", "mean_score"]).set_index(
                "Model version"
            )
            if not df.index.is_unique:
                raise ValueError(f"Duplicate Model version in {col}.csv")
            c4_tables[col] = df

        all4 = (
            pd.concat(
                [c4_tables[col]["mean_score"].rename(col) for col in CORE4_COLS],
                axis=1,
            )
            .dropna()
            .sort_index()
        )
        rel_dt = pd.to_datetime(
            meta_mv.reindex(all4.index)["date"], utc=True, errors="raise"
        )
        recent61 = all4.loc[
            (rel_dt >= pd.Timestamp("2026-01-01", tz="UTC"))
            & (rel_dt <= pd.Timestamp(f"{SNAPSHOT_DATE} 23:59:59", tz="UTC"))
        ]
        sq_started = pd.to_datetime(
            c4_tables["simpleqa_verified"].reindex(recent61.index)["Started at"],
            utc=True,
            errors="raise",
        )
        flagged7 = list(
            recent61.index[sq_started < pd.Timestamp("2026-08-27", tz="UTC")]
        )
        main54 = recent61.drop(index=flagged7)
        meta_main54 = meta_mv.reindex(main54.index).copy()
        meta_main54["eci"] = meta_main54["model_group"].map(grp_meta["eci"])

        # --- Helper for model_group aggregation (max score per group) ---
        def _agg_to_group(
            csv_name: str, score_col: str, scale: float
        ) -> Tuple[pd.Series, pd.Series]:
            with zf.open(csv_name) as fh:
                raw_df = pd.read_csv(fh)
            raw_df["score_num"] = pd.to_numeric(raw_df[score_col], errors="coerce") * scale
            raw_df = raw_df.dropna(subset=["Model version", "score_num"]).copy()
            raw_df["model_group"] = raw_df["Model version"].map(mv_to_grp)
            raw_df = raw_df.dropna(subset=["model_group"])

            flagged_grp = pd.Series(
                False, index=raw_df["model_group"].unique(), dtype=bool
            )
            if "Started at" in raw_df.columns and csv_name == "simpleqa_verified.csv":
                raw_df["started_dt"] = pd.to_datetime(
                    raw_df["Started at"], utc=True, errors="coerce"
                )
                idx_max = raw_df.groupby("model_group")["score_num"].idxmax()
                best_rows = raw_df.loc[idx_max].set_index("model_group")
                flagged_grp = best_rows["started_dt"] < pd.Timestamp(
                    "2026-08-27", tz="UTC"
                )
            grp_max = raw_df.groupby("model_group")["score_num"].max().clip(0.0, 1.0)
            return grp_max, flagged_grp

        valid_2025_2026 = grp_meta.index[
            (grp_meta["date_dt"] >= pd.Timestamp("2025-01-01", tz="UTC"))
            & (grp_meta["date_dt"] <= pd.Timestamp(f"{SNAPSHOT_DATE} 23:59:59", tz="UTC"))
        ]

        # --- Internal-6 ---
        i6_cols_map: Dict[str, pd.Series] = {}
        i6_sq_flag = pd.Series(dtype=bool)
        for col in INTERNAL6_COLS:
            s_grp, flg = _agg_to_group(f"{col}.csv", "mean_score", 1.0)
            i6_cols_map[col] = s_grp
            if col == "simpleqa_verified":
                i6_sq_flag = flg
        i6_mat = pd.DataFrame(i6_cols_map).sort_index()
        i6_mat = i6_mat.loc[i6_mat.index.intersection(valid_2025_2026)]
        i6_mat = i6_mat.loc[i6_mat.notna().sum(axis=1) >= 4].sort_index()
        i6_meta = grp_meta.reindex(i6_mat.index).copy()
        i6_meta["simpleqa_pre0827"] = (
            i6_meta.index.map(i6_sq_flag).fillna(False).astype(bool)
        )
        i6_cc = i6_mat.dropna()

        # --- Broad-10 ---
        b10_cols_map: Dict[str, pd.Series] = {}
        b10_sq_flag = pd.Series(dtype=bool)
        for key, csv_name, score_col, scale in BROAD10_SPECS:
            s_grp, flg = _agg_to_group(csv_name, score_col, scale)
            b10_cols_map[key] = s_grp
            if key == "simpleqa_verified":
                b10_sq_flag = flg
        b10_mat = pd.DataFrame(b10_cols_map).sort_index()
        b10_mat = b10_mat.loc[b10_mat.index.intersection(valid_2025_2026)]
        b10_mat = b10_mat.loc[b10_mat.notna().sum(axis=1) >= 7].sort_index()
        b10_meta = grp_meta.reindex(b10_mat.index).copy()
        b10_meta["simpleqa_pre0827"] = (
            b10_meta.index.map(b10_sq_flag).fillna(False).astype(bool)
        )
        b10_cc = b10_mat.dropna()

        # --- ECI-Resid9-CC ---
        with zf.open("epoch_capabilities_index/processed_data_for_eci.csv") as fh:
            proc_eci = pd.read_csv(fh)
        with zf.open("epoch_capabilities_index/eci_scores.csv") as fh:
            eci_df = pd.read_csv(fh)
        with zf.open("epoch_capabilities_index/edi_scores.csv") as fh:
            edi_df = pd.read_csv(fh)

        merged = proc_eci.merge(
            eci_df[
                [
                    "Model",
                    "eci",
                    "date",
                    "Organization",
                    "Country (of organization)",
                    "Accessibility group",
                ]
            ],
            on="Model",
            how="left",
            suffixes=("", "_eci"),
        ).merge(
            edi_df[["benchmark_name", "edi", "estimated_slope_scaled"]],
            left_on="benchmark",
            right_on="benchmark_name",
            how="left",
        )
        logits = merged["estimated_slope_scaled"] * (merged["eci"] - merged["edi"])
        merged["pred_eci_1d"] = 1.0 / (1.0 + np.exp(-logits))
        merged["resid_eci_1d"] = merged["performance"] - merged["pred_eci_1d"]
        merged["date_dt"] = pd.to_datetime(merged["date_eci"], utc=True, errors="coerce")

        recent_eci = merged.loc[
            merged["date_dt"] >= pd.Timestamp("2025-01-01", tz="UTC")
        ]
        resid9_cc = (
            recent_eci.pivot_table(
                index="Model",
                columns="benchmark",
                values="resid_eci_1d",
                aggfunc="mean",
            )
            .reindex(columns=ECI_CLEAN9_NAMES)
            .dropna()
            .sort_index()
        )
        resid9_meta = grp_meta.reindex(resid9_cc.index).copy()

    return {
        "core4_main54": main54,
        "core4_recent61": recent61,
        "core4_flagged7": flagged7,
        "core4_meta54": meta_main54,
        "core4_all4_n": len(all4),
        "internal6_scores": i6_mat,
        "internal6_meta": i6_meta,
        "internal6_cc": i6_cc,
        "broad10_scores": b10_mat,
        "broad10_meta": b10_meta,
        "broad10_cc": b10_cc,
        "eci_resid9_cc": resid9_cc,
        "eci_resid9_meta": resid9_meta,
    }


# ---------------------------------------------------------------------------
# Independent Mathematical Primitives (SVD / QR / Cholesky / statsmodels)
# ---------------------------------------------------------------------------


def logit_transform(
    x: np.ndarray,
    n_items: Optional[np.ndarray] = None,
    eps: float = 0.005,
) -> np.ndarray:
    """Elementwise bounded-proportion logit via item-count Laplace or eps squeeze."""
    arr = np.asarray(x, dtype=float)
    if n_items is not None:
        nv = np.asarray(n_items, dtype=float)
        p_star = (arr * nv + 0.5) / (nv + 1.0)
    else:
        p_star = arr * (1.0 - 2.0 * eps) + eps
    p_star = np.clip(p_star, 1e-9, 1.0 - 1e-9)
    return np.log(p_star / (1.0 - p_star))


def sigmoid(y: np.ndarray) -> np.ndarray:
    """Logistic inverse mapping R -> (0, 1)."""
    return 1.0 / (1.0 + np.exp(-np.asarray(y, dtype=float)))


def pca_via_svd(x: np.ndarray, ddof: int = 0) -> Dict[str, np.ndarray]:
    """Standardized PCA purely via scipy.linalg.svd (zero eigh / eig)."""
    arr = np.asarray(x, dtype=float)
    n, p = arr.shape
    mu = np.mean(arr, axis=0)
    sd = np.std(arr, axis=0, ddof=ddof)
    z = (arr - mu) / sd
    denom = np.sqrt(float(n - ddof))
    u, s, vt = linalg.svd(z / denom, full_matrices=False)
    ev = s ** 2
    v = vt.T.copy()
    # Canonical deterministic sign convention: max-abs entry per column positive
    for j in range(p):
        if v[int(np.argmax(np.abs(v[:, j]))), j] < 0.0:
            v[:, j] *= -1.0
    ratios = ev / np.sum(ev)
    corr_loadings = v * np.sqrt(np.clip(ev, 0.0, None))[None, :]
    scores = z @ v

    residuals: Dict[int, np.ndarray] = {}
    for k in (1, 2):
        ez = z - scores[:, :k] @ v[:, :k].T
        mse_z = np.mean(ez ** 2, axis=0)
        residuals[k] = 100.0 * np.sqrt(mse_z) * sd

    return {
        "mu": mu,
        "sd": sd,
        "z": z,
        "eigenvalues": ev,
        "ratios": ratios,
        "eigenvectors": v,
        "corr_loadings": corr_loadings,
        "scores": scores,
        "rmse_pp": residuals,
    }


def kmo_bartlett_via_cholesky(x: np.ndarray) -> Dict[str, float]:
    """Compute KMO and Bartlett's chi2 via Cholesky factorization (zero inv/slogdet)."""
    arr = np.asarray(x, dtype=float)
    n, p = arr.shape
    xc = arr - np.mean(arr, axis=0)
    sd = np.std(arr, axis=0, ddof=1)
    z = xc / sd
    r_mat = (z.T @ z) / float(n - 1)
    r_mat = 0.5 * (r_mat + r_mat.T)
    np.fill_diagonal(r_mat, 1.0)

    # Cholesky factor L such that R = L L^T
    chol_lower = linalg.cholesky(r_mat, lower=True)
    logdet = float(2.0 * np.sum(np.log(np.diag(chol_lower))))

    # Solve R @ R_inv = I via triangular Cholesky solve
    r_inv = linalg.cho_solve((chol_lower, True), np.eye(p, dtype=float))
    d_inv = np.sqrt(np.diag(r_inv))
    p_corr = -r_inv / np.outer(d_inv, d_inv)
    np.fill_diagonal(p_corr, 0.0)

    r_off = r_mat.copy()
    np.fill_diagonal(r_off, 0.0)
    r_sq = float(np.sum(r_off ** 2))
    p_sq = float(np.sum(p_corr ** 2))
    kmo = r_sq / (r_sq + p_sq)

    bartlett_chi2 = float(-(n - 1.0 - (2.0 * p + 5.0) / 6.0) * logdet)
    bartlett_df = int(p * (p - 1) // 2)
    bartlett_p = float(stats.chi2.sf(bartlett_chi2, bartlett_df))
    return {
        "kmo_overall": kmo,
        "bartlett_chi2": bartlett_chi2,
        "bartlett_df": float(bartlett_df),
        "bartlett_p": bartlett_p,
        "logdet_R": logdet,
    }


def mardia_via_svd(x: np.ndarray) -> Dict[str, float]:
    """Compute Mardia's b1p & b2p via SVD whitening (G = n * U @ U^T, zero matrix inv)."""
    arr = np.asarray(x, dtype=float)
    n, p = arr.shape
    xc = arr - np.mean(arr, axis=0)
    u, s, _ = linalg.svd(xc, full_matrices=False)
    if np.min(s) <= 1e-12:
        raise ValueError("Rank-deficient matrix encountered in Mardia SVD.")
    # Since Xc = U diag(s) V^T and S_mle = (1/n) V diag(s^2) V^T,
    # G = Xc S_mle^{-1} Xc^T = n * (U @ U^T).
    g_mat = float(n) * (u @ u.T)
    d_ii = np.diag(g_mat)

    b1p = float(np.sum(g_mat ** 3) / (n ** 2))
    b2p = float(np.mean(d_ii ** 2))

    df_skew = int(p * (p + 1) * (p + 2) // 6)
    chi2_asymp = float((n / 6.0) * b1p)
    k_small = float(((p + 1) * (n + 1) * (n + 3)) / (n * ((n + 1) * (p + 1) - 6)))
    chi2_small = float((n * k_small / 6.0) * b1p)
    sd_kurt = float(np.sqrt(8.0 * p * (p + 2) / n))
    z_kurt_asymp = float((b2p - p * (p + 2)) / sd_kurt)
    return {
        "b1p_skewness": b1p,
        "b2p_kurtosis": b2p,
        "skew_chi2_asymp": chi2_asymp,
        "skew_chi2_small": chi2_small,
        "skew_df": float(df_skew),
        "kurt_z_asymp": z_kurt_asymp,
    }


def mvn_em_cholesky(
    x: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-8,
    ridge: float = 1e-6,
) -> Dict[str, Any]:
    """Independent saturated MVN-EM solver using scipy.linalg Cholesky solves."""
    arr = np.asarray(x, dtype=float)
    n, p = arr.shape
    obs_mask = ~np.isnan(arr)
    if obs_mask.all():
        mu = np.mean(arr, axis=0)
        xc = arr - mu
        sigma = (xc.T @ xc) / float(n)
        return {
            "mu": mu,
            "sigma": sigma,
            "X_completed": arr.copy(),
            "n_iter": 0,
            "converged": True,
            "max_diff": 0.0,
        }

    mu = np.nanmean(arr, axis=0)
    x_init = np.where(obs_mask, arr, mu[None, :])
    xc = x_init - mu
    sigma = (xc.T @ xc) / float(n) + ridge * np.eye(p, dtype=float)

    patterns: Dict[Tuple[bool, ...], List[int]] = {}
    for idx in range(n):
        pat = tuple(bool(v) for v in obs_mask[idx])
        patterns.setdefault(pat, []).append(idx)

    converged = False
    max_diff = float("inf")
    it = 0
    x_comp = arr.copy()
    for it in range(1, max_iter + 1):
        x_new = arr.copy()
        extra_cov = np.zeros((p, p), dtype=float)
        for pat, rows in patterns.items():
            obs_idx = np.flatnonzero(pat)
            mis_idx = np.flatnonzero(~np.array(pat, dtype=bool))
            if len(mis_idx) == 0:
                continue
            s_oo = sigma[np.ix_(obs_idx, obs_idx)] + ridge * np.eye(len(obs_idx))
            s_mo = sigma[np.ix_(mis_idx, obs_idx)]
            s_mm = sigma[np.ix_(mis_idx, mis_idx)]
            c_fac = linalg.cho_factor(s_oo, lower=True)
            b_mat = linalg.cho_solve(c_fac, s_mo.T).T
            cond_cov = s_mm - b_mat @ s_mo.T
            x_obs = arr[np.ix_(rows, obs_idx)]
            x_new[np.ix_(rows, mis_idx)] = (
                mu[mis_idx][None, :] + (x_obs - mu[obs_idx][None, :]) @ b_mat.T
            )
            extra_cov[np.ix_(mis_idx, mis_idx)] += float(len(rows)) * cond_cov

        mu_new = np.mean(x_new, axis=0)
        xc_new = x_new - mu_new
        sigma_new = (xc_new.T @ xc_new + extra_cov) / float(n)
        sigma_new = 0.5 * (sigma_new + sigma_new.T)
        max_diff = max(
            float(np.max(np.abs(mu_new - mu))),
            float(np.max(np.abs(sigma_new - sigma))),
        )
        mu, sigma, x_comp = mu_new, sigma_new, x_new
        if max_diff < tol:
            converged = True
            break

    return {
        "mu": mu,
        "sigma": sigma,
        "X_completed": x_comp,
        "n_iter": it,
        "converged": converged,
        "max_diff": max_diff,
    }


def cca_via_qr_svd(x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Exact CCA via reduced QR (scipy.linalg.qr) + SVD (scipy.linalg.svd)."""
    xc = np.asarray(x, dtype=float) - np.mean(x, axis=0)
    yc = np.asarray(y, dtype=float) - np.mean(y, axis=0)
    qx, _ = linalg.qr(xc, mode="economic")
    qy, _ = linalg.qr(yc, mode="economic")
    rhos = linalg.svd(qx.T @ qy, compute_uv=False)
    rhos = np.clip(rhos, 0.0, 1.0)
    wilks_all = np.array([float(np.prod(1.0 - rhos[k:] ** 2)) for k in range(len(rhos))])
    return {
        "rhos": rhos,
        "wilks_lambdas": wilks_all,
        "wilks_lambda_1": float(wilks_all[0]),
    }


def run_statsmodels_manova(
    y_mat: np.ndarray,
    factors: Dict[str, Sequence[Any]],
    rhs_formula: str,
    terms: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    """Run statsmodels.multivariate.manova.MANOVA and extract exact statistics."""
    arr = np.asarray(y_mat, dtype=float)
    p = arr.shape[1]
    y_cols = [f"y{j}" for j in range(p)]
    df = pd.DataFrame(arr, columns=y_cols)
    for k, v in factors.items():
        df[k] = list(v)
    lhs = " + ".join(y_cols)
    formula = f"{lhs} ~ {rhs_formula}"
    mv = MANOVA.from_formula(formula, data=df).mv_test()

    extracted: Dict[str, Dict[str, float]] = {}
    for term in terms:
        stat_df = mv.results[term]["stat"]
        extracted[term] = {
            "pillai_stat": float(stat_df.loc["Pillai's trace", "Value"]),
            "pillai_F": float(stat_df.loc["Pillai's trace", "F Value"]),
            "pillai_df1": float(stat_df.loc["Pillai's trace", "Num DF"]),
            "pillai_df2": float(stat_df.loc["Pillai's trace", "Den DF"]),
            "pillai_p": float(stat_df.loc["Pillai's trace", "Pr > F"]),
            "wilks_stat": float(stat_df.loc["Wilks' lambda", "Value"]),
            "wilks_F": float(stat_df.loc["Wilks' lambda", "F Value"]),
            "wilks_df1": float(stat_df.loc["Wilks' lambda", "Num DF"]),
            "wilks_df2": float(stat_df.loc["Wilks' lambda", "Den DF"]),
            "wilks_p": float(stat_df.loc["Wilks' lambda", "Pr > F"]),
            "hl_trace": float(stat_df.loc["Hotelling-Lawley trace", "Value"]),
            "hl_F": float(stat_df.loc["Hotelling-Lawley trace", "F Value"]),
        }
    return extracted


# ---------------------------------------------------------------------------
# Check 1: Archive & Cohort Reconstruction
# ---------------------------------------------------------------------------


def verify_check1_archive_and_cohorts(
    tracker: VerificationTracker,
    cohorts: Dict[str, Any],
    baseline_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Verify SHA256 and exact cell-by-cell identity of all canonical cohorts."""
    cat = "1_Archive_Cohorts"
    actual_sha = compute_sha256(DATA_ZIP)
    tracker.record_exact_match(cat, "archive_sha256", EXPECTED_SHA256, actual_sha)
    tracker.record_exact_match(
        cat, "baseline_json_sha256", baseline_json["source_sha256"], actual_sha
    )

    # Verify cohort counts against baseline results.json
    tracker.record_numeric(
        cat, "core4_main_n", baseline_json["main_n"], len(cohorts["core4_main54"]), TOL_DATA
    )
    tracker.record_numeric(
        cat, "core4_recent_n", baseline_json["recent_n"], len(cohorts["core4_recent61"]), TOL_DATA
    )
    tracker.record_numeric(
        cat, "core4_all4_n", baseline_json["all4_n"], cohorts["core4_all4_n"], TOL_DATA
    )
    tracker.record_sequence_match(
        cat,
        "core4_flagged7_list",
        sorted(baseline_json["flagged"]),
        sorted(cohorts["core4_flagged7"]),
    )

    def _compare_panel_csv(
        label: str,
        rebuilt_df: pd.DataFrame,
        csv_path: Path,
        index_col: str,
        score_cols: List[str],
        meta_cols: Optional[List[str]] = None,
    ) -> float:
        saved = pd.read_csv(csv_path).set_index(index_col)
        tracker.record_sequence_match(
            cat, f"{label}_index_identity", list(saved.index), list(rebuilt_df.index)
        )
        saved_num = saved[score_cols].to_numpy(dtype=float)
        rebuilt_num = rebuilt_df[score_cols].to_numpy(dtype=float)
        nan_match = bool(np.array_equal(np.isnan(saved_num), np.isnan(rebuilt_num)))
        tracker.record_exact_match(cat, f"{label}_nan_mask_identity", True, nan_match)
        valid = ~np.isnan(saved_num)
        max_diff = (
            float(np.max(np.abs(saved_num[valid] - rebuilt_num[valid])))
            if np.any(valid)
            else 0.0
        )
        tracker.record_numeric(
            cat, f"{label}_scores_max_abs_diff", 0.0, max_diff, tol=TOL_DATA
        )
        if meta_cols:
            for mc in meta_cols:
                s_col = saved[mc].fillna("__NA__").astype(str).tolist()
                r_col = rebuilt_df[mc].fillna("__NA__").astype(str).tolist()
                tracker.record_sequence_match(cat, f"{label}_meta_{mc}", s_col, r_col)
        return max_diff

    c4_full = cohorts["core4_main54"].join(
        cohorts["core4_meta54"][
            ["model_group", "organization", "country_group", "open_status", "date", "eci"]
        ]
    )
    d_c4_main = _compare_panel_csv(
        "core4_main54_csv",
        c4_full,
        DATASETS_DIR / "core4_main54.csv",
        "Model version",
        CORE4_COLS + ["eci"],
        meta_cols=["model_group", "organization", "country_group", "open_status", "date"],
    )
    d_c4_recent = _compare_panel_csv(
        "core4_recent61_csv",
        cohorts["core4_recent61"],
        DATASETS_DIR / "core4_recent61.csv",
        "Model version",
        CORE4_COLS,
    )
    d_teammate = _compare_panel_csv(
        "teammate_main_data_csv",
        c4_full,
        BASELINE_RESULTS_DIR / "main_data.csv",
        "Model version",
        CORE4_COLS,
        meta_cols=["model_group", "organization", "date"],
    )

    i6_full = cohorts["internal6_scores"].join(
        cohorts["internal6_meta"][
            ["organization", "country_group", "open_status", "ecosystem", "year", "date", "eci", "simpleqa_pre0827"]
        ]
    )
    d_i6 = _compare_panel_csv(
        "internal6_panel_csv",
        i6_full,
        DATASETS_DIR / "internal6_panel.csv",
        "model_group",
        INTERNAL6_COLS + ["eci"],
        meta_cols=["organization", "country_group", "open_status", "ecosystem"],
    )
    tracker.record_numeric(
        cat, "internal6_n", 97, len(cohorts["internal6_scores"]), TOL_DATA
    )
    tracker.record_numeric(
        cat, "internal6_cc_n", 57, len(cohorts["internal6_cc"]), TOL_DATA
    )

    b10_full = cohorts["broad10_scores"].join(
        cohorts["broad10_meta"][
            ["organization", "country_group", "open_status", "ecosystem", "year", "date", "eci", "simpleqa_pre0827"]
        ]
    )
    d_b10 = _compare_panel_csv(
        "broad10_panel_csv",
        b10_full,
        DATASETS_DIR / "broad10_panel.csv",
        "model_group",
        BROAD10_COLS + ["eci"],
        meta_cols=["organization", "country_group", "open_status", "ecosystem"],
    )
    tracker.record_numeric(
        cat, "broad10_n", 83, len(cohorts["broad10_scores"]), TOL_DATA
    )
    tracker.record_numeric(
        cat, "broad10_cc_n", 37, len(cohorts["broad10_cc"]), TOL_DATA
    )

    er9_full = cohorts["eci_resid9_cc"].join(
        cohorts["eci_resid9_meta"][
            ["organization", "country_group", "open_status", "ecosystem", "year", "eci"]
        ]
    )
    d_er9 = _compare_panel_csv(
        "eci_resid9_cc_panel_csv",
        er9_full,
        DATASETS_DIR / "eci_resid9_cc_panel.csv",
        "Model",
        ECI_CLEAN9_NAMES + ["eci"],
        meta_cols=["organization", "country_group", "open_status", "ecosystem"],
    )
    tracker.record_numeric(
        cat, "eci_resid9_cc_n", 50, len(cohorts["eci_resid9_cc"]), TOL_DATA
    )

    return {
        "sha256": actual_sha,
        "core4_main54_max_abs_diff": d_c4_main,
        "core4_recent61_max_abs_diff": d_c4_recent,
        "teammate_main_data_max_abs_diff": d_teammate,
        "internal6_max_abs_diff": d_i6,
        "broad10_max_abs_diff": d_b10,
        "eci_resid9_cc_max_abs_diff": d_er9,
    }


# ---------------------------------------------------------------------------
# Check 2: PCA Cross-Check (SVD vs eigh)
# ---------------------------------------------------------------------------


def verify_check2_pca_svd(
    tracker: VerificationTracker,
    cohorts: Dict[str, Any],
    m1_json: Dict[str, Any],
    m2_json: Dict[str, Any],
    baseline_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Cross-check PCA via scipy.linalg.svd against Module 1, Module 2, and baseline."""
    cat = "2_PCA_SVD_vs_eigh"
    x_raw = cohorts["core4_main54"][CORE4_COLS].to_numpy(dtype=float)
    x_lap = logit_transform(x_raw, n_items=CORE4_ITEMS)
    x_er9 = cohorts["eci_resid9_cc"][ECI_CLEAN9_NAMES].to_numpy(dtype=float)

    pca_raw = pca_via_svd(x_raw, ddof=0)
    pca_lap = pca_via_svd(x_lap, ddof=0)
    pca_er9 = pca_via_svd(x_er9, ddof=1)

    # Core-4 Raw vs Module 1 AND Baseline results.json
    m1_raw = m1_json["scale_diagnostics"]["scales"]["raw"]["pca_standardized"]
    base_raw = baseline_json["panels"]["main54"]
    for j in range(4):
        tracker.record_numeric(
            cat, f"core4_raw_eigval_{j + 1}", m1_raw["eigenvalues"][j], pca_raw["eigenvalues"][j]
        )
        tracker.record_numeric(
            cat, f"core4_raw_eigval_{j + 1}_vs_baseline", base_raw["eigenvalues"][j], pca_raw["eigenvalues"][j]
        )
        tracker.record_numeric(
            cat, f"core4_raw_var_ratio_{j + 1}", m1_raw["ratios"][j], pca_raw["ratios"][j]
        )
        tracker.record_numeric(
            cat,
            f"core4_raw_pc1_coef_{CORE4_COLS[j]}",
            m1_raw["coefficients"][j][0],
            pca_raw["eigenvectors"][j, 0],
        )
        tracker.record_numeric(
            cat,
            f"core4_raw_pc2_coef_{CORE4_COLS[j]}",
            m1_raw["coefficients"][j][1],
            pca_raw["eigenvectors"][j, 1],
        )
        tracker.record_numeric(
            cat,
            f"core4_raw_pc1_corr_load_{CORE4_COLS[j]}",
            m1_raw["correlation_loadings"][j][0],
            pca_raw["corr_loadings"][j, 0],
        )
        tracker.record_numeric(
            cat,
            f"core4_raw_pc2_corr_load_{CORE4_COLS[j]}",
            m1_raw["correlation_loadings"][j][1],
            pca_raw["corr_loadings"][j, 1],
        )
        tracker.record_numeric(
            cat,
            f"core4_raw_1pc_rmse_pp_{CORE4_COLS[j]}",
            m1_raw["residuals"]["1"]["rmse_pp"][j],
            pca_raw["rmse_pp"][1][j],
        )
        tracker.record_numeric(
            cat,
            f"core4_raw_2pc_rmse_pp_{CORE4_COLS[j]}",
            m1_raw["residuals"]["2"]["rmse_pp"][j],
            pca_raw["rmse_pp"][2][j],
        )
        tracker.record_numeric(
            cat,
            f"core4_raw_1pc_rmse_pp_{CORE4_COLS[j]}_vs_baseline",
            base_raw["residuals"]["1"]["rmse_pp"][j],
            pca_raw["rmse_pp"][1][j],
        )
        tracker.record_numeric(
            cat,
            f"core4_raw_2pc_rmse_pp_{CORE4_COLS[j]}_vs_baseline",
            base_raw["residuals"]["2"]["rmse_pp"][j],
            pca_raw["rmse_pp"][2][j],
        )

    # Core-4 Laplace-Logit vs Module 1
    m1_lap = m1_json["scale_diagnostics"]["scales"]["laplace_logit"]["pca_standardized"]
    for j in range(4):
        tracker.record_numeric(
            cat, f"core4_logit_eigval_{j + 1}", m1_lap["eigenvalues"][j], pca_lap["eigenvalues"][j]
        )
        tracker.record_numeric(
            cat, f"core4_logit_var_ratio_{j + 1}", m1_lap["ratios"][j], pca_lap["ratios"][j]
        )
        tracker.record_numeric(
            cat,
            f"core4_logit_pc1_coef_{CORE4_COLS[j]}",
            m1_lap["coefficients"][j][0],
            pca_lap["eigenvectors"][j, 0],
        )
        tracker.record_numeric(
            cat,
            f"core4_logit_pc1_corr_load_{CORE4_COLS[j]}",
            m1_lap["correlation_loadings"][j][0],
            pca_lap["corr_loadings"][j, 0],
        )

    # ECI-Resid9-CC (n=50, p=9) via SVD vs Module 2
    m2_er9 = m2_json["part5_eci_convergence_and_fingerprints"]["resid9_cc"]
    for j in range(9):
        tracker.record_numeric(
            cat, f"eci_resid9_eigval_{j + 1}", m2_er9["pca_eigenvalues"][j], pca_er9["eigenvalues"][j]
        )
        tracker.record_numeric(
            cat, f"eci_resid9_var_share_{j + 1}", m2_er9["pca_var_share"][j], pca_er9["ratios"][j]
        )

    return {
        "core4_raw_pca": {
            "eigenvalues": pca_raw["eigenvalues"].tolist(),
            "ratios": pca_raw["ratios"].tolist(),
        },
        "core4_logit_pca": {
            "eigenvalues": pca_lap["eigenvalues"].tolist(),
            "ratios": pca_lap["ratios"].tolist(),
        },
        "eci_resid9_pca": {
            "eigenvalues": pca_er9["eigenvalues"].tolist(),
            "ratios": pca_er9["ratios"].tolist(),
            "scores": pca_er9["scores"],
        },
    }


# ---------------------------------------------------------------------------
# Check 3: KMO, Bartlett & Mardia MVN Cross-Check
# ---------------------------------------------------------------------------


def verify_check3_kmo_bartlett_mardia(
    tracker: VerificationTracker,
    cohorts: Dict[str, Any],
    m1_json: Dict[str, Any],
    m2_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Cross-check KMO/Bartlett (Cholesky) and Mardia MVN (SVD) against Modules 1 & 2."""
    cat = "3_KMO_Bartlett_Mardia"
    x_raw = cohorts["core4_main54"][CORE4_COLS].to_numpy(dtype=float)
    x_lap = logit_transform(x_raw, n_items=CORE4_ITEMS)
    x_i6_cc = logit_transform(
        cohorts["internal6_cc"][INTERNAL6_COLS].to_numpy(dtype=float), eps=0.005
    )

    kb_raw = kmo_bartlett_via_cholesky(x_raw)
    kb_lap = kmo_bartlett_via_cholesky(x_lap)
    kb_i6 = kmo_bartlett_via_cholesky(x_i6_cc)

    m1_kb_raw = m1_json["scale_diagnostics"]["scales"]["raw"]["sampling_adequacy"]
    m1_kb_lap = m1_json["scale_diagnostics"]["scales"]["laplace_logit"]["sampling_adequacy"]
    m2_kb_i6 = m2_json["part3_efa_oblimin_bifactor"]["internal6_cc"]["kmo_bartlett"]

    for label, primary, verify in [
        ("core4_raw", m1_kb_raw, kb_raw),
        ("core4_laplace_logit", m1_kb_lap, kb_lap),
        ("internal6_cc57_logit", m2_kb_i6, kb_i6),
    ]:
        tracker.record_numeric(
            cat, f"{label}_kmo_overall", primary["kmo_overall"], verify["kmo_overall"]
        )
        tracker.record_numeric(
            cat, f"{label}_bartlett_chi2", primary["bartlett_chi2"], verify["bartlett_chi2"]
        )
        tracker.record_numeric(
            cat, f"{label}_bartlett_p", primary["bartlett_p"], verify["bartlett_p"]
        )

    # Mardia MVN via SVD whitening
    mardia_raw = mardia_via_svd(x_raw)
    mardia_lap = mardia_via_svd(x_lap)
    m1_mar_raw = m1_json["scale_diagnostics"]["scales"]["raw"]["mardia_mvn"]
    m1_mar_lap = m1_json["scale_diagnostics"]["scales"]["laplace_logit"]["mardia_mvn"]

    for label, primary, verify in [
        ("core4_raw", m1_mar_raw, mardia_raw),
        ("core4_laplace_logit", m1_mar_lap, mardia_lap),
    ]:
        tracker.record_numeric(
            cat, f"{label}_mardia_b1p", primary["b1p_skewness"], verify["b1p_skewness"]
        )
        tracker.record_numeric(
            cat, f"{label}_mardia_b2p", primary["b2p_kurtosis"], verify["b2p_kurtosis"]
        )
        tracker.record_numeric(
            cat,
            f"{label}_mardia_skew_chi2_asymp",
            primary["skew_chi2_asymp"],
            verify["skew_chi2_asymp"],
        )
        tracker.record_numeric(
            cat,
            f"{label}_mardia_skew_chi2_small",
            primary["skew_chi2_small"],
            verify["skew_chi2_small"],
        )
        tracker.record_numeric(
            cat,
            f"{label}_mardia_kurt_z_asymp",
            primary["kurt_z_asymp"],
            verify["kurt_z_asymp"],
        )

    return {
        "kmo_bartlett": {
            "core4_raw": kb_raw,
            "core4_laplace_logit": kb_lap,
            "internal6_cc57_logit": kb_i6,
        },
        "mardia": {
            "core4_raw": mardia_raw,
            "core4_laplace_logit": mardia_lap,
        },
    }


# ---------------------------------------------------------------------------
# Check 4: OLS & Regression Diagnostics (statsmodels.api.OLS)
# ---------------------------------------------------------------------------


def verify_check4_ols_statsmodels(
    tracker: VerificationTracker,
    cohorts: Dict[str, Any],
    m1_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Cross-check all 8 Core-4 OLS equations via statsmodels.api.OLS."""
    cat = "4_OLS_statsmodels"
    x_raw = cohorts["core4_main54"][CORE4_COLS].to_numpy(dtype=float)
    x_lap = logit_transform(x_raw, n_items=CORE4_ITEMS)

    ols_out: Dict[str, Dict[str, Any]] = {}
    for scale_key, x_mat in [("raw", x_raw), ("laplace_logit", x_lap)]:
        ols_out[scale_key] = {}
        m1_ols = m1_json["outlier_influence"]["ols_diagnostics"][scale_key]
        for j, target in enumerate(CORE4_COLS):
            pred_idx = [c for c in range(4) if c != j]
            y = x_mat[:, j]
            exog = sm.add_constant(x_mat[:, pred_idx], has_constant="add")
            fit = sm.OLS(y, exog).fit()

            vifs = [
                float(variance_inflation_factor(exog, k))
                for k in range(1, exog.shape[1])
            ]
            max_vif = float(np.max(vifs))

            bp_koenker_lm, bp_koenker_p, _, _ = het_breuschpagan(
                fit.resid, exog, robust=True
            )
            bp_classic_lm, bp_classic_p, _, _ = het_breuschpagan(
                fit.resid, exog, robust=False
            )

            cooks_d = OLSInfluence(fit).cooks_distance[0]
            max_cooks = float(np.max(cooks_d))

            ref = m1_ols[target]
            prefix = f"{scale_key}_{target}"
            tracker.record_numeric(cat, f"{prefix}_R2", ref["r2"], float(fit.rsquared))
            tracker.record_numeric(
                cat, f"{prefix}_adj_R2", ref["adj_r2"], float(fit.rsquared_adj)
            )
            tracker.record_numeric(cat, f"{prefix}_max_VIF", ref["max_vif"], max_vif)
            tracker.record_numeric(
                cat, f"{prefix}_BP_Koenker_LM", ref["bp_koenker_lm"], float(bp_koenker_lm)
            )
            tracker.record_numeric(
                cat, f"{prefix}_BP_Classic_LM", ref["bp_classic_lm"], float(bp_classic_lm)
            )
            tracker.record_numeric(
                cat, f"{prefix}_max_Cooks_D", ref["max_cooks_d"], max_cooks
            )

            ols_out[scale_key][target] = {
                "r2": float(fit.rsquared),
                "adj_r2": float(fit.rsquared_adj),
                "max_vif": max_vif,
                "bp_koenker_lm": float(bp_koenker_lm),
                "bp_koenker_p": float(bp_koenker_p),
                "bp_classic_lm": float(bp_classic_lm),
                "bp_classic_p": float(bp_classic_p),
                "max_cooks_d": max_cooks,
            }

    return ols_out


# ---------------------------------------------------------------------------
# Check 5: MANOVA & Hotelling T^2 (statsmodels.multivariate.manova.MANOVA)
# ---------------------------------------------------------------------------


def verify_check5_manova_statsmodels(
    tracker: VerificationTracker,
    cohorts: Dict[str, Any],
    eci_resid9_scores: np.ndarray,
    m2_json: Dict[str, Any],
    m3_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Cross-check MANOVA & Hotelling T^2 via statsmodels.multivariate.manova.MANOVA."""
    cat = "5_MANOVA_statsmodels"
    results: Dict[str, Any] = {}

    # 1) Core-4 Logit (item-Laplace) USA vs China (n=52) & Two-Way (n=49)
    c4_raw = cohorts["core4_main54"][CORE4_COLS].to_numpy(dtype=float)
    c4_lap = logit_transform(c4_raw, n_items=CORE4_ITEMS)
    c4_meta = cohorts["core4_meta54"]

    c4_uc_mask = c4_meta["country_group"].isin(["USA", "China"]).to_numpy()
    sm_c4_uc = run_statsmodels_manova(
        c4_lap[c4_uc_mask],
        {"country_group": c4_meta.loc[c4_uc_mask, "country_group"].to_numpy()},
        "C(country_group)",
        ["C(country_group)"],
    )["C(country_group)"]
    m3_c4_uc = m3_json["block2_group_inference"]["core4_n54_logit"]["usa_vs_china"]
    df_e_c4 = int(np.sum(c4_uc_mask) - 2)
    t2_c4 = float(df_e_c4 * sm_c4_uc["hl_trace"])

    tracker.record_numeric(
        cat, "core4_logit_usa_china_pillai", m3_c4_uc["manova"]["pillai"]["stat"], sm_c4_uc["pillai_stat"]
    )
    tracker.record_numeric(
        cat, "core4_logit_usa_china_wilks", m3_c4_uc["manova"]["wilks"]["stat"], sm_c4_uc["wilks_stat"]
    )
    tracker.record_numeric(
        cat, "core4_logit_usa_china_exact_F", m3_c4_uc["manova"]["pillai"]["F"], sm_c4_uc["pillai_F"]
    )
    tracker.record_numeric(
        cat, "core4_logit_usa_china_hotelling_T2", m3_c4_uc["hotelling_t2"]["T2"], t2_c4
    )
    results["core4_logit_usa_china"] = {**sm_c4_uc, "hotelling_T2": t2_c4}

    # Core-4 Two-Way Country + Accessibility (n=49)
    tw_mask = (
        c4_meta["country_group"].isin(["USA", "China"])
        & c4_meta["open_status"].isin(["Closed", "Open"])
    ).to_numpy()
    tw_factors = {
        "country_group": c4_meta.loc[tw_mask, "country_group"].to_numpy(),
        "open_status": c4_meta.loc[tw_mask, "open_status"].to_numpy(),
    }
    sm_tw_add = run_statsmodels_manova(
        c4_lap[tw_mask],
        tw_factors,
        "C(country_group) + C(open_status)",
        ["C(country_group)", "C(open_status)"],
    )
    sm_tw_int = run_statsmodels_manova(
        c4_lap[tw_mask],
        tw_factors,
        "C(country_group) * C(open_status)",
        ["C(country_group):C(open_status)"],
    )
    m3_tw = m3_json["block2_group_inference"]["core4_n54_logit"][
        "twoway_manova_country_accessibility"
    ]
    tracker.record_numeric(
        cat, "core4_twoway_n", m3_tw["n"], int(np.sum(tw_mask)), TOL_DATA
    )
    for label, ref_block, sm_block in [
        ("core4_twoway_country_ctrl_open", m3_tw["country_controlling_accessibility"], sm_tw_add["C(country_group)"]),
        ("core4_twoway_open_ctrl_country", m3_tw["accessibility_controlling_country"], sm_tw_add["C(open_status)"]),
        ("core4_twoway_interaction", m3_tw["interaction_test"], sm_tw_int["C(country_group):C(open_status)"]),
    ]:
        tracker.record_numeric(cat, f"{label}_pillai", ref_block["pillai"]["stat"], sm_block["pillai_stat"])
        tracker.record_numeric(cat, f"{label}_wilks", ref_block["wilks"]["stat"], sm_block["wilks_stat"])
        tracker.record_numeric(cat, f"{label}_exact_F", ref_block["pillai"]["F"], sm_block["pillai_F"])
    results["core4_twoway"] = {
        "n": int(np.sum(tw_mask)),
        "country_ctrl_open": sm_tw_add["C(country_group)"],
        "open_ctrl_country": sm_tw_add["C(open_status)"],
        "interaction": sm_tw_int["C(country_group):C(open_status)"],
    }

    # 2) Internal-6 Logit-EM (n=97): USA vs China (n=95) & 2025 vs 2026 (n=97)
    i6_logit_inc = logit_transform(
        cohorts["internal6_scores"][INTERNAL6_COLS].to_numpy(dtype=float), eps=0.005
    )
    i6_em = mvn_em_cholesky(i6_logit_inc, max_iter=500, tol=1e-8, ridge=1e-6)
    i6_comp = i6_em["X_completed"]
    i6_meta = cohorts["internal6_meta"]

    # Also verify EM convergence sensitivity (tol=1e-12) for audit transparency
    i6_em_tight = mvn_em_cholesky(i6_logit_inc, max_iter=2000, tol=1e-12, ridge=1e-6)
    i6_em_tight_diff = float(np.max(np.abs(i6_comp - i6_em_tight["X_completed"])))

    i6_uc_mask = i6_meta["country_group"].isin(["USA", "China"]).to_numpy()
    sm_i6_uc = run_statsmodels_manova(
        i6_comp[i6_uc_mask],
        {"country_group": i6_meta.loc[i6_uc_mask, "country_group"].to_numpy()},
        "C(country_group)",
        ["C(country_group)"],
    )["C(country_group)"]
    m3_i6_uc = m3_json["block2_group_inference"]["internal6_n97_logit_em"]["usa_vs_china"]
    t2_i6_uc = float((int(np.sum(i6_uc_mask)) - 2) * sm_i6_uc["hl_trace"])

    tracker.record_numeric(
        cat, "internal6_em_usa_china_pillai", m3_i6_uc["manova"]["pillai"]["stat"], sm_i6_uc["pillai_stat"]
    )
    tracker.record_numeric(
        cat, "internal6_em_usa_china_wilks", m3_i6_uc["manova"]["wilks"]["stat"], sm_i6_uc["wilks_stat"]
    )
    tracker.record_numeric(
        cat, "internal6_em_usa_china_exact_F", m3_i6_uc["manova"]["pillai"]["F"], sm_i6_uc["pillai_F"]
    )
    tracker.record_numeric(
        cat, "internal6_em_usa_china_hotelling_T2", m3_i6_uc["hotelling_t2"]["T2"], t2_i6_uc
    )

    i6_yr_mask = i6_meta["year"].isin([2025, 2026]).to_numpy()
    sm_i6_yr = run_statsmodels_manova(
        i6_comp[i6_yr_mask],
        {"year": i6_meta.loc[i6_yr_mask, "year"].astype(int).astype(str).to_numpy()},
        "C(year)",
        ["C(year)"],
    )["C(year)"]
    m3_i6_yr = m3_json["block2_group_inference"]["internal6_n97_logit_em"]["year_2025_vs_2026"]
    t2_i6_yr = float((int(np.sum(i6_yr_mask)) - 2) * sm_i6_yr["hl_trace"])

    tracker.record_numeric(
        cat, "internal6_em_year_pillai", m3_i6_yr["manova"]["pillai"]["stat"], sm_i6_yr["pillai_stat"]
    )
    tracker.record_numeric(
        cat, "internal6_em_year_wilks", m3_i6_yr["manova"]["wilks"]["stat"], sm_i6_yr["wilks_stat"]
    )
    tracker.record_numeric(
        cat, "internal6_em_year_exact_F", m3_i6_yr["manova"]["pillai"]["F"], sm_i6_yr["pillai_F"]
    )
    tracker.record_numeric(
        cat, "internal6_em_year_hotelling_T2", m3_i6_yr["hotelling_t2"]["T2"], t2_i6_yr
    )
    results["internal6_em"] = {
        "em_n_iter": i6_em["n_iter"],
        "em_tight_tol1e12_max_cell_diff": i6_em_tight_diff,
        "usa_vs_china": {**sm_i6_uc, "hotelling_T2": t2_i6_uc},
        "year_2025_vs_2026": {**sm_i6_yr, "hotelling_T2": t2_i6_yr},
    }

    # 3) Broad-10 Logit-EM (n=83): USA vs China (n=82) & 2025 vs 2026 (n=83)
    b10_logit_inc = logit_transform(
        cohorts["broad10_scores"][BROAD10_COLS].to_numpy(dtype=float), eps=0.005
    )
    b10_em = mvn_em_cholesky(b10_logit_inc, max_iter=500, tol=1e-8, ridge=1e-6)
    b10_comp = b10_em["X_completed"]
    b10_meta = cohorts["broad10_meta"]

    b10_em_tight = mvn_em_cholesky(b10_logit_inc, max_iter=2000, tol=1e-12, ridge=1e-6)
    b10_em_tight_diff = float(np.max(np.abs(b10_comp - b10_em_tight["X_completed"])))

    b10_uc_mask = b10_meta["country_group"].isin(["USA", "China"]).to_numpy()
    sm_b10_uc = run_statsmodels_manova(
        b10_comp[b10_uc_mask],
        {"country_group": b10_meta.loc[b10_uc_mask, "country_group"].to_numpy()},
        "C(country_group)",
        ["C(country_group)"],
    )["C(country_group)"]
    m3_b10_uc = m3_json["block2_group_inference"]["broad10_n83_logit_em"]["usa_vs_china"]
    t2_b10_uc = float((int(np.sum(b10_uc_mask)) - 2) * sm_b10_uc["hl_trace"])

    tracker.record_numeric(
        cat, "broad10_em_usa_china_pillai", m3_b10_uc["manova"]["pillai"]["stat"], sm_b10_uc["pillai_stat"]
    )
    tracker.record_numeric(
        cat, "broad10_em_usa_china_wilks", m3_b10_uc["manova"]["wilks"]["stat"], sm_b10_uc["wilks_stat"]
    )
    tracker.record_numeric(
        cat, "broad10_em_usa_china_exact_F", m3_b10_uc["manova"]["pillai"]["F"], sm_b10_uc["pillai_F"]
    )
    tracker.record_numeric(
        cat, "broad10_em_usa_china_hotelling_T2", m3_b10_uc["hotelling_t2"]["T2"], t2_b10_uc
    )

    b10_yr_mask = b10_meta["year"].isin([2025, 2026]).to_numpy()
    sm_b10_yr = run_statsmodels_manova(
        b10_comp[b10_yr_mask],
        {"year": b10_meta.loc[b10_yr_mask, "year"].astype(int).astype(str).to_numpy()},
        "C(year)",
        ["C(year)"],
    )["C(year)"]
    m3_b10_yr = m3_json["block2_group_inference"]["broad10_n83_logit_em"]["year_2025_vs_2026"]
    t2_b10_yr = float((int(np.sum(b10_yr_mask)) - 2) * sm_b10_yr["hl_trace"])

    tracker.record_numeric(
        cat, "broad10_em_year_pillai", m3_b10_yr["manova"]["pillai"]["stat"], sm_b10_yr["pillai_stat"]
    )
    tracker.record_numeric(
        cat, "broad10_em_year_wilks", m3_b10_yr["manova"]["wilks"]["stat"], sm_b10_yr["wilks_stat"]
    )
    tracker.record_numeric(
        cat, "broad10_em_year_exact_F", m3_b10_yr["manova"]["pillai"]["F"], sm_b10_yr["pillai_F"]
    )
    tracker.record_numeric(
        cat, "broad10_em_year_hotelling_T2", m3_b10_yr["hotelling_t2"]["T2"], t2_b10_yr
    )
    results["broad10_em"] = {
        "em_n_iter": b10_em["n_iter"],
        "em_tight_tol1e12_max_cell_diff": b10_em_tight_diff,
        "usa_vs_china": {**sm_b10_uc, "hotelling_T2": t2_b10_uc},
        "year_2025_vs_2026": {**sm_b10_yr, "hotelling_T2": t2_b10_yr},
    }

    # 4) ECI-Resid9-CC 5-Lab MANOVA on (resid_pc1, resid_pc2) (n=43) vs Module 2
    er9_meta = cohorts["eci_resid9_meta"]
    orgs = er9_meta["organization"].fillna("Unknown").to_numpy(dtype=str)
    org_counts = pd.Series(orgs).value_counts()
    major_labs = set(org_counts[org_counts >= 3].index.tolist())
    lab_mask = np.isin(orgs, list(major_labs))

    sm_er9_5lab = run_statsmodels_manova(
        eci_resid9_scores[lab_mask, :2],
        {"organization": orgs[lab_mask]},
        "C(organization)",
        ["C(organization)"],
    )["C(organization)"]
    m2_er9_mv = m2_json["part5_eci_convergence_and_fingerprints"]["resid9_cc"][
        "lab_fingerprints"
    ]["major_labs_n_ge_3"]["multivariate_pc1_pc2"]

    tracker.record_numeric(
        cat, "eci_resid9_5lab_n", m2_er9_mv["n"], int(np.sum(lab_mask)), TOL_DATA
    )
    tracker.record_numeric(
        cat, "eci_resid9_5lab_pillai", m2_er9_mv["pillai_trace"], sm_er9_5lab["pillai_stat"]
    )
    tracker.record_numeric(
        cat, "eci_resid9_5lab_pillai_F", m2_er9_mv["pillai_f"], sm_er9_5lab["pillai_F"]
    )
    tracker.record_numeric(
        cat, "eci_resid9_5lab_pillai_p", m2_er9_mv["pillai_p_asym"], sm_er9_5lab["pillai_p"]
    )
    tracker.record_numeric(
        cat, "eci_resid9_5lab_wilks", m2_er9_mv["wilks_lambda"], sm_er9_5lab["wilks_stat"]
    )
    results["eci_resid9_5lab_pc1_pc2"] = {
        "n": int(np.sum(lab_mask)),
        **sm_er9_5lab,
    }

    return results


# ---------------------------------------------------------------------------
# Check 6: QR-SVD Canonical Correlation Analysis (CCA)
# ---------------------------------------------------------------------------


def verify_check6_cca_qr_svd(
    tracker: VerificationTracker,
    cohorts: Dict[str, Any],
    m2_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Cross-check CCA canonical correlations and Wilks Lambda via QR + SVD."""
    cat = "6_CCA_QR_SVD"
    out: Dict[str, Any] = {}

    # 1) Core-4 2x2 (eps=0.005 logit AND item-Laplace)
    c4_df = cohorts["core4_main54"]
    c4_x_cols = ["gpqa_diamond", "otis_mock_aime_2024_2025"]
    c4_y_cols = ["simpleqa_verified", "chess_puzzles"]

    c4_cca_eps = cca_via_qr_svd(
        logit_transform(c4_df[c4_x_cols].to_numpy(dtype=float), eps=0.005),
        logit_transform(c4_df[c4_y_cols].to_numpy(dtype=float), eps=0.005),
    )
    c4_cca_lap = cca_via_qr_svd(
        logit_transform(c4_df[c4_x_cols].to_numpy(dtype=float), n_items=CORE4_ITEMS[:2]),
        logit_transform(c4_df[c4_y_cols].to_numpy(dtype=float), n_items=CORE4_ITEMS[2:]),
    )

    # 2) Internal-6 CC 3x3 (n=57, eps=0.005 logit)
    i6_cc_df = cohorts["internal6_cc"]
    i6_x_cols = ["gpqa_diamond", "otis_mock_aime_2024_2025", "frontiermath_tiers_1_3_v2"]
    i6_y_cols = ["simpleqa_verified", "chess_puzzles", "mystery_game_puzzles"]
    i6_cca_cc = cca_via_qr_svd(
        logit_transform(i6_cc_df[i6_x_cols].to_numpy(dtype=float), eps=0.005),
        logit_transform(i6_cc_df[i6_y_cols].to_numpy(dtype=float), eps=0.005),
    )

    # 3) Broad-10 EM 5x5 (n=83, eps=0.005 logit, joint MVN-EM with tol=1e-9, ridge=1e-7)
    b10_df = cohorts["broad10_scores"]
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
    b10_xy_logit = logit_transform(
        b10_df[b10_x_cols + b10_y_cols].to_numpy(dtype=float), eps=0.005
    )
    b10_xy_em = mvn_em_cholesky(b10_xy_logit, max_iter=1500, tol=1e-9, ridge=1e-7)
    b10_comp = b10_xy_em["X_completed"]
    b10_cca_em = cca_via_qr_svd(b10_comp[:, :5], b10_comp[:, 5:])

    for key, calc in [
        ("core4_2x2_logit", c4_cca_eps),
        ("core4_2x2_item_laplace", c4_cca_lap),
        ("internal6_3x3_cc", i6_cca_cc),
        ("broad10_5x5_em", b10_cca_em),
    ]:
        ref_dims = m2_json["part4_cca"][key]["dimensions"]
        for k, dim_rec in enumerate(ref_dims):
            tracker.record_numeric(
                cat, f"{key}_rho_{k + 1}", dim_rec["rho"], float(calc["rhos"][k])
            )
        tracker.record_numeric(
            cat,
            f"{key}_wilks_lambda_1",
            ref_dims[0]["wilks_lambda"],
            calc["wilks_lambda_1"],
        )
        out[key] = {
            "rhos": calc["rhos"].tolist(),
            "wilks_lambdas": calc["wilks_lambdas"].tolist(),
            "wilks_lambda_1": calc["wilks_lambda_1"],
        }

    return out


# ---------------------------------------------------------------------------
# Check 7: Masked Grouped CV (QR/SVD vs eigh/lstsq)
# ---------------------------------------------------------------------------


def verify_check7_masked_cv_qr_svd(
    tracker: VerificationTracker,
    cohorts: Dict[str, Any],
    m1_json: Dict[str, Any],
    baseline_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Run all 52 LOMO + 11 LOO folds via SVD & QR and check cell-by-cell parity."""
    cat = "7_Masked_CV_QR_SVD"
    df_main = cohorts["core4_main54"]
    meta_main = cohorts["core4_meta54"]
    x_raw = df_main[CORE4_COLS].to_numpy(dtype=float)
    y_lap = logit_transform(x_raw, n_items=CORE4_ITEMS)

    saved_cv = pd.read_csv(RESULTS_DIR / "core4_masked_cv_all.csv")
    target_methods = [
        "Linear_PCA1",
        "Linear_OLS",
        "Logit_PCA1_sigmoid",
        "Logit_OLS_sigmoid",
    ]
    saved_cv = saved_cv[saved_cv["method_id"].isin(target_methods)].copy()

    schemes = [
        ("model_group_lomo", meta_main["model_group"].astype(str).to_numpy()),
        ("organization_loo", meta_main["organization"].astype(str).to_numpy()),
    ]

    records: List[Dict[str, Any]] = []
    for scheme_name, groups_arr in schemes:
        for grp_val in sorted(set(groups_arr.tolist())):
            te_mask = groups_arr == grp_val
            tr_mask = ~te_mask
            te_indices = np.flatnonzero(te_mask)

            # Raw training SD (ddof=0) for NMSE
            tr_raw_sd = np.std(x_raw[tr_mask], axis=0, ddof=0)

            for scale_tag, y_mat in [("linear", x_raw), ("laplace_logit", y_lap)]:
                y_tr = y_mat[tr_mask]
                y_te = y_mat[te_mask]
                n_tr = y_tr.shape[0]
                n_te = y_te.shape[0]

                # SVD-based training PCA (ddof=0)
                mu_tr = np.mean(y_tr, axis=0)
                sd_tr = np.std(y_tr, axis=0, ddof=0)
                z_tr = (y_tr - mu_tr) / sd_tr
                _, _, vt_tr = linalg.svd(
                    z_tr / np.sqrt(float(n_tr)), full_matrices=False
                )
                v1 = vt_tr[0].copy()
                if v1[int(np.argmax(np.abs(v1)))] < 0.0:
                    v1 *= -1.0

                for j, col in enumerate(CORE4_COLS):
                    obs = np.arange(4) != j
                    # Strictly mask target column j on test rows
                    z_te_obs = (y_te[:, obs] - mu_tr[obs]) / sd_tr[obs]
                    z_tr_obs = z_tr[:, obs]
                    y_tr_j = y_tr[:, j]

                    # 1) PCA1 via exact rank-1 SVD projection (no lstsq)
                    vo = v1[obs]
                    latent = (z_te_obs @ vo) / float(vo @ vo)
                    pred_pca1_work = latent * v1[j] * sd_tr[j] + mu_tr[j]

                    # 2) OLS via economic QR + triangular back-substitution (no lstsq)
                    des_tr = np.column_stack([np.ones(n_tr), z_tr_obs])
                    des_te = np.column_stack([np.ones(n_te), z_te_obs])
                    q_mat, r_mat = linalg.qr(des_tr, mode="economic")
                    beta_ols = linalg.solve_triangular(r_mat, q_mat.T @ y_tr_j)
                    pred_ols_work = des_te @ beta_ols

                    if scale_tag == "linear":
                        method_preds = [
                            ("Linear_PCA1", pred_pca1_work),
                            ("Linear_OLS", pred_ols_work),
                        ]
                    else:
                        method_preds = [
                            ("Logit_PCA1_sigmoid", sigmoid(pred_pca1_work)),
                            ("Logit_OLS_sigmoid", sigmoid(pred_ols_work)),
                        ]

                    for method_id, pred_prob in method_preds:
                        for h, idx in enumerate(te_indices):
                            records.append(
                                {
                                    "scheme": scheme_name,
                                    "fold": str(grp_val),
                                    "configuration": str(df_main.index[idx]),
                                    "benchmark": col,
                                    "method_id": method_id,
                                    "actual": float(x_raw[idx, j]),
                                    "prediction": float(pred_prob[h]),
                                    "train_sd_raw": float(tr_raw_sd[j]),
                                }
                            )

    pred_df = pd.DataFrame(records)

    # Cell-by-cell join & exact parity verification against core4_masked_cv_all.csv
    key_cols = ["scheme", "fold", "configuration", "benchmark", "method_id"]
    merged = saved_cv[key_cols + ["actual", "prediction"]].merge(
        pred_df[key_cols + ["actual", "prediction", "train_sd_raw"]],
        on=key_cols,
        suffixes=("_primary", "_verify"),
        how="outer",
        validate="one_to_one",
    )
    if merged["prediction_primary"].isna().any() or merged["prediction_verify"].isna().any():
        raise AssertionError("Row mismatch between independent CV and saved CSV.")

    summary_out: Dict[str, Any] = {}
    for scheme_name, _ in schemes:
        summary_out[scheme_name] = {}
        m1_overall = {
            row["method_id"]: row
            for row in m1_json["grouped_masked_cv"][scheme_name]["overall"]
        }
        base_key = "cv_group" if scheme_name == "model_group_lomo" else "cv_organization"
        base_overall = {row["method"]: row for row in baseline_json[base_key]}

        for method_id in target_methods:
            sub = merged[
                (merged["scheme"] == scheme_name) & (merged["method_id"] == method_id)
            ]
            n_cells = len(sub)
            tracker.record_numeric(
                cat, f"{scheme_name}_{method_id}_n_cells", 216, n_cells, TOL_DATA
            )
            max_cell_diff = float(
                np.max(
                    np.abs(
                        sub["prediction_primary"].to_numpy()
                        - sub["prediction_verify"].to_numpy()
                    )
                )
            )
            tracker.record_numeric(
                cat,
                f"{scheme_name}_{method_id}_cell_max_abs_diff",
                0.0,
                max_cell_diff,
                tol=TOL_CV,
            )

            err = sub["prediction_verify"].to_numpy() - sub["actual_verify"].to_numpy()
            sd_raw = sub["train_sd_raw"].to_numpy()
            rmse_pp = float(100.0 * np.sqrt(np.mean(err ** 2)))
            mae_pp = float(100.0 * np.mean(np.abs(err)))
            nmse = float(np.mean((err / sd_raw) ** 2))

            ref = m1_overall[method_id]
            tracker.record_numeric(
                cat, f"{scheme_name}_{method_id}_rmse_pp", ref["rmse_pp"], rmse_pp
            )
            tracker.record_numeric(
                cat, f"{scheme_name}_{method_id}_mae_pp", ref["mae_pp"], mae_pp
            )
            tracker.record_numeric(
                cat,
                f"{scheme_name}_{method_id}_nmse",
                ref["normalized_mse"],
                nmse,
            )

            # Also cross-check Linear_PCA1 and Linear_OLS directly against baseline results.json
            if method_id in ("Linear_PCA1", "Linear_OLS"):
                bm = method_id.replace("Linear_", "")
                tracker.record_numeric(
                    cat,
                    f"{scheme_name}_{method_id}_rmse_pp_vs_baseline",
                    base_overall[bm]["rmse_pp"],
                    rmse_pp,
                )

            summary_out[scheme_name][method_id] = {
                "n_cells": n_cells,
                "cell_max_abs_diff": max_cell_diff,
                "rmse_pp": rmse_pp,
                "mae_pp": mae_pp,
                "normalized_mse": nmse,
            }

    return summary_out


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------


def main() -> None:
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)

    # Confirm zero scikit-learn or internal module imports
    forbidden = [
        "sklearn",
        "common_data",
        "01_core4_scale_cv",
        "02_multidomain_efa_cca_eci",
        "03_cluster_manova_da",
    ]
    loaded_forbidden = [m for m in forbidden if m in sys.modules]
    if loaded_forbidden:
        raise RuntimeError(f"Independence violated: loaded {loaded_forbidden}")

    verify_env = {
        "python": platform.python_version(),
        "python_executable": Path(sys.executable).name,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "sklearn_imported": "sklearn" in sys.modules,
    }

    print("=" * 76)
    print("Independent Dual-Implementation Verification (Module 4)")
    print(f"Runtime : Python {verify_env['python']} ({verify_env['python_executable']})")
    print(
        f"Packages: numpy={verify_env['numpy']}, pandas={verify_env['pandas']}, "
        f"scipy={verify_env['scipy']}, statsmodels={verify_env['statsmodels']}"
    )
    print(f"Archive : {DATA_ZIP}")
    print(f"Source  : {SOURCE_URL} (snapshot {SNAPSHOT_DATE})")
    print("=" * 76)

    # Load primary JSONs & original baseline JSON (for comparison only)
    m1_json = json.loads((RESULTS_DIR / "module1_core4_scale_cv.json").read_text())
    m2_json = json.loads((RESULTS_DIR / "module2_efa_cca_eci.json").read_text())
    m3_json = json.loads((RESULTS_DIR / "module3_cluster_manova_da.json").read_text())
    baseline_json = json.loads((BASELINE_RESULTS_DIR / "results.json").read_text())

    tracker = VerificationTracker()

    # Rebuild all cohorts cleanly from raw ZIP
    cohorts = rebuild_all_cohorts(DATA_ZIP)

    # Execute all 7 independent verification pillars
    c1 = verify_check1_archive_and_cohorts(tracker, cohorts, baseline_json)
    c2 = verify_check2_pca_svd(tracker, cohorts, m1_json, m2_json, baseline_json)
    c3 = verify_check3_kmo_bartlett_mardia(tracker, cohorts, m1_json, m2_json)
    c4 = verify_check4_ols_statsmodels(tracker, cohorts, m1_json)
    c5 = verify_check5_manova_statsmodels(
        tracker, cohorts, c2["eci_resid9_pca"]["scores"], m2_json, m3_json
    )
    c6 = verify_check6_cca_qr_svd(tracker, cohorts, m2_json)
    c7 = verify_check7_masked_cv_qr_svd(tracker, cohorts, m1_json, baseline_json)

    # Remove numpy array before JSON serialization
    c2_jsonable = {
        "core4_raw_pca": c2["core4_raw_pca"],
        "core4_logit_pca": c2["core4_logit_pca"],
        "eci_resid9_pca": {
            "eigenvalues": c2["eci_resid9_pca"]["eigenvalues"],
            "ratios": c2["eci_resid9_pca"]["ratios"],
        },
    }

    summary = tracker.summarize()
    table_df = tracker.to_dataframe()

    table_path = CHECKS_DIR / "dual_verification_table.csv"
    report_path = CHECKS_DIR / "dual_verification_report.json"

    table_df.to_csv(table_path, index=False)

    report = {
        "metadata": {
            "module": "04_dual_verify",
            "source_url": SOURCE_URL,
            "snapshot_date": SNAPSHOT_DATE,
            "expected_sha256": EXPECTED_SHA256,
            "actual_sha256": c1["sha256"],
            "sha256_match": c1["sha256"] == EXPECTED_SHA256,
            "primary_environment": m1_json["metadata"]["environment"],
            "verify_environment": verify_env,
            "tolerances": {
                "dataset_cell_parity": TOL_DATA,
                "cv_cell_parity": TOL_CV,
                "global_numerical_parity": TOL_GLOBAL,
            },
        },
        "summary": summary,
        "checks": {
            "1_archive_and_cohorts": c1,
            "2_pca_svd_vs_eigh": c2_jsonable,
            "3_kmo_bartlett_mardia": c3,
            "4_ols_statsmodels": c4,
            "5_manova_statsmodels": c5,
            "6_cca_qr_svd": c6,
            "7_masked_cv_qr_svd": c7,
        },
        "table_rows": table_df.to_dict(orient="records"),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    # Print clean summary by category
    print("\nCategory Verification Summary:")
    print(f"{'Category':<26} {'Checks':>8} {'Passed':>8} {'Failed':>8} {'Max Abs Diff':>16}")
    print("-" * 72)
    for cat_name, cat_stat in summary["category_summary"].items():
        print(
            f"{cat_name:<26} {cat_stat['n_checks']:>8d} "
            f"{cat_stat['n_passed']:>8d} {cat_stat['n_failed']:>8d} "
            f"{cat_stat['max_abs_diff']:>16.3e}"
        )
    print("-" * 72)
    print(
        f"{'OVERALL':<26} {summary['total_checks']:>8d} "
        f"{summary['passed_checks']:>8d} {summary['failed_checks']:>8d} "
        f"{summary['overall_max_abs_diff']:>16.3e}"
    )
    print(f"Worst check : {summary['worst_check']}")
    print(f"Saved JSON  : {report_path}")
    print(f"Saved CSV   : {table_path}")

    if not summary["all_passed"]:
        failed_df = table_df[table_df["Status"] != "PASS"]
        print("\nFAILED CHECKS:")
        print(failed_df.to_string(index=False))
        sys.exit(1)

    print("\nALL INDEPENDENT DUAL-VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
