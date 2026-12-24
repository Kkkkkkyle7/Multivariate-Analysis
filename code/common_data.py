"""Shared data loader, schema normalizer, and core statistical utilities.

Public Data Source:
    Epoch AI Capabilities & Benchmarking Hub (frozen snapshot 2026-11-14)
    Download URL: https://epoch.ai/data/benchmark_data.zip
    Local Frozen Archive: data/Epoch_benchmark_data_20261114.zip
    SHA256: 2c3df4dba84e0259e16dc02d77d66567bcdb606959b5b8faa288c38fa8368bc4

All analyses strictly read from the local frozen ZIP archive with SHA256
verification. No network requests, no LLM API calls, and no ad-hoc manual edits.
"""

from __future__ import annotations

import hashlib
import json
import platform
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
DATA_ZIP = ROOT / "data" / "Epoch_benchmark_data_20261114.zip"
SOURCE_URL = "https://epoch.ai/data/benchmark_data.zip"
SNAPSHOT_DATE = "2026-11-14"
EXPECTED_SHA256 = (
    "2c3df4dba84e0259e16dc02d77d66567bcdb606959b5b8faa288c38fa8368bc4"
)

# Canonical Core-4 (preserving teammate's exact 4-benchmark strict-protocol core)
CORE4_COLS = [
    "gpqa_diamond",
    "otis_mock_aime_2024_2025",
    "simpleqa_verified",
    "chess_puzzles",
]
CORE4_LABELS_EN = ["GPQA", "Mock AIME", "SimpleQA", "Chess"]
CORE4_LABELS_ZH = ["GPQA科学", "Mock AIME数学", "SimpleQA事实", "Chess棋局"]
CORE4_ITEMS = {
    "gpqa_diamond": 198,
    "otis_mock_aime_2024_2025": 45,
    "simpleqa_verified": 1000,
    "chess_puzzles": 100,
}

# Expanded Pure-Internal 6 benchmarks (100% Epoch AI internal harness, mean_score)
INTERNAL6_COLS = [
    "gpqa_diamond",
    "otis_mock_aime_2024_2025",
    "frontiermath_tiers_1_3_v2",
    "simpleqa_verified",
    "chess_puzzles",
    "mystery_game_puzzles",
]
INTERNAL6_LABELS_ZH = [
    "GPQA科学",
    "Mock AIME数学",
    "FrontierMath前沿数学",
    "SimpleQA事实",
    "Chess棋局",
    "Mystery策略谜题",
]

# Expanded Cross-Source Broad-10 benchmarks across 5 domains (2025-2026)
# ProofBench is deliberately excluded due to its documented 2026-08-14 v1.0/v1.1 break.
BROAD10_SPECS = [
    ("gpqa_diamond", "gpqa_diamond.csv", "mean_score", 1.0, "科学推理", "内部"),
    ("otis_mock_aime_2024_2025", "otis_mock_aime_2024_2025.csv", "mean_score", 1.0, "竞赛数学", "内部"),
    ("frontiermath_tiers_1_3_v2", "frontiermath_tiers_1_3_v2.csv", "mean_score", 1.0, "前沿数学", "内部"),
    ("critpt_external", "critpt_external.csv", "Accuracy", 1.0, "前沿物理", "外部"),
    ("scicode_external", "scicode_external.csv", "Score", 1.0, "科学编程", "外部"),
    ("arc_agi_2_external", "arc_agi_2_external.csv", "Score", 1.0, "抽象推理", "外部"),
    ("dtbench_external", "dtbench_external.csv", "Accuracy", 1.0, "决策推理", "外部"),
    ("simpleqa_verified", "simpleqa_verified.csv", "mean_score", 1.0, "事实问答", "内部"),
    ("chess_puzzles", "chess_puzzles.csv", "mean_score", 1.0, "策略棋局", "内部"),
    ("mystery_game_puzzles", "mystery_game_puzzles.csv", "mean_score", 1.0, "策略推理", "内部"),
]
BROAD10_COLS = [s[0] for s in BROAD10_SPECS]
BROAD10_LABELS_ZH = [
    "GPQA科学",
    "Mock AIME数学",
    "FrontierMath数学",
    "CritPt前沿物理",
    "SciCode科学编程",
    "ARC-AGI-2抽象推理",
    "DTBench决策推理",
    "SimpleQA事实",
    "Chess棋局",
    "Mystery策略谜题",
]
BROAD10_SHORT_ZH = [
    "GPQA",
    "Mock AIME",
    "FrontierMath",
    "CritPt物理",
    "SciCode编程",
    "ARC-AGI-2",
    "DTBench决策",
    "SimpleQA",
    "Chess棋局",
    "Mystery谜题",
]

# Clean ECI 12-benchmark 2025-2026 subset (drops ProofBench v1.0/v1.1 break & FM-T4 high missingness)
ECI_CLEAN12_NAMES = [
    "GPQA diamond",
    "OTIS Mock AIME 2024-2025",
    "DTBench",
    "LMCA",
    "WeirdML",
    "ARC-AGI",
    "ARC-AGI-2",
    "FrontierMath-Tiers-1-3-v2-Private",
    "SimpleQA Verified",
    "Chess Puzzles",
    "SimpleBench",
    "Mystery Game Puzzles",
]

# Zero-imputation complete-case 9-benchmark ECI subset (drops ProofBench break for clean check)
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


def verify_archive(zip_path: Path = DATA_ZIP) -> str:
    """Verify frozen archive integrity via SHA256."""
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(
            f"SHA256 mismatch for {zip_path}: got {digest}, expected {EXPECTED_SHA256}"
        )
    return digest


def open_archive(zip_path: Path = DATA_ZIP) -> zipfile.ZipFile:
    """Verify and open the frozen Epoch AI ZIP archive."""
    verify_archive(zip_path)
    return zipfile.ZipFile(zip_path, "r")


def normalize_country(val: object) -> str:
    """Map raw country strings to compact analytical groups."""
    if pd.isna(val):
        return "Other/Unknown"
    s = str(val).strip()
    if s == "United States of America":
        return "USA"
    if s == "China":
        return "China"
    if "China" in s and "United States" in s:
        return "USA-China"
    if s in {"France", "United Kingdom", "Germany"} or "France" in s:
        return "Europe"
    return "Other"


def normalize_accessibility(val: object) -> str:
    """Map raw accessibility categories to Closed vs Open vs Unknown."""
    if pd.isna(val):
        return "Unknown"
    s = str(val).strip()
    if s.startswith("Open weights"):
        return "Open"
    if s in {"API access", "Hosted access (no API)", "Limited access", "Unreleased"}:
        return "Closed"
    return "Unknown"


def load_metadata(zf: zipfile.ZipFile) -> pd.DataFrame:
    """Load deduplicated model_metadata.csv indexed by model_version."""
    meta = pd.read_csv(zf.open("model_metadata.csv"))
    meta = meta.dropna(subset=["model_version"]).copy()
    # Deterministic deduplication (1 duplicate row: deepseek-r1-0528-qwen3-8b)
    meta = meta.sort_values(["model_version", "date"], na_position="last")
    meta = meta.drop_duplicates(subset=["model_version"], keep="first")
    meta["date_dt"] = pd.to_datetime(meta["date"], utc=True, errors="coerce")
    meta["year"] = meta["date_dt"].dt.year
    meta["country_group"] = meta["country"].map(normalize_country)
    meta["open_status"] = meta["accessibility"].map(normalize_accessibility)
    return meta.set_index("model_version")


def load_group_metadata(zf: zipfile.ZipFile) -> pd.DataFrame:
    """Aggregate model_metadata.csv cleanly to unique model_group level."""
    meta = load_metadata(zf).reset_index()
    meta = meta.dropna(subset=["model_group"]).copy()

    def first_nonnull(s: pd.Series):
        nn = s.dropna()
        return nn.iloc[0] if len(nn) > 0 else np.nan

    def mode_or_first(s: pd.Series):
        nn = s.dropna()
        if len(nn) == 0:
            return np.nan
        modes = nn.mode()
        return modes.iloc[0] if len(modes) > 0 else nn.iloc[0]

    grp = (
        meta.sort_values(["model_group", "date_dt"], na_position="last")
        .groupby("model_group", as_index=False)
        .agg(
            date=("date", first_nonnull),
            date_dt=("date_dt", "min"),
            organization=("organization", mode_or_first),
            country=("country", mode_or_first),
            accessibility=("accessibility", mode_or_first),
            n_versions=("model_version", "nunique"),
        )
    )
    grp["year"] = grp["date_dt"].dt.year
    grp["country_group"] = grp["country"].map(normalize_country)
    grp["open_status"] = grp["accessibility"].map(normalize_accessibility)

    # Merge official ECI scores (keyed by Model == model_group)
    eci = pd.read_csv(zf.open("epoch_capabilities_index/eci_scores.csv"))
    eci_sub = eci[
        [
            "Model",
            "eci",
            "eci_ci_low",
            "eci_ci_high",
            "Organization",
            "Country (of organization)",
            "Accessibility group",
        ]
    ].rename(columns={"Model": "model_group"})
    grp = grp.merge(eci_sub, on="model_group", how="left")

    # Fill missing country/accessibility from ECI official table if absent in model_metadata
    mask_c = grp["country"].isna() & grp["Country (of organization)"].notna()
    grp.loc[mask_c, "country"] = grp.loc[mask_c, "Country (of organization)"]
    grp["country_group"] = grp["country"].map(normalize_country)

    mask_a = grp["open_status"].eq("Unknown") & grp["Accessibility group"].notna()
    grp.loc[mask_a & grp["Accessibility group"].eq("Open weights"), "open_status"] = "Open"
    grp.loc[mask_a & grp["Accessibility group"].eq("Closed weights"), "open_status"] = "Closed"

    # Build 3-tier ecosystem label (US-Closed vs China-Closed vs Open)
    def tier_label(row) -> str:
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

    grp["ecosystem"] = grp.apply(tier_label, axis=1)
    return grp.set_index("model_group")


def load_core4(zip_path: Path = DATA_ZIP) -> Dict[str, object]:
    """Reproduce teammate's exact Core-4 cohort (n=54 main, n=61 with flagged) plus stderr."""
    with open_archive(zip_path) as zf:
        meta = load_metadata(zf)
        src = {}
        for c in CORE4_COLS:
            df = pd.read_csv(zf.open(f"{c}.csv")).dropna(
                subset=["Model version", "mean_score"]
            )
            df = df.set_index("Model version")
            if not df.index.is_unique:
                raise ValueError(f"Non-unique Model version in {c}.csv")
            src[c] = df

        all4 = pd.concat(
            [src[c]["mean_score"].rename(c) for c in CORE4_COLS], axis=1
        ).dropna().sort_index()
        release = pd.to_datetime(meta.reindex(all4.index)["date"], utc=True, errors="raise")
        recent = all4.loc[
            (release >= pd.Timestamp("2026-01-01", tz="UTC"))
            & (release <= pd.Timestamp(f"{SNAPSHOT_DATE} 23:59:59", tz="UTC"))
        ]
        sq_dates = pd.to_datetime(
            src["simpleqa_verified"].reindex(recent.index)["Started at"],
            utc=True,
            errors="raise",
        )
        flagged = recent.index[sq_dates < pd.Timestamp("2026-08-27", tz="UTC")]
        main = recent.drop(index=flagged)
        assert len(main) == 54 and len(recent) == 61 and len(flagged) == 7

        meta_main = meta.reindex(main.index).copy()
        grp_meta = load_group_metadata(zf)
        meta_main["eci"] = meta_main["model_group"].map(grp_meta["eci"])

        # Extract per-cell standard errors (stderr) for measurement-error propagation
        stderr_main = pd.concat(
            [pd.to_numeric(src[c].reindex(main.index)["stderr"], errors="coerce").rename(c) for c in CORE4_COLS],
            axis=1,
        )

        # Coverage union across 4 files for 2026 releases
        unions = sorted(set().union(*(set(d.index) for d in src.values())))
        coverage_rows = []
        for v in unions:
            if v not in meta.index:
                continue
            dt = str(meta.loc[v, "date"])
            if not ("2026-01-01" <= dt[:10] <= SNAPSHOT_DATE):
                continue
            coverage_rows.append(
                {"configuration": v, **{c: int(v in src[c].index) for c in CORE4_COLS}}
            )
        coverage_df = pd.DataFrame(coverage_rows)

        # Record-level audit table (61 x 4 = 244 rows)
        audit_rows = []
        for c in CORE4_COLS:
            for name in recent.index:
                row = src[c].loc[name]
                audit_rows.append(
                    {
                        "configuration": name,
                        "benchmark": c,
                        "score": float(row["mean_score"]),
                        "run_id": row["id"],
                        "started_at": row["Started at"],
                        "stderr": float(row["stderr"]) if pd.notna(row["stderr"]) else np.nan,
                        "log_url": row["Logs"],
                        "in_main": bool(name in main.index),
                    }
                )
        audit_df = pd.DataFrame(audit_rows)

        run_dates = {
            c: {
                "min": str(src[c].loc[main.index, "Started at"].min()),
                "max": str(src[c].loc[main.index, "Started at"].max()),
            }
            for c in CORE4_COLS
        }

    return {
        "main": main,
        "recent": recent,
        "flagged": list(flagged),
        "meta_main": meta_main,
        "stderr_main": stderr_main,
        "coverage_df": coverage_df,
        "audit_df": audit_df,
        "run_dates": run_dates,
        "all4_n": len(all4),
    }


def _aggregate_benchmark_to_group(
    zf: zipfile.ZipFile,
    csv_name: str,
    score_col: str,
    scale: float,
    mv_to_group: pd.Series,
    date_filter_simpleqa: bool = False,
) -> Tuple[pd.Series, pd.Series]:
    """Aggregate benchmark scores to model_group level using max score (matching Epoch ECI)."""
    df = pd.read_csv(zf.open(csv_name))
    df["score_num"] = pd.to_numeric(df[score_col], errors="coerce") * scale
    df = df.dropna(subset=["Model version", "score_num"]).copy()
    df["model_group"] = df["Model version"].map(mv_to_group)
    df = df.dropna(subset=["model_group"])

    # Track whether the best-scoring SimpleQA row precedes 2026-08-27
    flagged_groups = pd.Series(False, index=df["model_group"].unique(), dtype=bool)
    if "Started at" in df.columns and csv_name == "simpleqa_verified.csv":
        df["started_dt"] = pd.to_datetime(df["Started at"], utc=True, errors="coerce")
        if date_filter_simpleqa:
            df = df[df["started_dt"] >= pd.Timestamp("2026-08-27", tz="UTC")]
        # Check whether the max-score row is pre-2026-08-27
        idx_max = df.groupby("model_group")["score_num"].idxmax()
        best_rows = df.loc[idx_max].set_index("model_group")
        flagged_groups = best_rows["started_dt"] < pd.Timestamp("2026-08-27", tz="UTC")

    grp_scores = df.groupby("model_group")["score_num"].max()
    # Clip minor floating drift strictly inside [0, 1]
    grp_scores = grp_scores.clip(0.0, 1.0)
    return grp_scores, flagged_groups


def load_internal6(
    min_obs: int = 4,
    start_date: str = "2025-01-01",
    exclude_pre0827_simpleqa: bool = False,
    zip_path: Path = DATA_ZIP,
) -> Dict[str, object]:
    """Build 2025-2026 model_group panel on 6 pure Epoch-internal benchmarks."""
    with open_archive(zip_path) as zf:
        meta_mv = load_metadata(zf)
        mv_to_group = meta_mv["model_group"]
        grp_meta = load_group_metadata(zf)

        cols_data = {}
        sq_flagged = pd.Series(dtype=bool)
        for c in INTERNAL6_COLS:
            s, flg = _aggregate_benchmark_to_group(
                zf, f"{c}.csv", "mean_score", 1.0, mv_to_group,
                date_filter_simpleqa=exclude_pre0827_simpleqa,
            )
            cols_data[c] = s
            if c == "simpleqa_verified":
                sq_flagged = flg

        mat = pd.DataFrame(cols_data).sort_index()
        valid_groups = grp_meta.index[
            (grp_meta["date_dt"] >= pd.Timestamp(start_date, tz="UTC"))
            & (grp_meta["date_dt"] <= pd.Timestamp(f"{SNAPSHOT_DATE} 23:59:59", tz="UTC"))
        ]
        mat = mat.loc[mat.index.intersection(valid_groups)]
        mat = mat.loc[mat.notna().sum(axis=1) >= min_obs].sort_index()
        meta_sub = grp_meta.reindex(mat.index).copy()
        meta_sub["simpleqa_pre0827"] = meta_sub.index.map(sq_flagged).fillna(False).astype(bool)

    return {
        "scores": mat,
        "meta": meta_sub,
        "complete_scores": mat.dropna(),
        "complete_meta": meta_sub.loc[mat.dropna().index],
        "missing_rate": float(mat.isna().mean().mean()),
    }


def load_broad10(
    min_obs: int = 7,
    start_date: str = "2025-01-01",
    exclude_pre0827_simpleqa: bool = False,
    zip_path: Path = DATA_ZIP,
) -> Dict[str, object]:
    """Build 2025-2026 model_group panel across 10 multi-domain benchmarks (5 domains)."""
    with open_archive(zip_path) as zf:
        meta_mv = load_metadata(zf)
        mv_to_group = meta_mv["model_group"]
        grp_meta = load_group_metadata(zf)

        cols_data = {}
        sq_flagged = pd.Series(dtype=bool)
        for key, csv_name, score_col, scale, _, _ in BROAD10_SPECS:
            s, flg = _aggregate_benchmark_to_group(
                zf, csv_name, score_col, scale, mv_to_group,
                date_filter_simpleqa=exclude_pre0827_simpleqa,
            )
            cols_data[key] = s
            if key == "simpleqa_verified":
                sq_flagged = flg

        mat = pd.DataFrame(cols_data).sort_index()
        valid_groups = grp_meta.index[
            (grp_meta["date_dt"] >= pd.Timestamp(start_date, tz="UTC"))
            & (grp_meta["date_dt"] <= pd.Timestamp(f"{SNAPSHOT_DATE} 23:59:59", tz="UTC"))
        ]
        mat = mat.loc[mat.index.intersection(valid_groups)]
        mat = mat.loc[mat.notna().sum(axis=1) >= min_obs].sort_index()
        meta_sub = grp_meta.reindex(mat.index).copy()
        meta_sub["simpleqa_pre0827"] = meta_sub.index.map(sq_flagged).fillna(False).astype(bool)

    return {
        "scores": mat,
        "meta": meta_sub,
        "complete_scores": mat.dropna(),
        "complete_meta": meta_sub.loc[mat.dropna().index],
        "missing_rate": float(mat.isna().mean().mean()),
    }


def load_eci_residuals(
    start_date: str = "2025-01-01",
    zip_path: Path = DATA_ZIP,
) -> Dict[str, object]:
    """Compute exact 1D 2PL-IRT ECI predictions and residuals from processed_data_for_eci.csv."""
    with open_archive(zip_path) as zf:
        proc = pd.read_csv(zf.open("epoch_capabilities_index/processed_data_for_eci.csv"))
        eci = pd.read_csv(zf.open("epoch_capabilities_index/eci_scores.csv"))
        edi = pd.read_csv(zf.open("epoch_capabilities_index/edi_scores.csv"))
        grp_meta = load_group_metadata(zf)

    df = proc.merge(
        eci[["Model", "eci", "date", "Organization", "Country (of organization)", "Accessibility group"]],
        on="Model",
        how="left",
        suffixes=("", "_eci"),
    ).merge(
        edi[["benchmark_name", "edi", "estimated_slope_scaled"]],
        left_on="benchmark",
        right_on="benchmark_name",
        how="left",
    )
    # Exact 1D 2PL-IRT sigmoid formula used by Epoch AI
    logits = df["estimated_slope_scaled"] * (df["eci"] - df["edi"])
    df["pred_eci_1d"] = 1.0 / (1.0 + np.exp(-logits))
    df["resid_eci_1d"] = df["performance"] - df["pred_eci_1d"]
    df["date_dt"] = pd.to_datetime(df["date_eci"], utc=True, errors="coerce")

    # Full-dataset 1D-IRT fit summary
    full_r2 = float(
        1.0
        - np.sum(df["resid_eci_1d"] ** 2)
        / np.sum((df["performance"] - df["performance"].mean()) ** 2)
    )
    full_rmse = float(np.sqrt(np.mean(df["resid_eci_1d"] ** 2)))

    # Filter to 2025-2026 models
    recent_df = df[df["date_dt"] >= pd.Timestamp(start_date, tz="UTC")].copy()

    # Build clean 12-benchmark incomplete residual matrix (drops ProofBench break)
    piv_perf12 = recent_df.pivot_table(
        index="Model", columns="benchmark", values="performance", aggfunc="mean"
    ).reindex(columns=ECI_CLEAN12_NAMES)
    piv_res12 = recent_df.pivot_table(
        index="Model", columns="benchmark", values="resid_eci_1d", aggfunc="mean"
    ).reindex(columns=ECI_CLEAN12_NAMES)
    keep12 = piv_res12.notna().sum(axis=1) >= 8
    piv_perf12 = piv_perf12.loc[keep12].sort_index()
    piv_res12 = piv_res12.loc[keep12].sort_index()
    meta12 = grp_meta.reindex(piv_res12.index).copy()

    # Build zero-imputation complete-case 9-benchmark residual matrix (no ProofBench!)
    piv_res9 = recent_df.pivot_table(
        index="Model", columns="benchmark", values="resid_eci_1d", aggfunc="mean"
    ).reindex(columns=ECI_CLEAN9_NAMES).dropna().sort_index()
    piv_perf9 = recent_df.pivot_table(
        index="Model", columns="benchmark", values="performance", aggfunc="mean"
    ).reindex(index=piv_res9.index, columns=ECI_CLEAN9_NAMES)
    meta9 = grp_meta.reindex(piv_res9.index).copy()

    return {
        "full_long": df,
        "full_r2": full_r2,
        "full_rmse": full_rmse,
        "full_n_obs": len(df),
        "full_n_models": int(df["Model"].nunique()),
        "full_n_benchmarks": int(df["benchmark"].nunique()),
        "perf12": piv_perf12,
        "resid12": piv_res12,
        "meta12": meta12,
        "perf9_cc": piv_perf9,
        "resid9_cc": piv_res9,
        "meta9_cc": meta9,
    }


def laplace_logit(
    x: np.ndarray, n_items: Optional[np.ndarray] = None, eps: float = 0.005
) -> np.ndarray:
    """Bounded proportion -> unbounded logit via item-count Laplace squeeze or fixed eps.

    When n_items is given (vector of length p), applies p* = (N_j * x + 0.5) / (N_j + 1).
    Otherwise applies symmetric Smithson-Verkuilen / eps squeeze p* = x*(1-2*eps) + eps.
    Preserves NaNs cleanly.
    """
    arr = np.asarray(x, dtype=float)
    if n_items is not None:
        n_vec = np.asarray(n_items, dtype=float)
        p_star = (arr * n_vec + 0.5) / (n_vec + 1.0)
    else:
        p_star = arr * (1.0 - 2.0 * eps) + eps
    p_star = np.clip(p_star, 1e-9, 1.0 - 1e-9)
    return np.log(p_star / (1.0 - p_star))


def inv_laplace_logit(
    y: np.ndarray, n_items: Optional[np.ndarray] = None, eps: float = 0.005
) -> np.ndarray:
    """Inverse of laplace_logit, returning predictions strictly in (0, 1)."""
    p_star = 1.0 / (1.0 + np.exp(-np.asarray(y, dtype=float)))
    if n_items is not None:
        n_vec = np.asarray(n_items, dtype=float)
        x_hat = (p_star * (n_vec + 1.0) - 0.5) / n_vec
    else:
        x_hat = (p_star - eps) / (1.0 - 2.0 * eps)
    # Note: because p_star is in (0, 1), inverse of (N*x+0.5)/(N+1) can very rarely
    # approach -0.5/N or 1+0.5/N at extreme logits; we also provide pure sigmoid (0,1)
    # mapping when strictly interior probability is desired, or clip only floating drift.
    return np.clip(x_hat, 0.0, 1.0)


def pure_sigmoid(y: np.ndarray) -> np.ndarray:
    """Strict (0, 1) logistic inverse without post-hoc clipping."""
    return 1.0 / (1.0 + np.exp(-np.asarray(y, dtype=float)))


def mvn_em(
    X: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-8,
    ridge: float = 1e-6,
) -> Dict[str, object]:
    """Unrestricted saturated MVN Expectation-Maximization (Little & Rubin, 2019).

    Estimates (mu, Sigma) from an incomplete matrix X without imposing any low-rank
    factor structure (preventing circularity when subsequently fitting EFA or CCA).
    Returns MLE mu, MLE Sigma (ddof=0), correlation matrix R, conditional-expectation
    completed matrix X_imputed, and convergence metadata.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    obs_mask = ~np.isnan(X)
    if obs_mask.all():
        mu = np.mean(X, axis=0)
        xc = X - mu
        sigma = (xc.T @ xc) / n
        sd = np.sqrt(np.diag(sigma))
        corr = sigma / np.outer(sd, sd)
        return {
            "mu": mu,
            "sigma": sigma,
            "corr": corr,
            "X_completed": X.copy(),
            "n_iter": 0,
            "converged": True,
            "max_diff": 0.0,
        }

    # Initialize with column means and diagonal/pairwise variance
    mu = np.nanmean(X, axis=0)
    X_curr = np.where(obs_mask, X, mu[None, :])
    xc = X_curr - mu
    sigma = (xc.T @ xc) / n + ridge * np.eye(p)

    # Group rows by missingness pattern for fast exact E-step
    patterns = {}
    for i in range(n):
        pat = tuple(obs_mask[i].tolist())
        patterns.setdefault(pat, []).append(i)

    converged = False
    max_diff = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        X_new = X.copy()
        extra_cov = np.zeros((p, p), dtype=float)

        for pat, idxs in patterns.items():
            obs_idx = np.flatnonzero(pat)
            mis_idx = np.flatnonzero(~np.array(pat))
            if len(mis_idx) == 0:
                continue
            S_oo = sigma[np.ix_(obs_idx, obs_idx)]
            S_mo = sigma[np.ix_(mis_idx, obs_idx)]
            S_mm = sigma[np.ix_(mis_idx, mis_idx)]
            # Solve S_oo @ B^T = S_mo^T
            B = np.linalg.solve(S_oo + ridge * np.eye(len(obs_idx)), S_mo.T).T
            cond_cov = S_mm - B @ S_mo.T
            X_obs_sub = X[np.ix_(idxs, obs_idx)]
            X_mis_hat = mu[mis_idx][None, :] + (X_obs_sub - mu[obs_idx][None, :]) @ B.T
            X_new[np.ix_(idxs, mis_idx)] = X_mis_hat
            extra_cov[np.ix_(mis_idx, mis_idx)] += len(idxs) * cond_cov

        mu_new = np.mean(X_new, axis=0)
        xc = X_new - mu_new
        sigma_new = (xc.T @ xc + extra_cov) / n
        sigma_new = 0.5 * (sigma_new + sigma_new.T)

        max_diff = max(
            float(np.max(np.abs(mu_new - mu))),
            float(np.max(np.abs(sigma_new - sigma))),
        )
        mu, sigma = mu_new, sigma_new
        if max_diff < tol:
            converged = True
            break

    sd = np.sqrt(np.clip(np.diag(sigma), 1e-12, None))
    corr = sigma / np.outer(sd, sd)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return {
        "mu": mu,
        "sigma": sigma,
        "corr": corr,
        "X_completed": X_new,
        "n_iter": it,
        "converged": converged,
        "max_diff": max_diff,
    }


def log_environment() -> Dict[str, str]:
    """Capture exact software and package versions for reproducibility."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }
    for pkg in ["sklearn", "matplotlib", "seaborn", "statsmodels"]:
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            pass
    return info


def export_canonical_datasets(out_dir: Path = ROOT / "results" / "datasets") -> Dict[str, object]:
    """Build and export all canonical datasets + manifest to results/datasets/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = verify_archive()

    c4 = load_core4()
    c4["main"].join(
        c4["meta_main"][["model_group", "organization", "country_group", "open_status", "date", "eci"]]
    ).to_csv(out_dir / "core4_main54.csv")
    c4["recent"].to_csv(out_dir / "core4_recent61.csv")
    c4["stderr_main"].to_csv(out_dir / "core4_stderr54.csv")
    c4["audit_df"].to_csv(out_dir / "core4_record_audit.csv", index=False)
    c4["coverage_df"].to_csv(out_dir / "core4_coverage_union.csv", index=False)

    i6 = load_internal6(min_obs=4)
    i6["scores"].join(
        i6["meta"][["organization", "country_group", "open_status", "ecosystem", "year", "date", "eci", "simpleqa_pre0827"]]
    ).to_csv(out_dir / "internal6_panel.csv")

    b10 = load_broad10(min_obs=7)
    b10["scores"].join(
        b10["meta"][["organization", "country_group", "open_status", "ecosystem", "year", "date", "eci", "simpleqa_pre0827"]]
    ).to_csv(out_dir / "broad10_panel.csv")

    eci_res = load_eci_residuals()
    eci_res["resid12"].join(
        eci_res["meta12"][["organization", "country_group", "open_status", "ecosystem", "year", "eci"]]
    ).to_csv(out_dir / "eci_resid12_panel.csv")
    eci_res["resid9_cc"].join(
        eci_res["meta9_cc"][["organization", "country_group", "open_status", "ecosystem", "year", "eci"]]
    ).to_csv(out_dir / "eci_resid9_cc_panel.csv")

    manifest = {
        "source_url": SOURCE_URL,
        "snapshot_date": SNAPSHOT_DATE,
        "sha256": digest,
        "environment": log_environment(),
        "cohorts": {
            "core4_main": {
                "n": len(c4["main"]),
                "p": len(CORE4_COLS),
                "n_groups": int(c4["meta_main"]["model_group"].nunique()),
                "n_orgs": int(c4["meta_main"]["organization"].nunique()),
                "country_counts": c4["meta_main"]["country_group"].value_counts().to_dict(),
                "open_counts": c4["meta_main"]["open_status"].value_counts().to_dict(),
                "eci_matched": int(c4["meta_main"]["eci"].notna().sum()),
                "recent_n": len(c4["recent"]),
                "coverage_union": len(c4["coverage_df"]),
                "flagged_n": len(c4["flagged"]),
            },
            "internal6": {
                "n": len(i6["scores"]),
                "n_complete": len(i6["complete_scores"]),
                "p": len(INTERNAL6_COLS),
                "missing_rate": round(i6["missing_rate"], 4),
                "n_orgs": int(i6["meta"]["organization"].nunique()),
                "country_counts": i6["meta"]["country_group"].value_counts().to_dict(),
                "open_counts": i6["meta"]["open_status"].value_counts().to_dict(),
                "ecosystem_counts": i6["meta"]["ecosystem"].value_counts().to_dict(),
                "year_counts": {str(k): int(v) for k, v in i6["meta"]["year"].value_counts().items()},
                "eci_matched": int(i6["meta"]["eci"].notna().sum()),
                "simpleqa_pre0827_n": int(i6["meta"]["simpleqa_pre0827"].sum()),
            },
            "broad10": {
                "n": len(b10["scores"]),
                "n_complete": len(b10["complete_scores"]),
                "p": len(BROAD10_COLS),
                "missing_rate": round(b10["missing_rate"], 4),
                "n_orgs": int(b10["meta"]["organization"].nunique()),
                "country_counts": b10["meta"]["country_group"].value_counts().to_dict(),
                "open_counts": b10["meta"]["open_status"].value_counts().to_dict(),
                "ecosystem_counts": b10["meta"]["ecosystem"].value_counts().to_dict(),
                "year_counts": {str(k): int(v) for k, v in b10["meta"]["year"].value_counts().items()},
                "eci_matched": int(b10["meta"]["eci"].notna().sum()),
                "simpleqa_pre0827_n": int(b10["meta"]["simpleqa_pre0827"].sum()),
            },
            "eci_residuals": {
                "full_n_obs": eci_res["full_n_obs"],
                "full_n_models": eci_res["full_n_models"],
                "full_n_benchmarks": eci_res["full_n_benchmarks"],
                "full_r2": round(eci_res["full_r2"], 4),
                "full_rmse": round(eci_res["full_rmse"], 4),
                "resid12_n": len(eci_res["resid12"]),
                "resid12_missing_rate": round(float(eci_res["resid12"].isna().mean().mean()), 4),
                "resid9_cc_n": len(eci_res["resid9_cc"]),
                "resid9_cc_orgs": eci_res["meta9_cc"]["organization"].value_counts().to_dict(),
            },
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    return manifest


if __name__ == "__main__":
    m = export_canonical_datasets()
    print(json.dumps(m, ensure_ascii=False, indent=2))
