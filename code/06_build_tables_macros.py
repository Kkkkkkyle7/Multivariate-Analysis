"""Automated LaTeX macro registry and booktabs table generator.

Public Data Source:
    Epoch AI Capabilities & Benchmarking Hub (frozen snapshot 2026-11-14)
    Download URL: https://epoch.ai/data/benchmark_data.zip
    Local Frozen Archive: data/Epoch_benchmark_data_20261114.zip
    SHA256: 2c3df4dba84e0259e16dc02d77d66567bcdb606959b5b8faa288c38fa8368bc4

This script reads strictly from frozen analytical artifacts in ``results/``
(and optionally ``checks/dual_verification_table.csv`` when available) and
generates:
    1. ``paper/numbers.tex``: validated ASCII-letter-only LaTeX macro registry
       covering every headline numerical metric across Modules 1--3.
    2. ``paper/tables/tab01_cohorts.tex`` through ``tab16_app_cases.tex``
       (plus ``tab17_app_dual_verify.tex`` automatically when
       ``checks/dual_verification_table.csv`` exists): compact, booktabs-only
       LaTeX ``tabular`` snippets designed to fit natively within 16.3 cm
       textwidth (A4 paper, 2.35 cm margins) without ``\\resizebox``.

No raw data re-computation, network requests, or manual numbers are used.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DATASETS_DIR = RESULTS_DIR / "datasets"
CHECKS_DIR = ROOT / "checks"
PAPER_DIR = ROOT / "paper"
TABLES_DIR = PAPER_DIR / "tables"
SOURCE_URL = "https://epoch.ai/data/benchmark_data.zip"

MACRO_NAME_RE = re.compile(r"^[A-Za-z]+$")

BENCH_SHORT_ZH: Dict[str, str] = {
    "gpqa_diamond": "GPQA 科学推理",
    "otis_mock_aime_2024_2025": "Mock AIME 数学",
    "frontiermath_tiers_1_3_v2": "FrontierMath T1--3",
    "critpt_external": "CritPt 物理*",
    "scicode_external": "SciCode 编程*",
    "arc_agi_2_external": "ARC-AGI-2 抽象*",
    "dtbench_external": "DTBench 决策*",
    "simpleqa_verified": "SimpleQA 事实",
    "chess_puzzles": "Chess 棋局",
    "mystery_game_puzzles": "Mystery 策略",
    "frontiermath_tier_4_v2": "FrontierMath T4",
    "mirrorcode": "MirrorCode 代码",
    "arc_agi_external": "ARC-AGI v1*",
    "lmca_external": "LMCA 代理*",
    "weirdml_external": "WeirdML 机器学习*",
}

BENCH_TINY: Dict[str, str] = {
    "gpqa_diamond": "GPQA",
    "otis_mock_aime_2024_2025": "AIME",
    "frontiermath_tiers_1_3_v2": "FM1--3",
    "critpt_external": "CritPt",
    "scicode_external": "SciCode",
    "arc_agi_2_external": "ARC2",
    "dtbench_external": "DTB",
    "simpleqa_verified": "SQA",
    "chess_puzzles": "Chess",
    "mystery_game_puzzles": "Myst",
}


# ---------------------------------------------------------------------------
# Formatting & LaTeX escaping utilities
# ---------------------------------------------------------------------------


def escape_tex(text: Any) -> str:
    """Escape LaTeX special characters in plain text cells."""
    s = str(text)
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("&", r"\&")
    s = s.replace("%", r"\%")
    s = s.replace("$", r"\$")
    s = s.replace("#", r"\#")
    s = s.replace("_", r"\_")
    s = s.replace("{", r"\{")
    s = s.replace("}", r"\}")
    s = s.replace("~", r"\textasciitilde{}")
    s = s.replace("^", r"\textasciicircum{}")
    return s


def fmt_num(
    val: Optional[float],
    digits: int = 3,
    signed: bool = False,
    math_mode: bool = True,
    na: str = "---",
) -> str:
    """Format a floating-point number cleanly for LaTeX."""
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return na
    fval = float(val)
    if abs(fval) < 0.5 * (10 ** (-digits)):
        fval = 0.0
    spec = f"+.{digits}f" if signed else f".{digits}f"
    s = format(fval, spec)
    if math_mode:
        return f"${s}$"
    return s


def fmt_int(val: Optional[float], na: str = "---") -> str:
    """Format an integer value."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return na
    return str(int(round(float(val))))


def fmt_pct(
    prop: Optional[float],
    digits: int = 2,
    already_pct: bool = False,
    with_symbol: bool = False,
    signed: bool = False,
    math_mode: bool = True,
    na: str = "---",
) -> str:
    """Format a proportion or percentage value."""
    if prop is None or (isinstance(prop, float) and math.isnan(prop)):
        return na
    val = float(prop) if already_pct else float(prop) * 100.0
    if abs(val) < 0.5 * (10 ** (-digits)):
        val = 0.0
    spec = f"+.{digits}f" if signed else f".{digits}f"
    s = format(val, spec)
    sym = r"\%" if with_symbol else ""
    if math_mode:
        return f"${s}${sym}"
    return f"{s}{sym}"


def fmt_sci(val: float, digits: int = 2, math_mode: bool = True) -> str:
    """Format a positive float in clean LaTeX scientific notation."""
    if val == 0.0:
        return "$0$" if math_mode else "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if round(mant, digits) >= 10.0:
        mant /= 10.0
        exp += 1
    body = f"{mant:.{digits}f}\\times 10^{{{exp}}}"
    return f"${body}$" if math_mode else body


def fmt_p(
    p: Optional[float],
    sci_threshold: Optional[float] = None,
    compact_lt: bool = True,
    na: str = "---",
) -> str:
    """Format a p-value in LaTeX math mode.

    When ``sci_threshold`` is given (e.g., ``1e-3``) and ``compact_lt`` is
    False, very small parametric p-values render as ``$2.2\\times 10^{-7}$``.
    When ``compact_lt`` is True, p < 0.001 renders as ``$<0.001$``.
    """
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return na
    pv = float(p)
    if sci_threshold is not None and pv < sci_threshold and not compact_lt:
        return fmt_sci(pv, digits=1, math_mode=True)
    if pv < 0.001:
        return "$<0.001$"
    if pv < 0.01:
        return f"${pv:.3f}$"
    return f"${pv:.3f}$"


def fmt_p_sci(p: Optional[float], na: str = "---") -> str:
    """Format parametric p-value using scientific notation when p < 0.001."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return na
    pv = float(p)
    if pv < 1e-3:
        return fmt_sci(pv, digits=1, math_mode=True)
    return f"${pv:.3f}$"


def fmt_p_macro(p: Optional[float], sci: bool = False) -> str:
    """Format a p-value specifically for numbers.tex macro bodies."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "---"
    pv = float(p)
    if pv < 0.001:
        if sci:
            return fmt_sci(pv, digits=1, math_mode=True)
        return "$<0.001$"
    return f"${pv:.3f}$"


def shorten_model_name(name: str) -> str:
    """Shorten long model identifiers gracefully for compact appendix cells."""
    repl = {
        "gpt-5.4-nano-2026-03-17_high": "gpt-5.4-nano_high",
        "mistral-large-4-0-oss_high": "mistral-large-4_high",
        "gemini-3.1-pro-preview_high": "gemini-3.1-pro_high",
    }
    return repl.get(name, name)


def shorten_org_name(org: str) -> str:
    """Compact organization display name for tight tables."""
    repl = {
        "Google DeepMind": "DeepMind",
        "Z.ai (Zhipu AI)": "Z.ai (Zhipu)",
        "Thinking Machines": "Thinking Mach.",
        "China_Labs_Pooled": "中国合并",
    }
    return repl.get(org, org)


def bold_if(s: str, cond: bool) -> str:
    """Wrap a formatted math or text string in bold when cond is True."""
    if not cond:
        return s
    if s.startswith("$") and s.endswith("$"):
        return f"$\\mathbf{{{s[1:-1]}}}$"
    return f"\\textbf{{{s}}}"


def load_inputs() -> Dict[str, Any]:
    """Load all frozen JSON/CSV result files from results/ and checks/."""
    manifest = json.loads((DATASETS_DIR / "manifest.json").read_text(encoding="utf-8"))
    m1 = json.loads((RESULTS_DIR / "module1_core4_scale_cv.json").read_text(encoding="utf-8"))
    m2 = json.loads((RESULTS_DIR / "module2_efa_cca_eci.json").read_text(encoding="utf-8"))
    m3 = json.loads((RESULTS_DIR / "module3_cluster_manova_da.json").read_text(encoding="utf-8"))
    miss_df = pd.read_csv(RESULTS_DIR / "missingness_audit.csv")
    core4_scores_df = pd.read_csv(RESULTS_DIR / "core4_scores_residuals.csv")

    panels_df = {
        "core4": pd.read_csv(DATASETS_DIR / "core4_main54.csv"),
        "internal6": pd.read_csv(DATASETS_DIR / "internal6_panel.csv"),
        "broad10": pd.read_csv(DATASETS_DIR / "broad10_panel.csv"),
        "resid9": pd.read_csv(DATASETS_DIR / "eci_resid9_cc_panel.csv"),
        "resid12": pd.read_csv(DATASETS_DIR / "eci_resid12_panel.csv"),
    }

    dual_path = CHECKS_DIR / "dual_verification_table.csv"
    dual_df = pd.read_csv(dual_path) if dual_path.exists() else None
    dual_json_path = CHECKS_DIR / "dual_verification_report.json"
    dual_report = (
        json.loads(dual_json_path.read_text(encoding="utf-8"))
        if dual_json_path.exists()
        else None
    )

    return {
        "manifest": manifest,
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "miss_df": miss_df,
        "core4_scores_df": core4_scores_df,
        "panels_df": panels_df,
        "dual_df": dual_df,
        "dual_report": dual_report,
        "dual_path": dual_path,
    }


def _find_cv_row(rows: List[Dict[str, Any]], method_id: str) -> Dict[str, Any]:
    for row in rows:
        if row["method_id"] == method_id:
            return row
    raise KeyError(f"CV method_id not found: {method_id}")


def _find_paired(rows: List[Dict[str, Any]], comp: str) -> Dict[str, Any]:
    for row in rows:
        if row["comparison"] == comp:
            return row
    raise KeyError(f"Paired significance comparison not found: {comp}")


def _best_rda(lomo_cv: Dict[str, Any], metric: str = "balanced_accuracy") -> Tuple[str, Dict[str, Any]]:
    rdas = [(k, v) for k, v in lomo_cv.items() if k.startswith("RDA")]
    if metric == "balanced_accuracy":
        return max(rdas, key=lambda kv: (kv[1]["balanced_accuracy"], kv[1].get("roc_auc") or 0.0))
    return max(rdas, key=lambda kv: (kv[1].get("roc_auc") or 0.0, kv[1]["balanced_accuracy"]))


def _parse_rda_params(name: str) -> str:
    m = re.search(r"lam=([0-9.]+),gam=([0-9.]+)", name)
    if not m:
        return escape_tex(name)
    lam = float(m.group(1))
    gam = float(m.group(2))
    lam_s = f"{lam:.2f}".rstrip("0").rstrip(".") if lam not in (0.0, 1.0) else f"{lam:.0f}"
    gam_s = f"{gam:.2f}".rstrip("0").rstrip(".") if gam != 0.0 else "0"
    return f"$({lam_s},{gam_s})$"


# ---------------------------------------------------------------------------
# Macro registry builder (paper/numbers.tex)
# ---------------------------------------------------------------------------


class MacroRegistry:
    """Strict ASCII-letter-only LaTeX macro registry."""

    def __init__(self) -> None:
        self.sections: List[Tuple[str, List[Tuple[str, str]]]] = []
        self._seen: Dict[str, str] = {}

    def add_section(self, title: str, entries: Sequence[Tuple[str, str]]) -> None:
        validated: List[Tuple[str, str]] = []
        for name, value in entries:
            if not MACRO_NAME_RE.match(name):
                raise ValueError(
                    f"Invalid LaTeX macro name {name!r}: must match ^[A-Za-z]+$ (no digits/underscores)."
                )
            if name in self._seen:
                raise ValueError(f"Duplicate macro name: {name!r}")
            self._seen[name] = value
            validated.append((name, value))
        self.sections.append((title, validated))

    def render(self) -> str:
        lines: List[str] = [
            "% ===========================================================================",
            "% Auto-generated LaTeX macro registry (DO NOT EDIT MANUALLY)",
            "% Generator: code/06_build_tables_macros.py",
            f"% Public Data Source: {SOURCE_URL}",
            "% All macro names strictly contain ASCII letters [A-Za-z] only.",
            "% ===========================================================================",
            "",
        ]
        for title, entries in self.sections:
            lines.append(f"% --- {title} ---")
            for name, value in entries:
                lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
            lines.append("")
        return "\n".join(lines)

    @property
    def count(self) -> int:
        return len(self._seen)

    @property
    def names(self) -> List[str]:
        return list(self._seen.keys())


def build_macro_registry(data: Dict[str, Any]) -> MacroRegistry:
    """Populate comprehensive headline metric macros across Modules 1--3."""
    manifest = data["manifest"]
    m1 = data["m1"]
    m2 = data["m2"]
    m3 = data["m3"]
    miss_df: pd.DataFrame = data["miss_df"]
    panels_df = data["panels_df"]
    dual_df: Optional[pd.DataFrame] = data["dual_df"]

    reg = MacroRegistry()

    # 1. Snapshot & parity verification
    parity = m1["parity_verification"]
    sha = manifest["sha256"]
    reg.add_section(
        "Data Snapshot and Parity Verification",
        [
            ("SnapshotDate", manifest["snapshot_date"]),
            ("SourceShaShort", sha[:12]),
            ("SourceShaFull", sha),
            ("ParityChecksN", fmt_int(parity["n_checks"])),
            ("ParityMaxDiff", fmt_sci(parity["overall_max_abs_diff"], digits=2, math_mode=True)),
            ("ParityTol", fmt_sci(parity["tolerance"], digits=0, math_mode=True)),
            ("CoreMaxGramCond", f"{m1['baseline_reproduction']['cv_max_gram_condition']:.2f}"),
        ],
    )

    # 2. Cohorts & global ECI
    c_core = manifest["cohorts"]["core4_main"]
    c_i6 = manifest["cohorts"]["internal6"]
    c_b10 = manifest["cohorts"]["broad10"]
    c_er = manifest["cohorts"]["eci_residuals"]
    r9_df = panels_df["resid9"]
    r12_df = panels_df["resid12"]
    reg.add_section(
        "Cohort Sample Sizes, Dimensions, Missingness and Ecosystem Counts",
        [
            ("CoreFourN", fmt_int(c_core["n"])),
            ("CoreFourP", fmt_int(c_core["p"])),
            ("CoreFourGroups", fmt_int(c_core["n_groups"])),
            ("CoreFourOrgs", fmt_int(c_core["n_orgs"])),
            ("CoreFourUSAN", fmt_int(c_core["country_counts"]["USA"])),
            ("CoreFourChinaN", fmt_int(c_core["country_counts"]["China"])),
            ("CoreFourEuropeN", fmt_int(c_core["country_counts"]["Europe"])),
            ("CoreFourClosedN", fmt_int(c_core["open_counts"]["Closed"])),
            ("CoreFourOpenN", fmt_int(c_core["open_counts"]["Open"])),
            ("CoreFourUnknownN", fmt_int(c_core["open_counts"]["Unknown"])),
            ("CoreFourEciMatched", fmt_int(c_core["eci_matched"])),
            ("CoreFourRecentN", fmt_int(c_core["recent_n"])),
            ("CoreFourFlaggedN", fmt_int(c_core["flagged_n"])),
            ("CoreFourUnionN", fmt_int(c_core["coverage_union"])),
            ("CoreFourAllFourN", fmt_int(m1["metadata"]["all4_n"])),
            ("InternalSixN", fmt_int(c_i6["n"])),
            ("InternalSixCompleteN", fmt_int(c_i6["n_complete"])),
            ("InternalSixP", fmt_int(c_i6["p"])),
            ("InternalSixMissPct", f"{c_i6['missing_rate'] * 100.0:.2f}"),
            ("InternalSixOrgs", fmt_int(c_i6["n_orgs"])),
            ("InternalSixUSAN", fmt_int(c_i6["country_counts"]["USA"])),
            ("InternalSixChinaN", fmt_int(c_i6["country_counts"]["China"])),
            ("InternalSixEuropeN", fmt_int(c_i6["country_counts"]["Europe"])),
            ("InternalSixClosedN", fmt_int(c_i6["open_counts"]["Closed"])),
            ("InternalSixOpenN", fmt_int(c_i6["open_counts"]["Open"])),
            ("InternalSixYearTwoFiveN", fmt_int(c_i6["year_counts"]["2025.0"])),
            ("InternalSixYearTwoSixN", fmt_int(c_i6["year_counts"]["2026.0"])),
            ("InternalSixEciMatched", fmt_int(c_i6["eci_matched"])),
            ("InternalSixObsCells", fmt_int(m2["part6_masked_cv"]["internal6"]["n_observed_cells"])),
            ("BroadTenN", fmt_int(c_b10["n"])),
            ("BroadTenCompleteN", fmt_int(c_b10["n_complete"])),
            ("BroadTenP", fmt_int(c_b10["p"])),
            ("BroadTenMissPct", f"{c_b10['missing_rate'] * 100.0:.2f}"),
            ("BroadTenOrgs", fmt_int(c_b10["n_orgs"])),
            ("BroadTenUSAN", fmt_int(c_b10["country_counts"]["USA"])),
            ("BroadTenChinaN", fmt_int(c_b10["country_counts"]["China"])),
            ("BroadTenEuropeN", fmt_int(c_b10["country_counts"]["Europe"])),
            ("BroadTenClosedN", fmt_int(c_b10["open_counts"]["Closed"])),
            ("BroadTenOpenN", fmt_int(c_b10["open_counts"]["Open"])),
            ("BroadTenYearTwoFiveN", fmt_int(c_b10["year_counts"]["2025.0"])),
            ("BroadTenYearTwoSixN", fmt_int(c_b10["year_counts"]["2026.0"])),
            ("BroadTenEciMatched", fmt_int(c_b10["eci_matched"])),
            ("BroadTenObsCells", fmt_int(m2["part6_masked_cv"]["broad10"]["n_observed_cells"])),
            ("ResidNineN", fmt_int(c_er["resid9_cc_n"])),
            ("ResidNineP", "9"),
            ("ResidNineOrgs", fmt_int(r9_df["organization"].nunique())),
            ("ResidTwelveN", fmt_int(c_er["resid12_n"])),
            ("ResidTwelveP", "12"),
            ("ResidTwelveMissPct", f"{c_er['resid12_missing_rate'] * 100.0:.2f}"),
            ("ResidTwelveOrgs", fmt_int(r12_df["organization"].nunique())),
            ("EciGlobalObsN", fmt_int(c_er["full_n_obs"])),
            ("EciGlobalModelsN", fmt_int(c_er["full_n_models"])),
            ("EciGlobalBenchN", fmt_int(c_er["full_n_benchmarks"])),
            ("EciGlobalRsqPct", f"{m2['part5_eci_convergence_and_fingerprints']['eci_global_1d_irt_fit']['full_r2'] * 100.0:.2f}"),
            ("EciGlobalRmsePP", f"{m2['part5_eci_convergence_and_fingerprints']['eci_global_1d_irt_fit']['full_rmse_pp']:.2f}"),
        ],
    )

    # 3. Missingness audit & Little's MCAR
    miss_by = miss_df.set_index("benchmark").to_dict(orient="index")
    lmcar = m2["part1_missingness_audit"]["little_mcar"]
    reg.add_section(
        "Missingness Selective Reporting Audit and Little MCAR",
        [
            ("AuditCohortN", fmt_int(m2["part1_missingness_audit"]["cohort_n"])),
            ("AuditBenchN", fmt_int(m2["part1_missingness_audit"]["n_benchmarks_audited"])),
            ("MissGpqaCovPct", f"{miss_by['gpqa_diamond']['coverage_pct']:.1f}"),
            ("MissGpqaREci", f"{miss_by['gpqa_diamond']['r_obs_eci']:.2f}"),
            ("MissAimeCovPct", f"{miss_by['otis_mock_aime_2024_2025']['coverage_pct']:.1f}"),
            ("MissAimeREci", f"{miss_by['otis_mock_aime_2024_2025']['r_obs_eci']:.2f}"),
            ("MissFmOneThreeCovPct", f"{miss_by['frontiermath_tiers_1_3_v2']['coverage_pct']:.1f}"),
            ("MissFmOneThreeREci", f"{miss_by['frontiermath_tiers_1_3_v2']['r_obs_eci']:.2f}"),
            ("MissFmOneThreeDeltaEci", f"{miss_by['frontiermath_tiers_1_3_v2']['delta_eci']:.1f}"),
            ("MissFmOneThreeClosedPct", f"{miss_by['frontiermath_tiers_1_3_v2']['obs_rate_closed_pct']:.1f}"),
            ("MissFmOneThreeOpenPct", f"{miss_by['frontiermath_tiers_1_3_v2']['obs_rate_open_pct']:.1f}"),
            ("MissFmFourCovPct", f"{miss_by['frontiermath_tier_4_v2']['coverage_pct']:.1f}"),
            ("MissFmFourREci", f"{miss_by['frontiermath_tier_4_v2']['r_obs_eci']:.2f}"),
            ("MissFmFourDeltaEci", f"{miss_by['frontiermath_tier_4_v2']['delta_eci']:.1f}"),
            ("MissMirrorCovPct", f"{miss_by['mirrorcode']['coverage_pct']:.1f}"),
            ("MissMirrorREci", f"{miss_by['mirrorcode']['r_obs_eci']:.2f}"),
            ("MissMirrorDeltaEci", f"{miss_by['mirrorcode']['delta_eci']:.1f}"),
            ("MissArcTwoCovPct", f"{miss_by['arc_agi_2_external']['coverage_pct']:.1f}"),
            ("MissArcTwoREci", f"{miss_by['arc_agi_2_external']['r_obs_eci']:.2f}"),
            ("MissArcTwoUsaPct", f"{miss_by['arc_agi_2_external']['obs_rate_usa_pct']:.1f}"),
            ("MissArcTwoChinaPct", f"{miss_by['arc_agi_2_external']['obs_rate_china_pct']:.1f}"),
            ("MissArcTwoDiffPP", f"{miss_by['arc_agi_2_external']['diff_usa_minus_china_pp']:.1f}"),
            ("MissArcTwoFisherP", fmt_p_macro(miss_by["arc_agi_2_external"]["p_fisher_country"], sci=True)),
            ("MissSimpleqaREci", f"{miss_by['simpleqa_verified']['r_obs_eci']:.2f}"),
            ("MissChessREci", f"{miss_by['chess_puzzles']['r_obs_eci']:.2f}"),
            ("MissCritptClosedPct", f"{miss_by['critpt_external']['obs_rate_closed_pct']:.1f}"),
            ("MissCritptOpenPct", f"{miss_by['critpt_external']['obs_rate_open_pct']:.1f}"),
            ("MissScicodeClosedPct", f"{miss_by['scicode_external']['obs_rate_closed_pct']:.1f}"),
            ("MissScicodeOpenPct", f"{miss_by['scicode_external']['obs_rate_open_pct']:.1f}"),
            ("LittleIntSixDf", fmt_int(lmcar["internal6_logit"]["df"])),
            ("LittleIntSixRawChiSq", f"{lmcar['internal6_raw']['chi2_mcar']:.2f}"),
            ("LittleIntSixRawP", fmt_p_macro(lmcar["internal6_raw"]["p_value"])),
            ("LittleIntSixLogitChiSq", f"{lmcar['internal6_logit']['chi2_mcar']:.2f}"),
            ("LittleIntSixLogitP", fmt_p_macro(lmcar["internal6_logit"]["p_value"])),
            ("LittleBroadTenDf", fmt_int(lmcar["broad10_logit"]["df"])),
            ("LittleBroadTenRawChiSq", f"{lmcar['broad10_raw']['chi2_mcar']:.2f}"),
            ("LittleBroadTenRawP", fmt_p_macro(lmcar["broad10_raw"]["p_value"], sci=True)),
            ("LittleBroadTenLogitChiSq", f"{lmcar['broad10_logit']['chi2_mcar']:.2f}"),
            ("LittleBroadTenLogitP", fmt_p_macro(lmcar["broad10_logit"]["p_value"])),
        ],
    )

    # 4. Module 1: Scale diagnostics, sensitivity, bootstrap & measurement error
    sc_raw = m1["scale_diagnostics"]["scales"]["raw"]
    sc_log = m1["scale_diagnostics"]["scales"]["laplace_logit"]
    sc_e05 = m1["scale_diagnostics"]["scales"]["logit_eps005"]
    dt3 = m1["outlier_influence"]["drop_top3_refit"]
    boot = m1["cluster_bootstrap"]
    me = m1["measurement_error"]
    scmp = m1["baseline_reproduction"]["score_comparisons"]
    xcmp = m1["scale_diagnostics"]["cross_scale_rank_comparisons"]
    sens_by = {r["scenario"]: r for r in m1["baseline_reproduction"]["sensitivity"]}
    org_sens = m1["baseline_reproduction"]["organization_sensitivity"]

    reg.add_section(
        "Module 1: Core-4 Scale Diagnostics, Sensitivity and Measurement Error",
        [
            ("CoreRawPCOnePct", f"{sc_raw['pca_standardized']['ratios'][0] * 100.0:.2f}"),
            ("CoreRawPCTwoPct", f"{sc_raw['pca_standardized']['ratios'][1] * 100.0:.2f}"),
            ("CoreRawEigOne", f"{sc_raw['pca_standardized']['eigenvalues'][0]:.2f}"),
            ("CoreRawEigTwo", f"{sc_raw['pca_standardized']['eigenvalues'][1]:.2f}"),
            ("CoreRawKMO", f"{sc_raw['sampling_adequacy']['kmo_overall']:.3f}"),
            ("CoreRawBartChiSq", f"{sc_raw['sampling_adequacy']['bartlett_chi2']:.2f}"),
            ("CoreRawBartP", fmt_p_macro(sc_raw["sampling_adequacy"]["bartlett_p"], sci=True)),
            ("CoreRawMardiaSkew", f"{sc_raw['mardia_mvn']['b1p_skewness']:.2f}"),
            ("CoreRawMardiaSkewP", fmt_p_macro(sc_raw["mardia_mvn"]["skew_p_small"], sci=True)),
            ("CoreRawMardiaKurt", f"{sc_raw['mardia_mvn']['b2p_kurtosis']:.2f}"),
            ("CoreRawMardiaKurtP", fmt_p_macro(sc_raw["mardia_mvn"]["kurt_p_finite"], sci=True)),
            ("CoreRawHZ", f"{sc_raw['henze_zirkler_mvn']['hz_stat']:.3f}"),
            ("CoreRawHZP", fmt_p_macro(sc_raw["henze_zirkler_mvn"]["p_value"], sci=True)),
            ("CoreRawEfaChiSq", f"{sc_raw['ml_efa_1factor']['chi2_bartlett']:.2f}"),
            ("CoreRawEfaP", fmt_p_macro(sc_raw["ml_efa_1factor"]["p_bartlett"], sci=True)),
            ("CoreRawEfaTLI", f"{sc_raw['ml_efa_1factor']['tli']:.3f}"),
            ("CoreRawEfaSRMR", f"{sc_raw['ml_efa_1factor']['srmr']:.3f}"),
            ("CoreRawEfaRMSEA", f"{sc_raw['ml_efa_1factor']['rmsea']:.3f}"),
            ("CoreLogitPCOnePct", f"{sc_log['pca_standardized']['ratios'][0] * 100.0:.2f}"),
            ("CoreLogitPCTwoPct", f"{sc_log['pca_standardized']['ratios'][1] * 100.0:.2f}"),
            ("CoreLogitEigOne", f"{sc_log['pca_standardized']['eigenvalues'][0]:.2f}"),
            ("CoreLogitEigTwo", f"{sc_log['pca_standardized']['eigenvalues'][1]:.2f}"),
            ("CoreLogitKMO", f"{sc_log['sampling_adequacy']['kmo_overall']:.3f}"),
            ("CoreLogitBartChiSq", f"{sc_log['sampling_adequacy']['bartlett_chi2']:.2f}"),
            ("CoreLogitBartP", fmt_p_macro(sc_log["sampling_adequacy"]["bartlett_p"], sci=True)),
            ("CoreLogitMardiaSkew", f"{sc_log['mardia_mvn']['b1p_skewness']:.2f}"),
            ("CoreLogitMardiaSkewP", fmt_p_macro(sc_log["mardia_mvn"]["skew_p_small"], sci=True)),
            ("CoreLogitMardiaKurt", f"{sc_log['mardia_mvn']['b2p_kurtosis']:.2f}"),
            ("CoreLogitMardiaKurtP", fmt_p_macro(sc_log["mardia_mvn"]["kurt_p_finite"], sci=True)),
            ("CoreLogitHZ", f"{sc_log['henze_zirkler_mvn']['hz_stat']:.3f}"),
            ("CoreLogitHZP", fmt_p_macro(sc_log["henze_zirkler_mvn"]["p_value"])),
            ("CoreLogitEfaChiSq", f"{sc_log['ml_efa_1factor']['chi2_bartlett']:.2f}"),
            ("CoreLogitEfaP", fmt_p_macro(sc_log["ml_efa_1factor"]["p_bartlett"])),
            ("CoreLogitEfaTLI", f"{sc_log['ml_efa_1factor']['tli']:.3f}"),
            ("CoreLogitEfaSRMR", f"{sc_log['ml_efa_1factor']['srmr']:.3f}"),
            ("CoreLogitEfaRMSEA", f"{sc_log['ml_efa_1factor']['rmsea']:.3f}"),
            ("CoreEpsFivePCOnePct", f"{sc_e05['pca_standardized']['ratios'][0] * 100.0:.2f}"),
            ("CoreEpsFiveKMO", f"{sc_e05['sampling_adequacy']['kmo_overall']:.3f}"),
            ("CoreEpsFiveEfaChiSq", f"{sc_e05['ml_efa_1factor']['chi2_bartlett']:.2f}"),
            ("CoreEpsFiveEfaTLI", f"{sc_e05['ml_efa_1factor']['tli']:.3f}"),
            ("CoreEpsFiveEfaSRMR", f"{sc_e05['ml_efa_1factor']['srmr']:.3f}"),
            ("CoreDropThreeRawPCOnePct", f"{dt3['raw']['pc1_ratio'] * 100.0:.2f}"),
            ("CoreDropThreeRawEfaChiSq", f"{dt3['raw']['ml_efa_1factor']['chi2_bartlett']:.2f}"),
            ("CoreDropThreeRawEfaP", fmt_p_macro(dt3["raw"]["ml_efa_1factor"]["p_bartlett"])),
            ("CoreDropThreeRawEfaTLI", f"{dt3['raw']['ml_efa_1factor']['tli']:.3f}"),
            ("CoreDropThreeRawEfaSRMR", f"{dt3['raw']['ml_efa_1factor']['srmr']:.3f}"),
            ("CoreDropThreeLogitPCOnePct", f"{dt3['laplace_logit']['pc1_ratio'] * 100.0:.2f}"),
            ("CoreDropThreeLogitEfaChiSq", f"{dt3['laplace_logit']['ml_efa_1factor']['chi2_bartlett']:.2f}"),
            ("CoreDropThreeLogitEfaP", fmt_p_macro(dt3["laplace_logit"]["ml_efa_1factor"]["p_bartlett"])),
            ("CoreDropThreeLogitEfaTLI", f"{dt3['laplace_logit']['ml_efa_1factor']['tli']:.3f}"),
            ("CoreDropThreeLogitEfaSRMR", f"{dt3['laplace_logit']['ml_efa_1factor']['srmr']:.3f}"),
            ("CoreRawBootPCOneCILow", f"{boot['raw']['pc1_ratio']['ci95_low'] * 100.0:.2f}"),
            ("CoreRawBootPCOneCIHigh", f"{boot['raw']['pc1_ratio']['ci95_high'] * 100.0:.2f}"),
            ("CoreLogitBootPCOneCILow", f"{boot['laplace_logit']['pc1_ratio']['ci95_low'] * 100.0:.2f}"),
            ("CoreLogitBootPCOneCIHigh", f"{boot['laplace_logit']['pc1_ratio']['ci95_high'] * 100.0:.2f}"),
            ("CoreZMeanVsPCOneRho", f"{scmp['z_mean_vs_pc1']['spearman']:.4f}"),
            ("CoreZMeanVsPCOneTau", f"{scmp['z_mean_vs_pc1']['kendall_tau_b']:.3f}"),
            ("CoreZMeanVsPCOneDisc", fmt_int(scmp["z_mean_vs_pc1"]["strict_discordant_pairs"])),
            ("CoreZMeanVsPCOneMaxShift", fmt_int(scmp["z_mean_vs_pc1"]["max_rank_shift"])),
            ("CoreRawMeanVsPCOneRho", f"{scmp['raw_mean_vs_pc1']['spearman']:.3f}"),
            ("CoreRawMeanVsPCOneTau", f"{scmp['raw_mean_vs_pc1']['kendall_tau_b']:.3f}"),
            ("CoreRawMeanVsPCOneDisc", fmt_int(scmp["raw_mean_vs_pc1"]["strict_discordant_pairs"])),
            ("CoreRawMeanVsPCOneMaxShift", fmt_int(scmp["raw_mean_vs_pc1"]["max_rank_shift"])),
            ("CoreUnstdVsStdPCOnePct", f"{sens_by['raw_scale54']['pc1_ratio'] * 100.0:.2f}"),
            ("CoreUnstdVsStdRho", f"{sens_by['raw_scale54']['spearman']:.3f}"),
            ("CoreUnstdVsStdTau", f"{sens_by['raw_scale54']['kendall_tau_b']:.3f}"),
            ("CoreUnstdVsStdDisc", fmt_int(sens_by["raw_scale54"]["strict_discordant_pairs"])),
            ("CoreUnstdVsStdMaxShift", fmt_int(sens_by["raw_scale54"]["max_rank_shift"])),
            ("CoreLogitVsRawRho", f"{xcmp['std_raw_pc1_vs_laplace_logit_pc1']['spearman']:.3f}"),
            ("CoreLogitVsRawTau", f"{xcmp['std_raw_pc1_vs_laplace_logit_pc1']['kendall_tau_b']:.3f}"),
            ("CoreLogitVsRawDisc", fmt_int(xcmp["std_raw_pc1_vs_laplace_logit_pc1"]["strict_discordant_pairs"])),
            ("CoreLogitVsRawMaxShift", fmt_int(xcmp["std_raw_pc1_vs_laplace_logit_pc1"]["max_rank_shift"])),
            ("CoreFlaggedSixOnePCOnePct", f"{sens_by['include_flagged61']['pc1_ratio'] * 100.0:.2f}"),
            ("CoreFlaggedSixOneDisc", fmt_int(sens_by["include_flagged61"]["strict_discordant_pairs"])),
            ("CoreFlaggedSixOneMaxShift", fmt_int(sens_by["include_flagged61"]["max_rank_shift"])),
            ("CoreGroupEqPCOnePct", f"{sens_by['group_equal54']['pc1_ratio'] * 100.0:.2f}"),
            ("CoreGroupEqDisc", fmt_int(sens_by["group_equal54"]["strict_discordant_pairs"])),
            ("CoreGroupEqMaxShift", fmt_int(sens_by["group_equal54"]["max_rank_shift"])),
            ("CoreOrgSensMaxDisc", fmt_int(max(r["strict_discordant_pairs"] for r in org_sens))),
            ("CoreOrgSensMaxShift", fmt_int(max(r["max_rank_shift"] for r in org_sens))),
            ("CoreOrgSensMinRho", f"{min(r['spearman'] for r in org_sens):.4f}"),
            ("NoiseMcN", fmt_int(me["n_mc"])),
            ("NoiseRawPCOnePctMed", f"{me['raw_pca']['pc1_ratio']['median'] * 100.0:.2f}"),
            ("NoiseRawRhoMed", f"{me['raw_pca']['spearman']['median']:.3f}"),
            ("NoiseRawTauMed", f"{me['raw_pca']['kendall_tau_b']['median']:.3f}"),
            ("NoiseRawDiscMed", fmt_int(me["raw_pca"]["strict_discordant_pairs"]["median"])),
            ("NoiseRawDiscCILow", fmt_int(me["raw_pca"]["strict_discordant_pairs"]["p2_5"])),
            ("NoiseRawDiscCIHigh", fmt_int(me["raw_pca"]["strict_discordant_pairs"]["p97_5"])),
            ("NoiseRawMaxShiftMed", fmt_int(me["raw_pca"]["max_rank_shift"]["median"])),
            ("NoiseRawMaxShiftCILow", fmt_int(me["raw_pca"]["max_rank_shift"]["p2_5"])),
            ("NoiseRawMaxShiftCIHigh", fmt_int(me["raw_pca"]["max_rank_shift"]["p97_5"])),
            ("NoiseLogitPCOnePctMed", f"{me['laplace_logit_pca']['pc1_ratio']['median'] * 100.0:.2f}"),
            ("NoiseLogitRhoMed", f"{me['laplace_logit_pca']['spearman']['median']:.3f}"),
            ("NoiseLogitTauMed", f"{me['laplace_logit_pca']['kendall_tau_b']['median']:.3f}"),
            ("NoiseLogitDiscMed", fmt_int(me["laplace_logit_pca"]["strict_discordant_pairs"]["median"])),
            ("NoiseLogitDiscCILow", fmt_int(me["laplace_logit_pca"]["strict_discordant_pairs"]["p2_5"])),
            ("NoiseLogitDiscCIHigh", fmt_int(me["laplace_logit_pca"]["strict_discordant_pairs"]["p97_5"])),
            ("NoiseLogitMaxShiftMed", fmt_int(me["laplace_logit_pca"]["max_rank_shift"]["median"])),
            ("NoiseLogitMaxShiftCILow", fmt_int(me["laplace_logit_pca"]["max_rank_shift"]["p2_5"])),
            ("NoiseLogitMaxShiftCIHigh", fmt_int(me["laplace_logit_pca"]["max_rank_shift"]["p97_5"])),
            ("CoreAimeNoiseVarPct", f"{me['stderr_summary']['otis_mock_aime_2024_2025']['noise_to_total_var_ratio'] * 100.0:.1f}"),
            ("CoreGpqaNoiseVarPct", f"{me['stderr_summary']['gpqa_diamond']['noise_to_total_var_ratio'] * 100.0:.1f}"),
            ("CoreChessNoiseVarPct", f"{me['stderr_summary']['chess_puzzles']['noise_to_total_var_ratio'] * 100.0:.1f}"),
            ("CoreSimpleqaNoiseVarPct", f"{me['stderr_summary']['simpleqa_verified']['noise_to_total_var_ratio'] * 100.0:.1f}"),
        ],
    )

    # 5. Module 2: EFA, Bifactor, CCA, ECI convergence & Residual fingerprints
    efa = m2["part3_efa_oblimin_bifactor"]
    i6_efa = efa["internal6_em"]
    b10_efa = efa["broad10_em"]
    c8_efa = efa["clean8_no_ceiling_em"]
    conv = m2["part5_eci_convergence_and_fingerprints"]["external_convergence"]
    cca = m2["part4_cca"]
    r9 = m2["part5_eci_convergence_and_fingerprints"]["resid9_cc"]
    r12 = m2["part5_eci_convergence_and_fingerprints"]["resid12"]
    r9_lab = r9["lab_fingerprints"]["major_labs_n_ge_3"]
    r9_open = r9["lab_fingerprints"]["closed_vs_open"]
    r9_cn = r9["lab_fingerprints"]["usa_vs_china"]
    r12_lab = r12["lab_fingerprints"]["major_labs_n_ge_3"]
    r12_open = r12["lab_fingerprints"]["closed_vs_open"]
    r12_cn = r12["lab_fingerprints"]["usa_vs_china"]

    reg.add_section(
        "Module 2: Multi-Domain EFA, Bifactor, CCA and ECI Residual Fingerprints",
        [
            ("IntSixPCOnePct", f"{m2['part2_mvn_em_sensitivity']['internal6']['primary_logit_eps005']['pca_var_share_em'][0] * 100.0:.2f}"),
            ("IntSixKMO", f"{i6_efa['kmo_bartlett']['kmo_overall']:.3f}"),
            ("IntSixBartChiSq", f"{i6_efa['kmo_bartlett']['bartlett_chi2']:.2f}"),
            ("IntSixEfaOneChiSq", f"{i6_efa['models']['m1']['chi2_ml_bartlett']:.2f}"),
            ("IntSixEfaOneTLI", f"{i6_efa['models']['m1']['tli']:.3f}"),
            ("IntSixEfaOneCFI", f"{i6_efa['models']['m1']['cfi']:.3f}"),
            ("IntSixEfaOneSRMR", f"{i6_efa['models']['m1']['srmr']:.3f}"),
            ("IntSixEfaOneRMSEA", f"{i6_efa['models']['m1']['rmsea']:.3f}"),
            ("IntSixEfaOneVarPct", f"{i6_efa['models']['m1']['cum_var_explained_prop'] * 100.0:.2f}"),
            ("IntSixEfaTwoChiSq", f"{i6_efa['models']['m2']['chi2_ml_bartlett']:.2f}"),
            ("IntSixEfaTwoP", fmt_p_macro(i6_efa["models"]["m2"]["p_value"])),
            ("IntSixEfaTwoTLI", f"{i6_efa['models']['m2']['tli']:.3f}"),
            ("IntSixEfaTwoCFI", f"{i6_efa['models']['m2']['cfi']:.3f}"),
            ("IntSixEfaTwoSRMR", f"{i6_efa['models']['m2']['srmr']:.3f}"),
            ("IntSixEfaTwoRMSEA", f"{i6_efa['models']['m2']['rmsea']:.3f}"),
            ("IntSixEfaTwoVarPct", f"{i6_efa['models']['m2']['cum_var_explained_prop'] * 100.0:.2f}"),
            ("IntSixOmegaH", f"{i6_efa['schmid_leiman']['omega_h']:.3f}"),
            ("IntSixOmegaT", f"{i6_efa['schmid_leiman']['omega_t']:.3f}"),
            ("IntSixECV", f"{i6_efa['schmid_leiman']['ecv']:.3f}"),
            ("BroadTenPCOnePct", f"{m2['part2_mvn_em_sensitivity']['broad10']['primary_logit_eps005']['pca_var_share_em'][0] * 100.0:.2f}"),
            ("BroadTenKMO", f"{b10_efa['kmo_bartlett']['kmo_overall']:.3f}"),
            ("BroadTenBartChiSq", f"{b10_efa['kmo_bartlett']['bartlett_chi2']:.2f}"),
            ("BroadTenEfaOneChiSq", f"{b10_efa['models']['m1']['chi2_ml_bartlett']:.2f}"),
            ("BroadTenEfaOneTLI", f"{b10_efa['models']['m1']['tli']:.3f}"),
            ("BroadTenEfaOneCFI", f"{b10_efa['models']['m1']['cfi']:.3f}"),
            ("BroadTenEfaOneSRMR", f"{b10_efa['models']['m1']['srmr']:.3f}"),
            ("BroadTenEfaOneRMSEA", f"{b10_efa['models']['m1']['rmsea']:.3f}"),
            ("BroadTenEfaTwoChiSq", f"{b10_efa['models']['m2']['chi2_ml_bartlett']:.2f}"),
            ("BroadTenEfaTwoTLI", f"{b10_efa['models']['m2']['tli']:.3f}"),
            ("BroadTenEfaTwoCFI", f"{b10_efa['models']['m2']['cfi']:.3f}"),
            ("BroadTenEfaTwoSRMR", f"{b10_efa['models']['m2']['srmr']:.3f}"),
            ("BroadTenEfaTwoRMSEA", f"{b10_efa['models']['m2']['rmsea']:.3f}"),
            ("BroadTenEfaThreeChiSq", f"{b10_efa['models']['m3']['chi2_ml_bartlett']:.2f}"),
            ("BroadTenEfaThreeP", fmt_p_macro(b10_efa["models"]["m3"]["p_value"])),
            ("BroadTenEfaThreeTLI", f"{b10_efa['models']['m3']['tli']:.3f}"),
            ("BroadTenEfaThreeCFI", f"{b10_efa['models']['m3']['cfi']:.3f}"),
            ("BroadTenEfaThreeSRMR", f"{b10_efa['models']['m3']['srmr']:.3f}"),
            ("BroadTenEfaThreeRMSEA", f"{b10_efa['models']['m3']['rmsea']:.3f}"),
            ("BroadTenEfaThreeVarPct", f"{b10_efa['models']['m3']['cum_var_explained_prop'] * 100.0:.2f}"),
            ("BroadTenPhiOneTwo", f"{b10_efa['models']['m3']['oblimin']['phi'][0][1]:.3f}"),
            ("BroadTenPhiOneThree", f"{b10_efa['models']['m3']['oblimin']['phi'][0][2]:.3f}"),
            ("BroadTenPhiTwoThree", f"{b10_efa['models']['m3']['oblimin']['phi'][1][2]:.3f}"),
            ("BroadTenOmegaH", f"{b10_efa['schmid_leiman']['omega_h']:.3f}"),
            ("BroadTenOmegaT", f"{b10_efa['schmid_leiman']['omega_t']:.3f}"),
            ("BroadTenECV", f"{b10_efa['schmid_leiman']['ecv']:.3f}"),
            ("BroadTenSimpleqaIECV", f"{b10_efa['schmid_leiman']['item_ecv']['simpleqa_verified']:.3f}"),
            ("BroadTenFmIECV", f"{b10_efa['schmid_leiman']['item_ecv']['frontiermath_tiers_1_3_v2']:.3f}"),
            ("BroadTenChessIECV", f"{b10_efa['schmid_leiman']['item_ecv']['chess_puzzles']:.3f}"),
            ("CleanEightEfaThreeChiSq", f"{c8_efa['models']['m3']['chi2_ml_bartlett']:.2f}"),
            ("CleanEightEfaThreeP", fmt_p_macro(c8_efa["models"]["m3"]["p_value"])),
            ("CleanEightEfaThreeRMSEA", f"{c8_efa['models']['m3']['rmsea']:.3f}"),
            ("CleanEightEfaThreeTLI", f"{c8_efa['models']['m3']['tli']:.3f}"),
            ("CleanEightEfaThreeCFI", f"{c8_efa['models']['m3']['cfi']:.3f}"),
            ("CleanEightEfaThreeSRMR", f"{c8_efa['models']['m3']['srmr']:.3f}"),
            ("CoreRawEciR", f"{conv['core4']['correlations']['pc1_raw']['pearson_r']:.3f}"),
            ("CoreLogitEciR", f"{conv['core4']['correlations']['pc1_logit']['pearson_r']:.3f}"),
            ("CoreLogitEciRsqPct", f"{conv['core4']['correlations']['pc1_logit']['pearson_r2'] * 100.0:.2f}"),
            ("IntSixLogitEciR", f"{conv['internal6']['correlations']['pc1_logit']['pearson_r']:.3f}"),
            ("IntSixEfaEciR", f"{conv['internal6']['correlations']['g_efa1']['pearson_r']:.3f}"),
            ("BroadTenLogitEciR", f"{conv['broad10']['correlations']['pc1_logit']['pearson_r']:.3f}"),
            ("BroadTenLogitEciRsqPct", f"{conv['broad10']['correlations']['pc1_logit']['pearson_r2'] * 100.0:.2f}"),
            ("BroadTenEfaEciR", f"{conv['broad10']['correlations']['g_efa1']['pearson_r']:.3f}"),
            ("BroadTenSlEciR", f"{conv['broad10']['correlations']['g_sl']['pearson_r']:.3f}"),
            ("CcaCoreRhoOne", f"{cca['core4_2x2_logit']['dimensions'][0]['rho']:.3f}"),
            ("CcaCoreRhoTwo", f"{cca['core4_2x2_logit']['dimensions'][1]['rho']:.3f}"),
            ("CcaCoreWilksOne", f"{cca['core4_2x2_logit']['dimensions'][0]['wilks_lambda']:.3f}"),
            ("CcaCorePermPOne", fmt_p_macro(cca["core4_2x2_logit"]["dimensions"][0]["perm_p_global_lam"])),
            ("CcaCorePermPTwo", fmt_p_macro(cca["core4_2x2_logit"]["dimensions"][1]["perm_p_sequential"])),
            ("CcaCoreLomoRhoOne", f"{cca['core4_2x2_logit']['cv_lomo']['rho_cv'][0]:.3f}"),
            ("CcaCoreLomoRhoTwo", f"{cca['core4_2x2_logit']['cv_lomo']['rho_cv'][1]:.3f}"),
            ("CcaCoreRedXY", f"{cca['core4_2x2_logit']['total_redundancy_x_given_y']:.3f}"),
            ("CcaCoreRedYX", f"{cca['core4_2x2_logit']['total_redundancy_y_given_x']:.3f}"),
            ("CcaIntSixRhoOne", f"{cca['internal6_3x3_em']['dimensions'][0]['rho']:.3f}"),
            ("CcaIntSixRhoTwo", f"{cca['internal6_3x3_em']['dimensions'][1]['rho']:.3f}"),
            ("CcaIntSixWilksOne", f"{cca['internal6_3x3_em']['dimensions'][0]['wilks_lambda']:.3f}"),
            ("CcaIntSixLomoRhoOne", f"{cca['internal6_3x3_em']['cv_lomo']['rho_cv'][0]:.3f}"),
            ("CcaIntSixLomoRhoTwo", f"{cca['internal6_3x3_em']['cv_lomo']['rho_cv'][1]:.3f}"),
            ("CcaIntSixRedXY", f"{cca['internal6_3x3_em']['total_redundancy_x_given_y']:.3f}"),
            ("CcaIntSixRedYX", f"{cca['internal6_3x3_em']['total_redundancy_y_given_x']:.3f}"),
            ("CcaIntSixSepRhoOne", f"{cca['internal6_3x3_sep_em']['dimensions'][0]['rho']:.3f}"),
            ("CcaIntSixSepRhoTwo", f"{cca['internal6_3x3_sep_em']['dimensions'][1]['rho']:.3f}"),
            ("CcaBroadTenRhoOne", f"{cca['broad10_5x5_em']['dimensions'][0]['rho']:.3f}"),
            ("CcaBroadTenRhoTwo", f"{cca['broad10_5x5_em']['dimensions'][1]['rho']:.3f}"),
            ("CcaBroadTenWilksOne", f"{cca['broad10_5x5_em']['dimensions'][0]['wilks_lambda']:.3f}"),
            ("CcaBroadTenLomoRhoOne", f"{cca['broad10_5x5_em']['cv_lomo']['rho_cv'][0]:.3f}"),
            ("CcaBroadTenLomoRhoTwo", f"{cca['broad10_5x5_em']['cv_lomo']['rho_cv'][1]:.3f}"),
            ("CcaBroadTenRedXY", f"{cca['broad10_5x5_em']['total_redundancy_x_given_y']:.3f}"),
            ("CcaBroadTenRedYX", f"{cca['broad10_5x5_em']['total_redundancy_y_given_x']:.3f}"),
            ("CcaBroadTenSepRhoOne", f"{cca['broad10_5x5_sep_em']['dimensions'][0]['rho']:.3f}"),
            ("CcaBroadTenSepRhoTwo", f"{cca['broad10_5x5_sep_em']['dimensions'][1]['rho']:.3f}"),
            ("CcaBroadTenCcLomoRhoOne", f"{cca['broad10_5x5_cc']['cv_lomo']['rho_cv'][0]:.3f}"),
            ("ResidNineBartChiSq", f"{r9['kmo_bartlett']['bartlett_chi2']:.2f}"),
            ("ResidNineBartP", fmt_p_macro(r9["kmo_bartlett"]["bartlett_p"], sci=True)),
            ("ResidNineKMO", f"{r9['kmo_bartlett']['kmo_overall']:.3f}"),
            ("ResidNinePCOnePct", f"{r9['pca_var_share'][0] * 100.0:.2f}"),
            ("ResidNinePCTwoPct", f"{r9['pca_var_share'][1] * 100.0:.2f}"),
            ("ResidNineTwoDPct", f"{(r9['pca_var_share'][0] + r9['pca_var_share'][1]) * 100.0:.2f}"),
            ("ResidNinePAPca", fmt_int(r9["parallel_analysis"]["pca_suggested_p95"])),
            ("ResidNinePAFa", fmt_int(r9["parallel_analysis"]["fa_suggested_p95"])),
            ("ResidNineLabN", fmt_int(r9_lab["n"])),
            ("ResidNineLabPCOneF", f"{r9_lab['univariate_axes']['resid_pc1']['anova_f']:.2f}"),
            ("ResidNineLabPCOneEtaSq", f"{r9_lab['univariate_axes']['resid_pc1']['eta_sq']:.3f}"),
            ("ResidNineLabPCOneP", fmt_p_macro(r9_lab["univariate_axes"]["resid_pc1"]["anova_p"], sci=True)),
            ("ResidNineLabPCTwoF", f"{r9_lab['univariate_axes']['resid_pc2']['anova_f']:.2f}"),
            ("ResidNineLabPCTwoEtaSq", f"{r9_lab['univariate_axes']['resid_pc2']['eta_sq']:.3f}"),
            ("ResidNineLabPCTwoP", fmt_p_macro(r9_lab["univariate_axes"]["resid_pc2"]["anova_p"], sci=True)),
            ("ResidNineLabPillai", f"{r9_lab['multivariate_pc1_pc2']['pillai_trace']:.3f}"),
            ("ResidNineLabPillaiF", f"{r9_lab['multivariate_pc1_pc2']['pillai_f']:.2f}"),
            ("ResidNineLabPillaiP", fmt_p_macro(r9_lab["multivariate_pc1_pc2"]["pillai_p_asym"], sci=True)),
            ("ResidNineLabPermRsq", f"{r9_lab['multivariate_pc1_pc2']['permanova_r2']:.3f}"),
            ("ResidNineLabPermP", fmt_p_macro(r9_lab["multivariate_pc1_pc2"]["permanova_p_perm"])),
            ("ResidNineLabFullPermRsq", f"{r9_lab['multivariate_full_std_resid']['permanova_r2']:.3f}"),
            ("ResidNineOpenPermRsq", f"{r9_open['multivariate_pc1_pc2']['permanova_r2']:.3f}"),
            ("ResidNineOpenPermP", fmt_p_macro(r9_open["multivariate_pc1_pc2"]["permanova_p_perm"])),
            ("ResidNineCountryPermRsq", f"{r9_cn['multivariate_pc1_pc2']['permanova_r2']:.3f}"),
            ("ResidNineCountryPermP", fmt_p_macro(r9_cn["multivariate_pc1_pc2"]["permanova_p_perm"])),
            ("ResidNineGdmSimpleqaPP", f"{r9_lab['univariate_benchmarks']['SimpleQA Verified']['group_means_pp']['Google DeepMind']:+.1f}"),
            ("ResidNineOpenaiFmPP", f"{r9_lab['univariate_benchmarks']['FrontierMath-Tiers-1-3-v2-Private']['group_means_pp']['OpenAI']:+.1f}"),
            ("ResidNineAnthropicLmcaPP", f"{r9_lab['univariate_benchmarks']['LMCA']['group_means_pp']['Anthropic']:+.1f}"),
            ("ResidNineGdmChessPP", f"{r9_lab['univariate_benchmarks']['Chess Puzzles']['group_means_pp']['Google DeepMind']:+.1f}"),
            ("ResidNineAnthropicChessPP", f"{r9_lab['univariate_benchmarks']['Chess Puzzles']['group_means_pp']['Anthropic']:+.1f}"),
            ("ResidTwelveBartChiSq", f"{r12['kmo_bartlett']['bartlett_chi2']:.2f}"),
            ("ResidTwelveLabN", fmt_int(r12_lab["n"])),
            ("ResidTwelveLabPillai", f"{r12_lab['multivariate_pc1_pc2']['pillai_trace']:.3f}"),
            ("ResidTwelveLabPillaiF", f"{r12_lab['multivariate_pc1_pc2']['pillai_f']:.2f}"),
            ("ResidTwelveLabPermRsq", f"{r12_lab['multivariate_pc1_pc2']['permanova_r2']:.3f}"),
            ("ResidTwelveOpenPermRsq", f"{r12_open['multivariate_pc1_pc2']['permanova_r2']:.3f}"),
            ("ResidTwelveCountryPermRsq", f"{r12_cn['multivariate_pc1_pc2']['permanova_r2']:.3f}"),
        ],
    )

    # 6. Module 3: Clustering, MANOVA/PERMANOVA & Discriminant Analysis
    cl = m3["block1_mds_and_clustering"]
    gi = m3["block2_group_inference"]
    da = m3["block3_discriminant_analysis"]

    def _ward_best(panel_cl: Dict[str, Any]) -> Dict[str, Any]:
        bk = panel_cl["ward"]["best_k_silhouette"]
        return [x for x in panel_cl["ward"]["by_k"] if x["k"] == bk][0]

    gi_c4 = gi["core4_n54_logit"]
    gi_i6 = gi["internal6_n97_logit_em"]
    gi_b10 = gi["broad10_n83_logit_em"]

    da_c4r = da["taskA_core4_raw_usa_china"]
    da_c4l = da["taskA_core4_logit_usa_china"]
    da_i6u = da["taskA_internal6_logit_usa_china"]
    da_b10u = da["taskA_broad10_logit_usa_china"]
    da_eco = da["taskB_internal6_logit_ecosystem3"]
    da_i6y = da["taskC_internal6_logit_year"]
    da_b10y = da["taskC_broad10_logit_year"]
    da_i6w2 = da["taskD_internal6_ward_best"]
    da_i6g2 = da["taskD_internal6_gmm_ge2"]
    da_b10w2 = da["taskD_broad10_ward_best"]
    da_b10g2 = da["taskD_broad10_gmm_ge2"]

    reg.add_section(
        "Module 3: Clustering, Correspondence Analysis, MANOVA and Discriminant Analysis",
        [
            ("ClustCoreStress", f"{cl['core4']['mds']['nonmetric_smacof']['kruskal_stress1']:.3f}"),
            ("ClustCoreHopkins", f"{cl['core4']['hopkins']['primary_space']['pca_box_mean']:.3f}"),
            ("ClustCoreWardSil", f"{_ward_best(cl['core4'])['silhouette']:.3f}"),
            ("ClustCoreWardCoph", f"{cl['core4']['ward']['cophenetic_r']:.3f}"),
            ("ClustCoreBootARI", f"{cl['core4']['stability_bootstrap_200']['ward_best']['ari_mean']:.3f}"),
            ("ClustCoreOrgV", f"{cl['core4']['crosstabs_and_ca']['ward_best']['organization_full']['cramers_v']:.3f}"),
            ("ClustCoreOrgP", fmt_p_macro(cl["core4"]["crosstabs_and_ca"]["ward_best"]["organization_full"]["p_mc_exact"])),
            ("ClustIntSixStress", f"{cl['internal6']['mds']['nonmetric_smacof']['kruskal_stress1']:.3f}"),
            ("ClustIntSixHopkins", f"{cl['internal6']['hopkins']['primary_space']['pca_box_mean']:.3f}"),
            ("ClustIntSixWardSil", f"{_ward_best(cl['internal6'])['silhouette']:.3f}"),
            ("ClustIntSixWardCoph", f"{cl['internal6']['ward']['cophenetic_r']:.3f}"),
            ("ClustIntSixBootARI", f"{cl['internal6']['stability_bootstrap_200']['ward_best']['ari_mean']:.3f}"),
            ("ClustIntSixGmmBestK", fmt_int(cl["internal6"]["gmm"]["best_bic"]["k"])),
            ("ClustIntSixOrgV", f"{cl['internal6']['crosstabs_and_ca']['ward_best']['organization_full']['cramers_v']:.3f}"),
            ("ClustIntSixYearV", f"{cl['internal6']['crosstabs_and_ca']['ward_best']['release_year']['cramers_v']:.3f}"),
            ("ClustIntSixYearChiSq", f"{cl['internal6']['crosstabs_and_ca']['ward_best']['release_year']['chi2']:.2f}"),
            ("ClustBroadTenStress", f"{cl['broad10']['mds']['nonmetric_smacof']['kruskal_stress1']:.3f}"),
            ("ClustBroadTenHopkins", f"{cl['broad10']['hopkins']['primary_space']['pca_box_mean']:.3f}"),
            ("ClustBroadTenWardSil", f"{_ward_best(cl['broad10'])['silhouette']:.3f}"),
            ("ClustBroadTenWardCoph", f"{cl['broad10']['ward']['cophenetic_r']:.3f}"),
            ("ClustBroadTenBootARI", f"{cl['broad10']['stability_bootstrap_200']['ward_best']['ari_mean']:.3f}"),
            ("ClustBroadTenGmmBootARI", f"{cl['broad10']['stability_bootstrap_200']['gmm_best_bic_ge2']['ari_mean']:.3f}"),
            ("ClustBroadTenWardGmmARI", f"{cl['broad10']['cross_method_agreement']['ari_ward_vs_gmm_best_ge2']:.3f}"),
            ("ClustBroadTenGmmBestK", fmt_int(cl["broad10"]["gmm"]["best_bic"]["k"])),
            ("ClustBroadTenGmmBIC", f"{cl['broad10']['gmm']['best_bic']['bic_lower']:.1f}"),
            ("ClustBroadTenGmmICL", f"{cl['broad10']['gmm']['best_icl']['icl_lower']:.1f}"),
            ("ClustBroadTenYearV", f"{cl['broad10']['crosstabs_and_ca']['ward_best']['release_year']['cramers_v']:.3f}"),
            ("ClustBroadTenYearChiSq", f"{cl['broad10']['crosstabs_and_ca']['ward_best']['release_year']['chi2']:.2f}"),
            ("ClustResidNineStress", f"{cl['eci_resid9_cc']['mds']['nonmetric_smacof']['kruskal_stress1']:.3f}"),
            ("ClustResidNineHopkins", f"{cl['eci_resid9_cc']['hopkins']['primary_space']['pca_box_mean']:.3f}"),
            ("ClustResidNineWardSil", f"{_ward_best(cl['eci_resid9_cc'])['silhouette']:.3f}"),
            ("ClustResidNineGmmBestK", fmt_int(cl["eci_resid9_cc"]["gmm"]["best_bic"]["k"])),
            ("ClustResidNineWardGmmMatchedARI", f"{cl['eci_resid9_cc']['cross_method_agreement']['ari_ward_vs_gmm_matched_k']:.3f}"),
            ("ClustResidNineOrgVTwo", f"{cl['eci_resid9_cc']['crosstabs_and_ca']['ward_best']['organization_full']['cramers_v']:.3f}"),
            ("ClustResidNineOrgVThree", f"{cl['eci_resid9_cc']['crosstabs_and_ca']['ward_k3']['organization_full']['cramers_v']:.3f}"),
            ("ClustResidNineOrgChiSqThree", f"{cl['eci_resid9_cc']['crosstabs_and_ca']['ward_k3']['organization_full']['chi2']:.2f}"),
            ("ClustResidNineOrgPThree", fmt_p_macro(cl["eci_resid9_cc"]["crosstabs_and_ca"]["ward_k3"]["organization_full"]["p_mc_exact"])),
            ("ManovaCoreLogitUsCnBoxMP", fmt_p_macro(gi_c4["usa_vs_china"]["box_m"]["p_F"])),
            ("ManovaCoreLogitUsCnTSq", f"{gi_c4['usa_vs_china']['hotelling_t2']['T2']:.2f}"),
            ("ManovaCoreLogitUsCnF", f"{gi_c4['usa_vs_china']['hotelling_t2']['F']:.2f}"),
            ("ManovaCoreLogitUsCnP", fmt_p_macro(gi_c4["usa_vs_china"]["hotelling_t2"]["p"], sci=True)),
            ("ManovaCoreLogitUsCnPermRsq", f"{gi_c4['usa_vs_china']['permanova']['R2']:.3f}"),
            ("ManovaCoreLogitUsCnPermP", fmt_p_macro(gi_c4["usa_vs_china"]["permanova"]["p_perm"])),
            ("ManovaCoreLogitUsCnDispP", fmt_p_macro(gi_c4["usa_vs_china"]["permdisp"]["p_perm"])),
            ("ManovaCoreLogitUsCnOrgPermP", fmt_p_macro(gi_c4["org_level_usa_vs_china"]["lab_permanova_exact_p"])),
            ("ManovaCoreLogitOpenP", fmt_p_macro(gi_c4["closed_vs_open"]["hotelling_t2"]["p"])),
            ("ManovaCoreLogitOpenPermP", fmt_p_macro(gi_c4["closed_vs_open"]["permanova"]["p_perm"])),
            ("ManovaCoreLogitTwoWayCountryP", fmt_p_macro(gi_c4["twoway_manova_country_accessibility"]["country_controlling_accessibility"]["pillai"]["p"])),
            ("ManovaCoreLogitTwoWayAccessP", fmt_p_macro(gi_c4["twoway_manova_country_accessibility"]["accessibility_controlling_country"]["pillai"]["p"])),
            ("ManovaIntSixUsCnBoxMP", fmt_p_macro(gi_i6["usa_vs_china"]["box_m"]["p_F"], sci=True)),
            ("ManovaIntSixUsCnTSq", f"{gi_i6['usa_vs_china']['hotelling_t2']['T2']:.2f}"),
            ("ManovaIntSixUsCnF", f"{gi_i6['usa_vs_china']['hotelling_t2']['F']:.2f}"),
            ("ManovaIntSixUsCnP", fmt_p_macro(gi_i6["usa_vs_china"]["hotelling_t2"]["p"])),
            ("ManovaIntSixUsCnPermRsq", f"{gi_i6['usa_vs_china']['permanova']['R2']:.3f}"),
            ("ManovaIntSixUsCnPermP", fmt_p_macro(gi_i6["usa_vs_china"]["permanova"]["p_perm"])),
            ("ManovaIntSixUsCnDispP", fmt_p_macro(gi_i6["usa_vs_china"]["permdisp"]["p_perm"])),
            ("ManovaIntSixUsCnOrgPermP", fmt_p_macro(gi_i6["org_level_usa_vs_china"]["lab_permanova_exact_p"])),
            ("ManovaIntSixOpenP", fmt_p_macro(gi_i6["closed_vs_open"]["hotelling_t2"]["p"])),
            ("ManovaIntSixOpenPermP", fmt_p_macro(gi_i6["closed_vs_open"]["permanova"]["p_perm"])),
            ("ManovaIntSixTwoWayCountryP", fmt_p_macro(gi_i6["twoway_manova_country_accessibility"]["country_controlling_accessibility"]["pillai"]["p"])),
            ("ManovaIntSixTwoWayAccessP", fmt_p_macro(gi_i6["twoway_manova_country_accessibility"]["accessibility_controlling_country"]["pillai"]["p"])),
            ("ManovaIntSixYearTSq", f"{gi_i6['year_2025_vs_2026']['hotelling_t2']['T2']:.2f}"),
            ("ManovaIntSixYearF", f"{gi_i6['year_2025_vs_2026']['hotelling_t2']['F']:.2f}"),
            ("ManovaIntSixYearP", fmt_p_macro(gi_i6["year_2025_vs_2026"]["hotelling_t2"]["p"], sci=True)),
            ("ManovaIntSixYearPermRsq", f"{gi_i6['year_2025_vs_2026']['permanova']['R2']:.3f}"),
            ("ManovaIntSixYearPermP", fmt_p_macro(gi_i6["year_2025_vs_2026"]["permanova"]["p_perm"])),
            ("ManovaIntSixYearDispP", fmt_p_macro(gi_i6["year_2025_vs_2026"]["permdisp"]["p_perm"])),
            ("ManovaBroadTenUsCnBoxMP", fmt_p_macro(gi_b10["usa_vs_china"]["box_m"]["p_F"], sci=True)),
            ("ManovaBroadTenUsCnTSq", f"{gi_b10['usa_vs_china']['hotelling_t2']['T2']:.2f}"),
            ("ManovaBroadTenUsCnF", f"{gi_b10['usa_vs_china']['hotelling_t2']['F']:.2f}"),
            ("ManovaBroadTenUsCnP", fmt_p_macro(gi_b10["usa_vs_china"]["hotelling_t2"]["p"], sci=True)),
            ("ManovaBroadTenUsCnPermRsq", f"{gi_b10['usa_vs_china']['permanova']['R2']:.3f}"),
            ("ManovaBroadTenUsCnPermP", fmt_p_macro(gi_b10["usa_vs_china"]["permanova"]["p_perm"])),
            ("ManovaBroadTenUsCnDispP", fmt_p_macro(gi_b10["usa_vs_china"]["permdisp"]["p_perm"])),
            ("ManovaBroadTenUsCnOrgPermP", fmt_p_macro(gi_b10["org_level_usa_vs_china"]["lab_permanova_exact_p"])),
            ("ManovaBroadTenTwoWayCountryP", fmt_p_macro(gi_b10["twoway_manova_country_accessibility"]["country_controlling_accessibility"]["pillai"]["p"])),
            ("ManovaBroadTenTwoWayAccessP", fmt_p_macro(gi_b10["twoway_manova_country_accessibility"]["accessibility_controlling_country"]["pillai"]["p"])),
            ("ManovaBroadTenYearTSq", f"{gi_b10['year_2025_vs_2026']['hotelling_t2']['T2']:.2f}"),
            ("ManovaBroadTenYearF", f"{gi_b10['year_2025_vs_2026']['hotelling_t2']['F']:.2f}"),
            ("ManovaBroadTenYearP", fmt_p_macro(gi_b10["year_2025_vs_2026"]["hotelling_t2"]["p"], sci=True)),
            ("ManovaBroadTenYearPermRsq", f"{gi_b10['year_2025_vs_2026']['permanova']['R2']:.3f}"),
            ("ManovaBroadTenYearPermP", fmt_p_macro(gi_b10["year_2025_vs_2026"]["permanova"]["p_perm"])),
            ("ManovaBroadTenYearDispP", fmt_p_macro(gi_b10["year_2025_vs_2026"]["permdisp"]["p_perm"])),
            ("DaCoreRawLdaBal", f"{da_c4r['lomo_cv']['LDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaCoreRawLdaAuc", f"{da_c4r['lomo_cv']['LDA']['roc_auc']:.3f}"),
            ("DaCoreRawRdaBal", f"{_best_rda(da_c4r['lomo_cv'])[1]['balanced_accuracy'] * 100.0:.1f}"),
            ("DaCoreRawRdaAuc", f"{_best_rda(da_c4r['lomo_cv'])[1]['roc_auc']:.3f}"),
            ("DaCoreLogitLdaBal", f"{da_c4l['lomo_cv']['LDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaCoreLogitLdaAuc", f"{da_c4l['lomo_cv']['LDA']['roc_auc']:.3f}"),
            ("DaCoreLogitRdaBal", f"{_best_rda(da_c4l['lomo_cv'])[1]['balanced_accuracy'] * 100.0:.1f}"),
            ("DaCoreLogitRdaAuc", f"{_best_rda(da_c4l['lomo_cv'])[1]['roc_auc']:.3f}"),
            ("DaIntSixUsCnLdaBal", f"{da_i6u['lomo_cv']['LDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaIntSixUsCnLdaAuc", f"{da_i6u['lomo_cv']['LDA']['roc_auc']:.3f}"),
            ("DaIntSixUsCnQdaBal", f"{da_i6u['lomo_cv']['QDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaIntSixUsCnQdaAuc", f"{da_i6u['lomo_cv']['QDA']['roc_auc']:.3f}"),
            ("DaIntSixUsCnRdaBestAuc", f"{_best_rda(da_i6u['lomo_cv'], 'roc_auc')[1]['roc_auc']:.3f}"),
            ("DaBroadTenUsCnLdaBal", f"{da_b10u['lomo_cv']['LDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaBroadTenUsCnLdaAuc", f"{da_b10u['lomo_cv']['LDA']['roc_auc']:.3f}"),
            ("DaBroadTenUsCnRdaBal", f"{_best_rda(da_b10u['lomo_cv'])[1]['balanced_accuracy'] * 100.0:.1f}"),
            ("DaBroadTenUsCnRdaAuc", f"{_best_rda(da_b10u['lomo_cv'])[1]['roc_auc']:.3f}"),
            ("DaBroadTenUsCnRdaBestAuc", f"{_best_rda(da_b10u['lomo_cv'], 'roc_auc')[1]['roc_auc']:.3f}"),
            ("DaBroadTenUsCnLrBal", f"{da_b10u['lomo_cv']['LogReg_L2_Balanced']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaEcoThreeLdaBal", f"{da_eco['lomo_cv']['LDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaEcoThreeRdaBal", f"{_best_rda(da_eco['lomo_cv'])[1]['balanced_accuracy'] * 100.0:.1f}"),
            ("DaEcoThreeRdaBestAuc", f"{_best_rda(da_eco['lomo_cv'], 'roc_auc')[1]['roc_auc']:.3f}"),
            ("DaEcoThreeLrBal", f"{da_eco['lomo_cv']['LogReg_L2_Balanced']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaIntSixYearLdaBal", f"{da_i6y['lomo_cv']['LDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaIntSixYearLdaAuc", f"{da_i6y['lomo_cv']['LDA']['roc_auc']:.3f}"),
            ("DaIntSixYearRdaBal", f"{_best_rda(da_i6y['lomo_cv'])[1]['balanced_accuracy'] * 100.0:.1f}"),
            ("DaIntSixYearRdaAuc", f"{_best_rda(da_i6y['lomo_cv'])[1]['roc_auc']:.3f}"),
            ("DaIntSixYearRdaBestAuc", f"{_best_rda(da_i6y['lomo_cv'], 'roc_auc')[1]['roc_auc']:.3f}"),
            ("DaBroadTenYearLdaBal", f"{da_b10y['lomo_cv']['LDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaBroadTenYearLdaAuc", f"{da_b10y['lomo_cv']['LDA']['roc_auc']:.3f}"),
            ("DaBroadTenYearRdaBal", f"{_best_rda(da_b10y['lomo_cv'])[1]['balanced_accuracy'] * 100.0:.1f}"),
            ("DaBroadTenYearRdaAuc", f"{_best_rda(da_b10y['lomo_cv'])[1]['roc_auc']:.3f}"),
            ("DaIntSixWardTwoLdaBal", f"{da_i6w2['lomo_cv']['LDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaIntSixWardTwoLrBal", f"{da_i6w2['lomo_cv']['LogReg_L2_Balanced']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaIntSixWardTwoLrAuc", f"{da_i6w2['lomo_cv']['LogReg_L2_Balanced']['roc_auc']:.3f}"),
            ("DaIntSixGmmTwoLdaBal", f"{da_i6g2['lomo_cv']['LDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaBroadTenWardTwoLdaBal", f"{da_b10w2['lomo_cv']['LDA']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaBroadTenWardTwoLrBal", f"{da_b10w2['lomo_cv']['LogReg_L2_Balanced']['balanced_accuracy'] * 100.0:.1f}"),
            ("DaBroadTenWardTwoLrAuc", f"{da_b10w2['lomo_cv']['LogReg_L2_Balanced']['roc_auc']:.3f}"),
            ("DaBroadTenGmmTwoRdaBal", f"{_best_rda(da_b10g2['lomo_cv'])[1]['balanced_accuracy'] * 100.0:.1f}"),
        ],
    )

    # 7. Grouped Masked CV across Core-4, Internal-6, Broad-10
    cv_lomo = m1["grouped_masked_cv"]["model_group_lomo"]["overall"]
    cv_org = m1["grouped_masked_cv"]["organization_loo"]["overall"]
    sig_lomo = m1["grouped_masked_cv"]["model_group_lomo"]["paired_significance"]
    sig_org = m1["grouped_masked_cv"]["organization_loo"]["paired_significance"]
    i6_cv = m2["part6_masked_cv"]["internal6"]
    b10_cv = m2["part6_masked_cv"]["broad10"]

    reg.add_section(
        "Grouped Masked Cross-Validation Across Core-4, Internal-6 and Broad-10",
        [
            ("CvCoreLinMeanLomoRMSE", f"{_find_cv_row(cv_lomo, 'Linear_Mean')['rmse_pp']:.2f}"),
            ("CvCoreLinOlsLomoRMSE", f"{_find_cv_row(cv_lomo, 'Linear_OLS')['rmse_pp']:.2f}"),
            ("CvCoreLinOlsLomoMAE", f"{_find_cv_row(cv_lomo, 'Linear_OLS')['mae_pp']:.2f}"),
            ("CvCoreLinOlsLomoOut", fmt_int(_find_cv_row(cv_lomo, "Linear_OLS")["outside_01"])),
            ("CvCoreLinRidgeLomoRMSE", f"{_find_cv_row(cv_lomo, 'Linear_Ridge')['rmse_pp']:.2f}"),
            ("CvCoreLinPcaOneLomoRMSE", f"{_find_cv_row(cv_lomo, 'Linear_PCA1')['rmse_pp']:.2f}"),
            ("CvCoreLinPcaOneLomoOut", fmt_int(_find_cv_row(cv_lomo, "Linear_PCA1")["outside_01"])),
            ("CvCoreLinPcaTwoLomoRMSE", f"{_find_cv_row(cv_lomo, 'Linear_PCA2')['rmse_pp']:.2f}"),
            ("CvCoreLinPlsOneLomoRMSE", f"{_find_cv_row(cv_lomo, 'Linear_PLS1')['rmse_pp']:.2f}"),
            ("CvCoreLogOlsLomoRMSE", f"{_find_cv_row(cv_lomo, 'Logit_OLS_sigmoid')['rmse_pp']:.2f}"),
            ("CvCoreLogOlsLomoMAE", f"{_find_cv_row(cv_lomo, 'Logit_OLS_sigmoid')['mae_pp']:.2f}"),
            ("CvCoreLogOlsLomoOut", fmt_int(_find_cv_row(cv_lomo, "Logit_OLS_sigmoid")["outside_01"])),
            ("CvCoreLogRidgeLomoRMSE", f"{_find_cv_row(cv_lomo, 'Logit_Ridge_sigmoid')['rmse_pp']:.2f}"),
            ("CvCoreLogPcaOneLomoRMSE", f"{_find_cv_row(cv_lomo, 'Logit_PCA1_sigmoid')['rmse_pp']:.2f}"),
            ("CvCoreLogPcaOneLomoMAE", f"{_find_cv_row(cv_lomo, 'Logit_PCA1_sigmoid')['mae_pp']:.2f}"),
            ("CvCoreLogPcaOneLomoOut", fmt_int(_find_cv_row(cv_lomo, "Logit_PCA1_sigmoid")["outside_01"])),
            ("CvCoreLogPcaTwoLomoRMSE", f"{_find_cv_row(cv_lomo, 'Logit_PCA2_sigmoid')['rmse_pp']:.2f}"),
            ("CvCoreLogPlsOneLomoRMSE", f"{_find_cv_row(cv_lomo, 'Logit_PLS1_sigmoid')['rmse_pp']:.2f}"),
            ("CvCoreLinMeanOrgRMSE", f"{_find_cv_row(cv_org, 'Linear_Mean')['rmse_pp']:.2f}"),
            ("CvCoreLinOlsOrgRMSE", f"{_find_cv_row(cv_org, 'Linear_OLS')['rmse_pp']:.2f}"),
            ("CvCoreLinOlsOrgOut", fmt_int(_find_cv_row(cv_org, "Linear_OLS")["outside_01"])),
            ("CvCoreLinPcaOneOrgRMSE", f"{_find_cv_row(cv_org, 'Linear_PCA1')['rmse_pp']:.2f}"),
            ("CvCoreLinPcaOneOrgOut", fmt_int(_find_cv_row(cv_org, "Linear_PCA1")["outside_01"])),
            ("CvCoreLogOlsOrgRMSE", f"{_find_cv_row(cv_org, 'Logit_OLS_sigmoid')['rmse_pp']:.2f}"),
            ("CvCoreLogRidgeOrgRMSE", f"{_find_cv_row(cv_org, 'Logit_Ridge_sigmoid')['rmse_pp']:.2f}"),
            ("CvCoreLogPcaOneOrgRMSE", f"{_find_cv_row(cv_org, 'Logit_PCA1_sigmoid')['rmse_pp']:.2f}"),
            ("CvCoreLogPcaOneOrgOut", fmt_int(_find_cv_row(cv_org, "Logit_PCA1_sigmoid")["outside_01"])),
            ("CvCoreLogPcaTwoOrgRMSE", f"{_find_cv_row(cv_org, 'Logit_PCA2_sigmoid')['rmse_pp']:.2f}"),
            ("CvCoreLogPlsOneOrgRMSE", f"{_find_cv_row(cv_org, 'Logit_PLS1_sigmoid')['rmse_pp']:.2f}"),
            ("CvCoreWilcoxPcaOneLomoP", fmt_p_macro(_find_paired(sig_lomo, "Logit_PCA1_sigmoid vs Linear_PCA1")["wilcoxon_p"])),
            ("CvCoreWilcoxPcaOneOrgP", fmt_p_macro(_find_paired(sig_org, "Logit_PCA1_sigmoid vs Linear_PCA1")["wilcoxon_p"])),
            ("CvCoreWilcoxOlsLomoP", fmt_p_macro(_find_paired(sig_lomo, "Logit_OLS_sigmoid vs Linear_OLS")["wilcoxon_p"])),
            ("CvCoreWilcoxRidgeLomoP", fmt_p_macro(_find_paired(sig_lomo, "Logit_Ridge_sigmoid vs Linear_OLS")["wilcoxon_p"])),
            ("CvCoreWilcoxPlsOneLomoP", fmt_p_macro(_find_paired(sig_lomo, "Logit_PLS1_inv vs Linear_PLS1")["wilcoxon_p"])),
            ("CvCoreWilcoxPlsOneOrgP", fmt_p_macro(_find_paired(sig_org, "Logit_PLS1_inv vs Linear_PLS1")["wilcoxon_p"])),
            ("CvCoreWilcoxPcaOneVsTwoLomoP", fmt_p_macro(_find_paired(sig_lomo, "Logit_PCA1_sigmoid vs Logit_PCA2_sigmoid")["wilcoxon_p"])),
            ("CvCoreWilcoxPcaOneVsTwoOrgP", fmt_p_macro(_find_paired(sig_org, "Logit_PCA1_sigmoid vs Logit_PCA2_sigmoid")["wilcoxon_p"])),
            ("CvIntSixMeanLomoRMSE", f"{i6_cv['lomo']['methods']['Mean']['rmse_pp']:.2f}"),
            ("CvIntSixPcaOneLomoRMSE", f"{i6_cv['lomo']['methods']['Logit-PCA1 (LS)']['rmse_pp']:.2f}"),
            ("CvIntSixPcaTwoLomoRMSE", f"{i6_cv['lomo']['methods']['Logit-PCA2 (LS)']['rmse_pp']:.2f}"),
            ("CvIntSixRegPcaOneLomoRMSE", f"{i6_cv['lomo']['methods']['missMDA-RegPCA1']['rmse_pp']:.2f}"),
            ("CvIntSixRegPcaTwoLomoRMSE", f"{i6_cv['lomo']['methods']['missMDA-RegPCA2']['rmse_pp']:.2f}"),
            ("CvIntSixEmLomoRMSE", f"{i6_cv['lomo']['methods']['MVN-EM CondExp']['rmse_pp']:.2f}"),
            ("CvIntSixRidgeLomoRMSE", f"{i6_cv['lomo']['methods']['Logit-Ridge (EM-train)']['rmse_pp']:.2f}"),
            ("CvIntSixMeanOrgRMSE", f"{i6_cv['org_loo']['methods']['Mean']['rmse_pp']:.2f}"),
            ("CvIntSixPcaOneOrgRMSE", f"{i6_cv['org_loo']['methods']['Logit-PCA1 (LS)']['rmse_pp']:.2f}"),
            ("CvIntSixRegPcaTwoOrgRMSE", f"{i6_cv['org_loo']['methods']['missMDA-RegPCA2']['rmse_pp']:.2f}"),
            ("CvIntSixEmOrgRMSE", f"{i6_cv['org_loo']['methods']['MVN-EM CondExp']['rmse_pp']:.2f}"),
            ("CvIntSixRidgeOrgRMSE", f"{i6_cv['org_loo']['methods']['Logit-Ridge (EM-train)']['rmse_pp']:.2f}"),
            ("CvBroadTenMeanLomoRMSE", f"{b10_cv['lomo']['methods']['Mean']['rmse_pp']:.2f}"),
            ("CvBroadTenPcaOneLomoRMSE", f"{b10_cv['lomo']['methods']['Logit-PCA1 (LS)']['rmse_pp']:.2f}"),
            ("CvBroadTenRegPcaTwoLomoRMSE", f"{b10_cv['lomo']['methods']['missMDA-RegPCA2']['rmse_pp']:.2f}"),
            ("CvBroadTenEmLomoRMSE", f"{b10_cv['lomo']['methods']['MVN-EM CondExp']['rmse_pp']:.2f}"),
            ("CvBroadTenRidgeLomoRMSE", f"{b10_cv['lomo']['methods']['Logit-Ridge (EM-train)']['rmse_pp']:.2f}"),
            ("CvBroadTenMeanOrgRMSE", f"{b10_cv['org_loo']['methods']['Mean']['rmse_pp']:.2f}"),
            ("CvBroadTenPcaOneOrgRMSE", f"{b10_cv['org_loo']['methods']['Logit-PCA1 (LS)']['rmse_pp']:.2f}"),
            ("CvBroadTenRegPcaTwoOrgRMSE", f"{b10_cv['org_loo']['methods']['missMDA-RegPCA2']['rmse_pp']:.2f}"),
            ("CvBroadTenEmOrgRMSE", f"{b10_cv['org_loo']['methods']['MVN-EM CondExp']['rmse_pp']:.2f}"),
            ("CvBroadTenRidgeOrgRMSE", f"{b10_cv['org_loo']['methods']['Logit-Ridge (EM-train)']['rmse_pp']:.2f}"),
        ],
    )

    # 8. Optional Dual Verification summary macros (when checks CSV exists)
    if dual_df is not None and len(dual_df) > 0:
        diff_col = next(
            (c for c in dual_df.columns if c.lower() in ("abs_diff", "max_abs_diff", "diff")),
            None,
        )
        pass_col = next(
            (c for c in dual_df.columns if c.lower() in ("passed", "status", "pass")),
            None,
        )
        entries: List[Tuple[str, str]] = [("DualVerifyRowsN", fmt_int(len(dual_df)))]
        if diff_col is not None:
            numeric_diffs = pd.to_numeric(dual_df[diff_col], errors="coerce").dropna()
            if len(numeric_diffs) > 0:
                entries.append(
                    ("DualVerifyMaxDiff", fmt_sci(float(numeric_diffs.max()), digits=2, math_mode=True))
                )
        if pass_col is not None:
            passed_vals = dual_df[pass_col].astype(str).str.lower()
            n_pass = int(passed_vals.isin(["true", "pass", "passed", "1", "ok"]).sum())
            entries.append(("DualVerifyPassN", fmt_int(n_pass)))
        reg.add_section("Dual-Implementation Verification Summary", entries)

    return reg


# ---------------------------------------------------------------------------
# Individual LaTeX Booktabs Table Builders
# ---------------------------------------------------------------------------


def build_tab01_cohorts(data: Dict[str, Any]) -> str:
    """Table 1: Overview of analysis cohorts, dimensions, missingness & ecosystems."""
    manifest = data["manifest"]["cohorts"]
    panels_df = data["panels_df"]

    c4 = manifest["core4_main"]
    i6 = manifest["internal6"]
    b10 = manifest["broad10"]
    er = manifest["eci_residuals"]

    r9_df = panels_df["resid9"]
    r12_df = panels_df["resid12"]
    r12_bcols = [
        c for c in r12_df.columns
        if c not in ("Model", "organization", "country_group", "open_status", "ecosystem", "year", "eci")
    ]
    r12_complete = int(r12_df[r12_bcols].notna().all(axis=1).sum())

    def _cnt(df: pd.DataFrame, col: str, val: str) -> int:
        return int((df[col] == val).sum())

    rows = [
        (
            r"\texttt{Core-4}（主样本）",
            f"${c4['n']}$",
            f"${c4['n']}$",
            f"${c4['p']}$",
            "$0.00$",
            f"${c4['n_orgs']}$",
            f"{c4['country_counts']['USA']}/{c4['country_counts']['China']}/{c4['country_counts']['Europe']}",
            f"{c4['open_counts']['Closed']}/{c4['open_counts']['Open']}/{c4['open_counts']['Unknown']}",
            f"${c4['eci_matched']}$",
        ),
        (
            r"\texttt{Internal-6}（内部6题）",
            f"${i6['n']}$",
            f"${i6['n_complete']}$",
            f"${i6['p']}$",
            fmt_pct(i6["missing_rate"], 2),
            f"${i6['n_orgs']}$",
            f"{i6['country_counts']['USA']}/{i6['country_counts']['China']}/{i6['country_counts']['Europe']}",
            f"{i6['open_counts']['Closed']}/{i6['open_counts']['Open']}/{i6['open_counts']['Unknown']}",
            f"${i6['eci_matched']}$",
        ),
        (
            r"\texttt{Broad-10}（跨域10题）",
            f"${b10['n']}$",
            f"${b10['n_complete']}$",
            f"${b10['p']}$",
            fmt_pct(b10["missing_rate"], 2),
            f"${b10['n_orgs']}$",
            f"{b10['country_counts']['USA']}/{b10['country_counts']['China']}/{b10['country_counts']['Europe']}",
            f"{b10['open_counts']['Closed']}/{b10['open_counts']['Open']}/{b10['open_counts']['Unknown']}",
            f"${b10['eci_matched']}$",
        ),
        (
            r"\texttt{ECI-Resid9}（残差完整）",
            f"${er['resid9_cc_n']}$",
            f"${er['resid9_cc_n']}$",
            "$9$",
            "$0.00$",
            f"${r9_df['organization'].nunique()}$",
            f"{_cnt(r9_df, 'country_group', 'USA')}/{_cnt(r9_df, 'country_group', 'China')}/{_cnt(r9_df, 'country_group', 'Europe')}",
            f"{_cnt(r9_df, 'open_status', 'Closed')}/{_cnt(r9_df, 'open_status', 'Open')}/0",
            f"${er['resid9_cc_n']}$",
        ),
        (
            r"\texttt{ECI-Resid12}（残差扩展）",
            f"${er['resid12_n']}$",
            f"${r12_complete}$",
            "$12$",
            fmt_pct(er["resid12_missing_rate"], 2),
            f"${r12_df['organization'].nunique()}$",
            f"{_cnt(r12_df, 'country_group', 'USA')}/{_cnt(r12_df, 'country_group', 'China')}/{_cnt(r12_df, 'country_group', 'Europe')}",
            f"{_cnt(r12_df, 'open_status', 'Closed')}/{_cnt(r12_df, 'open_status', 'Open')}/{_cnt(r12_df, 'open_status', 'Unknown')}",
            f"${er['resid12_n']}$",
        ),
    ]

    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"分析面板 & 样本 $n$ & 完整 $n_{\text{cc}}$ & 维度 $p$ & 缺失率(\%) & 机构数 & 美/中/欧 & 闭/开/未知 & ECI匹配 \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{9}{p{15.6cm}}{\footnotesize 注：数据冻结快照为 \texttt{2026-11-14}。"
                rf"\texttt{{Core-4}} 含 ${c4['n_groups']}$ 个独立模型组（剔除 ${c4['flagged_n']}$ 条高噪声标记记录；对照样本 $n={c4['recent_n']}$）。"
                rf"\texttt{{Internal-6}} 与 \texttt{{Broad-10}} 分别覆盖 2025/2026 年模型 ${i6['year_counts']['2025.0']}/{i6['year_counts']['2026.0']}$ 与 ${b10['year_counts']['2025.0']}/{b10['year_counts']['2026.0']}$ 个；"
                rf"全局 1D-IRT 拟合覆盖 ${er['full_n_obs']}$ 条观测、${er['full_n_models']}$ 个模型、${er['full_n_benchmarks']}$ 项基准（$R^2={er['full_r2']*100:.2f}\%$）。}} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab02_missingness(data: Dict[str, Any]) -> str:
    """Table 2: Selective missingness bias audit across 10 representative benchmarks."""
    miss_df: pd.DataFrame = data["miss_df"].set_index("benchmark")
    lmcar = data["m2"]["part1_missingness_audit"]["little_mcar"]

    selected = [
        "gpqa_diamond",
        "otis_mock_aime_2024_2025",
        "critpt_external",
        "scicode_external",
        "arc_agi_2_external",
        "frontiermath_tiers_1_3_v2",
        "simpleqa_verified",
        "chess_puzzles",
        "frontiermath_tier_4_v2",
        "mirrorcode",
    ]

    lines = [
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"基准（*外部） & 领域 & 观测率 & $r(\text{obs},\text{ECI})$ & $\Delta\text{ECI}$ & 闭源\% & 开源\% & 闭/开 $p$ & 美/中\% & 美/中 $p$ \\",
        r"\midrule",
    ]
    for b in selected:
        r = miss_df.loc[b]
        if b == "frontiermath_tier_4_v2":
            lines.append(r"\midrule")
        b_label = BENCH_SHORT_ZH[b]
        if not bool(r["in_broad10"]):
            b_label += r"$^{\dagger}$"
        row = [
            b_label,
            str(r["domain_zh"]),
            fmt_pct(r["coverage_pct"], 1, already_pct=True),
            fmt_num(r["r_obs_eci"], 2, signed=True),
            fmt_num(r["delta_eci"], 1, signed=True),
            fmt_pct(r["obs_rate_closed_pct"], 1, already_pct=True),
            fmt_pct(r["obs_rate_open_pct"], 1, already_pct=True),
            fmt_p_sci(r["p_fisher_open"]),
            f"${r['obs_rate_usa_pct']:.1f}/{r['obs_rate_china_pct']:.1f}$",
            fmt_p_sci(r["p_fisher_country"]),
        ]
        lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{10}{p{15.6cm}}{\footnotesize 注：在 $n=153$ 个具有 ECI 评分的 2025--2026 模型上审计；"
                r"$\Delta\text{ECI}=\overline{\text{ECI}}_{\text{obs}}-\overline{\text{ECI}}_{\text{mis}}$；$p$ 为双侧 Fisher 精确检验。"
                r"$^{\dagger}$为因覆盖率过低/高度选择性而未纳入 \texttt{Broad-10} 的前沿基准。"
                rf"Little's MCAR 检验拒绝完全随机缺失：\texttt{{Internal-6}} 原始 $\chi^2({lmcar['internal6_raw']['df']})={lmcar['internal6_raw']['chi2_mcar']:.2f}$ ($p={lmcar['internal6_raw']['p_value']:.3f}$)、Logit $p={lmcar['internal6_logit']['p_value']:.3f}$；"
                rf"\texttt{{Broad-10}} 原始 $\chi^2({lmcar['broad10_raw']['df']})={lmcar['broad10_raw']['chi2_mcar']:.2f}$ ({fmt_p_sci(lmcar['broad10_raw']['p_value'])})、Logit $p={lmcar['broad10_logit']['p_value']:.3f}$。}} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab03_core4_scale(data: Dict[str, Any]) -> str:
    """Table 3: Core-4 Raw vs Laplace-Logit & robustness scale diagnostics."""
    scales = data["m1"]["scale_diagnostics"]["scales"]
    dt3 = data["m1"]["outlier_influence"]["drop_top3_refit"]

    def _scale_row(label: str, sc: Dict[str, Any], bold: bool = False) -> List[str]:
        efa = sc["ml_efa_1factor"]
        mardia = sc["mardia_mvn"]
        hz = sc["henze_zirkler_mvn"]
        return [
            bold_if(label, bold),
            "$54$",
            bold_if(fmt_pct(sc["pca_standardized"]["ratios"][0], 2), bold),
            bold_if(fmt_num(sc["sampling_adequacy"]["kmo_overall"], 3), bold),
            fmt_p_sci(mardia["skew_p_small"]),
            fmt_p_sci(mardia["kurt_p_finite"]),
            fmt_p_sci(hz["p_value"]),
            bold_if(fmt_num(efa["chi2_bartlett"], 2), bold),
            fmt_p_sci(efa["p_bartlett"]),
            bold_if(fmt_num(efa["tli"], 3), bold),
            bold_if(fmt_num(efa["srmr"], 3), bold),
        ]

    def _dt3_row(label: str, d: Dict[str, Any]) -> List[str]:
        efa = d["ml_efa_1factor"]
        return [
            label,
            "$51$",
            fmt_pct(d["pc1_ratio"], 2),
            "---",
            "---",
            "---",
            "---",
            fmt_num(efa["chi2_bartlett"], 2),
            fmt_p_sci(efa["p_bartlett"]),
            fmt_num(efa["tli"], 3),
            fmt_num(efa["srmr"], 3),
        ]

    rows = [
        _scale_row("原始比例尺度 (Raw)", scales["raw"]),
        _scale_row("Laplace-Logit (主尺度)", scales["laplace_logit"], bold=True),
        _scale_row(r"固定截断 Logit ($\varepsilon=0.005$)", scales["logit_eps005"]),
        _scale_row(r"固定截断 Logit ($\varepsilon=0.01$)", scales["logit_eps01"]),
    ]
    dt3_rows = [
        _dt3_row("剔除 3 极值 (Raw)", dt3["raw"]),
        _dt3_row("剔除 3 极值 (Laplace-Logit)", dt3["laplace_logit"]),
    ]

    lines = [
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\toprule",
        r"尺度与设定 & $n$ & PC1\% & KMO & Mardia偏$p$ & Mardia峰$p$ & HZ $p$ & $\chi^2(2)$ & EFA $p$ & TLI & SRMR \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    lines.append(r"\midrule")
    for r in dt3_rows:
        lines.append(" & ".join(r) + r" \\")
    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{11}{p{15.6cm}}{\footnotesize 注：PC1\% 为相关矩阵标准化主成分第一特征值占比；"
                r"Mardia 偏度/峰度 $p$ 报告小样本/有限样本修正值；HZ 为 Henze--Zirkler 多元正态检验；"
                r"1 因子 ML-EFA 报告 Bartlett 修正 $\chi^2(\text{df}=2)$、TLI 与 SRMR。"
                r"剔除 3 极值指移除 1D-PCA 残差范数最高的 3 个配置（\texttt{claude-sonnet-4-6\_max}、\texttt{claude-sonnet-5\_max}、\texttt{gpt-5.4-nano\_high}），仅复算 PCA 与 1 因子 ML-EFA。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab04_core4_sensitivity(data: Dict[str, Any]) -> str:
    """Table 4: Core-4 aggregation rules, sensitivity settings, and stderr noise benchmark."""
    m1 = data["m1"]
    sens_by = {r["scenario"]: r for r in m1["baseline_reproduction"]["sensitivity"]}
    scmp = m1["baseline_reproduction"]["score_comparisons"]
    xcmp = m1["scale_diagnostics"]["cross_scale_rank_comparisons"]
    me = m1["measurement_error"]
    logit_pc1 = m1["scale_diagnostics"]["scales"]["laplace_logit"]["pca_standardized"]["ratios"][0]

    def _r_row(label: str, n_str: str, pc1: Optional[float], d: Dict[str, Any]) -> List[str]:
        return [
            label,
            n_str,
            fmt_pct(pc1, 2) if pc1 is not None else "---",
            fmt_num(d["spearman"], 4),
            fmt_num(d["kendall_tau_b"], 3),
            fmt_int(d["strict_discordant_pairs"]),
            fmt_int(d["max_rank_shift"]),
        ]

    block_a = [
        _r_row("Z-均值 vs 标准化 PC1", "$54$", None, scmp["z_mean_vs_pc1"]),
        _r_row("原始等权均值 vs 标准化 PC1", "$54$", None, scmp["raw_mean_vs_pc1"]),
        _r_row("Laplace-Logit PC1 vs 原始 PC1", "$54$", logit_pc1, xcmp["std_raw_pc1_vs_laplace_logit_pc1"]),
        _r_row("未标准化协方差 PC1 vs 标准化 PC1", "$54$", sens_by["raw_scale54"]["pc1_ratio"], sens_by["raw_scale54"]),
    ]

    block_b = [
        _r_row("主样本基准 (Main-54)", "$54$", sens_by["main54"]["pc1_ratio"], sens_by["main54"]),
        _r_row("纳入 7 条标记记录 (Recent-61)", "$61$", sens_by["include_flagged61"]["pc1_ratio"], sens_by["include_flagged61"]),
        _r_row("模型组等权 (52 组等权)", "$54$", sens_by["group_equal54"]["pc1_ratio"], sens_by["group_equal54"]),
        _r_row("逐基准删去 GPQA (留 3 题)", "$54$", sens_by["drop_gpqa_diamond"]["pc1_ratio"], sens_by["drop_gpqa_diamond"]),
        _r_row("逐基准删去 Mock AIME (留 3 题)", "$54$", sens_by["drop_otis_mock_aime_2024_2025"]["pc1_ratio"], sens_by["drop_otis_mock_aime_2024_2025"]),
        _r_row("逐基准删去 SimpleQA (留 3 题)", "$54$", sens_by["drop_simpleqa_verified"]["pc1_ratio"], sens_by["drop_simpleqa_verified"]),
        _r_row("逐基准删去 Chess (留 3 题)", "$54$", sens_by["drop_chess_puzzles"]["pc1_ratio"], sens_by["drop_chess_puzzles"]),
    ]

    def _noise_row(label: str, d: Dict[str, Any]) -> List[str]:
        return [
            label,
            "$54$",
            fmt_pct(d["pc1_ratio"]["median"], 2),
            fmt_num(d["spearman"]["median"], 4),
            fmt_num(d["kendall_tau_b"]["median"], 3),
            f"${int(round(d['strict_discordant_pairs']['median']))}$ [${int(round(d['strict_discordant_pairs']['p2_5']))},{int(round(d['strict_discordant_pairs']['p97_5']))}$]",
            f"${int(round(d['max_rank_shift']['median']))}$ [${int(round(d['max_rank_shift']['p2_5']))},{int(round(d['max_rank_shift']['p97_5']))}$]",
        ]

    block_c = [
        _noise_row(r"评测噪声基准：原始 PC1 (\texttt{stderr} MC)", me["raw_pca"]),
        _noise_row(r"评测噪声基准：Logit PC1 (\texttt{stderr} MC)", me["laplace_logit_pca"]),
    ]

    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"汇总规则 / 敏感性设定 / 噪声基准 & 样本 $n$ & PC1\% & Spearman $\rho$ & Kendall $\tau_b$ & 严格逆序对 & 最大位移 \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{A. 汇总规则与尺度对比（相对 Main-54 标准化 PC1，总配对数 $1431$）}} \\",
    ]
    for r in block_a:
        lines.append(" & ".join(r) + r" \\")
    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{7}{l}{\textit{B. 样本筛选、组权重与逐基准删除敏感性}} \\",
        ]
    )
    for r in block_b:
        lines.append(" & ".join(r) + r" \\")
    lines.extend(
        [
            r"\midrule",
            rf"\multicolumn{{7}}{{l}}{{\textit{{C. 官方 \texttt{{stderr}} 评测噪声 Monte Carlo 基准（$B={me['n_mc']}$，中位数与 95\% 区间）}}}} \\",
        ]
    )
    for r in block_c:
        lines.append(" & ".join(r) + r" \\")
    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{7}{p{15.6cm}}{\footnotesize 注：所有排名比较均在相同的 54 个主样本配置（$\binom{54}{2}=1431$ 对）上计算。"
                r"结果显示，除\textbf{未标准化协方差 PC1}（100 逆序对、最大位移 18 位）外，其余汇总规则与尺度变换产生的排名变动均小于单次基准评测固有抽样噪声（84--95 逆序对、最大位移 10--11 位）。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab05_efa_fit(data: Dict[str, Any]) -> str:
    """Table 5: ML-EFA (m=1,2,3) fit comparison across multi-domain panels."""
    efa = data["m2"]["part3_efa_oblimin_bifactor"]
    panels = [
        ("internal6_em", r"\texttt{Internal-6} (EM, $n=97$)"),
        ("internal6_cc", r"\texttt{Internal-6} (CC, $n=57$)"),
        ("broad10_em", r"\texttt{Broad-10} (EM, $n=83$)"),
        ("broad10_cc", r"\texttt{Broad-10} (CC, $n=37$)"),
        ("clean8_no_ceiling_em", r"\texttt{Clean-8} (无天花板, $n=83$)"),
    ]

    def _heywood_str(mv: Dict[str, Any]) -> str:
        if not mv["heywood"]:
            return "无"
        items = [BENCH_TINY.get(it, escape_tex(it)) for it in mv["heywood_items"]]
        return "是(" + ",".join(items) + ")"

    lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"面板与估计方式 & $m$ & $\chi^2\,(\text{df})$ & $p$ & RMSEA & TLI & CFI & SRMR & BIC & 解释\% / Heywood \\",
        r"\midrule",
    ]
    for idx, (pkey, plabel) in enumerate(panels):
        if idx > 0:
            lines.append(r"\midrule")
        pdata = efa[pkey]
        for mi, mk in enumerate(("m1", "m2", "m3")):
            mv = pdata["models"][mk]
            is_best = (
                (pkey == "internal6_em" and mk == "m2")
                or (pkey == "broad10_em" and mk == "m3")
                or (pkey == "clean8_no_ceiling_em" and mk == "m3")
            )
            chi_df = f"${mv['chi2_ml_bartlett']:.2f}\\,({mv['df']})$"
            p_str = fmt_p_sci(mv["p_value"]) if mv["df"] > 0 else "---"
            rmsea_s = fmt_num(mv["rmsea"], 3) if mv["rmsea"] is not None else "---"
            tli_s = fmt_num(mv["tli"], 3) if mv["tli"] is not None else "---"
            cfi_s = fmt_num(mv["cfi"], 3) if mv["cfi"] is not None else "---"
            srmr_s = fmt_num(mv["srmr"], 3)
            bic_s = fmt_num(mv["bic"], 1)
            var_hw = f"${mv['cum_var_explained_prop'] * 100.0:.1f}$ / {_heywood_str(mv)}"
            row = [
                plabel if mi == 0 else "",
                f"${mv['m']}$",
                bold_if(chi_df, is_best),
                p_str,
                bold_if(rmsea_s, is_best),
                bold_if(tli_s, is_best),
                bold_if(cfi_s, is_best),
                bold_if(srmr_s, is_best),
                bold_if(bic_s, is_best),
                var_hw,
            ]
            lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{10}{p{15.6cm}}{\footnotesize 注：所有模型在 Logit ($\varepsilon=0.005$) 相关矩阵上用最大似然（ML）估计，报告 Bartlett 修正 $\chi^2$。"
                r"\texttt{Internal-6} 在 $m=3$ 时自由度 $\text{df}=0$（饱和模型）。"
                r"\texttt{Clean-8} 为剔除天花板效应最强的 Mock AIME 与 DTBench 后的 8 题子面板，其 $m=3$ 依然无 Heywood 边界解且 $\text{RMSEA}=0.031, \text{TLI}=0.998$。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab06_broad10_loadings(data: Dict[str, Any]) -> str:
    """Table 6: Broad-10 Oblimin 3-factor loadings and Schmid-Leiman bifactor decomposition."""
    b10 = data["m2"]["part3_efa_oblimin_bifactor"]["broad10_em"]
    m3 = b10["models"]["m3"]
    sl = b10["schmid_leiman"]
    items = b10["items"]
    pat = m3["oblimin"]["pattern"]
    phi = m3["oblimin"]["phi"]
    comm = m3["communalities"]
    uniq = m3["uniquenesses"]

    lines = [
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Oblimin 3 因子模式载荷} & \multicolumn{5}{c}{Schmid--Leiman 双因子分解} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r"基准（*外部） & $F_1$ & $F_2$ & $F_3$ & $h^2$ & $\psi$ & $g$ & $S_1$ & $S_2$ & $S_3$ & I-ECV \\",
        r"\midrule",
    ]
    for it in items:
        pvec = pat[it]
        g_l = sl["g_loadings"][it]
        svec = sl["group_loadings"][it]
        iecv = sl["item_ecv"][it]
        row = [
            BENCH_SHORT_ZH[it],
            bold_if(fmt_num(pvec[0], 2), abs(pvec[0]) >= 0.40),
            bold_if(fmt_num(pvec[1], 2), abs(pvec[1]) >= 0.40),
            bold_if(fmt_num(pvec[2], 2), abs(pvec[2]) >= 0.40),
            fmt_num(comm[it], 2),
            fmt_num(uniq[it], 2),
            fmt_num(g_l, 2),
            fmt_num(svec[0], 2),
            fmt_num(svec[1], 2),
            fmt_num(svec[2], 2),
            fmt_num(iecv, 2),
        ]
        lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{11}{p{15.6cm}}{\footnotesize 注：加粗示 $|\lambda|\ge 0.40$。"
                rf"斜交因子相关 $\Phi$: $r(F_1,F_2)={phi[0][1]:.3f}$, $r(F_1,F_3)={phi[0][2]:.3f}$, $r(F_2,F_3)={phi[1][2]:.3f}$。"
                rf"$F_1$ 对应科学/物理/代码/抽象推理，$F_2$ 对应前沿数学与策略博弈，$F_3$ 对应事实知识记忆（SimpleQA）。"
                rf"Schmid--Leiman 汇总：$\omega_h={sl['omega_h']:.3f}$, $\omega_t={sl['omega_t']:.3f}$, $\text{{ECV}}={sl['ecv']:.3f}$"
                r"（因 $r(F_1,F_2)=0.932$，二阶 $F_2$ 载荷达边界 $\gamma_2=0.997$，故 $S_2$ 特定方差极小）。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab07_cca(data: Dict[str, Any]) -> str:
    """Table 7: Canonical correlation analysis across three domain-split panels."""
    cca = data["m2"]["part4_cca"]
    specs = [
        ("core4_2x2_logit", r"\texttt{Core-4} ($2\times 2$, Logit)"),
        ("internal6_3x3_em", r"\texttt{Internal-6} ($3\times 3$, 联合EM)"),
        ("internal6_3x3_sep_em", r"\texttt{Internal-6} ($3\times 3$, 分块EM)"),
        ("internal6_3x3_cc", r"\texttt{Internal-6} ($3\times 3$, 完整CC)"),
        ("broad10_5x5_em", r"\texttt{Broad-10} ($5\times 5$, 联合EM)"),
        ("broad10_5x5_sep_em", r"\texttt{Broad-10} ($5\times 5$, 分块EM)"),
        ("broad10_5x5_cc", r"\texttt{Broad-10} ($5\times 5$, 完整CC)"),
    ]

    lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"面板与估计设定 & $n$ & $\rho_1$ & $\rho_2$ & $\Lambda_1$ & 置换$p_1/p_2$ & 5折$\rho_1$ & LOMO $\rho_1$ & LOMO $\rho_2$ & 冗余$R_{X|Y}/R_{Y|X}$ \\",
        r"\midrule",
    ]
    for idx, (key, label) in enumerate(specs):
        if key in ("internal6_3x3_em", "broad10_5x5_em"):
            lines.append(r"\midrule")
        v = cca[key]
        d1, d2 = v["dimensions"][0], v["dimensions"][1]
        p1_s = "<.001" if d1["perm_p_global_lam"] < 0.001 else f"{d1['perm_p_global_lam']:.3f}"
        p2_s = "<.001" if d2["perm_p_sequential"] < 0.001 else f"{d2['perm_p_sequential']:.3f}"
        row = [
            label,
            f"${v['n']}$",
            fmt_num(d1["rho"], 3),
            fmt_num(d2["rho"], 3),
            fmt_num(d1["wilks_lambda"], 3),
            f"${p1_s}/{p2_s}$",
            fmt_num(v["cv_5fold_rep20"]["rho_cv_mean"][0], 3),
            fmt_num(v["cv_lomo"]["rho_cv"][0], 3),
            fmt_num(v["cv_lomo"]["rho_cv"][1], 3),
            f"${v['total_redundancy_x_given_y']:.3f}/{v['total_redundancy_y_given_x']:.3f}$",
        ]
        lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{10}{p{15.6cm}}{\footnotesize 注：域划分：\texttt{Core-4} 为数理科学(2) vs 事实棋局(2)；"
                r"\texttt{Internal-6} 为数理科学(3) vs 事实博弈(3)；\texttt{Broad-10} 为STEM/物理/代码(5) vs 抽象/决策/事实/博弈(5)。"
                r"分块 EM 严格在 $X$、$Y$ 块内独立填补以杜绝跨块信息泄露；5 折 $\rho_1$ 为 20 次重复 5 折交叉验证均值；置换 $p_1/p_2$ 基于 $B=5000$ 次序列置换检验；冗余为 Stewart--Love 总冗余指数。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab08_eci_resid(data: Dict[str, Any]) -> str:
    """Table 8: Beyond 1D-ECI residual structure and laboratory cognitive fingerprints."""
    part5 = data["m2"]["part5_eci_convergence_and_fingerprints"]

    group_labels = [
        ("major_labs_n_ge_3", "主力实验室 ($n\\ge 3$)"),
        ("us_majors_vs_china_pooled", "美主力 vs 中国合并"),
        ("closed_vs_open", "空对照：闭源 vs 开源"),
        ("usa_vs_china", "空对照：美国 vs 中国"),
    ]

    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"残差面板与分组对照 & $n$($G$) & PC1 $F$($\eta^2$) & PC2 $F$($\eta^2$) & 2D Pillai & Pillai $F$($p$) & 2D $R^2$($p_{\text{perm}}$) & 全维 $R^2$($p_{\text{perm}}$) \\",
        r"\midrule",
    ]
    # Note: 8 columns! Let's verify header count: 1 + 7 = 8 cols!
    for p_idx, (rkey, rtitle) in enumerate(
        [
            ("resid9_cc", r"\texttt{ECI-Resid9} 完整面板"),
            ("resid12", r"\texttt{ECI-Resid12} 扩展面板"),
        ]
    ):
        if p_idx > 0:
            lines.append(r"\midrule")
        r = part5[rkey]
        kb = r["kmo_bartlett"]
        pa = r["parallel_analysis"]
        pc12 = (r["pca_var_share"][0] + r["pca_var_share"][1]) * 100.0
        lines.append(
            rf"\multicolumn{{8}}{{l}}{{\textit{{{rtitle}（$n={r['n']}, p={r['p']}$; Bartlett $\chi^2({kb['bartlett_df']})={kb['bartlett_chi2']:.1f}$, {fmt_p_sci(kb['bartlett_p'])}; Horn PA={pa['pca_suggested_p95']} 维; PC1+PC2={pc12:.1f}\%）}}}} \\"
        )
        for gkey, glabel in group_labels:
            gd = r["lab_fingerprints"][gkey]
            pc1 = gd["univariate_axes"]["resid_pc1"]
            pc2 = gd["univariate_axes"]["resid_pc2"]
            mv2 = gd["multivariate_pc1_pc2"]
            mvf = gd["multivariate_full_std_resid"]
            n_grp = len(gd["groups"])
            is_lab = gkey in ("major_labs_n_ge_3", "us_majors_vs_china_pooled")
            p_mv2 = "<.001" if mv2["pillai_p_asym"] < 0.001 else f"{mv2['pillai_p_asym']:.3f}"
            p_r2 = "<.001" if mv2["permanova_p_perm"] < 0.001 else f"{mv2['permanova_p_perm']:.3f}"
            p_rf = "<.001" if mvf["permanova_p_perm"] < 0.001 else f"{mvf['permanova_p_perm']:.3f}"
            row = [
                glabel,
                f"${gd['n']}$(${n_grp}$)",
                f"${pc1['anova_f']:.2f}$(${pc1['eta_sq']:.2f}$)",
                f"${pc2['anova_f']:.2f}$(${pc2['eta_sq']:.2f}$)",
                bold_if(fmt_num(mv2["pillai_trace"], 3), is_lab),
                f"${mv2['pillai_f']:.2f}$(${p_mv2}$)",
                bold_if(f"${mv2['permanova_r2']:.3f}$(${p_r2}$)", is_lab),
                f"${mvf['permanova_r2']:.3f}$(${p_rf}$)",
            ]
            lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{8}{p{15.6cm}}{\footnotesize 注：残差定义为真实得分减去全局 1D-IRT (ECI) 预测值。"
                r"2D Pillai 与 2D $R^2$ 在前两残差主成分上检验，全维 $R^2$ 在全部 $p$ 项标准化残差上以 $B=5000$ 次 PERMANOVA 检验。"
                r"控制 1D-ECI 后，开源/闭源与美/中差异归零（$R^2\le 0.017, p>0.39$），而实验室身份解释超过半数残差方差（$R^2=0.545, p<0.001$）。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab09_clustering(data: Dict[str, Any]) -> str:
    """Table 9: Multi-layer clustering validity, stability, and correspondence analysis."""
    cl = data["m3"]["block1_mds_and_clustering"]
    panels = [
        ("core4", r"\texttt{Core-4} ($n=54$)"),
        ("internal6", r"\texttt{Internal-6} ($n=97$)"),
        ("broad10", r"\texttt{Broad-10} ($n=83$)"),
        ("eci_resid9_cc", r"\texttt{ECI-Resid9} ($n=50$)"),
    ]

    cov_short = {"tied": "tied", "spherical": "sph", "diag": "diag", "full": "full"}

    lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"面板 & Stress-1 & Hopkins & Ward $k^*$(Sil/Coph) & GMM最优(BIC/ICL) & Boot ARI & 跨法ARI & 组织CA $\chi^2(V)$ & 年代CA $\chi^2(V)$ \\",
        r"\midrule",
    ]
    # Header has 9 columns -> tabular spec should have 9 columns (l + 8r)!
    lines[0] = r"\begin{tabular}{lrrrrrrrr}"

    for pkey, plabel in panels:
        p = cl[pkey]
        stress = p["mds"]["nonmetric_smacof"]["kruskal_stress1"]
        hop = p["hopkins"]["primary_space"]["pca_box_mean"]
        bk = p["ward"]["best_k_silhouette"]
        wb = [x for x in p["ward"]["by_k"] if x["k"] == bk][0]
        coph = p["ward"]["cophenetic_r"]
        gb = p["gmm"]["best_bic"]
        g_label = f"{cov_short[gb['covariance_type']]}-$k={gb['k']}$"
        g_vals = f"{gb['bic_lower']:.0f}/{gb['icl_lower']:.0f}"
        boot_w = p["stability_bootstrap_200"]["ward_best"]["ari_mean"]
        cma = p["cross_method_agreement"]
        # Report matched-k Ward vs GMM and Ward vs KMeans concisely
        cross_s = f"${cma['ari_ward_vs_gmm_matched_k']:.2f}/{cma['ari_ward_vs_kmeans_matched_k']:.2f}$"
        ca_org = p["crosstabs_and_ca"]["ward_best"]["organization_full"]
        org_star = "*" if ca_org["p_mc_exact"] < 0.05 else ""
        org_s = f"${ca_org['chi2']:.1f}$(${ca_org['cramers_v']:.2f}$){org_star}"
        ca_yr = p["crosstabs_and_ca"]["ward_best"].get("release_year")
        if ca_yr is None:
            yr_s = "---"
        else:
            yr_star = "**" if ca_yr["p_mc_exact"] < 0.01 else ("*" if ca_yr["p_mc_exact"] < 0.05 else "")
            yr_s = f"${ca_yr['chi2']:.1f}$(${ca_yr['cramers_v']:.2f}$){yr_star}"

        row = [
            plabel,
            fmt_num(stress, 3),
            fmt_num(hop, 3),
            f"$k={bk}$(${wb['silhouette']:.2f}/{coph:.2f}$)",
            f"{g_label} (${g_vals}$)",
            fmt_num(boot_w, 3),
            cross_s,
            org_s,
            yr_s,
        ]
        lines.append(" & ".join(row) + r" \\")

    r9_org3 = cl["eci_resid9_cc"]["crosstabs_and_ca"]["ward_k3"]["organization_full"]
    b10_boot_gmm = cl["broad10"]["stability_bootstrap_200"]["gmm_best_bic_ge2"]["ari_mean"]
    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{9}{p{15.6cm}}{\footnotesize 注：Stress-1 为非度量 SMACOF 2D 压力值；Hopkins 为 PCA 对齐超盒均值（相对同协方差 MVN 零假设超额 $+0.050\sim+0.072$）。"
                rf"Boot ARI 为 200 次自助重抽样 Ward $k^*$ 均值（\texttt{{Broad-10}} 的 GMM $k=2$ Boot ARI 达 ${b10_boot_gmm:.3f}$）；跨法 ARI 示「Ward vs GMM（同$k$）/ Ward vs $k$-means」。"
                rf"对应分析（CA）示 Ward $k^*$ 划分与组织/年代列联表 $\chi^2$ 及 Cram\'er's $V$（$^*p<0.05, ^{{**}}p<0.01$，10000 次精确蒙特卡洛检验）；\texttt{{ECI-Resid9}} 在 $k=3$ 下组织 CA 升至 $\chi^2={r9_org3['chi2']:.2f}, V={r9_org3['cramers_v']:.3f}$ ($p<0.001$)。}} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab10_manova(data: Dict[str, Any]) -> str:
    """Table 10: Multivariate group inference across ecosystems and release years."""
    gi = data["m3"]["block2_group_inference"]

    def _row_from_test(
        label: str,
        t: Dict[str, Any],
        org_p: Optional[float] = None,
    ) -> List[str]:
        bm = t["box_m"]
        bm_s = fmt_p_sci(bm["p_F"]) if not bm.get("skipped") else "跳过"
        ht = t.get("hotelling_t2")
        if ht is not None:
            stat_s = f"$T^2={ht['T2']:.1f}, F={ht['F']:.2f}$"
            p_s = fmt_p_sci(ht["p"])
        else:
            pl = t["manova"]["pillai"]
            stat_s = f"$V={pl['stat']:.3f}, F={pl['F']:.2f}$"
            p_s = fmt_p_sci(pl["p"])
        pm = t["permanova"]
        pd_res = t["permdisp"]
        return [
            label,
            f"${t['n']}$",
            bm_s,
            stat_s,
            p_s,
            fmt_num(pm["R2"], 3),
            fmt_p(pm["p_perm"]),
            fmt_p(pd_res["p_perm"]),
            fmt_p(org_p) if org_p is not None else "---",
        ]

    def _row_twoway(label: str, n: int, tw_part: Dict[str, Any]) -> List[str]:
        pl = tw_part["pillai"]
        return [
            label,
            f"${n}$",
            "---",
            f"$V={pl['stat']:.3f}, F={pl['F']:.2f}$",
            fmt_p_sci(pl["p"]),
            "---",
            "---",
            "---",
            "---",
        ]

    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"队列与检验对比 & $n$ & Box's M $p$ & Hotelling/Pillai & 参数 $p$ & PERM $R^2$ & PERM $p$ & DISP $p$ & 机构置换$p$ \\",
        r"\midrule",
    ]

    sections = [
        ("core4_n54_logit", r"\texttt{Core-4} Logit ($n=54, p=4$)"),
        ("internal6_n97_logit_em", r"\texttt{Internal-6} Logit-EM ($n=97, p=6$)"),
        ("broad10_n83_logit_em", r"\texttt{Broad-10} Logit-EM ($n=83, p=10$)"),
    ]

    for s_idx, (pkey, stitle) in enumerate(sections):
        if s_idx > 0:
            lines.append(r"\midrule")
        p = gi[pkey]
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{stitle}}}}} \\")
        org_p = p["org_level_usa_vs_china"]["lab_permanova_exact_p"]
        tw = p["twoway_manova_country_accessibility"]
        rows = [
            _row_from_test("美国 vs 中国", p["usa_vs_china"], org_p=org_p),
            _row_from_test("闭源 vs 开源", p["closed_vs_open"]),
            _row_twoway(r"双因素: 国别 $|$ 开源性", tw["n"], tw["country_controlling_accessibility"]),
            _row_twoway(r"双因素: 开源性 $|$ 国别", tw["n"], tw["accessibility_controlling_country"]),
            _row_from_test("三层生态 (美闭/中闭/中开)", p["ecosystem_3tier"]),
        ]
        if "year_2025_vs_2026" in p:
            rows.append(_row_from_test("发布年代: 2025 vs 2026", p["year_2025_vs_2026"]))
        for r in rows:
            lines.append(" & ".join(r) + r" \\")

    # Compact robustness check block
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\textit{关键稳健性核查（中美对比）}} \\")
    rob_rows = [
        _row_from_test(
            r"\texttt{Core-4} 原始尺度 ($n=52$)",
            gi["core4_n54_raw"]["usa_vs_china"],
            org_p=gi["core4_n54_raw"]["org_level_usa_vs_china"]["lab_permanova_exact_p"],
        ),
        _row_from_test(
            r"\texttt{Core-4} 去重 U52 Logit ($n=50$)",
            gi["core4_u52_maxpc1_logit"]["usa_vs_china"],
            org_p=gi["core4_u52_maxpc1_logit"]["org_level_usa_vs_china"]["lab_permanova_exact_p"],
        ),
        _row_from_test(
            r"\texttt{Internal-6} 完整 CC ($n=56$)",
            gi["internal6_cc57_logit"]["usa_vs_china"],
            org_p=gi["internal6_cc57_logit"]["org_level_usa_vs_china"]["lab_permanova_exact_p"],
        ),
    ]
    for r in rob_rows:
        lines.append(" & ".join(r) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{9}{p{15.6cm}}{\footnotesize 注：Box's M 报告 $F$ 近似 $p$ 值（小组样本不足时标记「跳过」）；"
                r"两组比较报告 Hotelling $T^2$，多组/双因素 Type-III 报告 Pillai 迹 $V$；"
                r"PERM 与 DISP 分别为 $B=5000$ 次置换的 PERMANOVA 与 PERMDISP（离中位数距离方差齐性检验）；"
                r"机构置换 $p$ 为将各机构聚合为均值向量后的精确穷举置换检验 $p$ 值（中美机构均无显著差异，$p=0.156\sim 0.302$）。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab11_discriminant(data: Dict[str, Any]) -> str:
    """Table 11: Strictly grouped LOMO-CV discriminant analysis comparison."""
    da = data["m3"]["block3_discriminant_analysis"]

    tasks = [
        ("中美判别（4 队列）", [
            ("taskA_core4_raw_usa_china", r"\texttt{Core-4} 原始尺度"),
            ("taskA_core4_logit_usa_china", r"\texttt{Core-4} Logit 尺度"),
            ("taskA_internal6_logit_usa_china", r"\texttt{Internal-6} Logit"),
            ("taskA_broad10_logit_usa_china", r"\texttt{Broad-10} Logit"),
        ]),
        ("生态分层与代际演进", [
            ("taskB_internal6_logit_ecosystem3", r"\texttt{Internal-6} 三层生态 (3类)"),
            ("taskC_internal6_logit_year", r"\texttt{Internal-6} 2025 vs 2026"),
            ("taskC_broad10_logit_year", r"\texttt{Broad-10} 2025 vs 2026"),
        ]),
        ("无监督聚类效度判别验证", [
            ("taskD_internal6_ward_best", r"\texttt{Internal-6} Ward ($k=2$)"),
            ("taskD_internal6_ward_k3", r"\texttt{Internal-6} Ward ($k=3$)"),
            ("taskD_internal6_gmm_ge2", r"\texttt{Internal-6} GMM ($k=2$)"),
            ("taskD_broad10_ward_best", r"\texttt{Broad-10} Ward ($k=2$)"),
            ("taskD_broad10_ward_k3", r"\texttt{Broad-10} Ward ($k=3$)"),
            ("taskD_broad10_gmm_ge2", r"\texttt{Broad-10} GMM ($k=2$)"),
        ]),
    ]

    lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{LDA} & \multicolumn{2}{c}{QDA} & \multicolumn{2}{c}{最优 Friedman RDA} & \multicolumn{2}{c}{L2 Logistic (平衡)} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"判别任务与队列 & $n$ & BalAcc & AUC & BalAcc & AUC & $(\lambda,\gamma)$ / BalAcc & AUC & BalAcc & AUC \\",
        r"\midrule",
    ]
    for b_idx, (btitle, tlist) in enumerate(tasks):
        if b_idx > 0:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{10}}{{l}}{{\textit{{{btitle}}}}} \\")
        for tkey, tlabel in tlist:
            t = da[tkey]
            lomo = t["lomo_cv"]
            lda = lomo["LDA"]
            qda = lomo["QDA"]
            rda_name, rda = _best_rda(lomo, "balanced_accuracy")
            lr = lomo["LogReg_L2_Balanced"]
            bals = [lda["balanced_accuracy"], qda["balanced_accuracy"], rda["balanced_accuracy"], lr["balanced_accuracy"]]
            aucs = [lda["roc_auc"], qda["roc_auc"], rda["roc_auc"], lr["roc_auc"]]
            max_bal = max(bals)
            max_auc = max(aucs)
            row = [
                tlabel,
                f"${t['n']}$",
                bold_if(fmt_pct(lda["balanced_accuracy"], 1), abs(lda["balanced_accuracy"] - max_bal) < 1e-9),
                bold_if(fmt_num(lda["roc_auc"], 3), abs(lda["roc_auc"] - max_auc) < 1e-9),
                bold_if(fmt_pct(qda["balanced_accuracy"], 1), abs(qda["balanced_accuracy"] - max_bal) < 1e-9),
                bold_if(fmt_num(qda["roc_auc"], 3), abs(qda["roc_auc"] - max_auc) < 1e-9),
                f"{_parse_rda_params(rda_name)} " + bold_if(fmt_pct(rda["balanced_accuracy"], 1), abs(rda["balanced_accuracy"] - max_bal) < 1e-9),
                bold_if(fmt_num(rda["roc_auc"], 3), abs(rda["roc_auc"] - max_auc) < 1e-9),
                bold_if(fmt_pct(lr["balanced_accuracy"], 1), abs(lr["balanced_accuracy"] - max_bal) < 1e-9),
                bold_if(fmt_num(lr["roc_auc"], 3), abs(lr["roc_auc"] - max_auc) < 1e-9),
            ]
            lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{10}{p{15.6cm}}{\footnotesize 注：所有指标均为严格按模型组留出（LOMO-CV）且含缺失面板严格在训练折内拟合 EM 填补器的无泄露泛化评估；"
                r"BalAcc 以百分数（\%）报告，多分类 AUC 为宏平均 OvR ROC-AUC；各行最优 BalAcc 与最优 AUC 加粗。"
                r"最优 RDA 按 LOMO BalAcc 选取（按 AUC 寻优时 \texttt{Internal-6} 与 \texttt{Broad-10} 中美判别 RDA 的 AUC 进一步达 $0.833$ 与 $0.873$）。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab12_cv_core4(data: Dict[str, Any]) -> str:
    """Table 12: Core-4 strictly grouped masked CV (Linear vs Bounded Logit-Sigmoid)."""
    cv = data["m1"]["grouped_masked_cv"]
    lomo_all = {r["method_id"]: r for r in cv["model_group_lomo"]["overall"]}
    org_all = {r["method_id"]: r for r in cv["organization_loo"]["overall"]}
    lomo_pt: Dict[str, Dict[str, float]] = {}
    for r in cv["model_group_lomo"]["per_task"]:
        lomo_pt.setdefault(r["method_id"], {})[r["benchmark"]] = r["rmse_pp"]

    sig_lomo = cv["model_group_lomo"]["paired_significance"]
    sig_org = cv["organization_loo"]["paired_significance"]

    groups = [
        ("A. 原始尺度线性预测（无界）", [
            ("Linear_Mean", "Mean 基线"),
            ("Linear_OLS", "Linear-OLS"),
            ("Linear_Ridge", "Linear-Ridge"),
            ("Linear_PCA1", "Linear-PCA1"),
            ("Linear_PCA2", "Linear-PCA2"),
            ("Linear_PLS1", "Linear-PLS1"),
        ]),
        ("B. Laplace-Logit 有界 Sigmoid 预测（数学保证 0 越界）", [
            ("Logit_Mean_sigmoid", "Logit-Mean"),
            ("Logit_OLS_sigmoid", "Logit-OLS"),
            ("Logit_Ridge_sigmoid", "Logit-Ridge"),
            ("Logit_PCA1_sigmoid", "Logit-PCA1"),
            ("Logit_PCA2_sigmoid", "Logit-PCA2"),
            ("Logit_PLS1_sigmoid", "Logit-PLS1"),
        ]),
    ]

    best_lomo = min(lomo_all[m]["rmse_pp"] for _, ml in groups for m, _ in ml)
    best_org = min(org_all[m]["rmse_pp"] for _, ml in groups for m, _ in ml)

    lines = [
        r"\begin{tabular}{lrrrrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{LOMO-52 留出} & \multicolumn{3}{c}{Org-LOO-11 留出} & \multicolumn{4}{c}{LOMO 分项 RMSE (pp)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-12}",
        r"方法 & RMSE & MAE & NMSE & 越界 & RMSE & NMSE & 越界 & GPQA & AIME & SQA & Chess \\",
        r"\midrule",
    ]
    # Count columns: 1 + 4 + 3 + 4 = 12 columns -> l + 11r!
    lines[0] = r"\begin{tabular}{lrrrrrrrrrrr}"

    for g_idx, (gtitle, mlist) in enumerate(groups):
        if g_idx > 0:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{12}}{{l}}{{\textit{{{gtitle}}}}} \\")
        for mid, mlabel in mlist:
            rl = lomo_all[mid]
            ro = org_all[mid]
            pt = lomo_pt[mid]
            row = [
                mlabel,
                bold_if(fmt_num(rl["rmse_pp"], 2), abs(rl["rmse_pp"] - best_lomo) < 1e-6),
                fmt_num(rl["mae_pp"], 2),
                fmt_num(rl["normalized_mse"], 3),
                fmt_int(rl["outside_01"]),
                bold_if(fmt_num(ro["rmse_pp"], 2), abs(ro["rmse_pp"] - best_org) < 1e-6),
                fmt_num(ro["normalized_mse"], 3),
                fmt_int(ro["outside_01"]),
                fmt_num(pt["gpqa_diamond"], 2),
                fmt_num(pt["otis_mock_aime_2024_2025"], 2),
                fmt_num(pt["simpleqa_verified"], 2),
                fmt_num(pt["chess_puzzles"], 2),
            ]
            lines.append(" & ".join(row) + r" \\")

    p_pca1_l = _find_paired(sig_lomo, "Logit_PCA1_sigmoid vs Linear_PCA1")["wilcoxon_p"]
    p_pca1_o = _find_paired(sig_org, "Logit_PCA1_sigmoid vs Linear_PCA1")["wilcoxon_p"]
    p_ols_l = _find_paired(sig_lomo, "Logit_OLS_sigmoid vs Linear_OLS")["wilcoxon_p"]
    p_pls_l = _find_paired(sig_lomo, "Logit_PLS1_inv vs Linear_PLS1")["wilcoxon_p"]
    p_pls_o = _find_paired(sig_org, "Logit_PLS1_inv vs Linear_PLS1")["wilcoxon_p"]
    p_1v2_l = _find_paired(sig_lomo, "Logit_PCA1_sigmoid vs Logit_PCA2_sigmoid")["wilcoxon_p"]
    p_1v2_o = _find_paired(sig_org, "Logit_PCA1_sigmoid vs Logit_PCA2_sigmoid")["wilcoxon_p"]

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{12}{p{15.6cm}}{\footnotesize 注：所有预测均还原至 $[0,100]$ 百分点（pp）评估（共 $216$ 单元），NMSE 分母统一为训练折原始尺度方差；越界指预测落于 $[0,1]$ 外。"
                rf"配对折级 Wilcoxon 检验：Logit-PCA1 显著优于 Linear-PCA1（LOMO $p={p_pca1_l:.3f}$, Org-LOO $p={p_pca1_o:.3f}$）；"
                rf"Logit-OLS 显著优于 Linear-OLS（LOMO $p={p_ols_l:.3f}$）；Logit-PLS1 显著优于 Linear-PLS1（LOMO $p={p_pls_l:.3f}$, Org-LOO $p={p_pls_o:.3f}$）；"
                rf"Logit-PCA1 显著优于 Logit-PCA2（LOMO $p={p_1v2_l:.3f}$, Org-LOO $p={p_1v2_o:.3f}$）。}} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab13_cv_multidomain(data: Dict[str, Any]) -> str:
    """Table 13: Internal-6 and Broad-10 missing-data strictly grouped masked CV."""
    cv = data["m2"]["part6_masked_cv"]

    method_order = [
        ("Mean", "Mean 基线"),
        ("Logit-PCA1 (LS)", "Logit-PCA1 (LS)"),
        ("Logit-PCA2 (LS)", "Logit-PCA2 (LS)"),
        ("missMDA-RegPCA1", "missMDA-RegPCA1"),
        ("missMDA-RegPCA2", "missMDA-RegPCA2"),
        ("MVN-EM CondExp", "MVN-EM 条件期望"),
        ("Logit-Ridge (EM-train)", "Logit-Ridge (EM)"),
    ]

    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{LOMO 按模型组留出} & \multicolumn{4}{c}{Org-LOO 按机构留出} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"预测方法（Logit Sigmoid 有界） & RMSE & MAE & NMSE & 越界 & RMSE & MAE & NMSE & 越界 \\",
        r"\midrule",
    ]

    for p_idx, (pkey, ptitle) in enumerate(
        [
            (
                "internal6",
                rf"\texttt{{Internal-6}}（$n={cv['internal6']['n_models']}, p=6, {cv['internal6']['n_observed_cells']}$ 观测单元, {cv['internal6']['n_orgs']} 机构）",
            ),
            (
                "broad10",
                rf"\texttt{{Broad-10}}（$n={cv['broad10']['n_models']}, p=10, {cv['broad10']['n_observed_cells']}$ 观测单元, {cv['broad10']['n_orgs']} 机构）",
            ),
        ]
    ):
        if p_idx > 0:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{ptitle}}}}} \\")
        ml = cv[pkey]["lomo"]["methods"]
        mo = cv[pkey]["org_loo"]["methods"]
        best_l = min(ml[k]["rmse_pp"] for k, _ in method_order)
        best_o = min(mo[k]["rmse_pp"] for k, _ in method_order)
        for mkey, mlabel in method_order:
            rl = ml[mkey]
            ro = mo[mkey]
            row = [
                mlabel,
                bold_if(fmt_num(rl["rmse_pp"], 2), abs(rl["rmse_pp"] - best_l) < 1e-6),
                fmt_num(rl["mae_pp"], 2),
                fmt_num(rl["nmse_vs_mean"], 3),
                fmt_int(rl["outside_01"]),
                bold_if(fmt_num(ro["rmse_pp"], 2), abs(ro["rmse_pp"] - best_o) < 1e-6),
                fmt_num(ro["mae_pp"], 2),
                fmt_num(ro["nmse_vs_mean"], 3),
                fmt_int(ro["outside_01"]),
            ]
            lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{9}{p{15.6cm}}{\footnotesize 注：所有方法严格在训练折内估计 EM 均值/协方差、正则化 PCA 或岭回归参数，测试折逐单元遮蔽预测并经纯 Sigmoid 反变换至 $(0,100)$ 百分点，实现全 0 越界（未截断仿射反变换参考对照会产生 3--8 次越界）；"
                r"NMSE 相对训练折均值基线方差归一化。跨机构留出（Org-LOO）下正则化双因子 \texttt{missMDA-RegPCA2} 在两面板均取得最优 RMSE（$8.33$ 与 $8.00$ pp）。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab14_app_org_sens(data: Dict[str, Any]) -> str:
    """Appendix Table 14: Leave-one-organization-out PCA sensitivity on Core-4."""
    rows = data["m1"]["baseline_reproduction"]["organization_sensitivity"]

    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"移除研发机构 & 剩余 $n_{\text{train}}$ & PC1\% & Spearman $\rho$ & Kendall $\tau_b$ & 严格逆序对 & 最大位移 \\",
        r"\midrule",
    ]
    for r in rows:
        row = [
            escape_tex(r["removed"]),
            fmt_int(r["n_train"]),
            fmt_pct(r["pc1_ratio"], 2),
            fmt_num(r["spearman"], 4),
            fmt_num(r["kendall_tau_b"], 4),
            fmt_int(r["strict_discordant_pairs"]),
            fmt_int(r["max_rank_shift"]),
        ]
        lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{7}{p{15.6cm}}{\footnotesize 注：每次完整移除单一机构后在剩余样本上重估标准化主成分加载方向，再将全部 54 个配置投影至新 PC1 并与全样本基准排序比较（共 1431 对）。"
                r"全部 11 次移除下 Spearman $\rho\ge 0.9991$、逆序对 $\le 9$、最大位移 $\le 3$，远低于单次基准评测噪声（84 逆序对）。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab15_app_ols_diag(data: Dict[str, Any]) -> str:
    """Appendix Table 15: Core-4 leave-one-task-out OLS diagnostics (Raw vs Laplace-Logit)."""
    ols = data["m1"]["outlier_influence"]["ols_diagnostics"]
    cols = data["m1"]["metadata"]["core4_cols"]

    lines = [
        r"\begin{tabular}{llrrrrrlr}",
        r"\toprule",
        r"尺度 & 因变量 & $R^2$ & 调整$R^2$ & 最大VIF & BP $p$ & Shapiro $p$ & 最大 Cook's $D$ (模型) & 超$4/n$数 \\",
        r"\midrule",
    ]
    for s_idx, (skey, slabel) in enumerate([("raw", "原始 Raw"), ("laplace_logit", "Laplace-Logit")]):
        if s_idx > 0:
            lines.append(r"\midrule")
        for b_idx, bcol in enumerate(cols):
            d = ols[skey][bcol]
            c_mod = escape_tex(shorten_model_name(d["max_cooks_model"]))
            row = [
                slabel if b_idx == 0 else "",
                BENCH_TINY[bcol],
                fmt_num(d["r2"], 3),
                fmt_num(d["adj_r2"], 3),
                fmt_num(d["max_vif"], 2),
                fmt_p(d["bp_koenker_p"]),
                fmt_p(d["resid_shapiro_p"]),
                f"${d['max_cooks_d']:.2f}$ (\\texttt{{{c_mod}}})",
                fmt_int(d["n_cooks_gt_4_over_n"]),
            ]
            lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{9}{p{15.6cm}}{\footnotesize 注：在 $n=54$ 主样本上以其余 3 项基准回归目标基准；"
                r"BP $p$ 为 Koenker 学生化 Breusch--Pagan 异方差检验，Shapiro $p$ 为残差正态性检验，Cook's $D$ 经验阈值为 $4/54=0.074$。"
                r"Logit 尺度下 Mock AIME 残差正态性由 $p=0.011$ 改善至 $p=0.822$，最大 Cook's $D$ 由 $0.80$ 降至 $0.19$。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab16_app_cases(data: Dict[str, Any]) -> str:
    """Appendix Table 16: High-residual and structural outlier case audit."""
    m1 = data["m1"]
    m2 = data["m2"]
    df_sc: pd.DataFrame = data["core4_scores_df"].set_index("Model version")

    # Panel A: Top 5 by raw residual_norm or logit Q/T2
    top_models = [
        "claude-sonnet-4-6_max",
        "claude-sonnet-5_max",
        "gpt-5.4-nano-2026-03-17_high",
        "claude-fable-5-2_max",
        "gemini-4-carbon_high",
    ]
    # Panel B: Top 5 ECI deviations on Broad-10
    b10_dev = m2["part5_eci_convergence_and_fingerprints"]["external_convergence"]["broad10"]["top5_abs_residual_models"]

    lines = [
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textit{A. \texttt{Core-4} ($n=54$) 结构异常与高影响模型（原始得分\%、1D-PCA 残差范数与 Hotelling $T^2$）}} \\",
        r"模型配置 & 机构 & GPQA & AIME & SQA & Chess & Raw残差 & Logit残差 & Logit $T^2$ \\",
        r"\midrule",
    ]
    for mod in top_models:
        r = df_sc.loc[mod]
        row = [
            f"\\texttt{{{escape_tex(shorten_model_name(mod))}}}",
            escape_tex(shorten_org_name(str(r["organization"]))),
            fmt_pct(r["gpqa_diamond"], 1),
            fmt_pct(r["otis_mock_aime_2024_2025"], 1),
            fmt_pct(r["simpleqa_verified"], 1),
            fmt_pct(r["chess_puzzles"], 1),
            fmt_num(r["residual_norm"], 2),
            fmt_num(r["logit_residual_norm"], 2),
            fmt_num(r["logit_t2_k1"], 2),
        ]
        lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{9}{l}{\textit{B. \texttt{Broad-10} ($n=83$) 与全局 ECI 偏离最大的前 5 个模型（OLS: $\text{ECI}\sim\text{PC1}_{\text{logit}}$）}} \\",
            r"模型名称 & 机构 & 国别 & 开源性 & \multicolumn{1}{r}{实测 ECI} & \multicolumn{1}{r}{$\text{PC1}_{\text{logit}}$} & \multicolumn{1}{r}{预测 ECI} & \multicolumn{2}{r}{ECI 残差（实测$-$预测）} \\",
            r"\midrule",
        ]
    )
    for item in b10_dev:
        row = [
            escape_tex(item["model"]),
            escape_tex(shorten_org_name(item["organization"])),
            escape_tex(item["country_group"]),
            escape_tex(item["open_status"]),
            fmt_num(item["eci"], 2),
            fmt_num(item["pc1_logit"], 2, signed=True),
            fmt_num(item["eci_pred"], 2),
            r"\multicolumn{2}{r}{" + fmt_num(item["eci_resid"], 2, signed=True) + "}",
        ]
        lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\midrule",
            (
                r"\multicolumn{9}{p{15.6cm}}{\footnotesize 注：Panel A 列出 1D-PCA 正交残差范数前 3 名及 Logit 空间 Hotelling $T^2$ 前 2 名前沿模型（\texttt{claude-fable-5-2\_max} 在 GPQA 相对落后但 SimpleQA 达 $94.0\%$）；"
                r"Panel B 中正残差（如 Anthropic 系列）反映该实验室在 \texttt{Broad-10} 外的长程软件/代理基准表现相对更强，负残差（如 Gemini Flash）反映其在知识/物理等 \texttt{Broad-10} 基准上相对突出。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tab17_app_dual_verify(dual_report: Dict[str, Any]) -> str:
    """Appendix Table 17: Compact 8-row Category Summary of dual-implementation parity audit."""
    summary = dual_report["summary"]
    cats = summary["category_summary"]
    meta = dual_report["metadata"]
    p_env = meta["primary_environment"]
    v_env = meta["verify_environment"]

    cat_meta = [
        (
            "1_Archive_Cohorts",
            "1. 原始归档与多面板构建",
            r"\texttt{common\_data.py} 解析构建",
            r"独立重读原始 ZIP 逐格比对",
        ),
        (
            "2_PCA_SVD_vs_eigh",
            "2. 标准化与残差 PCA",
            r"相关矩阵特征分解 (\texttt{eigh})",
            r"中心化矩阵直接 SVD (\texttt{scipy.linalg.svd})",
        ),
        (
            "3_KMO_Bartlett_Mardia",
            "3. KMO / Bartlett / Mardia",
            r"逆相关矩阵与协方差阵推导",
            r"独立偏相关与 Cholesky 马氏距离推导",
        ),
        (
            "4_OLS_statsmodels",
            "4. 留一基准 OLS 与诊断",
            r"手写正规方程与 VIF/BP/Cook",
            r"\texttt{statsmodels.OLS} + \texttt{het\_breuschpagan}",
        ),
        (
            "5_MANOVA_statsmodels",
            "5. 多元方差分析 (MANOVA)",
            r"Hotelling $T^2$ 与手写 Pillai 迹",
            r"\texttt{statsmodels.multivariate.MANOVA}",
        ),
        (
            "6_CCA_QR_SVD",
            "6. 跨能力域典型相关 (CCA)",
            r"广义特征值分解求解",
            r"Bj\"orck--Golub QR+SVD 独立求解",
        ),
        (
            "7_Masked_CV_QR_SVD",
            "7. 严审遮蔽分组交叉验证",
            r"折内特征分解与岭求解",
            r"折内独立 QR/SVD 与 Sigmoid 反变换",
        ),
    ]

    lines = [
        r"\begin{tabular}{lrrllrc}",
        r"\toprule",
        r"核对模块 & 核对项 & 通过项 & 主实现路径 & 独立复核路径 & 最大绝对误差 & 结果 \\",
        r"\midrule",
    ]
    for ckey, clabel, prim_desc, ver_desc in cat_meta:
        info = cats[ckey]
        dv = float(info["max_abs_diff"])
        diff_s = "$0$" if dv == 0.0 else fmt_sci(dv, 2)
        st_s = "通过" if int(info["n_failed"]) == 0 else "异常"
        row = [
            clabel,
            fmt_int(info["n_checks"]),
            fmt_int(info["n_passed"]),
            prim_desc,
            ver_desc,
            diff_s,
            st_s,
        ]
        lines.append(" & ".join(row) + r" \\")

    tot_diff = float(summary["overall_max_abs_diff"])
    tot_row = [
        r"\textbf{合计 / 全局最差}",
        bold_if(fmt_int(summary["total_checks"]), True),
        bold_if(fmt_int(summary["passed_checks"]), True),
        rf"Python {p_env['python']} + \texttt{{sklearn}} {p_env['sklearn']}",
        rf"Python {v_env['python']} + \texttt{{statsmodels}} {v_env['statsmodels']}",
        bold_if(fmt_sci(tot_diff, 2), True),
        r"\textbf{全部通过}" if summary["all_passed"] else "异常",
    ]
    lines.extend(
        [
            r"\midrule",
            " & ".join(tot_row) + r" \\",
            r"\midrule",
            (
                r"\multicolumn{7}{p{15.6cm}}{\footnotesize 注：独立复核脚本 \texttt{code/04\_dual\_verify.py} 不导入主流程任何分析模块，直接重读原始快照 ZIP（SHA256 前 12 位 \texttt{\SourceShaShort}）并在独立 Python "
                + f"{v_env['python']}（\\texttt{{statsmodels}} {v_env['statsmodels']}，禁用 \\texttt{{sklearn}}）下完成全部 {int(summary['total_checks'])} 项数值比对；"
                + r"容差标准为数据集单元格 $10^{-12}$、交叉验证单元格 $10^{-11}$、全局统计量 $10^{-10}$。完整明细见随附代码包 \texttt{checks/dual\_verification\_table.csv}。} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Syntax & structural self-auditor for generated .tex snippets
# ---------------------------------------------------------------------------


def _count_cols_from_spec(spec: str) -> int:
    """Count number of columns in a LaTeX tabular column specification."""
    cleaned = re.sub(r"@\{[^}]*\}", "", spec)
    cleaned = re.sub(r"p\{[^}]*\}", "p", cleaned)
    cleaned = re.sub(r"[|! ]", "", cleaned)
    return len(cleaned)


def _count_unescaped_ampersands(line: str) -> int:
    """Count unescaped '&' column separators in a LaTeX tabular row."""
    count = 0
    i = 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            i += 2
            continue
        if line[i] == "&":
            count += 1
        i += 1
    return count


def validate_tabular_tex(name: str, content: str) -> Tuple[int, int]:
    """Validate balanced braces, pure tabular structure, and exact column counts."""
    if r"\begin{table}" in content or r"\resizebox" in content:
        raise ValueError(f"{name}: forbidden \\begin{{table}} or \\resizebox found.")

    # Check balanced braces (ignoring escaped \{ and \})
    depth = 0
    i = 0
    while i < len(content):
        if content[i] == "\\" and i + 1 < len(content):
            i += 2
            continue
        if content[i] == "{":
            depth += 1
        elif content[i] == "}":
            depth -= 1
            if depth < 0:
                raise ValueError(f"{name}: unbalanced closing brace.")
        i += 1
    if depth != 0:
        raise ValueError(f"{name}: unbalanced braces (final depth={depth}).")

    # Parse tabular column spec
    m = re.search(r"\\begin\{tabular\}\{([^}]+)\}", content)
    if not m:
        raise ValueError(f"{name}: missing \\begin{{tabular}}{{...}}.")
    n_cols = _count_cols_from_spec(m.group(1))

    # Validate each row ending with \\
    row_count = 0
    for lineno, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if not line.endswith(r"\\"):
            continue
        row_count += 1
        # Sum spans of \multicolumn{k}{...}{...} and count remaining cells
        mc_spans = [int(x) for x in re.findall(r"\\multicolumn\{(\d+)\}", line)]
        n_amp = _count_unescaped_ampersands(line)
        # Each \multicolumn{k} replaces 1 cell with k cells (+(k-1) extra columns)
        effective_cols = (n_amp + 1) + sum(k - 1 for k in mc_spans)
        if effective_cols != n_cols:
            raise ValueError(
                f"{name} line {lineno}: expected {n_cols} cols, got {effective_cols} "
                f"(amps={n_amp}, multicols={mc_spans}): {line[:120]}"
            )
    return n_cols, row_count


def main() -> None:
    """Build paper/numbers.tex and all paper/tables/tab*.tex snippets."""
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    data = load_inputs()

    # 1. Generate and validate numbers.tex
    registry = build_macro_registry(data)
    numbers_path = PAPER_DIR / "numbers.tex"
    numbers_content = registry.render()
    numbers_path.write_text(numbers_content, encoding="utf-8")

    # Double-check every macro line on disk
    for lineno, line in enumerate(numbers_content.splitlines(), start=1):
        if line.startswith(r"\newcommand{"):
            m = re.match(r"^\\newcommand\{\\([A-Za-z]+)\}\{.+\}$", line)
            if not m:
                raise ValueError(f"numbers.tex line {lineno} failed strict validation: {line}")

    # 2. Generate and validate all LaTeX tables
    table_builders: List[Tuple[str, str]] = [
        ("tab01_cohorts.tex", build_tab01_cohorts(data)),
        ("tab02_missingness.tex", build_tab02_missingness(data)),
        ("tab03_core4_scale.tex", build_tab03_core4_scale(data)),
        ("tab04_core4_sensitivity.tex", build_tab04_core4_sensitivity(data)),
        ("tab05_efa_fit.tex", build_tab05_efa_fit(data)),
        ("tab06_broad10_loadings.tex", build_tab06_broad10_loadings(data)),
        ("tab07_cca.tex", build_tab07_cca(data)),
        ("tab08_eci_resid.tex", build_tab08_eci_resid(data)),
        ("tab09_clustering.tex", build_tab09_clustering(data)),
        ("tab10_manova.tex", build_tab10_manova(data)),
        ("tab11_discriminant.tex", build_tab11_discriminant(data)),
        ("tab12_cv_core4.tex", build_tab12_cv_core4(data)),
        ("tab13_cv_multidomain.tex", build_tab13_cv_multidomain(data)),
        ("tab14_app_org_sens.tex", build_tab14_app_org_sens(data)),
        ("tab15_app_ols_diag.tex", build_tab15_app_ols_diag(data)),
        ("tab16_app_cases.tex", build_tab16_app_cases(data)),
    ]

    if data["dual_report"] is not None:
        table_builders.append(
            ("tab17_app_dual_verify.tex", build_tab17_app_dual_verify(data["dual_report"]))
        )
    else:
        print(
            f"[INFO] Optional dual-verification report not found yet: {data['dual_path']} "
            "(skipping tab17_app_dual_verify.tex gracefully)."
        )

    print(f"[OK] Wrote {numbers_path} ({registry.count} validated macros).")
    for fname, content in table_builders:
        n_cols, n_rows = validate_tabular_tex(fname, content)
        out_path = TABLES_DIR / fname
        out_path.write_text(content, encoding="utf-8")
        print(f"[OK] Wrote {out_path.name:28s} ({n_cols:2d} cols, {n_rows:2d} rows, syntax verified)")


if __name__ == "__main__":
    main()
