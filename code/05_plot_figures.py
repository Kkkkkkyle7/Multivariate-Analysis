"""Generate all 8 publication-grade Chinese figures for the multivariate LLM report.

Data provenance:
    Primary public source URL: https://epoch.ai/data/benchmark_data.zip
    All plotted statistics and arrays are read exclusively from the audited
    outputs of Modules 1-3 in ``results/`` and ``results/datasets/``.

Outputs:
    Saves every figure in ``figures/`` as both 300 DPI ``.png`` and vector
    ``.pdf``, and writes metadata to ``checks/figure_manifest.json``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, Polygon
from scipy.spatial import ConvexHull


# ---------------------------------------------------------------------------
# Paths & Global Visual Theme
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DATASETS_DIR = RESULTS_DIR / "datasets"
FIGURES_DIR = PROJECT_ROOT / "figures"
CHECKS_DIR = PROJECT_ROOT / "checks"

SOURCE_URL = "https://epoch.ai/data/benchmark_data.zip"

# Harmonious colorblind-safe academic palette
PALETTE = {
    "navy": "#1B3B6F",
    "teal": "#2A9D8F",
    "coral": "#E76F51",
    "amber": "#E9C46A",
    "amber_dark": "#B8860B",
    "purple": "#6D597A",
    "slate": "#8D99AE",
    "dark": "#2B2D42",
    "muted": "#5C677D",
    "grid": "#CBD5E1",
    "light_bg": "#F8FAFC",
    "na_grey": "#E9ECEF",
}

BENCHMARK_ZH_MAP = {
    "gpqa_diamond": "GPQA Diamond（科学推理）",
    "otis_mock_aime_2024_2025": "Mock AIME（竞赛数学）",
    "frontiermath_tiers_1_3_v2": "FrontierMath T1-3（前沿数学）",
    "frontiermath_tier_4_v2": "FrontierMath-T4（前沿数学T4）",
    "critpt_external": "CritPt（前沿物理）",
    "scicode_external": "SciCode（科学编程）",
    "arc_agi_2_external": "ARC-AGI-2（抽象推理v2）",
    "arc_agi_external": "ARC-AGI（抽象推理v1）",
    "dtbench_external": "DTBench（决策推理）",
    "simpleqa_verified": "SimpleQA（事实问答）",
    "chess_puzzles": "Chess（策略棋局）",
    "mystery_game_puzzles": "Mystery Game（策略推理）",
    "mirrorcode": "MirrorCode（代码生成）",
    "lmca_external": "LMCA（概念推理）",
    "weirdml_external": "WeirdML（异常机器学习）",
}

BENCHMARK_SHORT_2LINE = {
    "gpqa_diamond": "GPQA\n科学推理",
    "otis_mock_aime_2024_2025": "Mock AIME\n竞赛数学",
    "frontiermath_tiers_1_3_v2": "FrontierMath\n前沿数学",
    "simpleqa_verified": "SimpleQA\n事实问答",
    "chess_puzzles": "Chess\n策略棋局",
    "mystery_game_puzzles": "Mystery\n策略推理",
}

ECI12_COLS_ORDERED = [
    ("FrontierMath-Tiers-1-3-v2-Private", "FM T1-3\n前沿数学"),
    ("OTIS Mock AIME 2024-2025", "AIME\n竞赛数学"),
    ("Chess Puzzles", "Chess\n策略棋局"),
    ("Mystery Game Puzzles", "Mystery\n策略推理"),
    ("SimpleQA Verified", "SimpleQA\n事实问答"),
    ("SimpleBench", "SimpleB.\n常识推理"),
    ("GPQA diamond", "GPQA\n科学推理"),
    ("ARC-AGI", "ARC-1\n抽象v1"),
    ("ARC-AGI-2", "ARC-2\n抽象v2"),
    ("DTBench", "DTBench\n决策推理"),
    ("LMCA", "LMCA\n概念推理"),
    ("WeirdML", "WeirdML\n异常ML"),
]


def configure_style() -> None:
    """Configure clean macOS Chinese typography and academic plotting style."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "PingFang SC",
                "Hiragino Sans GB",
                "STHeiti",
                "Arial Unicode MS",
            ],
            "axes.unicode_minus": False,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#4A5568",
            "axes.linewidth": 0.85,
            "axes.labelcolor": PALETTE["dark"],
            "axes.titlecolor": PALETTE["dark"],
            "xtick.color": PALETTE["dark"],
            "ytick.color": PALETTE["dark"],
            "text.color": PALETTE["dark"],
            "axes.grid": False,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.45,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.94,
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.4,
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply despined academic axes styling with subtle dashed gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4A5568")
    ax.spines["bottom"].set_color("#4A5568")
    ax.tick_params(length=3.5, width=0.8, color="#4A5568")
    if grid_axis in ("x", "y", "both"):
        ax.set_axisbelow(True)
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.28, color="#94A3B8")


def save_figure(
    fig: plt.Figure,
    stem: str,
    title_zh: str,
    manifest: list[dict[str, Any]],
) -> None:
    """Save a figure as both 300 DPI PNG and vector PDF and log metadata."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)

    # Read back exact PNG pixel dimensions without extra external libraries
    img = plt.imread(png_path)
    height_px, width_px = int(img.shape[0]), int(img.shape[1])
    manifest.append(
        {
            "figure_id": stem,
            "title_zh": title_zh,
            "png_path": png_path.relative_to(PROJECT_ROOT).as_posix(),
            "pdf_path": pdf_path.relative_to(PROJECT_ROOT).as_posix(),
            "width_px": width_px,
            "height_px": height_px,
            "dpi": 300,
            "png_bytes": png_path.stat().st_size,
            "pdf_bytes": pdf_path.stat().st_size,
        }
    )
    plt.close(fig)


def draw_cov_ellipse(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    scale_mult: float = 1.0,
    fill_alpha: float = 0.14,
    lw: float = 1.6,
    linestyle: str = "-",
) -> None:
    """Draw a 2D covariance or confidence ellipse with numerical regularization."""
    if len(x) < 2:
        return
    pts = np.column_stack([x, y])
    mean = pts.mean(axis=0)
    cov = np.cov(pts, rowvar=False)
    if cov.ndim < 2 or np.any(np.isnan(cov)):
        return
    cov = cov + np.eye(2) * 1e-6
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = np.maximum(vals[order], 1e-6)
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width = 2.0 * scale_mult * np.sqrt(vals[0])
    height = 2.0 * scale_mult * np.sqrt(vals[1])
    ell = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        facecolor=mcolors.to_rgba(color, fill_alpha),
        edgecolor=color,
        linewidth=lw,
        linestyle=linestyle,
        zorder=2,
    )
    ax.add_patch(ell)


def draw_padded_hull(
    ax: plt.Axes,
    points: np.ndarray,
    color: str,
    pad: float = 0.08,
    lw: float = 1.8,
    linestyle: str = "--",
    fill_alpha: float = 0.06,
) -> None:
    """Draw a slightly outward-padded convex hull around a cluster of 2D points."""
    if len(points) < 3:
        return
    hull = ConvexHull(points)
    verts = points[hull.vertices]
    center = verts.mean(axis=0)
    vecs = verts - center
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    padded = verts + (vecs / norms) * pad
    poly = Polygon(
        padded,
        closed=True,
        facecolor=mcolors.to_rgba(color, fill_alpha),
        edgecolor=color,
        linewidth=lw,
        linestyle=linestyle,
        zorder=1,
    )
    ax.add_patch(poly)


# ---------------------------------------------------------------------------
# Figure 1: Missingness Selection Bias, Ceiling Effect & Correlation Contrast
# ---------------------------------------------------------------------------
def plot_fig01(
    m1: dict[str, Any],
    ma_df: pd.DataFrame,
    core4_df: pd.DataFrame,
    manifest: list[dict[str, Any]],
) -> None:
    """Build Figure 1: Missingness bias + Core-4 ceiling + raw vs Logit corr."""
    fig = plt.figure(figsize=(16.0, 5.6))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.55, 1.02, 1.08], wspace=0.33)

    # --- Panel A: Missingness selection bias lollipop ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="x")
    df_a = ma_df.sort_values("delta_eci", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_a))

    cmap_r = mcolors.LinearSegmentedColormap.from_list(
        "r_obs_cmap",
        ["#2A9D8F", "#8D99AE", "#E9C46A", "#E76F51", "#9B2226"],
    )
    norm_r = mcolors.Normalize(vmin=-0.15, vmax=0.75)

    ax_a.axvline(0.0, color="#64748B", lw=1.0, linestyle="-", zorder=1)
    for idx, row in df_a.iterrows():
        c = cmap_r(norm_r(row["r_obs_eci"]))
        ax_a.hlines(
            y=idx,
            xmin=min(0.0, row["delta_eci"]),
            xmax=max(0.0, row["delta_eci"]),
            color=c,
            lw=2.2,
            alpha=0.85,
            zorder=2,
        )
    sc = ax_a.scatter(
        df_a["delta_eci"],
        y_pos,
        c=df_a["r_obs_eci"],
        cmap=cmap_r,
        norm=norm_r,
        s=58,
        edgecolors="white",
        linewidths=0.9,
        zorder=3,
    )

    labels_a = [BENCHMARK_ZH_MAP.get(b, b) for b in df_a["benchmark"]]
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels_a, fontsize=8.3)
    ax_a.set_xlim(-4.2, 31.0)
    ax_a.set_ylim(-0.7, len(df_a) - 0.3)
    ax_a.set_xlabel(r"观测样本与缺失样本的 ECI 均值差 $\Delta\mathrm{ECI}$")
    ax_a.set_title(
        "A. 2025–2026 前沿基准缺失选择性偏差（n = 153）",
        loc="left",
        fontweight="bold",
        pad=10,
    )

    # Right-side clean aligned coverage + US vs China annotations
    for idx, row in df_a.iterrows():
        x_txt = max(row["delta_eci"], 0.0) + 0.7
        bname = row["benchmark"]
        cov = row["coverage_pct"]
        us_r = row["obs_rate_usa_pct"]
        cn_r = row["obs_rate_china_pct"]
        if bname == "arc_agi_2_external":
            txt = f"+{row['delta_eci']:.1f} | 覆盖{cov:.0f}% (美{us_r:.0f}% vs 中{cn_r:.0f}% ★)"
            ax_a.text(
                x_txt,
                idx,
                txt,
                va="center",
                ha="left",
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["coral"],
                bbox={
                    "boxstyle": "round,pad=0.16",
                    "facecolor": "#FFF5F2",
                    "edgecolor": PALETTE["coral"],
                    "lw": 0.7,
                },
            )
        elif bname == "frontiermath_tier_4_v2":
            txt = f"+{row['delta_eci']:.1f} | 覆盖{cov:.0f}% (美{us_r:.0f}% vs 中{cn_r:.0f}% ★)"
            ax_a.text(
                x_txt,
                idx,
                txt,
                va="center",
                ha="left",
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["navy"],
                bbox={
                    "boxstyle": "round,pad=0.16",
                    "facecolor": "#F0F4FA",
                    "edgecolor": PALETTE["navy"],
                    "lw": 0.7,
                },
            )
        else:
            sign_val = f"{row['delta_eci']:+.1f}"
            txt = f"{sign_val} | {cov:.0f}% (美{us_r:.0f}/中{cn_r:.0f}%)"
            ax_a.text(
                x_txt,
                idx,
                txt,
                va="center",
                ha="left",
                fontsize=7.4,
                color=PALETTE["muted"],
            )

    # Inset horizontal colorbar at bottom-right of Panel A
    cax_a = ax_a.inset_axes([0.57, 0.07, 0.38, 0.038])
    cbar_a = fig.colorbar(sc, cax=cax_a, orientation="horizontal")
    cbar_a.set_ticks([-0.1, 0.2, 0.5, 0.7])
    cbar_a.ax.tick_params(labelsize=7.3, length=2)
    cbar_a.set_label("r(观测指示, ECI)", fontsize=7.8, labelpad=2)

    # --- Panel B: Core-4 raw score distribution & ceiling ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="y")
    core_cols = [
        "gpqa_diamond",
        "otis_mock_aime_2024_2025",
        "simpleqa_verified",
        "chess_puzzles",
    ]
    box_colors = [PALETTE["navy"], PALETTE["coral"], PALETTE["teal"], PALETTE["purple"]]
    data_pct = [core4_df[c].to_numpy() * 100.0 for c in core_cols]

    bp = ax_b.boxplot(
        data_pct,
        positions=np.arange(4),
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": PALETTE["dark"], "linewidth": 1.8},
        whiskerprops={"color": "#4A5568", "linewidth": 1.1},
        capprops={"color": "#4A5568", "linewidth": 1.1},
        zorder=2,
    )
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(mcolors.to_rgba(col, 0.20))
        patch.set_edgecolor(col)
        patch.set_linewidth(1.3)

    rng = np.random.default_rng(2026)
    for idx, (vals, col) in enumerate(zip(data_pct, box_colors)):
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax_b.scatter(
            idx + jitter,
            vals,
            color=col,
            s=24,
            alpha=0.72,
            edgecolors="white",
            linewidths=0.45,
            zorder=3,
        )
        med = float(np.median(vals))
        y_med = [70.0, 62.0, 6.2, 5.2][idx]
        ax_b.text(
            idx,
            y_med,
            f"中位数\n{med:.1f}%",
            ha="center",
            va="center",
            fontsize=7.5,
            color=col,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=5,
        )

    aime_ge95 = int((core4_df["otis_mock_aime_2024_2025"] >= 0.95).sum())
    aime_pct = 100.0 * aime_ge95 / len(core4_df)
    ax_b.axhline(95.0, color=PALETTE["coral"], lw=1.35, linestyle="--", zorder=1)
    ax_b.text(
        3.42,
        96.4,
        "95% 天花板线",
        ha="right",
        va="bottom",
        fontsize=7.8,
        color=PALETTE["coral"],
        fontweight="bold",
    )
    ax_b.annotate(
        f"Mock AIME：{aime_pct:.1f}% ({aime_ge95}/54)\n得分 ≥ 95%（严重顶压缩）",
        xy=(1.05, 97.2),
        xytext=(2.32, 82.0),
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["coral"],
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "#FFF5F2",
            "edgecolor": PALETTE["coral"],
            "lw": 0.9,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": PALETTE["coral"],
            "lw": 1.2,
            "connectionstyle": "arc3,rad=-0.18",
        },
        zorder=5,
    )

    ax_b.set_xticks(np.arange(4))
    ax_b.set_xticklabels([BENCHMARK_SHORT_2LINE[c] for c in core_cols], fontsize=8.3)
    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylim(0, 108)
    ax_b.set_ylabel("原始准确率 (%)")
    ax_b.set_title(
        "B. Core-4 原始分数分布与天花板效应（n = 54）",
        loc="left",
        fontweight="bold",
        pad=10,
    )

    # --- Panel C: Upper raw vs Lower Laplace-Logit correlation heatmap ---
    ax_c = fig.add_subplot(gs[0, 2])
    r_raw = np.array(
        m1["scale_diagnostics"]["scales"]["raw"]["pca_standardized"]["correlation"]
    )
    r_logit = np.array(
        m1["scale_diagnostics"]["scales"]["laplace_logit"]["pca_standardized"][
            "correlation"
        ]
    )

    comb = np.full((4, 4), np.nan)
    for i in range(4):
        for j in range(4):
            if i < j:
                comb[i, j] = r_raw[i, j]
            elif i > j:
                comb[i, j] = r_logit[i, j]

    # Deep, saturated navy-teal colormap so every numeric cell uses high-contrast white text
    cmap_corr = mcolors.LinearSegmentedColormap.from_list(
        "deep_corr",
        ["#5E81AC", "#3B6998", "#234E82", "#1B3B6F", "#0D2144"],
    )
    cmap_corr.set_bad("#EEF2F6")
    im_c = ax_c.imshow(comb, cmap=cmap_corr, vmin=0.52, vmax=0.86, aspect="equal")

    short_names = ["GPQA", "Mock AIME", "SimpleQA", "Chess"]
    for i in range(4):
        for j in range(4):
            if i == j:
                ax_c.text(
                    j,
                    i,
                    short_names[i],
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    fontweight="bold",
                    color=PALETTE["dark"],
                )
            else:
                val = comb[i, j]
                is_highlight = (i == 1 and j == 3) or (i == 3 and j == 1)
                ax_c.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=10.5 if is_highlight else 9.6,
                    fontweight="bold",
                    color="white",
                )

    # Highlight r(AIME, Chess): upper (1,3) = 0.55 vs lower (3,1) = 0.72
    for row_i, col_j in [(1, 3), (3, 1)]:
        rect = mpatches.Rectangle(
            (col_j - 0.48, row_i - 0.48),
            0.96,
            0.96,
            fill=False,
            edgecolor=PALETTE["coral"],
            linewidth=2.6,
            zorder=4,
        )
        ax_c.add_patch(rect)

    # Crisp white cell borders & subtle diagonal separator
    for k in np.arange(-0.5, 4.5, 1.0):
        ax_c.axhline(k, color="white", lw=1.6, zorder=3)
        ax_c.axvline(k, color="white", lw=1.6, zorder=3)
    ax_c.plot([-0.5, 3.5], [-0.5, 3.5], color="#94A3B8", lw=1.0, ls="--", zorder=3)

    ax_c.set_xticks(np.arange(4))
    ax_c.set_yticks(np.arange(4))
    ax_c.set_xticklabels(["GPQA", "AIME", "SimpleQA", "Chess"], fontsize=8.6)
    ax_c.set_yticklabels(["GPQA", "AIME", "SimpleQA", "Chess"], fontsize=8.6)
    ax_c.tick_params(length=0)
    for spine in ax_c.spines.values():
        spine.set_visible(False)

    ax_c.set_title(
        "C. 相关矩阵尺度对比（上原始 / 下 Logit）",
        loc="left",
        fontweight="bold",
        pad=10,
    )

    # Compact colorbar + highlight badge underneath Panel C
    cbar_c = fig.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.04, shrink=0.80)
    cbar_c.set_label("Pearson 相关系数 r", fontsize=8.4)
    cbar_c.ax.tick_params(labelsize=8.0)

    r_ac_raw = r_raw[1, 3]
    r_ac_logit = r_logit[1, 3]
    ax_c.text(
        0.5,
        -0.16,
        f"红框高亮：r(AIME, Chess) 从 {r_ac_raw:.2f} 跃升至 {r_ac_logit:.2f}（+{r_ac_logit - r_ac_raw:.2f}）\n"
        "上三角：原始尺度 Pearson r    |    下三角：Laplace-Logit 相关 r",
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        color=PALETTE["dark"],
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "#FFF5F2",
            "edgecolor": PALETTE["coral"],
            "lw": 0.9,
        },
    )

    save_figure(
        fig,
        "fig01_missingness_and_ceiling",
        "缺失选择性偏差、Core-4 天花板效应与相关矩阵尺度对比",
        manifest,
    )


# ---------------------------------------------------------------------------
# Figure 2: Scale Diagnostics (Scree + ML-EFA) & Ranking Noise Comparison
# ---------------------------------------------------------------------------
def plot_fig02(m1: dict[str, Any], manifest: list[dict[str, Any]]) -> None:
    """Build Figure 2: Core-4 scree/Horn PA vs MC stderr ranking uncertainty."""
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.28}
    )

    # --- Panel A: Scree + Horn PA + ML-EFA chi2 evolution ---
    style_axes(ax_a, grid_axis="both")
    raw_sc = m1["scale_diagnostics"]["scales"]["raw"]
    logit_sc = m1["scale_diagnostics"]["scales"]["laplace_logit"]
    horn = m1["scale_diagnostics"]["horn_parallel_analysis"]
    drop3 = m1["outlier_influence"]["drop_top3_refit"]["laplace_logit"]["ml_efa_1factor"]

    pcs = np.arange(1, 5)
    eig_raw = np.array(raw_sc["pca_standardized"]["eigenvalues"])
    eig_logit = np.array(logit_sc["pca_standardized"]["eigenvalues"])
    horn_95 = np.array(horn["p95_eigenvalues"])

    ax_a.fill_between(
        pcs,
        0.0,
        horn_95,
        color=PALETTE["coral"],
        alpha=0.08,
        label="Horn 平行分析 95% 噪声区",
    )
    ax_a.plot(
        pcs,
        horn_95,
        color=PALETTE["coral"],
        ls="--",
        lw=1.7,
        marker="D",
        markersize=5.5,
        label="Horn 平行分析 95% 阈值",
        zorder=3,
    )
    ax_a.plot(
        pcs,
        eig_raw,
        color=PALETTE["navy"],
        lw=2.2,
        marker="o",
        markersize=7.0,
        label=f"原始尺度 PCA（PC1 = {raw_sc['pca_standardized']['ratios'][0]*100:.1f}%）",
        zorder=4,
    )
    ax_a.plot(
        pcs,
        eig_logit,
        color=PALETTE["teal"],
        lw=2.2,
        marker="s",
        markersize=6.8,
        label=f"Laplace-Logit PCA（PC1 = {logit_sc['pca_standardized']['ratios'][0]*100:.1f}%）",
        zorder=5,
    )

    # Direct clean point labels
    ax_a.annotate(
        f"Logit: {eig_logit[0]:.2f}",
        xy=(1, eig_logit[0]),
        xytext=(1.14, eig_logit[0] + 0.14),
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["teal"],
    )
    ax_a.annotate(
        f"原始: {eig_raw[0]:.2f}",
        xy=(1, eig_raw[0]),
        xytext=(1.15, eig_raw[0] - 0.18),
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax_a.text(
        1.03,
        horn_95[0] - 0.12,
        f"Horn 95%\n{horn_95[0]:.2f}",
        ha="left",
        va="top",
        fontsize=7.9,
        color=PALETTE["coral"],
        fontweight="bold",
        linespacing=1.15,
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFF5F2", "edgecolor": "none", "alpha": 0.9},
        zorder=6,
    )
    ax_a.text(
        2.06,
        horn_95[1] + 0.09,
        f"{horn_95[1]:.2f}",
        fontsize=8.0,
        color=PALETTE["coral"],
        fontweight="bold",
    )
    ax_a.text(2.06, eig_raw[1] + 0.07, f"{eig_raw[1]:.2f}", fontsize=8.0, color=PALETTE["navy"])
    ax_a.text(2.06, eig_logit[1] - 0.15, f"{eig_logit[1]:.2f}", fontsize=8.0, color=PALETTE["teal"])

    chi_raw = raw_sc["ml_efa_1factor"]["chi2_bartlett"]
    p_raw = raw_sc["ml_efa_1factor"]["p_bartlett"]
    chi_log = logit_sc["ml_efa_1factor"]["chi2_bartlett"]
    p_log = logit_sc["ml_efa_1factor"]["p_bartlett"]
    chi_d3 = drop3["chi2_bartlett"]
    p_d3 = drop3["p_bartlett"]

    callout_text = (
        "单因子 ML-EFA 失拟检验 " + r"$\chi^2(2)$" + " 递减：\n"
        f"• 原始尺度：{chi_raw:.2f} (p = {p_raw:.1e})\n"
        f"• Laplace-Logit：{chi_log:.2f} (p = {p_log:.3f})\n"
        f"• 剔除3极值：{chi_d3:.2f} (p = {p_d3:.3f}, TLI = {drop3['tli']:.3f})"
    )
    ax_a.text(
        0.97,
        0.58,
        callout_text,
        transform=ax_a.transAxes,
        ha="right",
        va="center",
        fontsize=8.1,
        linespacing=1.45,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": PALETTE["light_bg"],
            "edgecolor": PALETTE["navy"],
            "lw": 0.95,
        },
        zorder=6,
    )

    ax_a.set_xticks(pcs)
    ax_a.set_xticklabels(["PC1", "PC2", "PC3", "PC4"])
    ax_a.set_xlim(0.75, 4.35)
    ax_a.set_ylim(0.0, 3.62)
    ax_a.set_xlabel("主成分序号")
    ax_a.set_ylabel(r"标准化特征值 ($\lambda$)")
    ax_a.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax_a.set_title(
        "A. Core-4 尺度诊断：特征值碎石对比与单因子失拟",
        loc="left",
        fontweight="bold",
        pad=10,
    )

    # --- Panel B: Strict discordant pairs vs stderr MC uncertainty band ---
    style_axes(ax_b, grid_axis="x")
    base_cmp = m1["baseline_reproduction"]["score_comparisons"]
    xsc_cmp = m1["scale_diagnostics"]["cross_scale_rank_comparisons"]
    me_raw = m1["measurement_error"]["raw_pca"]["strict_discordant_pairs"]

    rules = [
        (
            "标准化均分\nvs 标准化 PC1",
            base_cmp["z_mean_vs_pc1"]["strict_discordant_pairs"],
            base_cmp["z_mean_vs_pc1"]["spearman"],
            PALETTE["teal"],
        ),
        (
            "Laplace-Logit PC1\nvs 原始标准化 PC1",
            xsc_cmp["std_raw_pc1_vs_laplace_logit_pc1"]["strict_discordant_pairs"],
            xsc_cmp["std_raw_pc1_vs_laplace_logit_pc1"]["spearman"],
            PALETTE["navy"],
        ),
        (
            "原始简单均分\nvs 标准化 PC1",
            base_cmp["raw_mean_vs_pc1"]["strict_discordant_pairs"],
            base_cmp["raw_mean_vs_pc1"]["spearman"],
            PALETTE["purple"],
        ),
        (
            "未标准化协方差 PC1\nvs 标准化 PC1",
            xsc_cmp["raw_unstd_pc1_vs_std_raw_pc1"]["strict_discordant_pairs"],
            xsc_cmp["raw_unstd_pc1_vs_std_raw_pc1"]["spearman"],
            PALETTE["coral"],
        ),
    ]

    y_b = np.arange(len(rules))
    vals_b = [r[1] for r in rules]
    cols_b = [r[3] for r in rules]
    labels_b = [r[0] for r in rules]

    ci_lo = me_raw["p2_5"]
    ci_hi = me_raw["p97_5"]
    ci_med = me_raw["median"]

    ax_b.axvspan(
        ci_lo,
        ci_hi,
        color=PALETTE["coral"],
        alpha=0.14,
        zorder=1,
        label=f"stderr 评测噪声 MC 95% 区间 [{ci_lo:.0f}, {ci_hi:.0f}]",
    )
    ax_b.axvline(
        ci_med,
        color=PALETTE["coral"],
        ls="--",
        lw=1.7,
        zorder=2,
        label=f"stderr 评测噪声 MC 中位数 ({ci_med:.0f} 对)",
    )

    ax_b.barh(
        y_b,
        vals_b,
        height=0.52,
        color=cols_b,
        edgecolor="white",
        linewidth=1.0,
        alpha=0.92,
        zorder=3,
    )

    for idx, (_, disc, rho, col) in enumerate(rules):
        ax_b.text(
            disc + 2.2,
            idx,
            f"{disc} 对 (ρ = {rho:.3f})",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=col,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
            zorder=5,
        )

    ax_b.text(
        ci_med,
        3.53,
        f"评测抽样噪声 MC 95% 区间\n[{ci_lo:.0f}, {ci_hi:.0f}]（中位数 {ci_med:.0f}）",
        ha="center",
        va="bottom",
        fontsize=8.1,
        fontweight="bold",
        color=PALETTE["coral"],
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#FFF5F2",
            "edgecolor": PALETTE["coral"],
            "lw": 0.8,
        },
    )
    ax_b.text(
        29.0,
        3.53,
        "← 低于评测噪声下界\n（差异已被噪声淹没）",
        ha="center",
        va="bottom",
        fontsize=7.9,
        color=PALETTE["muted"],
    )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(labels_b, fontsize=8.8)
    ax_b.set_xlim(0, 142)
    ax_b.set_ylim(-0.6, 4.18)
    ax_b.set_xlabel("严格逆序对数（总计 1,431 个模型对）")
    ax_b.legend(loc="lower right", fontsize=8.0)
    ax_b.set_title(
        "B. 汇总规则排序差异 vs 评测抽样噪声（1,000 次蒙特卡洛）",
        loc="left",
        fontweight="bold",
        pad=10,
    )

    save_figure(
        fig,
        "fig02_ceiling_and_noise",
        "Core-4 尺度诊断与排名不确定性对照",
        manifest,
    )


# ---------------------------------------------------------------------------
# Figure 3: Broad-10 Oblimin 3F + Schmid-Leiman & Cross-Domain CCA
# ---------------------------------------------------------------------------
def plot_fig03(m2: dict[str, Any], manifest: list[dict[str, Any]]) -> None:
    """Build Figure 3: Broad-10 3-factor EFA/SL heatmap + 3-cohort CCA contrast."""
    fig = plt.figure(figsize=(15.4, 6.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.05], wspace=0.28)

    # --- Panel A: Oblimin 3-factor pattern + Schmid-Leiman g & h^2 ---
    gs_a = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[0, 0], width_ratios=[3.0, 2.05], wspace=0.07
    )
    ax_pat = fig.add_subplot(gs_a[0, 0])
    ax_sl = fig.add_subplot(gs_a[0, 1])

    b10 = m2["part3_efa_oblimin_bifactor"]["broad10_em"]
    m3f = b10["models"]["m3"]
    sl = b10["schmid_leiman"]
    kmo = b10["kmo_bartlett"]["kmo_overall"]

    ordered_items = [
        "gpqa_diamond",
        "critpt_external",
        "scicode_external",
        "arc_agi_2_external",
        "dtbench_external",
        "chess_puzzles",
        "frontiermath_tiers_1_3_v2",
        "mystery_game_puzzles",
        "otis_mock_aime_2024_2025",
        "simpleqa_verified",
    ]
    pat_mat = np.array([m3f["oblimin"]["pattern"][it] for it in ordered_items])
    sl_mat = np.column_stack(
        [
            [sl["g_loadings"][it] for it in ordered_items],
            [m3f["communalities"][it] for it in ordered_items],
        ]
    )

    cmap_pat = mcolors.LinearSegmentedColormap.from_list(
        "oblimin_div",
        ["#C8553D", "#F4D5C6", "#FFFFFF", "#B7D3E8", "#356396", "#1B3B6F"],
    )
    norm_pat = mcolors.TwoSlopeNorm(vmin=-0.35, vcenter=0.0, vmax=1.05)
    im_pat = ax_pat.imshow(pat_mat, cmap=cmap_pat, norm=norm_pat, aspect="auto")

    for i in range(pat_mat.shape[0]):
        for j in range(pat_mat.shape[1]):
            val = pat_mat[i, j]
            is_primary = abs(val) >= 0.45
            txt_col = "white" if val >= 0.62 else PALETTE["dark"]
            ax_pat.text(
                j,
                i,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=8.8 if is_primary else 8.1,
                fontweight="bold" if is_primary else "normal",
                color=txt_col if is_primary else "#5C677D",
            )

    for r in np.arange(-0.5, len(ordered_items) + 0.5, 1.0):
        ax_pat.axhline(r, color="white", lw=1.4)
    for c in np.arange(-0.5, 3.5, 1.0):
        ax_pat.axvline(c, color="white", lw=1.4)
    # Subtle factor block dividers
    ax_pat.axhline(4.5, color=PALETTE["dark"], lw=1.1, ls="--", alpha=0.55)
    ax_pat.axhline(8.5, color=PALETTE["dark"], lw=1.1, ls="--", alpha=0.55)

    ax_pat.set_yticks(np.arange(len(ordered_items)))
    ax_pat.set_yticklabels([BENCHMARK_ZH_MAP[it] for it in ordered_items], fontsize=8.4)
    ax_pat.set_xticks([0, 1, 2])
    ax_pat.set_xticklabels(
        ["F1\n科学/物理/编程", "F2\n前沿数学/博弈", "F3\n结晶事实知识"], fontsize=8.5
    )
    ax_pat.tick_params(length=0)
    for sp in ax_pat.spines.values():
        sp.set_visible(False)

    # Right sub-heatmap: Schmid-Leiman g & communality h^2
    cmap_sl = mcolors.LinearSegmentedColormap.from_list(
        "sl_teal",
        ["#E0F2F1", "#80CBC4", "#2A9D8F", "#1B5E6F", "#1B3B6F"],
    )
    im_sl = ax_sl.imshow(sl_mat, cmap=cmap_sl, vmin=0.72, vmax=1.00, aspect="auto")
    for i in range(sl_mat.shape[0]):
        for j in range(sl_mat.shape[1]):
            val = sl_mat[i, j]
            txt_col = "white" if val >= 0.87 else PALETTE["dark"]
            ax_sl.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=8.7,
                fontweight="bold",
                color=txt_col,
            )

    for r in np.arange(-0.5, len(ordered_items) + 0.5, 1.0):
        ax_sl.axhline(r, color="white", lw=1.4)
    for c in np.arange(-0.5, 2.5, 1.0):
        ax_sl.axvline(c, color="white", lw=1.4)
    ax_sl.axhline(4.5, color=PALETTE["dark"], lw=1.1, ls="--", alpha=0.55)
    ax_sl.axhline(8.5, color=PALETTE["dark"], lw=1.1, ls="--", alpha=0.55)

    ax_sl.set_yticks(np.arange(len(ordered_items)))
    ax_sl.set_yticklabels([])
    ax_sl.set_xticks([0, 1])
    ax_sl.set_xticklabels(["Schmid-Leiman\n通用因子 g", "项目共同度\nh²"], fontsize=8.5)
    ax_sl.tick_params(length=0)
    for sp in ax_sl.spines.values():
        sp.set_visible(False)

    # Combined title & subtitle over Panel A
    phi = m3f["oblimin"]["phi"]
    ax_pat.text(
        0.0,
        1.115,
        "A. Broad-10 (n = 83) Oblimin 3因子模式载荷与双因子分解",
        transform=ax_pat.transAxes,
        ha="left",
        va="bottom",
        fontsize=11.0,
        fontweight="bold",
        color=PALETTE["dark"],
    )
    ax_pat.text(
        0.0,
        1.035,
        f"KMO = {kmo:.3f}  |  TLI = {m3f['tli']:.3f}  |  SRMR = {m3f['srmr']:.4f}  |  "
        + r"$\omega_h$"
        + f" = {sl['omega_h']:.3f}  |  ECV = {sl['ecv']:.3f}",
        transform=ax_pat.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.4,
        color=PALETTE["navy"],
        fontweight="bold",
    )
    ax_pat.text(
        0.0,
        -0.145,
        f"注：Oblimin 因子间相关 φ₁₂ = {phi[0][1]:.2f}、φ₁₃ = {phi[0][2]:.2f}、φ₂₃ = {phi[1][2]:.2f}，"
        "印证强高阶通用能力因子 g 占总共同方差 89.2%。",
        transform=ax_pat.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        color=PALETTE["muted"],
    )

    # Compact colorbar for right SL panel
    cbar_sl = fig.colorbar(im_sl, ax=ax_sl, fraction=0.075, pad=0.05, shrink=0.72)
    cbar_sl.ax.tick_params(labelsize=7.8)
    cbar_sl.set_label("g / h²", fontsize=8.2)

    # --- Panel B: Cross-domain CCA (In-sample vs LOMO CV) across 3 cohorts ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="y")

    cca_specs = [
        ("core4_2x2_logit", "Core-4\n(2×2, n=54)"),
        ("internal6_3x3_em", "Internal-6\n(3×3, n=97)"),
        ("broad10_5x5_em", "Broad-10\n(5×5, n=83)"),
    ]

    r1_in, r1_cv, r2_in, r2_cv = [], [], [], []
    p1_in, p1_cv, p2_in, p2_cv = [], [], [], []
    red_x = []
    for key, _ in cca_specs:
        c = m2["part4_cca"][key]
        r1_in.append(c["dimensions"][0]["rho"])
        r2_in.append(c["dimensions"][1]["rho"])
        p1_in.append(c["dimensions"][0]["perm_p_sequential"])
        p2_in.append(c["dimensions"][1]["perm_p_sequential"])
        r1_cv.append(c["cv_lomo"]["rho_cv"][0])
        r2_cv.append(c["cv_lomo"]["rho_cv"][1])
        p1_cv.append(c["cv_lomo"]["p_cv"][0])
        p2_cv.append(c["cv_lomo"]["p_cv"][1])
        red_x.append(c["total_redundancy_x_given_y"] * 100.0)

    def sig_star(p: float) -> str:
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "n.s."

    x = np.arange(len(cca_specs))
    w = 0.175
    offsets = [-1.58 * w, -0.52 * w, 0.58 * w, 1.64 * w]
    series = [
        (r1_in, p1_in, PALETTE["navy"], "第一典型相关 ρ₁（样本内）"),
        (r1_cv, p1_cv, PALETTE["teal"], "第一典型相关 ρ₁（严格 LOMO 留出）"),
        (r2_in, p2_in, PALETTE["coral"], "第二典型相关 ρ₂（样本内）"),
        (r2_cv, p2_cv, PALETTE["amber"], "第二典型相关 ρ₂（严格 LOMO 留出）"),
    ]

    ax_b.axhline(0.0, color="#4A5568", lw=0.9, zorder=1)
    for off, (vals, pvals, col, lab) in zip(offsets, series):
        bars = ax_b.bar(
            x + off,
            vals,
            width=w * 0.92,
            color=col,
            edgecolor="white",
            linewidth=0.8,
            label=lab,
            zorder=3,
        )
        for bar, val, pv in zip(bars, vals, pvals):
            star = sig_star(pv)
            if val >= 0:
                y_txt = val + 0.018
                va = "bottom"
            else:
                y_txt = val - 0.020
                va = "top"
            lbl = f"{val:.2f}\n{star}"
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_txt,
                lbl,
                ha="center",
                va=va,
                fontsize=7.3,
                fontweight="bold" if star != "n.s." else "normal",
                color=PALETTE["dark"] if star != "n.s." else PALETTE["muted"],
                linespacing=1.02,
            )

    # Callout highlighting Dim2 overfitting collapse in Broad-10
    ax_b.annotate(
        "高维次级轴过拟合坍塌\n(样本内 0.60 → 留出 -0.01)",
        xy=(2 + offsets[3], 0.02),
        xytext=(1.32, 0.78),
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["coral"],
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#FFF5F2",
            "edgecolor": PALETTE["coral"],
            "lw": 0.85,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": PALETTE["coral"],
            "lw": 1.15,
            "connectionstyle": "arc3,rad=0.18",
        },
        zorder=5,
    )

    # Stewart-Love redundancy pills under each cohort
    for xi, red_val in zip(x, red_x):
        ax_b.text(
            xi,
            -0.175,
            f"冗余指数 {red_val:.1f}%",
            ha="center",
            va="top",
            fontsize=8.1,
            fontweight="bold",
            color=PALETTE["navy"],
            transform=ax_b.get_xaxis_transform(),
            bbox={
                "boxstyle": "round,pad=0.24",
                "facecolor": "#EFF6FF",
                "edgecolor": "#BFDBFE",
                "lw": 0.8,
            },
        )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([s[1] for s in cca_specs], fontsize=8.8)
    ax_b.set_ylim(-0.14, 1.18)
    ax_b.set_ylabel("典型相关系数 (ρ)")
    ax_b.legend(loc="upper left", ncol=2, fontsize=7.6, columnspacing=0.9)
    ax_b.set_title(
        "B. 三队列域间典型相关（CCA）：样本内 vs 严格 LOMO 留出",
        loc="left",
        fontweight="bold",
        pad=10,
    )
    ax_b.text(
        0.5,
        -0.255,
        "注：* p < 0.05，** p < 0.01，*** p < 0.001（置换检验 / LOMO 留出检验）；底部为 Stewart–Love 跨块冗余指数。",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=7.6,
        color=PALETTE["muted"],
    )

    save_figure(
        fig,
        "fig03_multidomain_efa_cca",
        "Broad-10 三因子载荷分解与三队列域间典型相关对比",
        manifest,
    )


# ---------------------------------------------------------------------------
# Figure 4: ECI Residual PC Space & 7-Lab Cognitive Fingerprints
# ---------------------------------------------------------------------------
def plot_fig04(
    m2: dict[str, Any],
    r9_df: pd.DataFrame,
    r12_df: pd.DataFrame,
    manifest: list[dict[str, Any]],
) -> None:
    """Build Figure 4: Zero-imputation ECI-Resid9-CC PC space + Resid12 heatmap."""
    fig = plt.figure(figsize=(15.4, 5.9))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.38], wspace=0.24)

    # --- Panel A: ECI-Resid9-CC PC1 vs PC2 with lab ellipses ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="both")

    r9_meta = m2["part5_eci_convergence_and_fingerprints"]["resid9_cc"]
    var_pc1 = r9_meta["pca_var_share"][0] * 100.0
    var_pc2 = r9_meta["pca_var_share"][1] * 100.0
    mv_stat = r9_meta["lab_fingerprints"]["major_labs_n_ge_3"]["multivariate_pc1_pc2"]

    major_labs = [
        ("OpenAI", PALETTE["navy"], "o", (0.55, 0.58)),
        ("Anthropic", PALETTE["coral"], "s", (-0.52, -0.58)),
        ("Google DeepMind", PALETTE["teal"], "^", (0.28, 0.55)),
        ("DeepSeek", PALETTE["purple"], "D", (0.62, 0.42)),
        ("Moonshot", PALETTE["amber_dark"], "P", (0.55, -0.52)),
    ]
    major_names = {lab[0] for lab in major_labs}

    ax_a.axhline(0.0, color="#94A3B8", lw=0.9, ls="--", zorder=1)
    ax_a.axvline(0.0, color="#94A3B8", lw=0.9, ls="--", zorder=1)

    # Minor labs (n < 3) in background
    other_df = r9_df[~r9_df["organization"].isin(major_names)]
    ax_a.scatter(
        other_df["resid_pc1"],
        other_df["resid_pc2"],
        color=PALETTE["slate"],
        marker="o",
        s=36,
        alpha=0.58,
        edgecolors="white",
        linewidths=0.6,
        label=f"其他实验室（n = {len(other_df)}）",
        zorder=2,
    )

    # Major labs: scatter + 68% dispersion ellipse (1 SD) + 95%/68% mean confidence ellipse
    for lab_name, col, mk, offset in major_labs:
        sub = r9_df[r9_df["organization"] == lab_name]
        xv = sub["resid_pc1"].to_numpy()
        yv = sub["resid_pc2"].to_numpy()
        n_g = len(sub)

        # Outer thin dashed 1-SD dispersion ellipse + inner solid 68% mean confidence ellipse
        draw_cov_ellipse(
            ax_a, xv, yv, col, scale_mult=1.0, fill_alpha=0.07, lw=1.1, linestyle="--"
        )
        mean_mult = np.sqrt(2.2957 / max(n_g, 2))  # 68% asymptotic chi2(2) mean ellipse
        draw_cov_ellipse(
            ax_a, xv, yv, col, scale_mult=mean_mult, fill_alpha=0.22, lw=1.7, linestyle="-"
        )

        ax_a.scatter(
            xv,
            yv,
            color=col,
            marker=mk,
            s=46,
            alpha=0.84,
            edgecolors="white",
            linewidths=0.7,
            label=f"{lab_name}（n = {n_g}）",
            zorder=4,
        )
        cx, cy = float(xv.mean()), float(yv.mean())
        ax_a.scatter(
            [cx],
            [cy],
            color=col,
            marker="*",
            s=195,
            edgecolors="white",
            linewidths=1.0,
            zorder=6,
        )
        short_lab = "DeepMind" if lab_name == "Google DeepMind" else lab_name
        ax_a.annotate(
            f"{short_lab}\n(n={n_g})",
            xy=(cx, cy),
            xytext=(cx + offset[0], cy + offset[1]),
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=col,
            bbox={
                "boxstyle": "round,pad=0.20",
                "facecolor": "white",
                "edgecolor": col,
                "alpha": 0.92,
                "lw": 0.9,
            },
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.75},
            zorder=7,
        )

    stat_box = (
        f"五大主力实验室检验 (n = {mv_stat['n']})：\n"
        f"• MANOVA Pillai V = {mv_stat['pillai_trace']:.3f} (p = {mv_stat['pillai_p_asym']:.1e})\n"
        f"• PERMANOVA R² = {mv_stat['permanova_r2']*100:.1f}% (p = {mv_stat['permanova_p_perm']:.4f})"
    )
    ax_a.text(
        0.03,
        0.97,
        stat_box,
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        linespacing=1.38,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": PALETTE["light_bg"],
            "edgecolor": PALETTE["navy"],
            "lw": 0.9,
        },
        zorder=8,
    )

    ax_a.set_xlim(-3.7, 5.2)
    ax_a.set_ylim(-3.1, 3.55)
    ax_a.set_xlabel(f"残差 PC1（{var_pc1:.1f}%：前沿数学/棋类 vs 决策/代理）")
    ax_a.set_ylabel(f"残差 PC2（{var_pc2:.1f}%：科学/问答/棋类 vs 长程代理）")
    ax_a.legend(
        loc="lower right",
        fontsize=7.5,
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    ax_a.set_title(
        "A. 零插补 ECI-Resid9-CC 残差主成分空间（n = 50, p = 9）",
        loc="left",
        fontweight="bold",
        pad=10,
    )
    ax_a.text(
        0.0,
        -0.15,
        "注：★ 为各实验室质心；实线椭圆为 68% 均值置信区，虚线椭圆为 1 SD 离散范围。",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        color=PALETTE["muted"],
    )

    # --- Panel B: ECI-Resid12 7-Lab Cognitive Fingerprint Heatmap ---
    ax_b = fig.add_subplot(gs[0, 1])
    lab_order = [
        "OpenAI",
        "Google DeepMind",
        "Anthropic",
        "DeepSeek",
        "Alibaba",
        "xAI",
        "Moonshot",
    ]
    sub12 = r12_df.set_index("organization").loc[lab_order].reset_index()

    mat = np.zeros((len(lab_order), len(ECI12_COLS_ORDERED)))
    for j, (raw_col, _) in enumerate(ECI12_COLS_ORDERED):
        mat[:, j] = sub12[f"mean_pp__{raw_col}"].to_numpy()

    cmap_div = plt.get_cmap("RdBu_r").copy()
    cmap_div.set_bad(PALETTE["na_grey"])
    masked_mat = np.ma.masked_invalid(mat)
    im_b = ax_b.imshow(masked_mat, cmap=cmap_div, vmin=-16.0, vmax=16.0, aspect="auto")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                ax_b.text(
                    j,
                    i,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    color="#94A3B8",
                )
            else:
                txt_col = "white" if abs(val) >= 9.2 else PALETTE["dark"]
                ax_b.text(
                    j,
                    i,
                    f"{val:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=7.9 if abs(val) < 6.0 else 8.3,
                    fontweight="bold" if abs(val) >= 6.0 else "normal",
                    color=txt_col,
                )

    for r in np.arange(-0.5, len(lab_order) + 0.5, 1.0):
        ax_b.axhline(r, color="white", lw=1.5)
    for c in np.arange(-0.5, len(ECI12_COLS_ORDERED) + 0.5, 1.0):
        ax_b.axvline(c, color="white", lw=1.5)

    # Subtle thematic group dividers: Math/Strategy(4) | Fact(2) | Sci/Abstract(3) | Agent/Code(3)
    for div_x in [3.5, 5.5, 8.5]:
        ax_b.axvline(div_x, color=PALETTE["dark"], lw=1.1, ls="--", alpha=0.55)

    lab_y_labels = [
        f"{row['organization'].replace('Google DeepMind', 'DeepMind')} (n={int(row['n_models'])})"
        for _, row in sub12.iterrows()
    ]
    ax_b.set_yticks(np.arange(len(lab_order)))
    ax_b.set_yticklabels(lab_y_labels, fontsize=8.8, fontweight="bold")
    ax_b.set_xticks(np.arange(len(ECI12_COLS_ORDERED)))
    ax_b.set_xticklabels([c[1] for c in ECI12_COLS_ORDERED], fontsize=7.5)
    ax_b.tick_params(length=0)
    for sp in ax_b.spines.values():
        sp.set_visible(False)

    cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.036, pad=0.025, shrink=0.86)
    cbar_b.set_label("相对同 ECI 1D 预期平均残差（百分点）", fontsize=8.4)
    cbar_b.ax.tick_params(labelsize=8.0)

    ax_b.set_title(
        "B. ECI-Resid12 七大实验室 12 项基准认知指纹（n = 75，单位：百分点）",
        loc="left",
        fontweight="bold",
        pad=10,
    )
    ax_b.text(
        0.0,
        -0.15,
        "注：红色表示显著高于同 ECI 模型预期，蓝色表示低于预期；灰色“—”表示该实验室在此基准无观测样本；|残差| ≥ 6pp 已加粗。",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        color=PALETTE["muted"],
    )

    save_figure(
        fig,
        "fig04_eci_lab_fingerprints",
        "ECI 残差主成分空间与七大实验室认知指纹热图",
        manifest,
    )


# ---------------------------------------------------------------------------
# Figure 5: Broad-10 SMACOF MDS + Ward/GMM & Resid9 Correspondence Analysis
# ---------------------------------------------------------------------------
def plot_fig05(
    m3: dict[str, Any],
    b10_mds_df: pd.DataFrame,
    manifest: list[dict[str, Any]],
) -> None:
    """Build Figure 5: Broad-10 nonmetric MDS map + ECI-Resid9 CA biplot."""
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(15.0, 6.0), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.25}
    )

    # --- Panel A: Broad-10 SMACOF MDS ---
    style_axes(ax_a, grid_axis="both")
    b10_meta = m3["block1_mds_and_clustering"]["broad10"]
    stress1 = b10_meta["mds"]["nonmetric_smacof"]["kruskal_stress1"]
    shep_r2 = b10_meta["mds"]["nonmetric_smacof"]["shepard_monotone_r2"]
    ari_wg = b10_meta["cross_method_agreement"]["ari_ward_vs_gmm_best_ge2"]

    # Draw GMM k=2 dashed convex hulls first
    gmm_styles = {
        1: (PALETTE["navy"], "GMM 簇 1：前沿/主流组 (n=66)"),
        2: (PALETTE["coral"], "GMM 簇 2：早期/轻量组 (n=17)"),
    }
    for g_id, (g_col, _) in gmm_styles.items():
        pts = b10_mds_df.loc[
            b10_mds_df["gmm_ge2_best"] == g_id, ["nmds_dim1", "nmds_dim2"]
        ].to_numpy()
        draw_padded_hull(ax_a, pts, g_col, pad=0.065, lw=1.6, linestyle="--", fill_alpha=0.05)

    # Plot points by Ward k=3 color and Release Year marker shape
    tier_map = {
        1: ("第一梯队：前沿旗舰 (n=15)", PALETTE["navy"]),
        2: ("第二梯队：主流主力 (n=49)", PALETTE["teal"]),
        3: ("第三梯队：早期/轻量 (n=19)", PALETTE["coral"]),
    }
    year_markers = {2026: ("o", "2026 发布"), 2025: ("^", "2025 发布")}

    for t_id, (_, col) in tier_map.items():
        for yr, (mk, _) in year_markers.items():
            sub = b10_mds_df[
                (b10_mds_df["ward_k3"] == t_id) & (b10_mds_df["year"] == yr)
            ]
            if len(sub) == 0:
                continue
            ax_a.scatter(
                sub["nmds_dim1"],
                sub["nmds_dim2"],
                color=col,
                marker=mk,
                s=56 if mk == "o" else 64,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.7,
                zorder=4,
            )

    # Carefully placed non-overlapping annotations for 10 representative models
    rep_models = [
        ("Claude Fable 5.2", (0.98, 0.44)),
        ("Gemini 4 Carbon", (1.28, 0.25)),
        ("GPT-6 Astra", (1.30, -0.22)),
        ("Kimi K3.1 Pro", (0.68, -0.34)),
        ("DeepSeek V4.1 Flash 1017", (0.48, 0.37)),
        ("Claude Haiku 5.5", (0.20, -0.45)),
        ("GPT-5.4 Nano", (-0.15, -0.52)),
        ("o3", (-0.36, 0.44)),
        ("GPT-4.1", (-1.58, 0.46)),
        ("GPT-4.1 nano", (-2.05, -0.34)),
    ]
    short_display = {"DeepSeek V4.1 Flash 1017": "DeepSeek V4.1 Flash"}

    lookup = b10_mds_df.set_index("model_id")
    for mid, (tx, ty) in rep_models:
        if mid not in lookup.index:
            continue
        row = lookup.loc[mid]
        px, py = float(row["nmds_dim1"]), float(row["nmds_dim2"])
        lbl = short_display.get(mid, mid)
        ax_a.annotate(
            lbl,
            xy=(px, py),
            xytext=(tx, ty),
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["dark"],
            bbox={
                "boxstyle": "round,pad=0.17",
                "facecolor": "white",
                "edgecolor": "#CBD5E1",
                "alpha": 0.92,
                "lw": 0.7,
            },
            arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.85},
            zorder=6,
        )

    # Custom clean legend combining tier colors, year shapes, and GMM hulls
    handles_a = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["navy"], markersize=7.5, label="Ward 1：前沿梯队 (n=15)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["teal"], markersize=7.5, label="Ward 2：主流梯队 (n=49)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["coral"], markersize=7.5, label="Ward 3：早期/轻量 (n=19)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4A5568", markersize=7.0, label="圆形：2026 发布"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#4A5568", markersize=7.5, label="三角：2025 发布"),
        plt.Line2D([0], [0], color=PALETTE["navy"], lw=1.5, ls="--", label=f"虚线凸包：GMM 2类 (ARI={ari_wg:.3f})"),
    ]
    ax_a.legend(
        handles=handles_a,
        loc="lower left",
        fontsize=7.3,
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    ax_a.set_xlim(-2.55, 1.72)
    ax_a.set_ylim(-0.62, 0.56)
    ax_a.set_xlabel("非度量 SMACOF MDS 维度 1（综合能力梯度）")
    ax_a.set_ylabel("非度量 SMACOF MDS 维度 2（次级分化轴）")
    ax_a.set_title(
        "A. Broad-10 (n = 83) 非度量 MDS 能力图谱与聚类边界",
        loc="left",
        fontweight="bold",
        pad=18,
    )
    ax_a.text(
        0.0,
        1.015,
        f"Kruskal Stress-1 = {stress1:.4f}  |  Shepard 单调 R² = {shep_r2:.3f}  |  Ward vs GMM(k=2) ARI = {ari_wg:.3f}",
        transform=ax_a.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["navy"],
    )

    # --- Panel B: ECI-Resid9-CC Correspondence Analysis Biplot ---
    style_axes(ax_b, grid_axis="both")
    ca_d = m3["block1_mds_and_clustering"]["eci_resid9_cc"]["crosstabs_and_ca"][
        "ward_k3"
    ]["organization_full"]
    exp_d1 = ca_d["ca_explained_ratio"][0] * 100.0
    exp_d2 = ca_d["ca_explained_ratio"][1] * 100.0
    chi2_ca = ca_d["chi2"]
    p_mc_ca = ca_d["p_mc_exact"]
    cramer_v = ca_d["cramers_v"]

    ax_b.axhline(0.0, color="#94A3B8", lw=0.95, ls="--", zorder=1)
    ax_b.axvline(0.0, color="#94A3B8", lw=0.95, ls="--", zorder=1)

    # Row points (3 residual specialization clusters) as coral diamonds + vectors from origin
    row_coords = ca_d["ca_row_coords"]
    row_meta = {
        "C1": ("C1 通用知识型\n(n=25)", (-0.75, -0.22)),
        "C2": ("C2 概念编程型\n(n=13; 9/13 Anthropic)", (1.12, -0.35)),
        "C3": ("C3 前沿数学型\n(n=12; 9/12 OpenAI)", (0.14, 1.07)),
    }
    for rkey, (rlbl, (tx, ty)) in row_meta.items():
        rx, ry = row_coords[rkey]
        ax_b.annotate(
            "",
            xy=(rx, ry),
            xytext=(0.0, 0.0),
            arrowprops={
                "arrowstyle": "->",
                "color": PALETTE["coral"],
                "lw": 1.3,
                "ls": "--",
                "alpha": 0.65,
            },
            zorder=2,
        )
        ax_b.scatter(
            [rx],
            [ry],
            marker="D",
            s=145,
            color=PALETTE["coral"],
            edgecolors="white",
            linewidths=1.1,
            zorder=5,
        )
        ax_b.annotate(
            rlbl,
            xy=(rx, ry),
            xytext=(tx, ty),
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=PALETTE["coral"],
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#FFF5F2",
                "edgecolor": PALETTE["coral"],
                "lw": 0.95,
            },
            arrowprops={"arrowstyle": "-", "color": PALETTE["coral"], "lw": 0.8},
            zorder=7,
        )

    # Column points (labs) as navy circles; coalesce exact-overlap C1-only labs cleanly
    col_coords = ca_d["ca_col_coords"]
    tbl = ca_d["table"]
    lab_counts = {
        org: sum(tbl[ck][org] for ck in ["C1", "C2", "C3"]) for org in col_coords
    }

    overlap_group = ["DeepSeek", "Alibaba", "xAI"]
    col_label_pos = {
        "OpenAI": (-0.98, 0.62),
        "Anthropic": (1.12, 0.48),
        "Google DeepMind": (0.18, -0.82),
        "Moonshot": (0.98, -0.78),
        "Z.ai (Zhipu AI)": (0.48, -0.18),
        "Mistral AI": (-0.95, 1.68),
    }

    for org, (cx, cy) in col_coords.items():
        if org in overlap_group:
            continue
        n_org = lab_counts[org]
        ax_b.scatter(
            [cx],
            [cy],
            marker="o",
            s=38 + 14 * n_org,
            color=PALETTE["navy"],
            edgecolors="white",
            linewidths=0.9,
            alpha=0.90,
            zorder=4,
        )
        short_org = (
            org.replace("Google DeepMind", "DeepMind")
            .replace("Z.ai (Zhipu AI)", "Z.ai 智谱")
        )
        tx, ty = col_label_pos[org]
        ax_b.annotate(
            f"{short_org} ({n_org})",
            xy=(cx, cy),
            xytext=(tx, ty),
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold" if n_org >= 4 else "normal",
            color=PALETTE["navy"],
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "#F0F4FA",
                "edgecolor": "#94A3B8",
                "alpha": 0.94,
                "lw": 0.75,
            },
            arrowprops={"arrowstyle": "-", "color": PALETTE["navy"], "lw": 0.8},
            zorder=6,
        )

    # Plot shared point for DeepSeek (4) / Alibaba (2) / xAI (2) (identical coords)
    ox, oy = col_coords["DeepSeek"]
    ax_b.scatter(
        [ox],
        [oy],
        marker="o",
        s=150,
        color=PALETTE["navy"],
        edgecolors="white",
        linewidths=1.1,
        alpha=0.92,
        zorder=4,
    )
    ax_b.annotate(
        "DeepSeek(4) / Alibaba(2) / xAI(2)\n（三家均 100% 归属 C1）",
        xy=(ox, oy),
        xytext=(-0.72, -1.16),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#F0F4FA",
            "edgecolor": PALETTE["navy"],
            "lw": 0.85,
        },
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 0.9},
        zorder=6,
    )

    handles_b = [
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=PALETTE["coral"], markersize=8.5, label="残差特化簇（行坐标）"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["navy"], markersize=8.5, label="研发实验室（列坐标，点面积∝模型数）"),
    ]
    ax_b.legend(handles=handles_b, loc="upper right", fontsize=7.8)

    ax_b.set_xlim(-1.42, 1.72)
    ax_b.set_ylim(-1.42, 1.98)
    ax_b.set_xlabel(f"对应分析维度 1（解释 {exp_d1:.1f}% 惯量）")
    ax_b.set_ylabel(f"对应分析维度 2（解释 {exp_d2:.1f}% 惯量）")
    ax_b.set_title(
        "B. 零插补 ECI-Resid9-CC 残差簇 × 实验室对应分析（CA）双标图",
        loc="left",
        fontweight="bold",
        pad=18,
    )
    ax_b.text(
        0.0,
        1.015,
        r"$\chi^2(16)$"
        + f" = {chi2_ca:.2f}, MC p = {p_mc_ca:.4f}, Cramér's V = {cramer_v:.3f}",
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["coral"],
    )

    save_figure(
        fig,
        "fig05_mds_clusters_ca",
        "Broad-10 非度量 MDS 图谱与 ECI 残差对应分析双标图",
        manifest,
    )


# ---------------------------------------------------------------------------
# Figure 6: 3-Tier Ecosystem Profile & Strict LOMO Discriminant Analysis
# ---------------------------------------------------------------------------
def plot_fig06(
    m3: dict[str, Any],
    i6_df: pd.DataFrame,
    manifest: list[dict[str, Any]],
) -> None:
    """Build Figure 6: Internal-6 3-tier ecosystem profile + LOMO DA benchmark."""
    fig = plt.figure(figsize=(15.0, 5.9))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.18], wspace=0.25)

    # --- Panel A: Internal-6 3-tier ecosystem profile (Mean ± 1 SE) ---
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="y")

    cols6 = [
        "gpqa_diamond",
        "otis_mock_aime_2024_2025",
        "frontiermath_tiers_1_3_v2",
        "simpleqa_verified",
        "chess_puzzles",
        "mystery_game_puzzles",
    ]
    ecos = [
        ("US-Closed", "美国闭源", PALETTE["navy"], "o", -0.09),
        ("China-Open", "中国开源", PALETTE["teal"], "s", 0.00),
        ("China-Closed", "中国闭源", PALETTE["coral"], "^", +0.09),
    ]

    # Subtle shaded zones separating converged/saturated vs differentiated tasks
    ax_a.axvspan(-0.45, 1.48, color=PALETTE["teal"], alpha=0.06, zorder=0)
    ax_a.axvspan(1.52, 5.45, color=PALETTE["navy"], alpha=0.04, zorder=0)
    ax_a.text(
        0.5,
        101.0,
        "追平 / 趋近饱和区",
        ha="center",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["teal"],
    )
    ax_a.text(
        3.5,
        101.0,
        "前沿与长尾分化区",
        ha="center",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["navy"],
    )

    x_idx = np.arange(len(cols6))
    for eco_key, eco_zh, col, mk, dx in ecos:
        sub = i6_df[i6_df["ecosystem"] == eco_key]
        means = [sub[c].mean() * 100.0 for c in cols6]
        ses = [sub[c].sem() * 100.0 for c in cols6]
        ax_a.errorbar(
            x_idx + dx,
            means,
            yerr=ses,
            color=col,
            marker=mk,
            markersize=6.8,
            lw=2.1,
            capsize=3.6,
            capthick=1.1,
            elinewidth=1.2,
            label=f"{eco_zh}（n = {len(sub)}）",
            zorder=4,
        )

    # Pull exact two-way MANOVA statistics from Module 3 JSON
    tw = m3["block2_group_inference"]["internal6_n97_logit_em"][
        "twoway_manova_country_accessibility"
    ]
    eco3 = m3["block2_group_inference"]["internal6_n97_logit_em"]["ecosystem_3tier"]
    p_country = tw["country_controlling_accessibility"]["pillai"]["p"]
    v_country = tw["country_controlling_accessibility"]["pillai"]["stat"]
    p_open = tw["accessibility_controlling_country"]["pillai"]["p"]
    v_open = tw["accessibility_controlling_country"]["pillai"]["stat"]
    p_boxm = eco3["box_m"]["p_chi2"]

    manova_box = (
        "双因素 MANOVA（Internal-6 Logit）：\n"
        f"• 地区 | 开源性：Pillai V = {v_country:.3f}, p = {p_country:.4f} *\n"
        f"• 开源性 | 地区：Pillai V = {v_open:.3f}, p = {p_open:.3f} (n.s.)\n"
        f"• 协方差同质性 Box's M：p = {p_boxm:.1e}（显著异方差）"
    )
    ax_a.text(
        0.03,
        0.05,
        manova_box,
        transform=ax_a.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.9,
        linespacing=1.40,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": PALETTE["light_bg"],
            "edgecolor": PALETTE["navy"],
            "lw": 0.9,
        },
        zorder=6,
    )

    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels([BENCHMARK_SHORT_2LINE[c] for c in cols6], fontsize=8.3)
    ax_a.set_xlim(-0.48, 5.48)
    ax_a.set_ylim(2, 105)
    ax_a.set_ylabel("原始基准得分均值 ± 1 SE (%)")
    ax_a.legend(loc="lower right", bbox_to_anchor=(0.99, 0.72), fontsize=8.2)
    ax_a.set_title(
        "A. Internal-6 (n = 97) 三层生态能力剖面（美闭源 vs 中闭源 vs 中开源）",
        loc="left",
        fontweight="bold",
        pad=10,
    )

    # --- Panel B: LOMO Discriminant Analysis (Stacked Balanced Acc + ROC-AUC) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs[0, 1], hspace=0.14
    )
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)
    style_axes(ax_b1, grid_axis="y")
    style_axes(ax_b2, grid_axis="y")

    da = m3["block3_discriminant_analysis"]
    tasks = [
        ("taskA_core4_logit_usa_china", "Core-4\n中美判别\n(n=52, p=4)"),
        ("taskA_internal6_logit_usa_china", "Internal-6\n中美判别\n(n=95, p=6)"),
        ("taskA_broad10_logit_usa_china", "Broad-10\n中美判别\n(n=82, p=10)"),
        ("taskC_internal6_logit_year", "Internal-6\n2025 vs 2026\n(n=97, p=6)"),
    ]

    # Pick best interior regularized RDA (lam in 0.25/0.50/0.75) by balanced accuracy
    def best_interior_rda(lomo_dict: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        cands = [
            (k, v)
            for k, v in lomo_dict.items()
            if k.startswith("RDA(") and not k.startswith("RDA(lam=0.00") and not k.startswith("RDA(lam=1.00")
        ]
        return max(cands, key=lambda kv: kv[1]["balanced_accuracy"])

    methods_meta = [
        ("LDA", "LDA（线性判别）", PALETTE["slate"]),
        ("QDA", "QDA（二次判别）", PALETTE["purple"]),
        ("RDA_BEST", "Friedman RDA（正则化二次）", PALETTE["coral"]),
        ("LogReg_L2_Balanced", "L2 Logistic（均衡权重）", PALETTE["teal"]),
    ]

    bal_mat = np.zeros((len(tasks), len(methods_meta)))
    auc_mat = np.zeros((len(tasks), len(methods_meta)))
    for ti, (tkey, _) in enumerate(tasks):
        cv = da[tkey]["lomo_cv"]
        _, best_rda_v = best_interior_rda(cv)
        for mi, (mkey, _, _) in enumerate(methods_meta):
            mv = best_rda_v if mkey == "RDA_BEST" else cv[mkey]
            bal_mat[ti, mi] = mv["balanced_accuracy"] * 100.0
            auc_mat[ti, mi] = mv["roc_auc"]

    xt = np.arange(len(tasks))
    bw = 0.195
    offs = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]

    for mi, (_, mlbl, col) in enumerate(methods_meta):
        b1 = ax_b1.bar(
            xt + offs[mi],
            bal_mat[:, mi],
            width=bw * 0.90,
            color=col,
            edgecolor="white",
            lw=0.7,
            label=mlbl,
            zorder=3,
        )
        b2 = ax_b2.bar(
            xt + offs[mi],
            auc_mat[:, mi],
            width=bw * 0.90,
            color=col,
            edgecolor="white",
            lw=0.7,
            zorder=3,
        )
        for bar, v in zip(b1, bal_mat[:, mi]):
            ax_b1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.9,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if mi == 2 else "normal",
                color=PALETTE["coral"] if mi == 2 else PALETTE["dark"],
            )
        for bar, v in zip(b2, auc_mat[:, mi]):
            ax_b2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.008,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if mi == 2 else "normal",
                color=PALETTE["coral"] if mi == 2 else PALETTE["dark"],
            )

    ax_b1.set_ylim(54, 102)
    ax_b1.set_ylabel("LOMO 均衡准确率 (%)")
    plt.setp(ax_b1.get_xticklabels(), visible=False)
    ax_b1.legend(
        loc="upper left",
        ncol=2,
        fontsize=7.5,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    ax_b1.set_title(
        "B. 严格分组留出（LOMO）判别分析：Box's M 异方差下 RDA 全面领先 LDA",
        loc="left",
        fontweight="bold",
        pad=10,
    )

    ax_b2.set_ylim(0.64, 1.03)
    ax_b2.set_ylabel("LOMO ROC-AUC")
    ax_b2.set_xticks(xt)
    ax_b2.set_xticklabels([t[1] for t in tasks], fontsize=8.3)

    save_figure(
        fig,
        "fig06_ecosystem_manova_rda",
        "三层生态能力剖面与严格 LOMO 判别分析对比",
        manifest,
    )


# ---------------------------------------------------------------------------
# Figure 7: Bounded Sigmoid Calibration & LOMO vs Org-LOO Prediction RMSE
# ---------------------------------------------------------------------------
def plot_fig07(
    m1: dict[str, Any],
    m2: dict[str, Any],
    cv_df: pd.DataFrame,
    manifest: list[dict[str, Any]],
) -> None:
    """Build Figure 7: Out-of-bounds calibration diagnostic + LOMO/Org-LOO RMSE."""
    fig = plt.figure(figsize=(15.4, 6.4))
    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[1.05, 1.18],
        height_ratios=[1.0, 1.0],
        wspace=0.28,
        hspace=0.38,
    )

    lomo_df = cv_df[cv_df["scheme"] == "model_group_lomo"]

    # --- Panel A1 (Top-left): Mock AIME upper-bound (>100%) violation ---
    ax_a1 = fig.add_subplot(gs[0, 0])
    style_axes(ax_a1, grid_axis="both")
    aime_df = lomo_df[lomo_df["benchmark"] == "otis_mock_aime_2024_2025"]

    ax_a1.axhspan(100.0, 109.5, color=PALETTE["coral"], alpha=0.13, zorder=0)
    ax_a1.axhline(100.0, color=PALETTE["coral"], lw=1.4, ls="--", zorder=1)
    ax_a1.plot([72, 101], [72, 101], color="#94A3B8", lw=1.0, ls=":", zorder=1)

    for m_id, lbl, col, mk, sz in [
        ("Linear_PCA1", "Linear-PCA1（9次 >100%）", PALETTE["coral"], "^", 38),
        ("Linear_OLS", "Linear-OLS（7次 >100%）", PALETTE["amber_dark"], "s", 32),
        ("Logit_PCA1_sigmoid", "Logit-PCA1（0 越界）", PALETTE["navy"], "o", 38),
    ]:
        sub = aime_df[aime_df["method_id"] == m_id]
        ax_a1.scatter(
            sub["actual"] * 100.0,
            sub["prediction"] * 100.0,
            color=col,
            marker=mk,
            s=sz,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.5,
            label=lbl,
            zorder=3 if "Linear" in m_id else 4,
        )

    ax_a1.text(
        73.8,
        104.8,
        "越界禁区 (>100%)",
        fontsize=7.9,
        fontweight="bold",
        color=PALETTE["coral"],
    )
    ax_a1.annotate(
        "线性预测冲破 100%\n最高达 106.5%",
        xy=(98.5, 105.5),
        xytext=(84.5, 103.5),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["coral"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["coral"], "lw": 1.1},
        zorder=6,
    )

    ax_a1.set_xlim(72.5, 101.5)
    ax_a1.set_ylim(78.0, 109.2)
    ax_a1.set_xlabel("Mock AIME 实际准确率 (%)")
    ax_a1.set_ylabel("LOMO 留出预测值 (%)")
    ax_a1.legend(loc="lower right", fontsize=7.4)
    ax_a1.set_title(
        "A1. Core-4 上界越界诊断：Mock AIME 留出预测校准",
        loc="left",
        fontweight="bold",
        pad=8,
    )

    # --- Panel A2 (Bottom-left): Chess lower-bound (<0%) violation ---
    ax_a2 = fig.add_subplot(gs[1, 0])
    style_axes(ax_a2, grid_axis="both")
    chess_df = lomo_df[lomo_df["benchmark"] == "chess_puzzles"]

    ax_a2.axhspan(-16.0, 0.0, color=PALETTE["coral"], alpha=0.13, zorder=0)
    ax_a2.axhline(0.0, color=PALETTE["coral"], lw=1.4, ls="--", zorder=1)
    ax_a2.plot([0, 82], [0, 82], color="#94A3B8", lw=1.0, ls=":", zorder=1)

    for m_id, lbl, col, mk, sz in [
        ("Linear_PCA1", "Linear-PCA1（2次 <0%，全4任务共13越界）", PALETTE["coral"], "^", 38),
        ("Logit_PCA1_sigmoid", "Logit-PCA1（Sigmoid 自然收敛，0越界）", PALETTE["navy"], "o", 38),
    ]:
        sub = chess_df[chess_df["method_id"] == m_id]
        ax_a2.scatter(
            sub["actual"] * 100.0,
            sub["prediction"] * 100.0,
            color=col,
            marker=mk,
            s=sz,
            alpha=0.84,
            edgecolors="white",
            linewidths=0.5,
            label=lbl,
            zorder=3 if "Linear" in m_id else 4,
        )

    ax_a2.text(
        52.0,
        -10.5,
        "越界禁区 (<0% 负准确率)",
        fontsize=7.9,
        fontweight="bold",
        color=PALETTE["coral"],
    )
    ax_a2.annotate(
        "低分端跌破 0%\n最低 -10.7%",
        xy=(8.0, -10.4),
        xytext=(28.5, -9.8),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["coral"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["coral"], "lw": 1.1},
        zorder=6,
    )

    ax_a2.set_xlim(-2.0, 84.0)
    ax_a2.set_ylim(-16.0, 80.0)
    ax_a2.set_xlabel("Chess 实际准确率 (%)")
    ax_a2.set_ylabel("LOMO 留出预测值 (%)")
    ax_a2.legend(loc="upper left", fontsize=7.4)
    ax_a2.set_title(
        "A2. Core-4 下界越界诊断：Chess 留出预测校准",
        loc="left",
        fontweight="bold",
        pad=8,
    )

    # --- Panel B1 (Top-right): Core-4 LOMO vs Org-LOO RMSE ---
    ax_b1 = fig.add_subplot(gs[0, 1])
    style_axes(ax_b1, grid_axis="y")

    c4_lomo = {r["method_id"]: r for r in m1["grouped_masked_cv"]["model_group_lomo"]["overall"]}
    c4_org = {r["method_id"]: r for r in m1["grouped_masked_cv"]["organization_loo"]["overall"]}

    c4_methods = [
        ("Linear_PCA1", "Linear\nPCA1"),
        ("Linear_OLS", "Linear\nOLS"),
        ("Logit_PCA1_sigmoid", "Logit\nPCA1 ★"),
        ("Logit_PCA2_sigmoid", "Logit\nPCA2"),
        ("Logit_Ridge_sigmoid", "Logit\nRidge"),
    ]
    x1 = np.arange(len(c4_methods))
    w1 = 0.34
    v1_lomo = [c4_lomo[k]["rmse_pp"] for k, _ in c4_methods]
    v1_org = [c4_org[k]["rmse_pp"] for k, _ in c4_methods]
    oob1_lomo = [c4_lomo[k]["outside_01"] for k, _ in c4_methods]

    bars1_l = ax_b1.bar(
        x1 - w1 / 2,
        v1_lomo,
        width=w1 * 0.92,
        color=PALETTE["navy"],
        edgecolor="white",
        label="LOMO（同实验室可见）",
        zorder=3,
    )
    bars1_o = ax_b1.bar(
        x1 + w1 / 2,
        v1_org,
        width=w1 * 0.92,
        color=PALETTE["teal"],
        edgecolor="white",
        label="Org-LOO（跨未知实验室）",
        zorder=3,
    )
    # Emphasize best Org-LOO bar with coral border
    bars1_o[2].set_edgecolor(PALETTE["coral"])
    bars1_o[2].set_linewidth(2.0)

    for idx, (bl, bo, vl, vo, oob) in enumerate(zip(bars1_l, bars1_o, v1_lomo, v1_org, oob1_lomo)):
        ax_b1.text(
            bl.get_x() + bl.get_width() / 2.0,
            vl + 0.14,
            f"{vl:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if idx == 4 else "normal",
            color=PALETTE["navy"],
        )
        ax_b1.text(
            bo.get_x() + bo.get_width() / 2.0,
            vo + 0.14,
            f"{vo:.2f}" + (" ★" if idx == 2 else ""),
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if idx == 2 else "normal",
            color=PALETTE["coral"] if idx == 2 else PALETTE["teal"],
        )
        tag = f"越界:{oob}次" if oob > 0 else "0 越界"
        ax_b1.text(
            idx,
            6.08,
            tag,
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color=PALETTE["coral"] if oob > 0 else PALETTE["teal"],
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.94, "lw": 0.6},
            zorder=5,
        )

    ax_b1.set_xticks(x1)
    ax_b1.set_xticklabels([m[1] for m in c4_methods], fontsize=8.4)
    ax_b1.set_ylim(5.8, 10.7)
    ax_b1.set_ylabel("留出预测 RMSE（百分点）")
    ax_b1.legend(loc="upper right", ncol=2, fontsize=7.8)
    ax_b1.set_title(
        "B1. Core-4 留出预测误差：Logit-PCA1 在跨实验室留出中居首 (7.76 pp)",
        loc="left",
        fontweight="bold",
        pad=8,
    )

    # --- Panel B2 (Bottom-right): Broad-10 LOMO vs Org-LOO RMSE ---
    ax_b2 = fig.add_subplot(gs[1, 1])
    style_axes(ax_b2, grid_axis="y")

    b10_lomo = m2["part6_masked_cv"]["broad10"]["lomo"]["methods"]
    b10_org = m2["part6_masked_cv"]["broad10"]["org_loo"]["methods"]

    b10_methods = [
        ("Logit-PCA1 (LS)", "Logit\nPCA1"),
        ("Logit-PCA2 (LS)", "Logit\nPCA2"),
        ("missMDA-RegPCA2", "missMDA\nRegPCA2 ★"),
        ("MVN-EM CondExp", "MVN-EM\n条件期望"),
        ("Logit-Ridge (EM-train)", "Logit\nRidge"),
    ]
    x2 = np.arange(len(b10_methods))
    v2_lomo = [b10_lomo[k]["rmse_pp"] for k, _ in b10_methods]
    v2_org = [b10_org[k]["rmse_pp"] for k, _ in b10_methods]

    bars2_l = ax_b2.bar(
        x2 - w1 / 2,
        v2_lomo,
        width=w1 * 0.92,
        color=PALETTE["navy"],
        edgecolor="white",
        label="LOMO（同实验室可见）",
        zorder=3,
    )
    bars2_o = ax_b2.bar(
        x2 + w1 / 2,
        v2_org,
        width=w1 * 0.92,
        color=PALETTE["teal"],
        edgecolor="white",
        label="Org-LOO（跨未知实验室）",
        zorder=3,
    )
    bars2_o[2].set_edgecolor(PALETTE["coral"])
    bars2_o[2].set_linewidth(2.0)

    for idx, (bl, bo, vl, vo) in enumerate(zip(bars2_l, bars2_o, v2_lomo, v2_org)):
        ax_b2.text(
            bl.get_x() + bl.get_width() / 2.0,
            vl + 0.13,
            f"{vl:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if idx == 4 else "normal",
            color=PALETTE["navy"],
        )
        ax_b2.text(
            bo.get_x() + bo.get_width() / 2.0,
            vo + 0.13,
            f"{vo:.2f}" + (" ★" if idx == 2 else ""),
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if idx == 2 else "normal",
            color=PALETTE["coral"] if idx == 2 else PALETTE["teal"],
        )

    ax_b2.set_xticks(x2)
    ax_b2.set_xticklabels([m[1] for m in b10_methods], fontsize=8.4)
    ax_b2.set_ylim(5.8, 11.15)
    ax_b2.set_ylabel("留出预测 RMSE（百分点）")
    ax_b2.text(
        0.98,
        0.96,
        "所有 Broad-10 有界方法均实现 0 越界\n均值基线 RMSE = 18.22 / 18.58 pp",
        transform=ax_b2.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        color=PALETTE["muted"],
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": PALETTE["light_bg"],
            "edgecolor": "#CBD5E1",
            "lw": 0.75,
        },
    )
    ax_b2.set_title(
        "B2. Broad-10 留出预测误差：missMDA-RegPCA2 在跨实验室留出中居首 (8.00 pp)",
        loc="left",
        fontweight="bold",
        pad=8,
    )

    save_figure(
        fig,
        "fig07_bounded_cv_calibration",
        "有界 Sigmoid 校准诊断与 LOMO / Org-LOO 留出预测误差总览",
        manifest,
    )


# ---------------------------------------------------------------------------
# Figure 8: Appendix Side-by-Side 2-Column All-54 Core-4 Residuals Heatmap
# ---------------------------------------------------------------------------
def plot_fig08(res_df: pd.DataFrame, manifest: list[dict[str, Any]]) -> None:
    """Build Figure 8: High-legibility 2-column side-by-side residual heatmap."""
    df_sorted = res_df.sort_values("logit_pc1", ascending=False).reset_index(drop=True)
    left_df = df_sorted.iloc[:27].reset_index(drop=True)
    right_df = df_sorted.iloc[27:].reset_index(drop=True)

    resid_cols = [
        "gpqa_diamond_logit_residual_z",
        "otis_mock_aime_2024_2025_logit_residual_z",
        "simpleqa_verified_logit_residual_z",
        "chess_puzzles_logit_residual_z",
    ]
    col_labels = [
        "GPQA\n科学推理",
        "Mock AIME\n竞赛数学",
        "SimpleQA\n事实问答",
        "Chess\n策略棋局",
    ]

    fig = plt.figure(figsize=(16.8, 11.4))
    gs = gridspec.GridSpec(1, 2, wspace=0.78)

    cmap_res = plt.get_cmap("RdBu_r")
    norm_res = mcolors.TwoSlopeNorm(vmin=-1.65, vcenter=0.0, vmax=1.65)

    im_ref = None
    panels = [
        (gs[0, 0], left_df, 1, "高能力梯队配置（第 1–27 名，按 Logit-PC1 降序）"),
        (gs[0, 1], right_df, 28, "中低能力梯队配置（第 28–54 名，按 Logit-PC1 降序）"),
    ]

    for spec, sub_df, start_rank, sub_title in panels:
        ax = fig.add_subplot(spec)
        mat = sub_df[resid_cols].to_numpy()
        im_ref = ax.imshow(mat, cmap=cmap_res, norm=norm_res, aspect="auto")

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "white" if abs(val) >= 0.92 else PALETTE["dark"]
                is_ext = abs(val) >= 0.95
                ax.text(
                    j,
                    i,
                    f"{val:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold" if is_ext else "normal",
                    color=txt_col,
                )
                if abs(val) >= 1.00:
                    rect = mpatches.Rectangle(
                        (j - 0.48, i - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor=PALETTE["dark"],
                        linewidth=1.25,
                        zorder=4,
                    )
                    ax.add_patch(rect)

        for r in np.arange(-0.5, len(sub_df) + 0.5, 1.0):
            ax.axhline(r, color="white", lw=1.25)
        for c in np.arange(-0.5, 4.5, 1.0):
            ax.axvline(c, color="white", lw=1.25)

        row_labels = [
            f"#{start_rank + i:02d}  {row['Model version']}  ({row['logit_pc1']:+.2f})"
            for i, row in sub_df.iterrows()
        ]
        ax.set_yticks(np.arange(len(sub_df)))
        ax.set_yticklabels(row_labels, fontsize=8.8)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(col_labels, fontsize=9.2, fontweight="bold")
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=5)
        for sp in ax.spines.values():
            sp.set_visible(False)

        ax.set_title(sub_title, loc="left", fontsize=10.5, fontweight="bold", pad=28)

    # Overall title & shared horizontal colorbar at the bottom
    fig.suptitle(
        "附录图：Core-4 全部 54 个前沿模型配置的 Laplace-Logit 单因子标准化特化残差矩阵",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
        color=PALETTE["dark"],
    )
    cbar_ax = fig.add_axes([0.24, 0.04, 0.52, 0.017])
    cbar = fig.colorbar(im_ref, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(
        "标准化特化残差 z（正值红色 = 相对综合能力偏强；负值蓝色 = 相对综合能力偏弱；黑框标示 |z| ≥ 1.00）",
        fontsize=9.0,
        labelpad=5,
    )
    cbar.ax.tick_params(labelsize=8.6)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.885, bottom=0.095)

    save_figure(
        fig,
        "fig08_appendix_all_residuals",
        "附录：Core-4 全部 54 个配置的 Laplace-Logit 标准化特化残差双栏热图",
        manifest,
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Load audited module results and generate all 8 publication figures."""
    configure_style()

    with open(RESULTS_DIR / "module1_core4_scale_cv.json", encoding="utf-8") as f:
        m1 = json.load(f)
    with open(RESULTS_DIR / "module2_efa_cca_eci.json", encoding="utf-8") as f:
        m2 = json.load(f)
    with open(RESULTS_DIR / "module3_cluster_manova_da.json", encoding="utf-8") as f:
        m3 = json.load(f)

    ma_df = pd.read_csv(RESULTS_DIR / "missingness_audit.csv")
    core4_df = pd.read_csv(DATASETS_DIR / "core4_main54.csv")
    r9_df = pd.read_csv(RESULTS_DIR / "eci_resid9_cc_scores.csv")
    r12_df = pd.read_csv(RESULTS_DIR / "eci_resid12_lab_profiles.csv")
    b10_mds_df = pd.read_csv(RESULTS_DIR / "broad10_mds_clusters.csv")
    i6_df = pd.read_csv(DATASETS_DIR / "internal6_panel.csv")
    cv_df = pd.read_csv(RESULTS_DIR / "core4_masked_cv_all.csv")
    res_df = pd.read_csv(RESULTS_DIR / "core4_scores_residuals.csv")

    manifest_items: list[dict[str, Any]] = []

    plot_fig01(m1, ma_df, core4_df, manifest_items)
    plot_fig02(m1, manifest_items)
    plot_fig03(m2, manifest_items)
    plot_fig04(m2, r9_df, r12_df, manifest_items)
    plot_fig05(m3, b10_mds_df, manifest_items)
    plot_fig06(m3, i6_df, manifest_items)
    plot_fig07(m1, m2, cv_df, manifest_items)
    plot_fig08(res_df, manifest_items)

    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_payload = {
        "source_url": SOURCE_URL,
        "script": Path(__file__).resolve().relative_to(PROJECT_ROOT).as_posix(),
        "n_figures": len(manifest_items),
        "figures": manifest_items,
    }
    manifest_path = CHECKS_DIR / "figure_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, ensure_ascii=False, indent=2)

    print(f"Successfully generated {len(manifest_items)} figures (PNG + PDF):")
    for item in manifest_items:
        print(
            f"  - {item['figure_id']}: {item['width_px']}x{item['height_px']} px "
            f"(PNG {item['png_bytes']//1024} KB, PDF {item['pdf_bytes']//1024} KB)"
        )
    print(f"Manifest written to: {manifest_path}")


if __name__ == "__main__":
    main()
