#!/usr/bin/env python3
"""Master one-click reproduction pipeline for Applied Multivariate Analysis final project.

Public Data Source:
    Epoch AI Capabilities & Benchmarking Hub (frozen snapshot 2026-11-14)
    Download URL: https://epoch.ai/data/benchmark_data.zip
    Local Frozen Archive: data/Epoch_benchmark_data_20261114.zip
    Expected SHA256: 2c3df4dba84e0259e16dc02d77d66567bcdb606959b5b8faa288c38fa8368bc4

Execution Order:
    1. code/common_data.py              -> Build & SHA256-verify nested cohort datasets
    2. code/01_core4_scale_cv.py        -> Core-4 scale diagnostics, stderr MC, bounded CV
    3. code/02_multidomain_efa_cca_eci.py -> Missingness, MVN-EM, EFA/Bifactor, CCA, ECI fingerprints, missMDA CV
    4. code/03_cluster_manova_da.py     -> SMACOF MDS, Ward/GMM/CA, Box's M/MANOVA/PERMANOVA, Friedman RDA
    5. code/04_dual_verify.py           -> Independent dual-implementation check (Python 3.13 + statsmodels)
    6. code/05_plot_figures.py          -> Generate 8 Chinese 300-DPI figures (PNG + PDF)
    7. code/06_build_tables_macros.py   -> Run 07–10, export macros and tables, render figures
    8. xelatex paper/main.tex (up to 3 passes)      -> Compile final PDF report
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
PAPER_DIR = ROOT / "paper"
DATA_ZIP = ROOT / "data" / "Epoch_benchmark_data_20261114.zip"
SOURCE_URL = "https://epoch.ai/data/benchmark_data.zip"

def detect_verify_python(explicit: str | None) -> str | None:
    """Locate a Python interpreter that has statsmodels installed."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    else:
        env_py = os.environ.get("VERIFY_PYTHON")
        if env_py:
            candidates.append(env_py)
        candidates.append(sys.executable)
        for name in ("python3", "python"):
            found = shutil.which(name)
            if found and found not in candidates:
                candidates.append(found)
    for cand in candidates:
        if not cand or not Path(cand).exists():
            continue
        res = subprocess.run(
            [cand, "-c", "import statsmodels; print(statsmodels.__version__)"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return cand
    return None


def run_step(label: str, cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    """Execute one pipeline stage with timing and strict error checking."""
    print(f"\n{'=' * 72}\n[RUN] {label}\n      CMD: {' '.join(cmd)}\n{'=' * 72}")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, check=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed (exit {proc.returncode}): {label}")
    print(f"[OK]  {label} completed in {dt:.1f}s.")


def compile_paper(env: dict[str, str]) -> None:
    """Publish the report only after compilation passes succeed."""
    xelatex = shutil.which("xelatex") or "/Library/TeX/texbin/xelatex"
    if not Path(xelatex).exists():
        raise FileNotFoundError("xelatex not found in PATH or /Library/TeX/texbin/xelatex.")
    for pass_i in (1, 2, 3):
        run_step(
            f"8/8 XeLaTeX Compilation (Pass {pass_i})",
            [xelatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            PAPER_DIR,
            env,
        )
        log = (PAPER_DIR / "main.log").read_text(encoding="utf-8", errors="replace")
        if pass_i >= 2 and "Rerun to get cross-references right" not in log:
            break
    shutil.copyfile(PAPER_DIR / "main.pdf", ROOT / "多元统计分析.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all analyses, figures, tables, and PDF.")
    parser.add_argument(
        "--primary-python",
        default=sys.executable,
        help="Python executable for main modeling/plotting modules (default: current interpreter).",
    )
    parser.add_argument(
        "--verify-python",
        default=None,
        help="Independent Python executable with statsmodels for 04_dual_verify.py.",
    )
    parser.add_argument("--skip-verify", action="store_true", help="Skip 04_dual_verify.py.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paper-only", action="store_true", help="Compile the existing manuscript without rerunning analyses.")
    mode.add_argument("--skip-pdf", action="store_true", help="Skip XeLaTeX PDF compilation.")
    args = parser.parse_args()

    if args.paper_only:
        compile_paper(os.environ.copy())
        return

    if not DATA_ZIP.exists():
        raise FileNotFoundError(
            f"Frozen data archive not found: {DATA_ZIP}\n"
            f"Public benchmark data URL: {SOURCE_URL}"
        )

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

    primary_steps = [
        ("1/8 Shared Data Pipeline & Cohort Builder", "common_data.py"),
        ("2/8 Module 1: Core-4 Scale Diagnostics, stderr MC & Bounded CV", "01_core4_scale_cv.py"),
        ("3/8 Module 2: Missingness, EFA/Bifactor, CCA, ECI Fingerprints & missMDA CV", "02_multidomain_efa_cca_eci.py"),
        ("4/8 Module 3: MDS, Ward/GMM/CA, MANOVA/PERMANOVA & Friedman RDA", "03_cluster_manova_da.py"),
    ]
    for label, script in primary_steps:
        run_step(label, [args.primary_python, str(CODE_DIR / script)], ROOT, env)

    if not args.skip_verify:
        vpy = detect_verify_python(args.verify_python)
        if vpy is None:
            print("[WARN] No Python with statsmodels found; skipping 04_dual_verify.py.")
        else:
            run_step(
                "5/8 Module 4: Independent Dual-Implementation Verification (statsmodels/SVD/QR)",
                [vpy, str(CODE_DIR / "04_dual_verify.py")],
                ROOT,
                env,
            )

    run_step("6/8 Module 5: Chinese 300-DPI Academic Figures", [args.primary_python, str(CODE_DIR / "05_plot_figures.py")], ROOT, env)

    for script, extra in [
        ("07_ecv_bootstrap.py", []),
        ("08_paired_sensitivity.py", []),
        ("09_rotation_check.py", []),
        ("09_rotation_check.py", ["--starts", "6"]),
        ("10_paper_estimates.py", []),
        ("11_selection.py", []),
        ("12_selection_heterogeneity.py", []),
    ]:
        run_step(f"7/8 Sensitivity analysis: {script}", [args.primary_python, str(CODE_DIR / script), *extra], ROOT, env)
    run_step("7/8 Module 6: LaTeX Macros & Booktabs Tables", [args.primary_python, str(CODE_DIR / "06_build_tables_macros.py")], ROOT, env)
    run_step("7/8 Paper figures", [args.primary_python, str(PAPER_DIR / "draw.py")], ROOT, env)
    if not args.skip_pdf:
        compile_paper(env)

    print("\n[DONE] Full reproduction pipeline finished successfully.")


if __name__ == "__main__":
    main()
