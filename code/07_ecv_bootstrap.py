"""Model-group bootstrap of the ten-task ECV. Run from the repository root."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
from importlib import import_module
from concurrent.futures import ProcessPoolExecutor
import argparse
import time
import json
import numpy as np
import pandas as pd
import common_data as cd

model = import_module("02_multidomain_efa_cca_eci")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sensitivity"
SEED = 20261224


def estimate(args):
    index, x = args
    seed = model.SEED + 3
    em = cd.mvn_em(x, max_iter=2000, tol=1e-9, ridge=1e-7)
    r = em["corr"]
    fit = model.fit_ml_efa(r, len(x), 3, cd.BROAD10_COLS, seed=seed)
    rot = model.oblimin_rotation(fit["loadings_unrotated"], seed=seed)
    sl = model.schmid_leiman(rot["pattern"], rot["phi"], fit["uniquenesses"], r, cd.BROAD10_COLS)
    ecv = sl["ecv"]
    if not np.isfinite(ecv) or not 0 <= ecv <= 1:
        raise ArithmeticError(f"Invalid ECV at draw {index}")
    return dict(draw=index, ecv=ecv, **sl["item_ecv"], em_converged=em["converged"],
                rotation_converged=rot["converged"], boundary=fit["heywood"],
                higher_boundary=bool(max(abs(np.array(sl["second_order_gamma"]))) >= np.sqrt(.995)-1e-6),
                repro_diff=sl["repro_diff_frob"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    cd.verify_archive()
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(ROOT/"results/datasets/broad10_panel.csv", index_col=0, float_precision="round_trip")
    x = cd.laplace_logit(frame[cd.BROAD10_COLS].to_numpy(), eps=.005)
    assert x.shape == (83, 10) and frame.index.is_unique
    t = time.monotonic()
    base = estimate((0, x))
    archived = json.loads((ROOT/"results/module2_efa_cca_eci.json").read_text(encoding="utf8"))
    target = archived["part3_efa_oblimin_bifactor"]["broad10_em"]["schmid_leiman"]["ecv"]
    print("Full sample:", base, "elapsed", time.monotonic()-t, flush=True)
    np.testing.assert_allclose(base["ecv"], target, atol=2e-5)
    ids = np.random.default_rng(SEED).integers(len(x), size=(args.draws, len(x)))
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item in pool.map(estimate, ((i, x[idx]) for i, idx in enumerate(ids, 1))):
            records.append(item)
            if len(records) % 25 == 0:
                print(len(records), round(time.monotonic()-t, 1), flush=True)
    data = pd.DataFrame(records)
    data.to_csv(OUT/"ecv_bootstrap.csv", index=False)
    print(data[["em_converged", "rotation_converged", "boundary", "higher_boundary"]].sum())
    print(data[["ecv", "simpleqa_verified"]].quantile([.025,.5,.975]))


if __name__ == "__main__":
    main()
