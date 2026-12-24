"""Numerical check of Quartimin rotations on the same bootstrap draws."""
from importlib import import_module
from concurrent.futures import ProcessPoolExecutor
import argparse
import time

boot = import_module("07_ecv_bootstrap")
import numpy as np
import pandas as pd
from scipy.optimize import minimize, least_squares
from numpy.linalg import norm
import common_data as cd

model = boot.model


def normalize(flat):
    matrix = flat.reshape(3, 3)
    return matrix / norm(matrix, axis=0)


def objective(flat, a):
    t = normalize(flat)
    inv = np.linalg.inv(t)
    l = a @ inv.T
    sq = l*l
    other = sq.sum(axis=1, keepdims=True)-sq
    grad = -inv.T @ (l*other).T @ l
    projected = grad-t*(t*grad).sum(axis=0)
    return (sq*other).sum()/4, (projected/norm(flat.reshape(3, 3), axis=0)).ravel()


def check(args, details=False):
    i, x, starts_count = args
    em = cd.mvn_em(x, max_iter=2000, tol=1e-9, ridge=1e-7)
    r = em["corr"]
    fit = model.fit_ml_efa(r, len(x), 3, cd.BROAD10_COLS, seed=model.SEED+3)
    a = fit["loadings_unrotated"]
    rng = np.random.default_rng(model.SEED+3+31*3 if starts_count == 14 else boot.SEED+1)
    starts = [np.eye(3), model.varimax_rotation(a, normalize=False)["T"]]
    starts += [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(starts_count - 2)]
    opts = dict(maxiter=1000, ftol=1e-15, gtol=1e-10)
    candidates = [minimize(objective, t.flatten(), args=(a,), jac=True, method="L-BFGS-B",
                           options=opts) for t in starts]
    t = normalize(min(candidates, key=lambda res: res.fun).x)
    # Refine the projected gradient at a stationary point, enforcing unit columns.
    def score(flat):
        mat = flat.reshape(3, 3)
        return np.r_[objective(flat, a)[1], norm(mat, axis=0)-1]
    sol = least_squares(score, t.ravel(), gtol=1e-13, ftol=1e-13, xtol=1e-13, max_nfev=80)
    t = normalize(sol.x)
    loss, grad = objective(t.flatten(), a)
    pattern = a @ np.linalg.inv(t).T
    # Axis signs are arbitrary. Orient Phi to its leading eigenvector so that
    # the positive-root second-order formula also works after sign reversals.
    phi = t.T @ t
    signs = np.where(np.linalg.eigh(phi)[1][:,-1] >= 0, 1., -1.)
    t *= signs
    sl = model.schmid_leiman(pattern*signs, t.T@t, fit["uniquenesses"], r, cd.BROAD10_COLS)
    if norm(grad) >= 1e-9 or not em["converged"] or not np.isfinite(sl["ecv"]):
        raise ArithmeticError(f"Check convergence for draw {i}.")
    if details:
        # Present the complete-sample solution in descending factor contribution.
        pattern *= signs
        phi = t.T @ t
        order = np.argsort(np.sum(pattern*(pattern@phi), axis=0))[::-1]
        pattern = pattern[:, order]
        if pattern.sum() < 0:
            pattern *= -1
        phi = phi[np.ix_(order, order)]
        sl = model.schmid_leiman(pattern, phi, fit["uniquenesses"], r, cd.BROAD10_COLS)
        return dict(pattern=dict(zip(cd.BROAD10_COLS, pattern.tolist())), phi=phi.tolist(),
                    gradient=float(norm(grad)), criterion=float(loss),
                    schmid_leiman={k: v for k, v in sl.items() if k not in ("g_vector","group_matrix")})
    return dict(draw=i, ecv=sl["ecv"], **sl["item_ecv"],
                boundary=fit["heywood"], higher_boundary=bool(max(abs(np.array(sl["second_order_gamma"]))) >= np.sqrt(.995)-1e-6),
                gradient=norm(grad), criterion=loss, em_converged=em["converged"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--starts", type=int, default=14, choices=(6, 14))
    args = parser.parse_args()
    cd.verify_archive()
    boot.OUT.mkdir(exist_ok=True, parents=True)
    frame = pd.read_csv(boot.ROOT/"results/datasets/broad10_panel.csv", index_col=0,
                        float_precision="round_trip")
    x = cd.laplace_logit(frame[cd.BROAD10_COLS].to_numpy(), eps=.005)
    ids = np.random.default_rng(boot.SEED).integers(len(x), size=(args.draws, len(x)))
    start = time.monotonic()
    records = [check((0, x, args.starts))]
    print("Full sample", records[0], flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item in pool.map(check, ((i, x[idx], args.starts) for i, idx in enumerate(ids, 1))):
            records.append(item)
            if len(records) % 100 == 0:
                print(len(records), round(time.monotonic()-start, 1), flush=True)
    out = pd.DataFrame(records)
    filename = "rotation_check.csv" if args.starts == 14 else "rotation_six_starts.csv"
    out.to_csv(boot.OUT/filename, index=False)
    print(out.gradient.max(), out.em_converged.sum())
    print(out.iloc[1:].ecv.quantile([.025,.5,.975]))
