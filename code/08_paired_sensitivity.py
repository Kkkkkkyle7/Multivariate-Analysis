"""Leave-one-lab-out PERMANOVA and paired organization-level prediction comparisons."""
from importlib import import_module
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import common_data as cd

model = import_module("02_multidomain_efa_cca_eci")
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "sensitivity"
SEED = 20261224


def labs():
    df = pd.read_csv(RESULTS/"datasets/eci_resid9_cc_panel.csv", index_col=0, float_precision="round_trip")
    assert df.shape[0] == 50 and df.columns[9] == "organization"
    x = df.iloc[:, :9]
    z = (x-x.mean())/x.std(ddof=1)
    group = df.organization
    eligible = group.map(group.value_counts()) >= 3
    assert eligible.sum() == 43 and group[eligible].nunique() == 5
    estimates = []
    for i, lab in enumerate(["All", *sorted(group[eligible].unique())]):
        keep = eligible & (group != lab)
        values = z.loc[keep].to_numpy()
        labels = group[keep].values
        result = model.pillai_manova_and_permanova(values, labels, n_perm=5000,
                                                     seed=model.SEED + 153 + i)
        total = np.sum((values-values.mean(axis=0))**2)
        within = np.sum((z.loc[keep] - z.loc[keep].groupby(labels).transform("mean")).values**2)
        np.testing.assert_allclose(1-within/total, result["permanova_r2"])
        estimates.append(dict(omitted=lab, n=len(values), groups=result["n_groups"],
                              r2=result["permanova_r2"], p=result["permanova_p_perm"]))
    table = pd.DataFrame(estimates)
    assert round(table.r2.iloc[0], 3) == .366
    table.to_csv(OUT/"lab_deletion.csv", index=False)
    print(table.to_string(index=False))


def predict(panel):
    df = pd.read_csv(RESULTS/f"datasets/{panel}_panel.csv", index_col=0, float_precision="round_trip")
    tasks = list(df.columns[:df.columns.get_loc("organization")])
    org = df.organization.fillna("Unknown").to_numpy()
    raw = df[tasks].to_numpy()
    x = cd.laplace_logit(raw, eps=.005)
    rows = []
    for lab in sorted(set(org)):
        train = x[org != lab]
        fits = [model.fit_missmda_reg_pca(train, ncp=k) for k in (1, 2)]
        for i in np.flatnonzero(org == lab):
            observed = np.flatnonzero(np.isfinite(x[i]))
            for j in observed:
                visible = observed[observed != j]
                row = x[i].copy()
                row[j] = np.nan
                logits = [model.predict_missmda_cell(fit, row, visible, j) for fit in fits]
                pred1, pred2 = 100*cd.pure_sigmoid(np.asarray(logits))
                rows.append([lab, df.index[i], tasks[j], 100*raw[i,j], pred1, pred2])
    d = pd.DataFrame(rows, columns=["lab", "model", "task", "actual", "pred1", "pred2"])
    assert len(d) == np.isfinite(x).sum() and not d.duplicated(["model", "task"]).any()
    ref = json.loads((RESULTS/"module2_efa_cca_eci.json").read_text(encoding="utf8"))
    for k in [1, 2]:
        d[f"se{k}"] = (d[f"pred{k}"]-d.actual)**2
        archived = ref["part6_masked_cv"][panel]["org_loo"]["methods"][f"missMDA-RegPCA{k}"]
        np.testing.assert_allclose(np.sqrt(d[f"se{k}"].mean()), archived["rmse_pp"], atol=1e-7)
        for task, value in archived["per_benchmark_rmse_pp"].items():
            np.testing.assert_allclose(np.sqrt(d.loc[d.task == task, f"se{k}"].mean()), value, atol=1e-7)
    d.to_csv(OUT/f"{panel}_paired_cells.csv", index=False)
    return d


def summarize(data, key):
    g = data.groupby(key)
    res = g.agg(n=("actual", "size"), sse1=("se1", "sum"), sse2=("se2", "sum"))
    for k in [1, 2]:
        res[f"rmse{k}"] = np.sqrt(res[f"sse{k}"]/res.n)
    res["gain"] = res.rmse1 - res.rmse2
    res["sse_gain"] = res.sse1 - res.sse2
    return res


def paired(panel):
    data = predict(panel)
    by_lab = summarize(data, "lab")
    by_task = summarize(data, "task")
    # Swapping an entire institution's predictions leaves the pooled denominator
    # fixed. The absolute RMSE gap increases monotonically with the absolute SSE gap.
    delta = by_lab.sse_gain.to_numpy()
    n = len(delta)
    signs = 1 - 2*((np.arange(2**n)[:,None] >> np.arange(n)) & 1)
    p = np.mean(np.abs(signs @ delta) >= abs(delta.sum())-1e-9)
    weights = np.random.default_rng(SEED+n).multinomial(n, np.full(n, 1/n), size=20000)
    counts = weights @ by_lab.n.to_numpy()
    boot = [np.sqrt((weights @ by_lab[f"sse{k}"].to_numpy())/counts) for k in [1, 2]]
    lo, hi = np.quantile(boot[0]-boot[1], [.025,.975])
    r1, r2 = np.sqrt(data.se1.mean()), np.sqrt(data.se2.mean())
    assert np.isclose(by_task.sse_gain.sum(), delta.sum())
    # Signed contributions to the pooled RMSE gain, sum exactly to r1-r2.
    by_task["contribution"] = by_task.sse_gain/(len(data)*(r1+r2))
    assert np.isclose(by_task.contribution.sum(), r1-r2)
    # Recompute the pooled gap without each institution's test records, keeping
    # predictions fixed. This changes evaluation weights, not the training folds.
    by_lab["gain_without_test_lab"] = (
        np.sqrt((data.se1.sum()-by_lab.sse1)/(len(data)-by_lab.n))
        - np.sqrt((data.se2.sum()-by_lab.sse2)/(len(data)-by_lab.n)))
    by_lab.to_csv(OUT/f"{panel}_by_lab.csv")
    by_task.to_csv(OUT/f"{panel}_by_task.csv")
    print(panel, by_lab[["n","gain"]], by_task[["n","gain","contribution"]], sep="\n")
    return dict(panel=panel, n=len(data), labs=n, better=int((delta>0).sum()),
                rmse1=r1, rmse2=r2, gain=r1-r2, lo=lo, hi=hi, p=p,
                equal_lab_gain=by_lab.gain.mean(),
                sign_test=binomtest(int((delta>0).sum()), int((delta!=0).sum())).pvalue)


if __name__ == "__main__":
    cd.verify_archive()
    OUT.mkdir(parents=True, exist_ok=True)
    labs()
    summary = pd.DataFrame([paired(panel) for panel in ("internal6","broad10")])
    summary.to_csv(OUT/"paired_summary.csv", index=False)
    print(summary.to_string(index=False))
