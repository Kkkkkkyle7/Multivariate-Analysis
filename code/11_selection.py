"""Within-lab selection from script 08's masked leave-one-lab-out predictions."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sensitivity"
METRICS = ["hit1", "hit3", "loss1", "loss3"]


def shortlist(actual, scores, k):
    """Uniform tie breaking at cutoff, exact even for random ranking."""
    cutoff = np.sort(scores)[-k]
    fixed = np.flatnonzero(scores > cutoff).tolist()
    ties = np.flatnonzero(scores == cutoff)
    best = np.array(
        [max(actual[fixed + list(draw)]) for draw in combinations(ties, k - len(fixed))]
    )
    loss = actual.max() - best
    return (loss == 0).mean(), loss.mean()


def evaluate(panel):
    data = pd.read_csv(
        ROOT / f"results/datasets/{panel}_panel.csv", index_col=0, float_precision="round_trip"
    )
    x = data.iloc[:, : data.columns.get_loc("organization")] * 100
    cells = pd.read_csv(OUT / f"{panel}_paired_cells.csv", float_precision="round_trip")
    assert x.index.is_unique and not cells.duplicated(["model", "task"]).any()
    assert len(cells) == x.count().sum()
    for (lab, task), g in cells.groupby(["lab", "task"]):
        rows = x.loc[g.model]
        assert data.loc[g.model, "organization"].eq(lab).all()
        np.testing.assert_array_equal(rows[task], g.actual)
        rest = rows.drop(columns=task)
        for sample in ("observed", "complete"):
            keep = (
                rest.notna().all(axis=1).to_numpy()
                if sample == "complete"
                else np.ones(len(g), bool)
            )
            test = g.loc[keep]
            if len(test) < 4:
                continue
            actual = test.actual.to_numpy()
            rules = {
                "random": np.zeros(len(test)),
                "mean": rest.loc[keep].mean(axis=1).to_numpy(),
                "pca1": test.pred1.to_numpy(),
                "pca2": test.pred2.to_numpy(),
            }
            for rule, scores in rules.items():
                assert np.isfinite(scores).all()
                hit1, loss1 = shortlist(actual, scores, 1)
                hit3, loss3 = shortlist(actual, scores, 3)
                assert 0 <= hit1 <= hit3 <= 1 and 0 <= loss3 <= loss1 + 1e-10
                sse = test["se" + rule[-1]].sum() if rule.startswith("pca") else np.nan
                yield dict(
                    sse=sse,
                    panel=panel,
                    sample=sample,
                    lab=lab,
                    task=task,
                    rule=rule,
                    n=len(test),
                    best=actual.max(),
                    n_best=sum(actual == actual.max()),
                    hit1=hit1,
                    hit3=hit3,
                    loss1=loss1,
                    loss3=loss3,
                )


def summarize(events):
    for (panel, sample, rule), g in events.groupby(["panel", "sample", "rule"]):
        for weighting in ("event", "lab", "six_plus"):
            sub = g[g.n >= 6] if weighting == "six_plus" else g
            if sub.empty:
                continue
            values = sub[METRICS]
            if weighting == "lab":
                values = values.groupby(sub.lab).mean()
            # Pool squared prediction errors over the exact same eligible cells.
            rmse = np.sqrt(sub.sse.sum(min_count=1) / sub.n.sum())
            yield dict(
                pooled_rmse=rmse,
                panel=panel,
                sample=sample,
                rule=rule,
                weighting=weighting,
                events=len(sub),
                labs=sub.lab.nunique(),
                tasks=sub.task.nunique(),
                n_min=sub.n.min(),
                n_max=sub.n.max(),
                candidates=sub.n.sum(),
                **values.mean().to_dict(),
            )


def main():
    events = pd.DataFrame(r for panel in ("internal6", "broad10") for r in evaluate(panel))
    summary = pd.DataFrame(summarize(events))
    events.to_csv(OUT / "selection_events.csv", index=False)
    summary.to_csv(OUT / "selection_summary.csv", index=False)
    print(summary.query("weighting == 'event'").to_string(index=False))
    rows = []
    for panel, label in [("internal6", "六项"), ("broad10", "十项")]:
        subset = summary.query("panel == @panel and sample == 'observed' and weighting == 'event'")
        for rule, method in [
            ("random", "随机"),
            ("mean", "均分"),
            ("pca1", "一维"),
            ("pca2", "二维"),
        ]:
            r = subset.set_index("rule").loc[rule]
            rows.append(
                f"{label if rule == 'random' else ''} & {method} & {100*r.hit1:.1f}"
                f" & {100*r.hit3:.1f} & {r.loss1:.2f} & {r.loss3:.2f}" + r"\\"
            )
        if panel == "internal6":
            rows.append(r"\midrule")
    (ROOT / "paper/selection_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
