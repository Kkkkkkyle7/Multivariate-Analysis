"""Post-hoc diagnostics of within-lab selection. All ranking inputs exclude the target."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "sensitivity"


def disagreement(visible):
    """Fraction of (model pair, task pair) comparisons with opposite strict orders."""
    i, j = np.triu_indices(len(visible), 1)
    delta = visible[i] - visible[j]
    wins = (delta > 0).sum(1)
    losses = (delta < 0).sum(1)
    count = wins + losses
    pairs = int((count * (count - 1)).sum() // 2)
    flips = int(wins @ losses)
    assert pairs > 0
    return flips, pairs


def scores(actual, ranking):
    # No ties in these rankings on the frozen panels. Never break ties by row order.
    assert ranking.is_unique and ranking.notna().all()
    ordered = actual.loc[ranking.sort_values(ascending=False).index].to_numpy()
    return ordered, ordered.max() - ordered[0], ordered.max() - ordered[:3].max()


def subsample(ordered, size):
    """Exact expectations over subsets, retaining the visible-mean order."""
    idx = np.fromiter(combinations(range(len(ordered)), size), dtype=(np.int32, size))
    subset = ordered[idx]
    best = subset.max(axis=1)
    one = best - subset[:, 0]
    three = best - subset[:, :3].max(axis=1)
    return dict(
        size=size,
        subsets=len(idx),
        hit1=(one == 0).mean(),
        hit3=(three == 0).mean(),
        loss1=one.mean(),
        loss3=three.mean(),
    )


def diagnostics():
    reference = pd.read_csv(OUT / "selection_events.csv").query(
        "sample == 'observed' and rule == 'mean'"
    )
    records, subsets = [], []
    for panel, events in reference.groupby("panel"):
        data = pd.read_csv(
            RESULTS / f"datasets/{panel}_panel.csv", index_col=0, float_precision="round_trip"
        )
        x = data.iloc[:, : data.columns.get_loc("organization")] * 100
        for r in events.itertuples():
            key = dict(panel=panel, lab=r.lab, task=r.task)
            test = data.organization == r.lab
            group = x.loc[test & x[r.task].notna()]
            assert len(group) == r.n
            visible = group.drop(columns=r.task)
            train = x.loc[~test, visible.columns]
            raw = visible.mean(axis=1)
            adjusted = (visible - train.mean()).mean(axis=1)
            flips, pairs = disagreement(visible.to_numpy())
            outcome = group[r.task]
            order, loss1, loss3 = scores(outcome, raw)
            np.testing.assert_allclose([loss1, loss3], [r.loss1, r.loss3], atol=1e-10)
            _, ctr1, ctr3 = scores(outcome, adjusted)
            records.append(
                dict(
                    **key,
                    n=r.n,
                    rho=raw.corr(outcome, method="spearman"),
                    flips=flips,
                    pairs=pairs,
                    discord=flips / pairs,
                    loss1=loss1,
                    loss3=loss3,
                    gain=loss1 - loss3,
                    centered_loss1=ctr1,
                    centered_loss3=ctr3,
                    centered_hit1=int(ctr1 == 0),
                    centered_hit3=int(ctr3 == 0),
                )
            )
            if r.n >= 6:
                for size in (4, 6):
                    subsets.append(dict(**key, **subsample(order, size)))
    return pd.DataFrame(records), pd.DataFrame(subsets)


def main():
    events, subsets = diagnostics()
    labs = (
        events.groupby(["panel", "lab"])
        .agg(
            events=("n", "size"),
            mean_n=("n", "mean"),
            rho=("rho", "mean"),
            discord=("discord", "mean"),
            loss1=("loss1", "mean"),
            loss3=("loss3", "mean"),
            gain=("gain", "mean"),
            total_gain=("gain", "sum"),
            centered_loss1=("centered_loss1", "mean"),
            centered_loss3=("centered_loss3", "mean"),
        )
        .reset_index()
    )
    labs["share"] = labs.total_gain / labs.groupby("panel").total_gain.transform("sum")
    stats = []
    for panel, g in labs.groupby("panel"):

        def rank_corr(df):
            return df.discord.corr(df.gain, method="spearman")

        deleted = [rank_corr(g.drop(i)) for i in g.index]
        largest = g.nlargest(2, "total_gain")
        e = events[events.panel == panel]
        rest = e[~e.lab.isin(largest.lab)]
        stats.append(
            dict(
                panel=panel,
                labs=len(g),
                events=len(e),
                rho=rank_corr(g),
                centered_rho=g.discord.corr(g.centered_loss1 - g.centered_loss3, method="spearman"),
                min_delete=min(deleted),
                max_delete=max(deleted),
                largest_two=" / ".join(largest.lab),
                share=largest.share.sum(),
                rest_n=len(rest),
                rest_loss1=rest.loss1.mean(),
                rest_loss3=rest.loss3.mean(),
                centered_hit1=e.centered_hit1.sum(),
                centered_hit3=e.centered_hit3.sum(),
                centered_loss1=e.centered_loss1.mean(),
                centered_loss3=e.centered_loss3.mean(),
                improved=(e.loss1 > e.centered_loss1).sum(),
                worse=(e.loss1 < e.centered_loss1).sum(),
            )
        )
    stats = pd.DataFrame(stats)
    by_size = (
        subsets.groupby(["panel", "size"])
        .agg(
            events=("lab", "size"),
            labs=("lab", "nunique"),
            hit1=("hit1", "mean"),
            hit3=("hit3", "mean"),
            loss1=("loss1", "mean"),
            loss3=("loss3", "mean"),
        )
        .reset_index()
    )
    for name, df in [
        ("events", events),
        ("labs", labs),
        ("summary", stats),
        ("subsets", subsets),
        ("sizes", by_size),
    ]:
        df.to_csv(OUT / f"heterogeneity_{name}.csv", index=False, float_format="%.12g")
    for df in (labs, stats, by_size):
        print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
