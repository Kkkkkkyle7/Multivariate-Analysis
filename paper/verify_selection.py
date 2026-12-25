"""Independent rank probabilities for the frozen panels and their held-out predictions."""

import csv, math, statistics, itertools
from pathlib import Path


def read(path):
    with open(Path(__file__).resolve().parents[1] / path, encoding="utf8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    base = Path("results/sensitivity")
    rows = read(base / "selection_events.csv")
    summary = read(base / "selection_summary.csv")

    def test(col, a, b):
        assert math.isclose(float(a), float(b), abs_tol=1e-10), (col, a, b)

    def check(d, n, v):
        test(n, d[n], v)

    metrics = ["hit1", "hit3", "loss1", "loss3"]
    for panel in ["internal6", "broad10"]:
        data = read("results/datasets/" + panel + "_panel.csv")
        tasks = list(data[0])[1 : list(data[0]).index("organization")]
        pred = {(r["model"], r["task"]): r for r in read(base / (panel + "_paired_cells.csv"))}
        ind = {
            (r["sample"], r["task"], r["lab"], r["rule"]): r for r in rows if r["panel"] == panel
        }
        count = 0
        for lab, task, sample in itertools.product(
            set(r["organization"] for r in data), tasks, ["observed", "complete"]
        ):
            group = [
                r
                for r in data
                if r["organization"] == lab
                and r[task]
                and (sample == "observed" or all(r[t] for t in tasks))
            ]
            if len(group) < 4:
                continue
            actual = [float(r[task]) * 100 for r in group]
            x = [statistics.mean(float(r[t]) for t in tasks if t != task and r[t]) for r in group]
            for rule, scores in [("mean", x), ("random", [0] * len(x))] + [
                ("pca" + k, [float(pred[r["model_group"], task]["pred" + k]) for r in group])
                for k in "12"
            ]:
                r = ind[sample, task, lab, rule]
                count += 1
                if rule.startswith("pca"):
                    check(r, "sse", sum((a - b) ** 2 for a, b in zip(actual, scores)))
                check(r, "best", max(actual))
                check(r, "n_best", actual.count(max(actual)))
                check(r, "n", len(group))
                for k in [1, 3]:
                    # A uniform random subset of a tied block. Sum event probabilities by rank.
                    order = sorted(range(len(actual)), key=lambda i: -scores[i])
                    threshold = scores[order[k - 1]]
                    definite = [actual[i] for i in order if scores[i] > threshold]
                    tied = sorted(actual[i] for i in order if scores[i] == threshold)
                    need = k - len(definite)
                    prob = [
                        math.comb(i, need - 1) / math.comb(len(tied), need)
                        for i in range(len(tied))
                    ]
                    best = [max(definite + [a]) for a in tied]
                    check(r, "hit" + str(k), sum(p for p, v in zip(prob, best) if v == max(actual)))
                    check(r, "loss" + str(k), max(actual) - sum(p * v for p, v in zip(prob, best)))
        assert count == len(ind)
        print(panel, count, "verified")
    for s in summary:
        obs = [
            r
            for r in rows
            if all(r[k] == s[k] for k in ["panel", "sample", "rule"])
            and (s["weighting"] != "six_plus" or int(r["n"]) >= 6)
        ]
        labs = set(r["lab"] for r in obs)
        check(s, "events", len(obs))
        check(s, "candidates", sum(int(r["n"]) for r in obs))
        check(s, "labs", len(labs))
        if s["rule"].startswith("pca"):
            check(
                s,
                "pooled_rmse",
                math.sqrt(sum(float(r["sse"]) for r in obs) / int(s["candidates"])),
            )
        for key in metrics:
            v = [float(r[key]) for r in obs]
            if s["weighting"] == "lab":
                v = [statistics.mean(float(r[key]) for r in obs if r["lab"] == l) for l in labs]
            check(s, key, statistics.mean(v))
        if s["weighting"] == "event" and s["sample"] == "observed" and s["rule"] == "mean":
            print(
                s["panel"], sum(float(r["hit1"]) for r in obs), sum(float(r["hit3"]) for r in obs)
            )
    assert len(rows) == 720 and len(summary) == 48
    print("verified", len(rows), len(summary))
