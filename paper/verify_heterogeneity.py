"""Rebuild the selection diagnostics using only the standard library and original panels."""

import csv
import math
from itertools import combinations
from pathlib import Path
from statistics import mean, correlation

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(file):
    with file.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def ranks(xs):
    return [sum(v < x for v in xs) + xs.count(x) / 2 for x in xs]


def rho(xs, ys):
    return correlation(ranks(xs), ranks(ys))


def check(row, **values):
    for key, expected in values.items():
        assert math.isclose(float(row[key]), expected, abs_tol=1e-9), (row, key, expected)


def run(panel):
    def table(name):
        rows = read(ROOT / f"sensitivity/heterogeneity_{name}.csv")
        return [row for row in rows if row["panel"] == panel]

    events = {(r["lab"], r["task"]): r for r in table("events")}
    subsets = {(r["lab"], r["task"], int(r["size"])): r for r in table("subsets")}
    data = read(ROOT / f"datasets/{panel}_panel.csv")
    tasks = list(data[0])[1 : list(data[0]).index("organization")]
    for lab in sorted(set(r["organization"] for r in data)):
        base = {
            t: mean(float(r[t]) for r in data if r["organization"] != lab and r[t]) for t in tasks
        }
        for target in tasks:
            group = [r for r in data if r["organization"] == lab and r[target]]
            if len(group) < 4:
                continue
            e = events.pop((lab, target))
            visible = [t for t in tasks if t != target]

            def score(r, adjust=False):
                return mean(float(r[t]) - (base[t] if adjust else 0) for t in visible if r[t])

            order = sorted(group, key=score, reverse=True)
            y = [float(r[target]) * 100 for r in order]
            centered = [
                float(r[target]) * 100
                for r in sorted(group, key=lambda r: score(r, True), reverse=True)
            ]
            total = flips = 0
            for a, b in combinations(group, 2):
                signs = [
                    float(a[t]) > float(b[t])
                    for t in visible
                    if a[t] and b[t] and float(a[t]) != float(b[t])
                ]
                for first, second in combinations(signs, 2):
                    total += 1
                    flips += first != second
            check(
                e,
                n=len(y),
                rho=rho([score(r) for r in order], y),
                flips=flips,
                pairs=total,
                discord=flips / total,
                loss1=max(y) - y[0],
                loss3=max(y) - max(y[:3]),
                gain=max(y[:3]) - y[0],
                centered_loss1=max(y) - centered[0],
                centered_loss3=max(y) - max(centered[:3]),
                centered_hit1=int(max(y) == centered[0]),
                centered_hit3=int(max(y) == max(centered[:3])),
            )
            if len(y) >= 6:
                for k in (4, 6):
                    # Count completions of a fixed top three, without enumerating full subsets.
                    count = math.comb(len(y), k)
                    one = three = h1 = h3 = 0
                    for i, j, l in combinations(range(len(y)), 3):
                        tail = y[l + 1 :]
                        ways = math.comb(len(tail), k - 3)
                        one += ways * y[i]
                        three += ways * max(y[i], y[j], y[l])
                        h1 += int(y[i] >= max(y[j], y[l])) * math.comb(
                            sum(v <= y[i] for v in tail), k - 3
                        )
                        h3 += math.comb(sum(v <= max(y[i], y[j], y[l]) for v in tail), k - 3)
                    oracle = sum(value * math.comb(i, k - 1) for i, value in enumerate(sorted(y)))
                    check(
                        subsets.pop((lab, target, k)),
                        subsets=count,
                        hit1=h1 / count,
                        hit3=h3 / count,
                        loss1=(oracle - one) / count,
                        loss3=(oracle - three) / count,
                    )
    assert not events and not subsets
    labs = table("labs")
    records = table("events")
    total_gain = sum(float(r["gain"]) for r in records)
    for lab in labs:
        rows = [r for r in records if r["lab"] == lab["lab"]]
        gain = sum(float(r["gain"]) for r in rows)
        check(
            lab,
            events=len(rows),
            mean_n=mean(int(r["n"]) for r in rows),
            total_gain=gain,
            share=gain / total_gain,
            **{
                t: mean(float(r[t]) for r in rows)
                for t in (
                    "discord",
                    "rho",
                    "loss1",
                    "loss3",
                    "gain",
                    "centered_loss1",
                    "centered_loss3",
                )
            },
        )

    def assoc(rows, centered=False):
        return rho(
            [float(r["discord"]) for r in rows],
            [
                (
                    float(r["centered_loss1"]) - float(r["centered_loss3"])
                    if centered
                    else float(r["gain"])
                )
                for r in rows
            ],
        )

    omitted = [assoc([b for b in labs if a != b]) for a in labs]
    largest = sorted(labs, key=lambda r: -float(r["share"]))[:2]
    others = [r for r in records if r["lab"] not in [l["lab"] for l in largest]]
    check(
        table("summary")[0],
        labs=len(labs),
        events=len(records),
        rho=assoc(labs),
        centered_rho=assoc(labs, True),
        min_delete=min(omitted),
        max_delete=max(omitted),
        share=sum(float(l["share"]) for l in largest),
        rest_n=len(others),
        rest_loss1=mean(float(r["loss1"]) for r in others),
        rest_loss3=mean(float(r["loss3"]) for r in others),
        centered_hit1=sum(int(r["centered_hit1"]) for r in records),
        centered_hit3=sum(int(r["centered_hit3"]) for r in records),
        centered_loss1=mean(float(r["centered_loss1"]) for r in records),
        centered_loss3=mean(float(r["centered_loss3"]) for r in records),
    )
    for row in table("sizes"):
        sub = [r for r in table("subsets") if r["size"] == row["size"]]
        check(
            row,
            events=len(sub),
            labs=len(set(r["lab"] for r in sub)),
            **{t: mean(float(r[t]) for r in sub) for t in ("hit1", "hit3", "loss1", "loss3")},
        )
    print(
        panel,
        len(records),
        "selections,",
        len(labs),
        "labs,",
        len(table("subsets")),
        "subset expectations verified",
    )


if __name__ == "__main__":
    for panel in ["internal6", "broad10"]:
        run(panel)
