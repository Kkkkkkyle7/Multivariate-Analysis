"""Three distinct estimands in the paper, all plotted from the saved analyses."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from palette import BLUE, TEAL, ORANGE, SUB, INK, GRID, tint

BASE = Path(__file__).resolve().parent
SRC = BASE.parent / "results" / "sensitivity"


def overview():
    structure = pd.read_csv(SRC / "rotation_check.csv", index_col="draw")
    errors = pd.read_csv(SRC / "weighting_summary.csv").query("method == '观测等权'")
    picks = (
        pd.read_csv(SRC / "selection_summary.csv")
        .query("sample == 'observed' and panel == 'broad10' and weighting == 'event'")
        .set_index("rule")
    )
    fig = plt.figure(figsize=(6.3, 1.58))
    headings = [
        (0.005, "a   能力结构", "通用因子占共同方差的比例"),
        (0.348, "b   跨机构预测", "第二主成分的误差降幅（百分点）"),
        (0.699, "c   机构内选型", "最高分入选率"),
    ]
    for x, title, desc in headings:
        fig.text(x, 0.97, title, size=8.7, weight="bold", color=INK, va="top")
        fig.text(x, 0.82, desc, size=7.3, color=SUB, va="top")
    for x, color, name in [(0.831, ORANGE, "均分"), (0.919, SUB, "随机")]:
        fig.add_artist(
            Line2D([x, x + 0.018], [0.785, 0.785], color=color, lw=3, transform=fig.transFigure)
        )
        fig.text(x + 0.027, 0.82, name, va="top", size=7.3, color=color)
    for x in (0.324, 0.674):
        fig.add_artist(Line2D([x, x], [0.03, 0.96], color=GRID, lw=0.7, transform=fig.transFigure))

    def panel(left, width, limits, ticks, labels):
        ax = fig.add_axes([left, 0.17, width, 0.50])
        ax.set(xlim=limits, xticks=ticks, ylim=(-0.5, 1.5), yticks=[1, 0], yticklabels=labels)
        ax.tick_params(length=0, labelsize=7.1, pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.55, color=GRID)
        ax.spines["bottom"].set_visible(False)
        return ax

    a = panel(0.083, 0.212, (0, 100), [0, 50, 100], ["十项整体", "事实问答"])
    for y, key in [(1, "ecv"), (0, "simpleqa_verified")]:
        value = 100 * structure.loc[0, key]
        a.barh(y, 100, color=tint(BLUE, 0.09), height=0.46)
        a.barh(y, value, color=BLUE, height=0.46)
        a.text(value - 4, y, f"{value:.1f}%", ha="right", va="center", color="white", size=7.4)
    b = panel(0.400, 0.240, (-0.55, 0.82), [-0.5, 0, 0.5], ["六项", "十项"])
    b.axvline(0, lw=0.85, ls="--", color=SUB)
    for y, name in [(1, "internal6"), (0, "broad10")]:
        r = errors.set_index("panel").loc[name]
        b.plot([r.lo, r.hi], [y, y], "|-", color=TEAL, ms=5, lw=1.25)
        b.plot(r.gain, y, "o", color=TEAL, ms=5)
        b.text(r.gain, y + 0.20, f"{r.gain:.2f}", size=7.4, ha="center", color=TEAL)
    c = panel(0.765, 0.207, (0, 100), [0, 50, 100], ["选第一", "选前三"])
    for y, metric in [(1, "hit1"), (0, "hit3")]:
        for rule, offset, color in [("mean", 0.18, ORANGE), ("random", -0.18, SUB)]:
            value = 100 * picks.loc[rule, metric]
            c.barh(y + offset, value, height=0.27, color=color)
            inside = value > 42
            c.text(
                value + (-3 if inside else 3),
                y + offset,
                f"{value:.1f}%",
                ha="right" if inside else "left",
                va="center",
                size=7.0,
                color="white" if inside else color,
            )
    fig.savefig(BASE / "figures/f18.pdf", metadata={"CreationDate": None})
    plt.close(fig)
