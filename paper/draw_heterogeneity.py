"""Institution-level diagnostic for the held-out ten-task panel."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

from palette import BLUE, TEAL, ORANGE, SUB, INK, GRID, tint

BASE = Path(__file__).resolve().parent


def draw():
    all_labs = pd.read_csv(BASE.parent / "results/sensitivity/heterogeneity_labs.csv")
    labs = all_labs.query("panel=='broad10'").sort_values("share", ascending=False)
    names = {"Google DeepMind": "DeepMind", "Z.ai (Zhipu AI)": "Z.ai"}
    installed = {f.name for f in font_manager.fontManager.ttflist}
    face = next(
        f
        for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
        if f in installed
    )
    with mpl.rc_context(
        {"font.family": ["DejaVu Sans", face], "pdf.fonttype": 42, "pdf.use14corefonts": False}
    ):
        fig = plt.figure(figsize=(6.30, 2.36))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, 454), ylim=(0, 170))
        ax.axis("off")

        def text(x, y, value, color=INK, align="center", size=7.4, bold=False):
            ax.text(
                x,
                y,
                value,
                color=color,
                fontsize=size,
                ha=align,
                va="center",
                weight="bold" if bold else "normal",
            )

        def rule(x1, x2, y, color=GRID, lw=0.6):
            ax.plot([x1, x2], [y, y], color=color, lw=lw, solid_capstyle="butt")

        text(1, 162, "a   候选规模与排名一致性", align="left", size=8.5, bold=True)
        text(191, 162, "b   平均损失（百分点）", align="left", size=8.5, bold=True)
        text(349, 162, "c   损失降幅占比", align="left", size=8.5, bold=True)
        text(2, 145, "机构", align="left", color=SUB)
        for x, label in [(65, "次数"), (96, "候选数"), (127, "秩相关"), (161, "反转率")]:
            text(x, 145, label, SUB)
        for x, color, label, marker in [(208, ORANGE, "选一", "o"), (268, TEAL, "选三", "D")]:
            ax.scatter(
                x, 145, fc="white" if marker == "o" else color, ec=color, s=17, marker=marker
            )
            text(x + 9, 145, label, color, "left")
        for x1, x2 in [(1, 178), (191, 335), (349, 453)]:
            rule(x1, x2, 136, SUB, 0.75)
            rule(x1, x2, 15, SUB, 0.65)
        for x in (0, 2, 4, 6, 8, 10):
            xpos = 196 + 12.7 * x
            ax.plot([xpos] * 2, [15, 136], lw=0.55, c=GRID)
            text(xpos, 6, str(x), SUB, size=7)
        for i, r in enumerate(labs.itertuples()):
            y = 128 - 15 * i
            if i < 2:
                ax.add_patch(Rectangle((1, y - 7.5), 177, 15, fc=tint(BLUE, 0.062), ec="none"))
            text(2, y, names.get(r.lab, r.lab), align="left", bold=i < 2)
            for x, label in [
                (65, str(r.events)),
                (96, f"{r.mean_n:.1f}"),
                (127, f"{r.rho:.2f}"),
                (161, f"{100*r.discord:.1f}%"),
            ]:
                text(x, y, label)
            left, right = 196 + 12.7 * r.loss3, 196 + 12.7 * r.loss1
            rule(left, right, y, tint(SUB, 0.55), 1.4)
            ax.scatter(right, y, s=24, fc="white", ec=ORANGE, lw=1.15, zorder=3)
            ax.scatter(left, y, s=10, marker="D", fc=TEAL, ec="none", zorder=4)
            if r.loss1 > 0:
                text(right + 5, y, f"{r.loss1:.2f}", ORANGE, "left", 7)
            if r.loss3 > 0.2:
                text(left - 4, y, f"{r.loss3:.2f}", TEAL, "right", 7)
            ax.add_patch(Rectangle((350, y - 3.3), 154 * r.share, 6.6, fc=BLUE, ec="none"))
            text(452, y, f"{100*r.share:.1f}%", BLUE, "right", 7.5, bold=i < 2)
        fig.savefig(BASE / "figures/f19.pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    draw()
