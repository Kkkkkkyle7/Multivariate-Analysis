"""Sensitivity figures and a check of the paper's rounded results."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from palette import BLUE, TEAL, ORANGE, SUB, INK, GRID, tint

SRC = Path(__file__).resolve().parents[1] / "results/sensitivity"


def table(name):
    return pd.read_csv(SRC / (name + ".csv"), index_col=0)


def axis(fig, rect, labels, limits, ticks):
    ax = fig.add_axes(rect)
    ax.set(xlim=limits, xticks=ticks, yticks=np.arange(len(labels)),
           yticklabels=labels, ylim=(len(labels)-.45, -.55))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.tick_params(length=0, pad=3)
    return ax


def compact(lab):
    return {"Google DeepMind":"DeepMind", "Thinking Machines":"Thinking M.",
            "Z.ai (Zhipu AI)":"Z.ai"}.get(lab, lab)


def draw_sensitivity(tasks, names, title, save):
    main = table("rotation_check")
    original, samples = main.loc[0], main.drop(0)
    alt = table("rotation_six_starts").drop(0)
    old = table("ecv_bootstrap")
    assert len(samples) == len(alt) == len(old) == 1000
    assert main.gradient.max() < 1e-9 and alt.gradient.max() < 1e-9
    print("Bootstrap percentiles:", samples.ecv.quantile([.025, .5, .975]).to_list())
    print("Other starts:", alt.ecv.quantile([.025, .5, .975]).to_list())
    print("QA paired:", (samples.ecv-samples.simpleqa_verified).quantile([.025,.975]).to_list())
    print("Boundary counts:", samples.boundary.sum(), samples.higher_boundary.sum())
    print("Original stopping condition:", old.rotation_converged.sum())
    labs = table("lab_deletion")
    full = 100*labs.loc["All","r2"]
    labs = labs.drop("All").sort_values("r2")
    fig = plt.figure(figsize=(6.30, 3.53))
    title(fig, .003, "(a)  通用因子在共同方差中的占比")
    title(fig, .556, "(b)  移除单家实验室后的解释率")
    keys = ["ecv"] + sorted(tasks, key=lambda t: -original[t])
    labels = ["十项整体"] + [dict(zip(tasks, names))[k] for k in keys[1:]]
    left = axis(fig, [.092,.164,.359,.656], labels, (37,102), [40,60,80,100])
    left.set_xlabel("共同方差占比（%）")
    for j,key in enumerate(keys):
        low,high = samples[key].quantile([.025,.975])*100
        value = original[key]*100
        color = TEAL if key=="ecv" else (ORANGE if key=="simpleqa_verified" else BLUE)
        if j==0:
            left.axhspan(-.49, .49, color=tint(TEAL,.07), lw=0)
        left.hlines(j, low, high, color=tint(color,.58), lw=1.5)
        left.vlines([low,high], j-.13, j+.13, color=color, lw=.7)
        left.scatter(value, j, marker="D" if j==0 else "o", c=color, s=19, edgecolor="white", lw=.4, zorder=4)
        left.text(104, j, f"{value:.1f}", color=color, va="center", fontsize=7.1, weight="bold")
    left.text(.5, 1.07, "点为样本估计，线段为 95% 区间", ha="center",
              transform=left.transAxes, color=SUB, fontsize=7.1)
    labels = [f"{compact(k)}  ({n})" for k,n in zip(labs.index,labs.n)]
    right = axis(fig, [.735,.164,.254,.656], labels, (24,43.5), [25,30,35,40])
    right.axvline(full, color=SUB, ls="--", lw=.9)
    right.text(.5, 1.07, f"全样本  {full:.1f}%", color=SUB, ha="center", transform=right.transAxes, fontsize=7.2)
    right.set_xlabel("九维残差解释率（%）")
    for j, value in enumerate(labs.r2*100):
        color = ORANGE if value < full else TEAL
        right.hlines(j, value, full, color=tint(color,.58), lw=1.9)
        right.scatter(value,j,c=color,s=24,marker="D" if value>full else "o", zorder=3)
        right.text(value,j-.23,f"{value:.1f}",color=color,ha="center",size=7.4,weight="bold",
                   bbox=dict(facecolor="white", edgecolor="none", pad=.5))
    save(fig,16)

    fig = plt.figure(figsize=(6.30, 3.32))
    title(fig, .003, "(a)  各机构的误差变化")
    title(fig, .543, "(b)  各基准的误差变化")
    panels = ["internal6","broad10"]
    handles = [Line2D([],[],color=c,marker=m,lw=0,ms=4.5,label=t)
               for c,m,t in [(BLUE,"o","六项面板"),(ORANGE,"D","十项面板")]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.50,.906), ncol=2,
               frameon=False, fontsize=7.8, handletextpad=.1, columnspacing=1.6)
    for side, (kind, pos, limits, ticks) in enumerate([
        ("lab", [.156,.145,.321,.647], (-2.1,4.8), [-2,-1,0,1,2,3,4]),
        ("task", [.633,.145,.354,.647], (-.64,2.05), [-.5,0,.5,1,1.5,2])]):
        gain = pd.concat([table(k+"_by_"+kind).gain.rename(k) for k in panels], axis=1)
        gain = gain.loc[gain.mean(axis=1).sort_values(ascending=False).index]
        labels = [compact(k) if side==0 else dict(zip(tasks,names))[k] for k in gain.index]
        ax = axis(fig,pos,labels,limits,ticks)
        ax.axvline(0,c=INK,lw=.85,zorder=2)
        for i, (_, row) in enumerate(gain.iterrows()):
            if i%2==0:
                ax.axhspan(i-.48,i+.48,fc=tint(BLUE,.047),lw=0,zorder=-2)
            for j, value in enumerate(row):
                if not np.isfinite(value):
                    continue
                y = i + (j-.5)*.32
                c = [BLUE,ORANGE][j]
                ax.hlines(y,0,value,color=tint(c,.68),lw=1.1)
                ax.scatter(value,y,c=c,marker=["o","D"][j],s=14,lw=.34,ec="white",zorder=4)
        ax.set_xlabel("RMSE 降幅（百分点）")
    save(fig,17)
