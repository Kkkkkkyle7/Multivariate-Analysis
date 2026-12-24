"""Generate the vector appendix figures from the frozen analysis results."""
from importlib import import_module
from pathlib import Path
import json
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.stats import probplot

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
import common_data as cd

from palette import INK, SUB, GRID, BLUE, TEAL, ORANGE, DIVERGING, tint, text_on
TASKS = ["科学推理", "竞赛数学", "前沿数学", "前沿物理", "科学编程",
         "抽象推理", "决策推理", "事实问答", "策略棋局", "策略谜题"]
W = 6.30


def load_module(n):
    path, = RESULTS.glob(f"module{n}_*.json")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(fig, num):
    fig.savefig(PAPER / "figures" / f"f{num}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def title(fig, x, text, y=.97):
    fig.text(x, y, text, color=INK, size=8.75, va="top", weight="bold")


def clean(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=.55)
    ax.tick_params(length=0, pad=3)


def heat(ax, vals, labels):
    cmap = LinearSegmentedColormap.from_list("coverage", [tint(BLUE, .04), BLUE])
    h, w = vals.shape
    ax.pcolormesh(np.arange(w+1), np.arange(h+1), vals, cmap=cmap, vmin=0, vmax=100,
                  edgecolors="white", linewidth=.9)
    ax.set(ylim=(h, 0), yticks=[], xticks=np.arange(w)+.5, xticklabels=labels)
    ax.tick_params(length=0, pad=4, labelsize=7.3)
    ax.xaxis.tick_top()
    for (i, j), val in np.ndenumerate(vals):
        ax.text(j+.5, i+.5, f"{val:.1f}", ha="center", va="center",
                color=text_on(cmap(val/100)), size=7.35)


def coverage():
    # Same eligibility, model aggregation and audit date as module 2.
    audit = pd.read_csv(RESULTS / "missingness_audit.csv").set_index("benchmark")
    specs = import_module("02_multidomain_efa_cca_eci").AUDIT_ALL_SPECS
    with cd.open_archive() as zf:
        eci = pd.read_csv(zf.open("epoch_capabilities_index/eci_scores.csv"))
        dates = pd.to_datetime(eci.date, utc=True, errors="coerce")
        eci = eci[dates.between("2025-01-01", f"{cd.SNAPSHOT_DATE} 23:59:59")].sort_values("eci")
        mapping = cd.load_metadata(zf)["model_group"]
        assert len(eci) == 153 and not eci.eci.isna().any()
        groups = np.array_split(np.arange(len(eci)), 5)
        names = dict(zip([s[0] for s in cd.BROAD10_SPECS], TASKS))
        names.update(frontiermath_tier_4_v2="前沿数学 IV", mirrorcode="MirrorCode")
        rows = {}
        for key, filename, field, scale, _, _ in specs:
            if key not in names:
                continue
            scores, _ = cd._aggregate_benchmark_to_group(zf, filename, field, scale, mapping)
            present = eci.Model.isin(scores.index).to_numpy()
            assert present.sum() == audit.at[key, "n_obs"]
            rows[key] = [100*present[idx].mean() for idx in groups]
    keys = sorted(rows, key=lambda k: -audit.at[k, "n_obs"])
    data = audit.loc[keys]
    assert len(keys) == 12
    print("Coverage by ECI rank:", np.round(rows["frontiermath_tiers_1_3_v2"], 1))
    fig = plt.figure(figsize=(W, 3.18))
    title(fig, .004, "(a)  按 ECI 从低到高分组（%）")
    title(fig, .537, "(b)  开放状态（%）")
    title(fig, .766, "(c)  平均 ECI 差")
    a = fig.add_axes([.148, .113, .355, .693])
    heat(a, np.array([rows[k] for k in keys]), ["最低", "第 2 组", "第 3 组", "第 4 组", "最高"])
    for i, k in enumerate(keys):
        a.text(-.14, i+.5, "前沿数学 I–III" if k.startswith("frontiermath_tiers") else names[k],
               ha="right", va="center", size=7.2)
    b = fig.add_axes([.551, .113, .152, .693])
    heat(b, data[["obs_rate_closed_pct", "obs_rate_open_pct"]].values, ["闭源", "开源"])
    c = fig.add_axes([.766, .113, .226, .693])
    clean(c)
    c.set(xticks=[0, 5, 10, 15], xlim=(-.2, 18.2), ylim=(len(keys), 0), yticks=[])
    c.xaxis.tick_top()
    for i, value in enumerate(data.delta_eci):
        c.plot([0, value], [i+.5]*2, lw=1.4, c=tint(TEAL, .36))
        c.scatter(value, i+.5, s=15, color=TEAL, zorder=3)
        c.text(value+.85, i+.5, f"{value:.1f}", va="center", size=7, color=TEAL)
    fig.text(.326, .035, "每组 30 或 31 个模型", ha="center", color=SUB, size=7.3)
    fig.text(.627, .035, "92 个     57 个", ha="center", color=SUB, size=7.3)
    fig.text(.88, .035, "已公布减未公布", ha="center", color=SUB, size=7.3)
    save(fig, 10)


def dimensions(efa):
    fig = plt.figure(figsize=(W, 3.16))
    title(fig, .005, "(a)  主成分特征值与随机阈值")
    title(fig, .51, "(b)  各样本内的因子模型比较")
    for i, key in enumerate(["internal6_em", "broad10_em"]):
        pa = efa[key]["parallel_analysis"]
        ax = fig.add_axes([.075, .59-i*.44, .38, .26])
        obs, null = np.array(pa["pca_observed"]), np.array(pa["pca_sim_p95"])
        assert pa["n_iter"] == 1000 and np.sum(obs > null) == 1
        x = np.arange(1, len(obs)+1)
        clean(ax, "y")
        ax.plot(x, null, color=ORANGE, lw=1.1, ls="--", marker="D", ms=3, label="随机第 95 百分位")
        ax.plot(x, obs, color=BLUE, lw=1.4, marker="o", ms=3.9, label="实测")
        ax.set(xlim=(.78, len(x)+.25), xticks=x, ylim=(-.35, 9.7), yticks=[0, 3, 6, 9])
        ax.text(1.45, obs[0]+.1, f"{obs[0]:.2f}", color=BLUE, weight="bold", size=7.5)
        ax.text(.98, .89, ["六项  n = 97", "十项  n = 83"][i], transform=ax.transAxes,
                color=SUB, ha="right", va="top", weight="bold", size=7.6)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.258, -.015),
               frameon=False, fontsize=7.3, ncol=2, columnspacing=1.1, handlelength=1.6)
    ax = fig.add_axes([.664, .198, .294, .614])
    clean(ax)
    labels = ["六项 EM", "六项完整", "十项 EM", "十项完整", "八项 EM"]
    keys = ["internal6_em", "internal6_cc", "broad10_em", "broad10_cc", "clean8_no_ceiling_em"]
    ax.set(xlim=(-1.2, 29), ylim=(4.58, -.6), xticks=[0, 5, 10, 15, 20, 25], yticks=[])
    for j, (label, key) in enumerate(zip(labels, keys)):
        item = efa[key]
        models = [item["models"][f"m{k}"] for k in range(1, 4)]
        bic = np.array([m["bic"] for m in models])
        dx = bic - bic.min()
        ax.text(-2.33, j, f"{label}  ({item['n']})", va="center", ha="right", size=7.15)
        if j < 4:
            ax.axhline(j+.5, lw=.52, c=GRID)
        for k, (color, shape) in enumerate(zip([BLUE, ORANGE, TEAL], ["o", "D", "s"])):
            y = j + (k-1)*.23
            ax.hlines(y, 0, dx[k], colors=color, lw=1.1, alpha=.57)
            ax.scatter(dx[k], y, s=19, marker=shape, ec=color, lw=1,
                       fc="white" if models[k]["heywood"] else color, zorder=4,
                       clip_on=False)
    markers = [Line2D([], [], color=color, marker=shape, lw=0, ms=4.4, label=f"{k+1} 因子")
               for k, (color, shape) in enumerate(zip([BLUE, ORANGE, TEAL], ["o", "D", "s"]))]
    ax.legend(handles=markers, loc="lower right", bbox_to_anchor=(1.1, 1.015), frameon=False, fontsize=7.2,
              ncol=3, columnspacing=.92, handletextpad=.18, handlelength=1)
    ax.set_xlabel("BIC 与本组最小值之差", labelpad=5)
    save(fig, 11)


def hierarchy(efa):
    data = efa["broad10_em"]
    primary = json.loads((RESULTS / "sensitivity/primary_rotation.json").read_text(encoding="utf8"))
    assert primary["gradient"] < 1e-9
    pattern = primary["pattern"]
    gamma = primary["schmid_leiman"]["second_order_gamma"]
    groups = [[], [], []]
    for key, task in zip(data["items"], TASKS):
        values = np.array(pattern[key])
        j = np.argmax(abs(values))
        assert np.sum(abs(values) >= .4) == 1
        groups[j].append((task, values[j]))
    fig = plt.figure(figsize=(W, 1.70))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def node(x, y, w, h, text, fc, color, size=8):
        patch = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                               fc=fc, ec="none", zorder=2)
        ax.add_patch(patch)
        ax.text(x, y, text, size=size, ha="center", va="center", color=color, weight="bold", zorder=3)

    node(52, 92, 24, 15, "高阶通用因子", INK, "white", 8.35)
    for k, (x, group, col, bg) in enumerate(zip([24.6, 67.8, 92.2], groups,
            [BLUE, TEAL, ORANGE], [tint(c, .10) for c in (BLUE, TEAL, ORANGE)])):
        ax.plot([52, 52, x, x], [85, 78, 78, 61], color=tint(SUB, .75), lw=1)
        ax.text(x, 70, f"{gamma[k]:.3f}", ha="center", va="center", weight="bold",
                color=col, fontsize=8, bbox=dict(facecolor="white", edgecolor="none", pad=.8))
        node(x, 53, 14.3, 14.5, f"因子 F{k+1}", col, "white")
        for j, (name, value) in enumerate(group):
            tx = x+(j-(len(group)-1)/2)*9.78
            ax.plot([x, x, tx, tx], [46, 40, 40, 28], c=col, lw=.83, alpha=.8)
            node(tx, 15, 9.35, 28, "", bg, col)
            ax.text(tx, 20.7, name, size=7, color=INK, ha="center", va="center")
            ax.text(tx, 9, f"{value:.2f}", size=8, color=col, ha="center", va="center", weight="bold")
    save(fig, 12)


def clusters(panels):
    frame = pd.read_csv(RESULTS / "datasets/broad10_panel.csv")
    scores = cd.laplace_logit(frame[cd.BROAD10_COLS].to_numpy())
    complete = cd.mvn_em(scores)["X_completed"]
    z = (complete - complete.mean(axis=0)) / complete.std(axis=0, ddof=1)
    tree = linkage(z, method="ward", optimal_ordering=True)
    labels = fcluster(tree, 2, criterion="maxclust")
    assert sorted(np.bincount(labels)[1:]) == [19, 64]
    fig = plt.figure(figsize=(W, 2.99))
    title(fig, .006, "(a)  十项评测的 Ward 聚类")
    title(fig, .688, "(b)  重抽样稳定性")
    top = fig.add_axes([.109, .60, .535, .246])
    cut = tree[-2:, 2].mean()
    out = dendrogram(tree, no_plot=True)
    order = out["leaves"]
    if z[order[:8]].mean() > z[order[-8:]].mean():
        order = order[::-1]
        top.invert_xaxis()
    for xs, ys in zip(out["icoord"], out["dcoord"]):
        mid = int((xs[0]+xs[-1])/20)
        col = SUB if max(ys) > cut else (ORANGE if labels[out["leaves"][mid]] == labels[order[0]] else BLUE)
        top.plot(xs, ys, c=col, lw=.76)
    top.set(xlim=(830, 0) if top.xaxis_inverted() else (0, 830), ylim=(0, tree[-1, 2]*1.06))
    top.set_axis_off()
    top.axhline(cut, lw=.7, c=SUB, ls=(0, (3, 2)))
    top.text(-.02, cut, "切分", transform=top.get_yaxis_transform(), ha="right", va="center", size=7)
    hm = fig.add_axes([.109, .139, .535, .436])
    cm = LinearSegmentedColormap.from_list("standard", DIVERGING,
                                           N=256)
    hm.pcolormesh(np.arange(84)-.5, np.arange(11)-.5, z[order].T, cmap=cm,
                  vmin=-2, vmax=2, edgecolors="face", linewidth=.08)
    hm.set(yticks=np.arange(10), yticklabels=TASKS, xticks=[], ylim=(9.5, -.5))
    hm.tick_params(length=0, labelsize=7, pad=3)
    edge = np.count_nonzero(labels == labels[order[0]])
    assert edge == 19
    hm.axvline(edge-.5, color=INK, lw=.8)
    for x, name, col in [(edge/166, "19 个", ORANGE), ((edge+83)/166, "64 个", BLUE)]:
        hm.text(x, -.13, name, color=col, weight="bold", ha="center", va="center",
                transform=hm.transAxes, size=7.7)
    cb = fig.add_axes([.421, .871, .22, .034])
    cb.pcolormesh(np.arange(100)[None, :], cmap=cm, edgecolors="face", linewidth=.12)
    cb.axis("off")
    for pos, value in zip([.421, .531, .641], ["−2", "0", "+2"]):
        fig.text(pos, .919, value, size=6.8, ha="center")
    side = fig.add_axes([.71, .152, .27, .66])
    clean(side)
    side.set(xlim=(0, 1.01), ylim=(3.35, -.88), xticks=[0, .5, 1], yticks=[])
    for j, (key, name) in enumerate(zip(["core4", "internal6", "broad10", "eci_resid9_cc"],
                                       ["核心四项", "内部六项", "跨域十项", "九项残差"])):
        boot = panels[key]["stability_bootstrap_200"]["ward_best"]
        assert boot["n_boot"] == 200
        val = boot["ari_mean"]
        col = ORANGE if key == "broad10" else BLUE
        side.barh(j, val, height=.2, color=col)
        side.text(0, j-.23, name, size=7.6, va="bottom")
        side.text(1, j-.23, f"{val:.3f}", color=col, weight="bold", ha="right", va="bottom", size=7.7)
    side.set_xlabel("平均调整兰德指数", labelpad=3)
    save(fig, 13)


def stability(module):
    data = sorted(module["baseline_reproduction"]["organization_sensitivity"],
                  key=lambda row: (-row["strict_discordant_pairs"], row["removed"]))
    assert len(data) == 11
    fig = plt.figure(figsize=(W, 3.19))
    title(fig, .003, "移除的研发机构")
    title(fig, .245, "(a)  PC1 方差占比（%）")
    title(fig, .546, "(b)  逆序对数")
    title(fig, .814, "(c)  最大位移")
    positions = [(.239, .262), (.55, .192), (.817, .155)]
    for j, (x, width) in enumerate(positions):
        ax = fig.add_axes([x, .121, width, .725])
        clean(ax)
        ax.set(ylim=(10.55, -.55), yticks=[])
        ax.set_xlim([(71.3, 83.6), (-.45, 10.4), (-.35, 3.65)][j])
        ax.set_xticks([[72, 76, 80], [0, 3, 6, 9], [0, 1, 2, 3]][j])
        ax.xaxis.tick_top()
        if j == 0:
            ax.axvline(76.23, lw=.9, c=SUB, ls="--")
        for i, row in enumerate(data):
            if i % 2 == 0:
                ax.axhspan(i-.47, i+.47, fc=tint(BLUE, .055), zorder=-2)
            if j == 0:
                ax.text(-.075, i, row["removed"], transform=ax.get_yaxis_transform(), size=7.2,
                        va="center", ha="right", color=INK)
                val = row["pc1_ratio"]*100
                ax.hlines(i, min(76.23, val), max(76.23, val), color=BLUE, lw=1.55)
                ax.scatter(val, i, color=BLUE, s=16, zorder=4)
                ax.text(83.55, i, f"{val:.1f}", ha="right", va="center", color=BLUE, size=7)
            elif j == 1:
                val = row["strict_discordant_pairs"]
                ax.hlines(i, 0, val, lw=2, color=tint(TEAL, .37))
                ax.scatter(val, i, color=TEAL, s=17, zorder=4)
                ax.text(val+.63, i, str(val), ha="left", va="center", color=TEAL, size=7.5)
            else:
                val = int(row["max_rank_shift"])
                ax.scatter(val, i, marker="D", color=ORANGE, s=18, zorder=4)
    fig.text(.36, .028, "虚线为全样本的 76.23%", color=SUB, ha="center", size=7)
    fig.text(.645, .028, "共 1,431 对配置", color=SUB, ha="center", size=7)
    fig.text(.899, .028, "单位为名次", color=SUB, ha="center", size=7)
    save(fig, 14)


def diagnostics(module):
    frame = pd.read_csv(RESULTS / "datasets/core4_main54.csv", index_col=0)
    values = cd.laplace_logit(frame[cd.CORE4_COLS].values, np.array(list(cd.CORE4_ITEMS.values())))
    summary = module["outlier_influence"]["ols_diagnostics"]["laplace_logit"]
    fig = plt.figure(figsize=(W, 3.57))
    n = len(values)
    for j, (task, key) in enumerate(zip(["科学推理", "竞赛数学", "事实问答", "策略棋局"], cd.CORE4_COLS)):
        y = values[:, j]
        x = np.column_stack([np.ones(n), np.delete(values, j, axis=1)])
        hat = x @ np.linalg.pinv(x)
        fit = hat @ y
        e = y - fit
        h = np.diag(hat)
        std = e / np.sqrt(e@e/(n-x.shape[1]) * (1-h))
        cooks = std**2 * h/(x.shape[1]*(1-h))
        check = summary[key]
        np.testing.assert_allclose(cooks.max(), check["max_cooks_d"], atol=1e-9)
        assert frame.index[np.argmax(cooks)] == check["max_cooks_model"]
        high = cooks > 4/n
        assert high.sum() == check["n_cooks_gt_4_over_n"]
        x0 = .109+j*.227
        fig.text(x0+.093, .987, task, size=8.6, va="top", ha="center", weight="bold")
        ax, qq, bar = [fig.add_axes([x0, bottom, .189, .19]) for bottom in [.706, .395, .086]]
        for panel, name in zip([ax, qq, bar], ["标准化残差", "残差分位数", "Cook 距离"]):
            clean(panel, "y")
            panel.tick_params(labelsize=6.45, pad=1.8)
            if j == 0:
                panel.set_ylabel(name, labelpad=2, size=7.35)
            else:
                panel.tick_params(labelleft=False)
        ax.set(ylim=(-4.25, 4.25), yticks=[-3, 0, 3])
        ax.axhline(0, color=SUB, lw=.7)
        for mask, color, shape in [(~high, BLUE, "o"), (high, ORANGE, "D")]:
            ax.scatter(fit[mask], std[mask], c=color, marker=shape, s=8.8, alpha=.9, ec="white", lw=.25, zorder=3)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        (u, v), (slope, intercept, _) = probplot(e)
        qq.set(xlim=(-2.75, 2.75), ylim=(-4.3, 4.3), xticks=[-2, 0, 2], yticks=[-3, 0, 3])
        qq.plot(u, (slope*u+intercept-e.mean())/e.std(ddof=1), color=SUB, ls="--", lw=.85)
        for mask, color, shape in [(~high, BLUE, "o"), (high, ORANGE, "D")]:
            take = mask[np.argsort(e)]
            qq.scatter(u[take], (v[take]-e.mean())/e.std(ddof=1), c=color, marker=shape,
                       s=8.4, ec="white", lw=.22, zorder=3)
        bar.set(xlim=(-.5, 55.5), ylim=(-.018, .94), xticks=[1, 27, 54], yticks=[0, .4, .8])
        bar.axhline(4/n, c=SUB, ls="--", lw=.75)
        bar.vlines(np.arange(1, n+1), 0, cooks, colors=np.where(high, ORANGE, BLUE), lw=1)
        for panel, label in [(ax, f"BP   p = {check['bp_koenker_p']:.3f}"),
                             (qq, f"SW   p = {check['resid_shapiro_p']:.3f}"),
                             (bar, f"超阈值  {high.sum()} 个")]:
            panel.set_title(label, fontsize=7.25, pad=2.5, color=SUB)
        for panel, label in [(ax, "拟合值"), (qq, "正态理论分位数"), (bar, "配置序号")]:
            panel.set_xlabel(label, size=6.8, labelpad=1)
        assert max(abs(std)) < 4.25 and max(abs(v-e.mean())) / e.std(ddof=1) < 4.3
    save(fig, 15)


def main():
    cd.verify_archive()
    (PAPER / "figures").mkdir(exist_ok=True)
    available = {f.name for f in font_manager.fontManager.ttflist}
    face = next(f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"] if f in available)
    mpl.rcParams.update({"font.family": ["DejaVu Sans", face], "font.size": 8, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK, "axes.unicode_minus": False,
                         "xtick.color": SUB, "ytick.color": SUB, "axes.labelsize": 7.5,
                         "xtick.labelsize": 7.15, "ytick.labelsize": 7.15,
                         **{f"axes.spines.{edge}": False for edge in ["top", "bottom", "left", "right"]}})
    model = load_module(1)
    efa = load_module(2)["part3_efa_oblimin_bifactor"]
    coverage()
    dimensions(efa)
    hierarchy(efa)
    clusters(load_module(3)["block1_mds_and_clustering"])
    stability(model)
    diagnostics(model)
    from draw_sensitivity import draw_sensitivity
    draw_sensitivity(cd.BROAD10_COLS, TASKS, title, save)


if __name__ == "__main__":
    main()
