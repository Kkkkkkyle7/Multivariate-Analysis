# 超越单一总分：大语言模型的多维能力结构与跨基准泛化

[论文 PDF](../多元统计分析.pdf) 采用 ACL 的 preprint 双栏版式。全文 22 页。正文结束于第 13 页，参考文献在第 14 页，附录 A 至 H 从第 15 页开始，采用通栏排版。完整程序在仓库的 `code/` 目录。

## 编译

用 TeX Live 2025 或兼容版本在本目录运行以下命令生成本地编译文件 `main.pdf`。Overleaf 选择 XeLaTeX 编译 main.tex，保留 fonts、sections、figures 与 tables 文件夹。

```sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

- authors.tex 保存题目、署名和贡献比例。sections/references.tex 提供作者年份制的文献条目，无需另跑 BibTeX。
- acl.sty 与 acl_natbib.bst 沿用民航稿使用的 [ACL 官方样式](https://github.com/acl-org/acl-style-files)。
- 为减少浏览器 PDF 阅读器对外部 CMap 的依赖，XeLaTeX 直接嵌入带 Unicode 映射的静态 TrueType 中文字体。fonts 内含 Noto Serif SC 的 400 和 700 字重子集，重命名为 Study Serif SC，授权文本见 fonts/OFL.txt。字库覆盖本稿及 GB2312 常用字。新增罕见字符后应检查编译日志中的 Missing character。
- 论文包已含全部矢量图、表格和字体，编译无需下载实验数据或安装 Python。

## 核对与重绘

以下命令在完整仓库根目录执行，依赖原始快照与 requirements.txt 中的科学计算包。

```sh
python paper/verify_examples.py
python paper/draw.py
```

verify_examples.py 复算核心四项 PC1、案例实测值、ECI 预期、实验室分组的两个解释率及机构留出预测。draw.py 生成 19 张矢量图，附录部分由 draw_appendix.py 绘制。palette.py 统一定义蓝色、青绿和铜橙等色值。重绘时读取 results/ 下的汇总结果、数据面板及原始归档，需要微软雅黑、Noto Sans CJK SC、苹方或黑体中的一种。

| 论文图号 | 文件 | 数据与方法 |
|---|---|---|
| 图 1 | f1.pdf | 54 个配置的分项成绩和均分 |
| 图 2 | f18.pdf | 共同方差占比、机构留出误差变化和机构内选型命中率 |
| 图 3 | f2.pdf | 官方标准误、1,000 次扰动及原排序汇总结果 |
| 图 4 | f3.pdf | 表 11 的载荷、共同方差与表 12 的典型相关 |
| 图 5 | f4.pdf | 同一九项完整残差面板的主成分和实验室均值 |
| 图 6 | f5.pdf | 跨域十项补全后的 Ward 分组、年份和逐样本轮廓系数 |
| 图 7 | f9.pdf | 两种分组验证的训练样本构成与单项预测示例 |
| 图 8 | f6.pdf | 核心四项 216 个机构留出预测及分项误差 |
| 图 9 | f7.pdf | 表 16 的两种留出结果，差值按显示值计算 |
| 图 10 | f17.pdf | 正则化一维和二维预测在同一批留出机构及任务上的 RMSE 差 |
| 图 11 | f19.pdf | 十项面板各机构的候选数量、秩相关、反转率、选一及选三损失和降幅占比 |
| 图 12 | f10.pdf | 153 个模型按 ECI 等人数分组的逐项覆盖率，按开放状态分组的覆盖率与 ECI 均值差 |
| 图 13 | f11.pdf | 六项和十项的 Horn 平行分析、各样本内候选模型的 BIC 差值 |
| 图 14 | f12.pdf | 高阶载荷与各任务绝对值最大的斜交模式载荷 |
| 图 15 | f13.pdf | 83 个模型的 Ward 树状图、标准化成绩与四个面板的重抽样稳定性 |
| 图 16 | f14.pdf | 逐一移除机构后的 PC1 方差占比、逆序对数与最大位移 |
| 图 17 | f15.pdf | 四项 Logit 回归的残差、正态概率图、Cook 距离及高影响配置核对 |
| 图 18 | f8.pdf | 重构残差向量最长的 8 个配置及引言中的 2 个案例，完整 54 行见 `results/core4_scores_residuals.csv` |
| 图 19 | f16.pdf | 通用因子占比分布与逐一移除实验室后的解释率 |

正文有 7 张表，附录有 10 张表（表 8 至 17）。`tables/` 完整保留 17 份数值表。tab02、tab05、tab09、tab14、tab15 在论文中分别改用图 12、13、15、16、17 展示重点。图 14 与表 11 配合阅读。完整的判别结果、异常配置与核验表分别见 tab11、tab16、tab17。正文表 6 和附录表 17 来自 `results/sensitivity/weighting_summary.csv` 与 `boundary_summary.csv`。手稿、部分图中标注与表格基于 2026 年 11 月 14 日的固定快照，切换数据版本后须重新核实数值。

## 主估计、配对推断与敏感性分析

以下命令从仓库根目录执行，使用主分析环境和已经生成的 `results/`。一键流程已包含这些步骤。只重编译论文可运行 `python code/run_all.py --paper-only`。

```sh
python code/07_ecv_bootstrap.py
python code/08_paired_sensitivity.py
python code/09_rotation_check.py
python code/09_rotation_check.py --starts 6
python code/10_paper_estimates.py
python code/11_selection.py
python paper/verify_selection.py
python code/12_selection_heterogeneity.py
python paper/verify_heterogeneity.py
python code/06_build_tables_macros.py
python paper/draw.py
```

- 07 与 09 使用相同的随机种子 20261224 和 1,000 组有放回抽样的行号。每组均在原始缺失模式上重做 EM、三因子极大似然估计、Oblimin 斜交旋转（Quartimin 准则）与层次分解。可用 `--workers 2` 降低并行度。
- 07 的 `ecv_bootstrap.csv` 保存原算法和收敛标记。原旋转算法在全样本及 999 次重抽样中未达到 10⁻⁹ 的投影梯度阈值，仅用作数值对照。09 用同样的目标函数和 14 个起点，在列向量单位长度约束下通过 L-BFGS-B 优化和投影梯度方程精化求解，要求投影梯度范数小于 10⁻⁹，按因子相关矩阵的首特征向量统一符号。`rotation_check.csv` 为图 19 的依据，编号 0 是原样本，区间只用编号 1 至 1,000。`rotation_six_starts.csv` 使用另选的 6 个起点检查敏感性。三因子数固定，边界解保留。区间不覆盖模型选择或未观测样本带来的不确定性。
- 08 对 50 个完整模型的残差按列标准化，在五家机构的 43 个模型中轮流排除一家，以 5,000 次置换重算四组的解释率。`lab_deletion.csv` 的 All 行为五组参照。
- 08 在每一折重新拟合两个正则化主成分模型，用已测项预测同一组遮蔽项，核对原分析的整体和分项 RMSE。`*_paired_cells.csv` 为逐条预测，`*_by_lab.csv` 与 `*_by_task.csv` 为机构和任务汇总。gain 为一维减二维的 RMSE，正值表示改善。gain_without_test_lab 只剔除评分记录。contribution 按附录 E.3 的平方差公式分解。
- `paired_summary.csv` 的 p 值来自按整家机构交换预测的双侧检验，区间按机构重抽样 20,000 次。equal_lab_gain 给出机构降幅的均值。sign_test 只检验改善机构的比例，正文表 6 两种汇总规则的双侧检验均采用整家机构交换。训练折重叠，预测固定，推断限于当前样本。这些新结果不属于此前的 289 项独立复核。

- 10 在原始十项面板上计算通过收敛检查的主估计，写入 `results/sensitivity/primary_rotation.json`。06 与绘图脚本使用这份载荷及层次分解，原始模块 2 的结果用于对照。先运行 09 和 10，再运行 06。边界分组只用 14 个起点的重抽样，保留完整分布。
- 机构等权先求每家机构的 RMSE 再取均值，观测等权对全部单元计算总体 RMSE。10 使用相同的抽样索引和成对交换规则，写入 `paper/weighting_rows.tex` 和 `paper/boundary_rows.tex`，编译时需保留两份文件。

## 机构内选型与独立核对

脚本 11 使用脚本 08 的逐项机构留出预测，按机构和目标任务划分候选集。排序时遮蔽目标成绩，不使用 ECI 或残差。每次至少有四个候选，随机抽取和截点并列按所有可能的取法等权。候选中的实测最高分是计算损失的参照。每次选型会重复使用机构与模型，统计量只描述本快照。

- 表 7 由脚本 11 写入 `paper/selection_rows.tex`，图 2 由 draw_overview.py 绘制。
- selection_events.csv 保存两种样本口径的逐次结果。selection_summary.csv 分别列出按选型次数等权、按机构等权和至少六个候选时的汇总。observed 使用可见项均分，complete 仅保留全项完整候选。hit1、hit3 是最高分入选概率，loss1、loss3 是名单内最优与全体最优之差的绝对值（百分点）。sse 和 pooled_rmse 只用于一维和二维预测，后者对该子集的所有评分单元等权计算。
- verify_selection.py 从面板与逐项预测重新构建候选集，用组合计数独立核对 720 行结果和 48 行汇总。该核对不重新拟合模型。单独复算选型时依次运行脚本 11、verify_selection.py、脚本 12、verify_heterogeneity.py 和 draw.py。
- 十项面板含 8 家机构、71 次选型。均分第一有 42 次命中，前三覆盖 68 次。三个名额是比较预算，未优化名单长度。完整样本和大候选集的排序优劣不同，详见第 8 节。

## 选型收益的机构差异

脚本 12 使用脚本 11 的可见均分结果，所有比较都在同一机构内部进行。脚本 12 和图 11 属于事后探索。各项收益指选一与选三的得分损失之差，不涉及货币成本或独立重复测量。两面板有重叠，不能合并为独立重复实验。结果保存在 results/sensitivity 下。

| 文件 | 含义 |
|---|---|
| heterogeneity_events.csv | 每次选型的可见均分与目标成绩秩相关、可见任务间的反转计数与分母、原始和中心化损失 |
| heterogeneity_labs.csv | 各机构指标的算术均值、累计降幅和占全体降幅的比例，图 11 的数据源 |
| heterogeneity_summary.csv | 机构均值间的 Spearman 秩相关、逐一排除机构后的范围、贡献最大的两家机构合计份额与其余样本的结果 |
| heterogeneity_subsets.csv | 原集合至少有六个候选时，分别枚举大小为四和六的子集，以子集内最高分为参照 |
| heterogeneity_sizes.csv | 先对子集等权，再按原选型等权的命中率与损失 |

对同一模型对，统计在共同可见且排除平分的任务上各自领先的次数 a 和 b。反转数为 a×b，可比较数为 (a+b)(a+b−1)/2。跨模型对分别加总分子、分母再相除。目标成绩只用于评价，未参与可见任务反转率和中心化均分的构造。中心化采用该项在其余机构中有记录的所有模型组的算术均分。若当前快照的均分或中心化排序出现并列，脚本 12 会停止以避免按行号截断。脚本 11 的一般并列规则仍适用于主分析。

独立程序 verify_heterogeneity.py 按任务对直接计数，使用组合数计算不同前三名单的出现概率，核对 120 次选型、17 行机构统计和 134 个子集期望。可运行 python paper/draw_heterogeneity.py 单独重绘该图。

## 完整复现

仓库版本 `47fc9b1` 已将 Core-4 的历史基线纳入版本控制。主分析从 `data/Epoch_benchmark_data_20261114.zip` 重建样本。脚本 01 读取 `data/baseline_reference/results.json` 执行 234 项一致性核对。脚本 04 还读取同目录下的 `main_data.csv`，通过独立实现核对 289 项指标。两组检查的范围有重叠，分别报告。

在完整仓库根目录使用 Python 3.11.15 和 Python 3.13.12 两个环境。主环境运行 `python -m pip install -r requirements.txt`，复核环境安装 `numpy==2.4.4 pandas==3.0.2 scipy==1.17.1 statsmodels==0.14.6`。随后从主环境运行以下命令，将参数换为复核环境中 Python 的实际路径。

```sh
python -X utf8 code/run_all.py --verify-python /path/to/verify/python
```

该命令会在当前工作目录所对应的仓库内更新 `results/`、`checks/`、`figures/` 和 `paper/` 下的生成文件。核验时应确认日志包含独立复核步骤和最终的通过数。该入口会重绘论文中的 19 张图，编译 `paper/main.tex` 并覆盖仓库根目录的 `多元统计分析.pdf`。

Windows 下应在启动前设置环境变量 `PYTHONUTF8=1`，使子进程也按 UTF-8 读取数据。论文使用随附的静态中文字体。`figures/` 保存补充分析图，论文插图由 `paper/draw.py` 写入 `paper/figures/`。

## 基于 47fc9b1 的重跑记录

以提交 `47fc9b1` 的代码与数据为起点，在独立目录中从冻结快照开始，依次执行数据构建、四项基线分析、多域建模、分组分析、独立核对、原稿制图、表格导出和原稿编译。未带入历史生成的 results、checks、figures 或 LaTeX 数值表。随后运行双栏稿的 verify_examples.py、draw.py 并单独编译。

| 检查 | 结果 |
|---|---|
| 核心四项基线比较 | 234 / 234 通过，最大绝对误差 1.24 × 10⁻¹⁴ |
| 独立复核 | 289 / 289 通过，最大绝对误差 1.56 × 10⁻¹¹ |
| 与仓库的 17 张原稿结果表对照 | 前 16 张逐行一致，最后一张仅核对误差数值不同 |
| 518 条数值宏 | 516 条完全一致，其余两条为上述最大绝对误差 |

`tables/tab17_app_dual_verify.tex` 使用本次 Windows 重跑的误差，逐项核验明细随复现包提供。仓库根目录的原始 checks 文件保留原运行记录。主成分方向允许整体反号，图 6 统一了第二主成分的方向并扩大纵坐标范围，以便不同计算库下显示全部 83 个模型。
