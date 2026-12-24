# 超越单一总分：大语言模型的多维能力结构与跨基准泛化

[论文 PDF](main.pdf) 采用 ACL 的 preprint 双栏版式。正文结束于第 10 页，参考文献在第 10 至 11 页，附录从第 12 页开始。附录中的完整统计表与代码节选采用通栏排版。论文没有设置正文页数上限。

## 编译

用 TeX Live 2025 或兼容版本在本目录运行以下命令。Overleaf 选择 XeLaTeX 编译 main.tex，保留 fonts、sections、figures 与 tables 文件夹。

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
python new_paper/verify_examples.py
python new_paper/draw.py
```

verify_examples.py 复算核心四项 PC1、案例实测值、ECI 预期、实验室分组的两个解释率及机构留出预测。draw.py 生成九张矢量图，需要微软雅黑、Noto Sans CJK SC、苹方或黑体中的一种。

| 正文图号 | 文件 | 数据与方法 |
|---|---|---|
| 图 1 | f1.pdf | 54 个配置的分项成绩和均分 |
| 图 2 | f2.pdf | 官方标准误、1,000 次扰动及原排序汇总结果 |
| 图 3 | f3.pdf | 表 13 的载荷、共同方差与表 14 的典型相关 |
| 图 4 | f4.pdf | 同一九项完整残差面板的主成分和实验室均值 |
| 图 5 | f5.pdf | 跨域十项补全后的 Ward 分组、年份和逐样本轮廓系数 |
| 图 6 | f9.pdf | 两种分组验证的训练样本构成与单项预测示例 |
| 图 7 | f6.pdf | 核心四项 216 个机构留出预测及分项误差 |
| 图 8 | f7.pdf | 表 20 的两种留出结果，差值按显示值计算 |
| 图 9 | f8.pdf | 54 个配置的标准化重构残差 |

附录中的 17 张完整结果表对应本版表 8 至 24。正文另列 7 张简表。手稿、部分图中标注与表格基于 2026 年 11 月 14 日的固定快照，切换数据版本后须重新核实数值。

## 原分析的完整复现

仓库版本 `47fc9b1` 已将 Core-4 的历史基线纳入版本控制。主分析从 `data/Epoch_benchmark_data_20261114.zip` 重建样本。脚本 01 读取 `data/baseline_reference/results.json` 执行 234 项一致性核对。脚本 04 还读取同目录下的 `main_data.csv`，通过独立实现核对 289 项指标。两组检查的范围有重叠，分别报告。

在完整仓库根目录使用 Python 3.11.15 和 Python 3.13.12 两个环境。主环境运行 `python -m pip install -r requirements.txt`，复核环境安装 `numpy==2.4.4 pandas==3.0.2 scipy==1.17.1 statsmodels==0.14.6`。随后从主环境运行以下命令，将参数换为复核环境中 Python 的实际路径。

```sh
python -X utf8 code/run_all.py --verify-python /path/to/verify/python
```

该命令会在当前工作目录所对应的仓库内更新 `results/`、`checks/`、`figures/` 和 `paper/` 下的生成文件。核验时应确认日志包含独立复核步骤和最终的通过数。此入口编译的是原稿 `paper/main.tex`，双栏稿请按本文开头的命令单独编译。

Windows 下应在启动前设置环境变量 `PYTHONUTF8=1`，使子进程也按 UTF-8 读取数据。原稿和原图默认使用 macOS 字体。本次在独立副本中将脚本 05 的绘图字体设为微软雅黑与 DejaVu Sans，并将原稿的 macOS 专用字体替换为 TeX Gyre Heros、Latin Modern Mono 和 Fandol 系列。统计脚本与基线数据保持原样。

## 本次重跑结果

以提交 `47fc9b1` 的代码与数据为起点，在独立目录中从冻结快照开始，依次执行数据构建、四项基线分析、多域建模、分组分析、独立核对、原稿制图、表格导出和原稿编译。未带入历史生成的 results、checks、figures 或 LaTeX 数值表。随后运行双栏稿的 verify_examples.py、draw.py 并单独编译。

| 检查 | 结果 |
|---|---|
| 核心四项基线比较 | 234 / 234 通过，最大绝对误差 1.24 × 10⁻¹⁴ |
| 独立复核 | 289 / 289 通过，最大绝对误差 1.56 × 10⁻¹¹ |
| 与仓库的 17 张原稿结果表对照 | 前 16 张逐行一致，最后一张仅核对误差数值不同 |
| 518 条数值宏 | 516 条完全一致，其余两条为上述最大绝对误差 |

双栏稿表 24 与附录 H 使用本次 Windows 重跑的误差。仓库根目录的原始 checks 文件保留原运行记录。主成分方向允许整体反号，图 5 统一了第二主成分的方向并扩大纵坐标范围，以便不同计算库下显示全部 83 个模型。
