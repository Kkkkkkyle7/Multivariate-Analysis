# 多元统计分析

[超越单一总分：大语言模型的多维能力结构与跨基准泛化](多元统计分析.pdf)

[论文源文件与编译说明](paper/README.md)

**公开数据来源**：Epoch AI Capabilities & Benchmarking Hub  
**公开下载地址**：`https://epoch.ai/data/benchmark_data.zip`  
**冻结数据快照**：`data/Epoch_benchmark_data_20261114.zip`（快照日期：`2026-11-14`）  
**SHA256 校验值**：`2c3df4dba84e0259e16dc02d77d66567bcdb606959b5b8faa288c38fa8368bc4`

---

## 一、目录结构

```text
.
├── README.md                          # 本复现说明文档
├── 多元统计分析.pdf                    # 论文全文
├── requirements.txt                   # 软件与核心依赖包版本清单
├── data/
│   ├── Epoch_benchmark_data_20261114.zip  # 原始只读冻结数据快照
│   └── baseline_reference/                # 先期 Core-4 基线对照快照（results.json / main_data.csv，供 234/289 项一致性核验）
├── code/
│   ├── run_all.py                     # 一键全流程复现主脚本
│   ├── common_data.py                 # SHA256校验、原始协议清洗与四层嵌套面板构建
│   ├── 01_core4_scale_cv.py           # 模块1：Core-4 尺度诊断、stderr 噪声传播与有界分组CV
│   ├── 02_multidomain_efa_cca_eci.py  # 模块2：缺失审计、MVN-EM、EFA/双因子、CCA、ECI残差指纹与missMDA
│   ├── 03_cluster_manova_da.py        # 模块3：SMACOF MDS、Ward/GMM/CA、MANOVA/PERMANOVA 与 Friedman RDA
│   ├── 04_dual_verify.py              # 模块4：不导入主流程的独立 Python 3.13 + statsmodels 289项双实现核验
│   ├── 05_plot_figures.py             # 模块5：生成全部 8 幅 300-DPI 中文出版级图件（PNG + PDF）
│   ├── 06_build_tables_macros.py      # 模块6：自动导出 518 条 LaTeX 数值宏与 17 张 booktabs 三线表
│   ├── 07_ecv_bootstrap.py            # 按模型组重抽样估计共同方差占比
│   ├── 08_paired_sensitivity.py       # 实验室删组、机构配对与任务贡献
│   ├── 09_rotation_check.py           # 精化斜交旋转并检查梯度
│   ├── 10_paper_estimates.py          # 生成主估计、边界分组和两种加权比较
│   ├── 11_selection.py                # 机构内候选筛选与选型损失
│   └── 12_selection_heterogeneity.py   # 排名反转、机构差异与候选集对照
├── checks/
│   ├── dual_verification_report.json  # 289/289 项双实现交叉验证结构化报告（最大误差 4.14e-11）
│   └── dual_verification_table.csv    # 289 项双实现逐项核对明细表
├── results/                           # 脚本生成的全套中间数据集（datasets/）及模块 1–3 结果和 sensitivity/ 补充分析
├── figures/                           # 8 幅补充分析图
└── paper/
    ├── main.tex                       # XeLaTeX 论文主文件
    ├── authors.tex                    # 论文题目、作者、学号与贡献比例
    ├── draw.py                        # 生成论文中的 19 张矢量图
    ├── draw_appendix.py               # 附录的覆盖率、模型选择、结构和诊断图
    ├── draw_sensitivity.py            # 抽样区间、实验室删组与按机构配对图
    ├── draw_overview.py               # 结构、预测与选型的主要结果
    ├── verify_selection.py            # 独立核对候选集、命中率和损失
    ├── draw_heterogeneity.py          # 机构内排名与选型损失
    ├── verify_heterogeneity.py        # 独立复核反转率与子集枚举
    ├── palette.py                     # 全文插图色板
    ├── verify_examples.py             # 核验正文案例与主要结果
    ├── figures/                       # 论文插图
    ├── fonts/                         # 随附中文字体及许可
    ├── numbers.tex                    # 脚本自动生成的 518 条数值宏（禁止手工编辑）
    ├── sections/                      # 模块化正文章节、参考文献与附录
    └── tables/                        # 保留 17 张数据表，附录选用其中 9 张，另列边界解汇总
```

---

## 二、软件与计算环境版本

- **主分析与可视化环境**：Python `3.11.15`（macOS arm64），`numpy 2.4.6`、`pandas 3.0.4`、`scipy 1.17.1`、`scikit-learn 1.9.0`、`matplotlib 3.11.0`、`seaborn 0.13.2`
- **独立双实现复核环境**：Python `3.13.12`（禁用 `scikit-learn`），`numpy 2.4.4`、`pandas 3.0.2`、`scipy 1.17.1`、`statsmodels 0.14.6`
- **排版编译环境**：TeX Live 2025 或兼容版本（XeLaTeX、ctex、ACL 样式）

---

## 三、一键复现步骤

1. **安装依赖**：
   ```bash
   pip install -r requirements.txt
   ```
2. **一键运行全部建模、交叉验证、图表导出与 PDF 编译**：
   ```bash
   python3 code/run_all.py
   ```
   若仅需复现全部统计数值与图表而不重新编译 PDF，可运行：
   ```bash
   python3 code/run_all.py --skip-pdf
   ```
   若主环境与独立复核环境使用不同 Python 解释器，可显式指定：
   ```bash
   python3 code/run_all.py \
     --primary-python /path/to/python3.11 \
     --verify-python /path/to/python3.13
   ```
3. **修改作者/分工后快速重编译 PDF**：
   直接编辑 `paper/authors.tex`，然后在仓库根目录运行 `python code/run_all.py --paper-only`。此命令直接覆盖 `多元统计分析.pdf`，无需重跑统计分析。
