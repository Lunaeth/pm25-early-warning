# Uncertainty-Aware Early Warning of PM2.5 Pollution

**课程 / Course:** MITS 6800G — Machine Learning (Fall 2026, Ontario Tech University)  
**小组 / Group:** Final Project Group 1 — Andrew Yin, Fuyuan Cui, Qingyuan Xue  
**快速跳转 / Quick Navigation:** [中文说明](#中文说明) | [English Version](#english-version)

### 项目文档 / Project Documents (`docs/`)
- **RQ3 实验与看板 / RQ3 results and replay:** [2025 evidence and dashboard walkthrough](docs/RQ3_HANDOFF.md) · [subgroup definitions](docs/RQ3_METHODS.md) · [reading notes for papers 8–10](docs/rq3_literature_notes.md)
- **项目执行计划与时间表（双语网页版） / Project Plan & Schedule (Bilingual):** [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md)
- **项目计划与时间表（中文排版 PDF） / Project Plan PDF (Chinese):** [docs/MITS6800G_Group1_项目计划与时间表.pdf](docs/MITS6800G_Group1_%E9%A1%B9%E7%9B%AE%E8%AE%A1%E5%88%92%E4%B8%8E%E6%97%B6%E9%97%B4%E8%A1%A8.pdf)
- **小组立项书 / Approved Project Proposal:** [docs/Project_Proposal_Group1.pdf](docs/Project_Proposal_Group1.pdf)

---

## 中文说明

### 1. 项目简介
本仓库用于存放 MITS 6800G 期末项目（**基于 AirQualityBench 2021–2025 的 PM2.5 不确定性感知早期预警系统**）的可复现代码、统一配置与协作文档。在每个预测时刻 `t`，系统输出各站点未来 6 小时（`t+1` 至 `t+6`）的 **PM2.5 最高浓度预测** 及其名义 **90% 预测区间**（第 5 与第 95 百分位数），并围绕三大研究问题展开评估：

- **RQ1（Andrew Yin）：** 在可比的误报预算下，结合预测区间的告警是否能比点预测告警检出更多污染过程，或提供更早的预警？
- **RQ2（Fuyuan Cui）：** 基于独立校准集的区间校准如何影响未来 6 小时峰值预测区间的实际覆盖率、平均宽度与 Interval Score？
- **RQ3（Qingyuan Xue）：** 点预测、不确定性估计与早期预警表现在不同站点、不同季节及高污染条件下是否保持稳定？

> 注：完整的时间节点、12 页 ACM 双栏报告配额与 10 篇文献认领表见 [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md)（Role B 与 Role C 可由 Fuyuan 和 Qingyuan 按偏好互换）。

### 2. 仓库目录结构
```text
pm25-early-warning/
├── .gitignore                      # 屏蔽原始 *.h5 数据、大缓存与本地虚拟环境
├── README.md                       # 中英双语项目与协作指南
├── requirements.txt                # 团队统一 Python 依赖
├── configs/
│   └── experiment_config.yaml      # 统一配置（10-20 个站点 ID、2024 三段切分日期与种子）
├── docs/                           # 项目计划、时间表与小组 Proposal
│   ├── PROJECT_PLAN.md
│   ├── MITS6800G_Group1_项目计划与时间表.pdf
│   └── Project_Proposal_Group1.pdf
├── data/                           # 本地数据目录（原始 HDF5 不入库）
├── outputs/                        # 导出的指标汇总表与自绘高清图表
└── src/
    ├── data_prep.py                # Andrew: 选站、6 小时峰值标签构造与特征工程
    ├── base_modelling.py           # Andrew: Persistence + LightGBM 点预测与分位数模型
    ├── rq1_alerts.py               # Andrew: 污染事件聚合、重复告警合并与误报预算对齐
    ├── rq2_cqr.py                  # Fuyuan: CQR 区间校准、Coverage / Width / Interval Score
    ├── rq3_stability.py            # Qingyuan: 跨站点、季节与污染等级稳定性分析
    └── dashboard.py                # Qingyuan: Historical Replay Dashboard（Streamlit/Plotly）
```

### 3. 本地环境与数据准备
1. 创建并激活 Python 虚拟环境（建议 Python 3.10+）：
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
2. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
3. **大文件切勿提交到 Git**：原始 `AirQualityBench` 的 `.h5` 文件放在本地 `data/raw/`（已在 `.gitignore` 中屏蔽）。阶段 2 选定 10–20 个站点后，会通过共享盘同步精简后的站点 `.parquet` 数据与标准化预测表。

### 4. 防数据泄漏时序切分与统一预测表接口
- **训练集（2021–2023）：** 仅依据训练期 PM2.5 `masks` 覆盖率筛选 10–20 个同区域站点、计算各站小时 PM2.5 第 90 百分位污染阈值并训练模型。
- **验证集（2024，三段独立时序切分，段间留 6 小时防泄漏间隔）：** `2024-Val`（模型选参）→ `2024-Cal`（RQ2 区间校准）→ `2024-Alert`（RQ1 告警误报预算对齐）。
- **最终测试集（2025）：** 锁定全部模型、校准参数与告警阈值后统一评估。

`src/base_modelling.py` 导出标准化预测表（`outputs/predictions/*.parquet`），核心字段约定如下：

| 字段名 | 说明 |
|---|---|
| `timestamp` | 预测起点时间 `t` |
| `station_id` | AirQualityBench 站点 ID |
| `split` | 数据段标识：`val_model` / `val_cal` / `val_alert` / `test_2025` |
| `y_true_peak6h` | `t+1` 至 `t+6` 有效观测中的最高 PM2.5 浓度 |
| `valid_future_hours` | `t+1` 至 `t+6` 内有效观测小时数（基于原始 `masks`） |
| `pred_persistence` | Persistence 基线点预测 |
| `pred_lgbm_point` | LightGBM 点预测 |
| `pred_lgbm_q05` | 未校准 LightGBM 第 5 百分位预测 |
| `pred_lgbm_q95` | 未校准 LightGBM 第 95 百分位预测 |

`src/rq2_cqr.py` 会在上述基础上补充校准上下界 `cal_q05`、`cal_q95`，供 `rq1_alerts.py`、`rq3_stability.py` 与 `dashboard.py` 直接调用。

### 5. 协作与学术规范提醒
- 课程结束前本仓库保持 **Private**；开始写代码前先 `git pull`，尽量只在各自负责的 `src/` 模块内修改，减少合并冲突。
- 课程大纲严禁直接引用原句（Avoid quotations）与搬运原图：报告正文（ACM 双栏 12 页，不含 References）必须 100% 自主改写并引用全部 10 篇文献，所有图表必须由本仓库代码自主生成。

---

## English Version

### 1. Project Overview
This repository contains the reproducible codebase, shared configuration, and team documentation for our MITS 6800G final project on **AirQualityBench (2021–2025)**. At each forecast origin `t`, our system predicts the highest hourly PM2.5 concentration over the next six hours (`t+1` to `t+6`) along with a nominal **90% prediction interval** (5th and 95th quantiles), and evaluates three research questions:

- **RQ1 (Andrew Yin):** At comparable false-alarm budgets, do interval-informed alerts detect more pollution episodes or provide earlier warnings than point-based alerts?
- **RQ2 (Fuyuan Cui):** How does interval calibration affect empirical coverage, interval width, and interval score for six-hour peak forecasts?
- **RQ3 (Qingyuan Xue):** How stable are prediction accuracy, uncertainty estimation, and warning performance across stations, seasons, and high-pollution conditions?

> See [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) for the full milestone timeline, 12-page ACM report budget, and 10-paper review split (Fuyuan and Qingyuan are welcome to swap Role B and Role C if preferred).

### 2. Repository Structure
```text
pm25-early-warning/
├── .gitignore                      # Ignores raw .h5 files, large caches, and local envs
├── README.md                       # Bilingual project and team workflow guide
├── requirements.txt                # Shared Python dependencies
├── configs/
│   └── experiment_config.yaml      # Shared station IDs, 2024 split dates, and random seed
├── docs/                           # Team project plan, schedule, and proposal
│   ├── PROJECT_PLAN.md
│   ├── MITS6800G_Group1_项目计划与时间表.pdf
│   └── Project_Proposal_Group1.pdf
├── data/                           # Local dataset folder (raw HDF5 files are git-ignored)
├── outputs/                        # Exported metrics tables and self-generated figures
└── src/
    ├── data_prep.py                # Andrew: station selection, 6h peak target, feature pipeline
    ├── base_modelling.py           # Andrew: Persistence + LightGBM point & quantile models
    ├── rq1_alerts.py               # Andrew: episode grouping, alert merging, budget matching
    ├── rq2_cqr.py                  # Fuyuan: CQR calibration, coverage, width, interval score
    ├── rq3_stability.py            # Qingyuan: station, season, and regime stability analysis
    └── dashboard.py                # Qingyuan: historical replay dashboard (Streamlit/Plotly)
```

### 3. Quick Setup
1. Create and activate a Python virtual environment (Python 3.10+ recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
2. Install shared dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. **Never commit raw `.h5` or large `.parquet` files to Git.** Place raw `AirQualityBench` files (`aq_compact_2021.h5` – `aq_compact_2025.h5`) in `data/raw/`, or place the shared 10–20 station subset files in `data/processed/`.

### 4. Leakage-Free Split Protocol & Standardized Interface
- **Train (`2021–2023`):** Regional station filtering (strictly by training-period PM2.5 mask coverage), station-level 90th-percentile pollution thresholds, and base model training.
- **Validation (`2024`, three chronological segments with 6-hour boundary gaps):** `2024-Val` (model selection) → `2024-Cal` (RQ2 interval calibration) → `2024-Alert` (RQ1 alert-rule tuning).
- **Final Test (`2025`):** Held-out evaluation set touched only after models, calibration adjustments, and alert thresholds are frozen.

`src/base_modelling.py` exports standardized prediction files (`outputs/predictions/*.parquet`) with the following columns:

| Column | Description |
|---|---|
| `timestamp` | Forecast origin timestamp `t` |
| `station_id` | Station identifier from AirQualityBench |
| `split` | One of `val_model`, `val_cal`, `val_alert`, `test_2025` |
| `y_true_peak6h` | Observed maximum valid PM2.5 across `t+1` to `t+6` |
| `valid_future_hours` | Count of valid mask hours in `t+1` to `t+6` |
| `pred_persistence` | Persistence baseline point forecast |
| `pred_lgbm_point` | LightGBM point forecast |
| `pred_lgbm_q05` | Uncalibrated LightGBM 5th-percentile forecast |
| `pred_lgbm_q95` | Uncalibrated LightGBM 95th-percentile forecast |

`src/rq2_cqr.py` appends calibrated bounds (`cal_q05`, `cal_q95`) for downstream use by `src/rq1_alerts.py`, `src/rq3_stability.py`, and `src/dashboard.py`.

### 5. Team Workflow & Academic Integrity Reminders
- Keep this repository **Private** throughout the term, pull `main` before starting new edits, and keep changes focused on your assigned files under `src/`.
- Per the course syllabus, the final report (**12 pages double-column ACM SIG format, excluding references**) must review all **10 proposal papers** in our own paraphrased words (zero direct quotations, zero copied sentences), and every figure must be generated by our own code.
