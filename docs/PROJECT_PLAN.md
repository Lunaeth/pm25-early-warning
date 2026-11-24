# Final Project Plan & Milestone Schedule / 期末项目执行计划与时间表

**Course / 课程:** MITS 6800G — Machine Learning (Fall 2026)  
**Project / 项目:** Uncertainty Aware Early Warning of PM2.5 Pollution  
**Team Members / 小组成员:** Andrew Yin, Fuyuan Cui, Qingyuan Xue (Group 1)  
**Timeline / 周期:** Nov 24 – Dec 10, 2026 (16 days / 共 16 天)  
**Quick Navigation / 快速跳转:** [中文版计划与时间表](#中文版计划与时间表) | [English Plan & Schedule](#english-plan--schedule)

> **排版 PDF 版下载：** [MITS6800G_Group1_项目计划与时间表.pdf](MITS6800G_Group1_%E9%A1%B9%E7%9B%AE%E8%AE%A1%E5%88%92%E4%B8%8E%E6%97%B6%E9%97%B4%E8%A1%A8.pdf) | **立项书原文：** [Project_Proposal_Group1.pdf](Project_Proposal_Group1.pdf)

---

## 中文版计划与时间表

### 一、课程硬性要求与红线（Syllabus 核心核对）
1. **最终截止与成绩权重：** **2026 年 12 月 10 日（周四）**，占总评 **30%**（三人同分，质量与学术诚信共担）。兼顾 11 月 26 日 Assignment 2 截止，前三天轻量准备，11 月 28 日全面启动实验。
2. **报告格式与长度：** 必须使用 **ACM SIG Proceedings 双栏模板**，正文满 **12 页（不含 References）**。
3. **文献综述要求：** Related Work 必须完整讨论并引用 Proposal 列出的 **全部 10 篇参考文献 `[1]–[10]`**。
4. **最终交付物：** ① 12 页 ACM 双栏报告；② 可复现实验代码库；③ **Historical Replay Dashboard**（展示预测 6 小时峰值、90% 预测区间与站点监测优先级）。
5. **学术诚信与版权红线：** 严禁直接引用原句（Avoid quotations），哪怕照搬一句话也会全组 0 分并上报；所有文献必须自主改写（Paraphrase）并规范引用，所有图表与截图必须由本组代码自主生成。

### 二、三人角色与工作量分工
> 说明：底层数据管道、基础预测模型与逻辑最复杂的 **RQ1** 由 **Andrew Yin** 负责；**Role B（RQ2）** 与 **Role C（RQ3 + Dashboard）** 暂按下表分配，Fuyuan 与 Qingyuan 可按个人偏好自由互换。

| 角色与负责人 | 核心代码与实验职责 | 认领文献 | 负责报告章节与页数 |
|---|---|---|---|
| **Role A · Andrew Yin**<br>数据底座 + Base Modelling + **RQ1** | 1. 解析 2021–2025 HDF5，按训练期覆盖率筛选 10–20 个同区域站点，构造 6h 峰值标签、防泄漏切分与特征工程；<br>2. 训练 Persistence、LightGBM 点预测与 5%/95% 分位数模型，导出标准化预测表；<br>3. **RQ1**：各站训练期 90 分位阈值、连续超标事件聚合、同事件重复告警合并、在 `2024-Alert` 对齐误报预算，在 `2025` 评估 Event Recall、每站每天误报数与预警提前量（Lead Time）。 | `[1, 3, 4, 5]`（4 篇） | Abstract、Sec 1 Intro、Sec 3 Dataset & Split、Sec 4.1/4.3 Base & Alert、Sec 5 RQ1、Conclusion 及统稿（约 **4.5–5.0 页**） |
| **Role B · Fuyuan Cui**<br>**RQ2** 区间校准 + 验证核对 | 1. **RQ2**：在独立校准段 `2024-Cal` 实现 Conformalized Quantile Regression（CQR），对比未校准与校准后 90% 区间；<br>2. 在 `2025` 评估 Empirical Coverage（目标 90%）、Mean Width 与 Interval Score，绘制校准图并将校准上下界同步给 RQ1 和 RQ3；<br>3. 协助核对 `2024-Val` 模型选择验证指标表（MAE / RMSE / Quantile Loss）。 | `[2, 6, 7]`（3 篇） | Sec 2 Related Work（概率预测与共形校准部分）、Sec 4.2 CQR & Scoring Rules、Sec 6 RQ2（约 **3.5 页**） |
| **Role C · Qingyuan Xue**<br>**RQ3** 稳定性 + **Dashboard** | 1. **RQ3**：汇总 `2025` 点误差、区间指标与预警指标，按 **站点（含区域分布图）**、**季节**、**高污染等级** 做三维稳定性分析与可视化；<br>2. **Historical Replay Dashboard**：用 Streamlit 或 Plotly 搭建历史回放看板，展示未来 6h 预测峰值、90% 区间、污染阈值与站点监测优先级排序，并导出高清截图。 | `[8, 9, 10]`（3 篇） | Sec 2 Related Work（时序与区间评估部分）、Sec 7 RQ3 Stability、Sec 8 Dashboard & Discussion/Limitations（约 **3.5–4.0 页**） |

### 三、12 页 ACM 报告配额与 10 篇文献对照
- **章节页数目标（合计 12.0 页正文，References 从第 13 页起）：** Abstract & Sec 1（1.25 页）· Sec 2 Related Work（2.00 页）· Sec 3 Dataset & Split（1.50 页）· Sec 4 Methodology（2.25 页）· Sec 5 RQ1（1.75 页）· Sec 6 RQ2（1.25 页）· Sec 7 RQ3（1.25 页）· Sec 8 Dashboard, Discussion & Conclusion（0.75 页）。
- **10 篇必读文献清单：**
  - Andrew：`[1]` Zheng et al. ('15) · `[3]` Wang et al. ('17) · `[4]` Xu et al. ('26) AirQualityBench · `[5]` Ke et al. ('17) LightGBM
  - Fuyuan：`[2]` Vasseur & Aznarte ('21) · `[6]` Romano et al. ('19) CQR · `[7]` Gneiting & Raftery ('07) Proper Scoring Rules
  - Qingyuan：`[8]` Angelopoulos & Bates ('23) Conformal Prediction · `[9]` Cerqueira et al. ('17) Time-Series Eval · `[10]` Bracher et al. ('21) Interval Eval

### 四、五阶段推进时间表（11 月 24 日 – 12 月 10 日）

| 阶段与时间节点 | Andrew Yin（数据底座 + RQ1） | Fuyuan Cui（RQ2 区间校准） | Qingyuan Xue（RQ3 + Dashboard） |
|---|---|---|---|
| **阶段 1 · 启动对齐**<br>11.24 – 11.27（周二–周五）<br>*兼顾 11.26 A2，轻量准备* | 建好 GitHub 私有库与 Overleaf ACM 模板；筛出候选区域 10–20 站；冻结切分日期与接口格式；精读 `[1, 3, 4, 5]`。 | 确认分工与协作环境；精读 `[2, 6, 7]` 并起草改写笔记；梳理 CQR 与 Interval Score 计算公式。 | 确认分工与协作环境；精读 `[8, 9, 10]` 并起草改写笔记；确定季节与污染等级分档口径并画 Dashboard 草图。 |
| **阶段 2 · 底座与框架**<br>11.28 – 12.1（周六–周二）<br>**关键节点：12.1 导出预测表** | 完成特征工程，训练 Persistence + LightGBM 点/分位数模型；**12.1 晚前**导出 `2024`/`2025` 标准化预测表；写好 RQ1 事件聚合代码。 | 写好 CQR 校准与评估绘图脚本（先用模拟数据联调）；12.1 晚接入真实预测表试跑，协助核对 `2024-Val` 误差表。 | 写好 RQ3 分站点/季节/污染等级统计与绘图脚本；绘制区域站点分布图；搭好 Dashboard 框架。 |
| **阶段 3 · 实验闭环**<br>12.2 – 12.5（周三–周六）<br>**交接链：12.3 → 12.4 → 12.5** | 接入校准区间，在 `2024-Alert` 对齐误报预算；**12.4 前**完成 `2025` RQ1 全部指标与权衡曲线，导出告警事件日志给 Qingyuan。 | **12.3 前**完成 `2024-Cal` 校准并同步校准上下界给 Andrew 与 Qingyuan；**12.5 前**完成 RQ2 全部测试集对比表与图表。 | 接入最终预测、校准区间与告警日志；**12.5 前**跑完 RQ3 三维稳定性图表，完成 Dashboard 回放联调并导出高清截图。 |
| **阶段 4 · 报告撰写**<br>12.6 – 12.8（周日–周二）<br>**关键节点：12.8 合入初稿** | 统一全组图表配色与字号；完成约 4.5–5 页正文撰写；**12.8 晚**合入三人章节至 ACM 主文档。 | 完成 Related Work（概率/共形）、Sec 4.2 与 Sec 6 RQ2 撰写（约 3.5 页），核对公式符号一致。 | 完成 Related Work（时序/区间评估）、Sec 7 RQ3 与 Sec 8 Dashboard/局限性撰写（约 3.5–4 页）。 |
| **阶段 5 · 审校提交**<br>12.9 – 12.10（周三–周四）<br>**最终截止：12.10** | **12.9 全员交叉审校：** 核查满 12 页正文（不含 References）、10 篇文献覆盖、100% 自主改写（零直接引用）、自绘高清图表及代码 `README.md`。<br>**12.10 正式提交：** 三人确认签字，提前上传 Canvas 并留存回执截图。 | ← 全员协同 | ← 全员协同 |

---

## English Plan & Schedule

### 1. Key Course Requirements (From Syllabus)
1. **Final Deadline & Weight:** **Thursday, December 10, 2026**, worth **30%** of the final course grade (shared group mark). Workload during Nov 24–27 is kept light so everyone can finish Assignment 2 (due Nov 26), and core coding begins on Nov 28.
2. **Format & Length:** **ACM SIG Proceedings double-column template**, **12 pages excluding references**.
3. **Related Work:** Must review and cite **all 10 papers `[1]–[10]`** listed in our proposal.
4. **Deliverables:** (1) 12-page ACM report; (2) reproducible code repository; (3) **Historical Replay Dashboard** showing predicted six-hour peaks, 90% intervals, and station monitoring priority.
5. **Academic Integrity:** Zero direct quotations and zero copied sentences (even one borrowed sentence results in a zero and an academic misconduct report for the entire group). All literature reviews must be paraphrased in our own words, and every figure must be generated by our own code.

### 2. Team Role & Workload Split
> Note: **Andrew Yin** leads the shared data/modelling backbone plus **RQ1** (highest event-matching complexity). **Role B (RQ2)** and **Role C (RQ3 + Dashboard)** are assigned below, and Fuyuan and Qingyuan are welcome to swap them if preferred.

| Role & Owner | Technical & Experimental Scope | Assigned Papers | Report Sections & Target Length |
|---|---|---|---|
| **Role A · Andrew Yin**<br>Data Pipeline + Base Modelling + **RQ1** | 1. Load 2021–2025 HDF5 files, filter 10–20 regional stations strictly by training-period coverage, build 6h peak targets, leakage-free splits, and lag/rolling/time/mask features.<br>2. Train Persistence, LightGBM point, and LightGBM 5%/95% quantile models; export standardized prediction tables.<br>3. **RQ1:** Station-level 90th-percentile thresholds, consecutive-hour episode grouping, repeated-alert merging, matched false-alarm budget tuning on `2024-Alert`, and 2025 evaluation (Event Recall, False Alarms per Station-Day, Warning Lead Time). | `[1, 3, 4, 5]` (4 papers) | Abstract, Sec 1 Intro, Sec 3 Dataset & Split, Sec 4.1/4.3 Base & Alert Rules, Sec 5 RQ1, Conclusion, final integration (**~4.5–5.0 pages**) |
| **Role B · Fuyuan Cui**<br>**RQ2** Calibration + Val Checks | 1. **RQ2:** Implement Conformalized Quantile Regression (CQR) on `2024-Cal` and compare uncalibrated vs. calibrated 90% intervals.<br>2. Evaluate 2025 Empirical Coverage (90% target), Mean Width, and Interval Score; export calibrated bounds for RQ1 and RQ3.<br>3. Assist in verifying the `2024-Val` model-selection validation table (MAE, RMSE, quantile loss). | `[2, 6, 7]` (3 papers) | Sec 2 Related Work (probabilistic forecasting & conformal calibration), Sec 4.2 CQR & Scoring Rules, Sec 6 RQ2 (**~3.5 pages**) |
| **Role C · Qingyuan Xue**<br>**RQ3** Stability + **Dashboard** | 1. **RQ3:** Evaluate 2025 point errors, interval metrics, and warning metrics stratified by **Station** (with a regional station map), **Season**, and **Pollution Level**.<br>2. **Historical Replay Dashboard:** Build a lightweight interactive dashboard (Streamlit/Plotly) displaying predicted 6h peaks, 90% intervals, thresholds, and monitoring priority rankings, and export clean report screenshots. | `[8, 9, 10]` (3 papers) | Sec 2 Related Work (time-series & interval evaluation), Sec 7 RQ3 Stability, Sec 8 Dashboard & Discussion/Limitations (**~3.5–4.0 pages**) |

### 3. Five-Stage Milestone Schedule (Nov 24 – Dec 10, 2026)

| Stage & Dates | Andrew Yin (Backbone + RQ1) | Fuyuan Cui (RQ2 Calibration) | Qingyuan Xue (RQ3 + Dashboard) |
|---|---|---|---|
| **Stage 1 · Kickoff**<br>Nov 24 – Nov 27<br>*Light load before A2* | Set up private GitHub repo & Overleaf ACM template; shortlist 10–20 regional stations; freeze split dates & schema; read `[1, 3, 4, 5]`. | Confirm role & Overleaf access; read/paraphrase `[2, 6, 7]`; finalize CQR & Interval Score equations. | Confirm role & Overleaf access; read/paraphrase `[8, 9, 10]`; define seasonal/pollution bins and sketch Dashboard UI. |
| **Stage 2 · Backbone**<br>Nov 28 – Dec 1<br>**Milestone: Dec 1 Export** | Finish feature pipeline; train Persistence + LightGBM point/quantile models; **by Dec 1 night** export standardized `2024`/`2025` prediction tables; build RQ1 episode grouping. | Write CQR calibration, scoring, and plotting scripts (test on sample data first); run on real Dec 1 predictions and check `2024-Val` metrics. | Write RQ3 subgroup aggregation/plotting scripts; generate regional station map; build Dashboard skeleton. |
| **Stage 3 · Experiments**<br>Dec 2 – Dec 5<br>**Handoff: Dec 3 → 4 → 5** | Plug in calibrated bounds; tune matched false-alarm alert rules on `2024-Alert`; **by Dec 4** finish 2025 RQ1 metrics/curves and share alert logs with Qingyuan. | **By Dec 3** run `2024-Cal` calibration and export calibrated bounds to Andrew & Qingyuan; **by Dec 5** finalize all RQ2 test tables and plots. | Plug in final predictions, calibrated bounds, and alert logs; **by Dec 5** complete all RQ3 stability plots and Dashboard replay screenshots. |
| **Stage 4 · Drafting**<br>Dec 6 – Dec 8<br>**Milestone: Dec 8 Merge** | Standardize plot colours and fonts; draft ~4.5–5 pages; **by Dec 8 night** merge all sections into the main ACM document. | Draft Related Work (Part A), Sec 4.2, and Sec 6 RQ2 (~3.5 pages); verify consistent mathematical notation. | Draft Related Work (Part B), Sec 7 RQ3, and Sec 8 Dashboard/Limitations (~3.5–4 pages); document dashboard usage. |
| **Stage 5 · Final QA**<br>Dec 9 – Dec 10<br>**Due Date: Dec 10** | **Dec 9 (Full-Team Cross-Review):** Verify 12 full pages (excluding references), all 10 papers cited & paraphrased (zero direct quotes), self-generated figures, and reproducible `README.md`.<br>**Dec 10 (Submission):** Final sign-off and Canvas upload well before the deadline. | ← All members | ← All members |
