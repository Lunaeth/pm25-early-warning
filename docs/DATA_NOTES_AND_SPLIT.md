# 关键数据发现与防泄漏时序切分说明 / Key Data Findings & Leakage-Free Split Rationale

**课程 / Course:** MITS 6800G — Machine Learning (Fall 2026)  
**项目 / Project:** Uncertainty-Aware Early Warning of PM2.5 Pollution (Group 1)  
**对应配置 / Config:** `configs/experiment_config.yaml`  
**对应代码 / Scripts:**
1. `src/explore_and_select_stations.py`（复现本文第一部分全部数据核查、覆盖率审计与区域对比，输出 `outputs/metrics/region_selection_audit.csv` 与 `outputs/metrics/great_lakes_20stations_audit.csv`）
2. `src/data_prep.py`（复现本文第二部分防泄漏切分与特征工程，输出 `data/processed/` 下 3 个文件）
3. `src/base_modelling.py`（复现本文第三部分基线对比、LightGBM 调参与未校准区间分析，输出 `outputs/predictions/*.parquet` 及 `outputs/metrics/val_model_*.csv`、`lgbm_feature_importance.csv`）  
**一键复现顺序 / Reproducibility Order:** `python src/explore_and_select_stations.py` → `python src/data_prep.py` → `python src/base_modelling.py`  
**用途 / Purpose:** 记录 Stage 1–2 的原始数据核查结论、20 站点选择依据、时序切分防数据泄漏设计原因，以及基础建模在 `val_model` 上的核心发现与解读，供全组对齐及撰写最终报告 **Section 3 (Dataset & Experimental Protocol)** 与 **Section 4.1 (Base Modelling)** 直接参考。

---

## 一、AirQualityBench 关键数据发现（Key Data Findings）

### 1. 原始 HDF5 结构与一致性核对
对 2021–2025 共 5 个原始文件（`aq_compact_2021.h5` – `aq_compact_2025.h5`）与 `selected_nodes_metadata.csv` 核查结果如下：
- **空间维度完全一致**：5 个年份均包含相同的 **3,720 个站点**，且 `station_ids` 排列顺序跨年份 100% 一致，与 `selected_nodes_metadata.csv` 行顺序一一对应。
- **时间长度准确无缺行**：2021、2022、2023、2025 各 **8,760 小时**（365 天 × 24 小时），2024（闰年）为 **8,784 小时**（366 天 × 24 小时）。
- **污染物通道**：6 个通道依次为 `['pm25', 'pm10', 'no2', 'o3', 'so2', 'co']`，其中 **`params[0]` 为目标污染物 `pm25`**。
- **物理有效性**：在选定区域 2021–2023 训练期的所有有效掩码观测（`mask == True`）中，PM2.5 最小值为 `0.00 µg/m³`，**不存在负值异常**。

### 2. 为什么将训练期覆盖率阈值从 `0.85` 调整为 `0.60`？（重要发现）
在最初的占位配置中，我们曾假设筛选 3 年覆盖率 `≥ 0.85` 的站点；但对 2021–2023 训练期真实 `masks` 探查后发现：
- **2022 年存在全库级缺测天花板**：2022 年全年仅有 `72.35%` 的小时至少存在一个全球有效站点，全库 3,720 个站点中 **2022 年单站最高覆盖率仅为 `67.82%`**。
- 因此，全球范围内 **2021–2023 三年平均覆盖率 `≥ 0.85` 的站点数量为 0**（全库最高为 `76.78%`；`≥ 0.70` 有 39 站；`≥ 0.60` 有 442 站）。
- **处理决策**：将 `min_train_coverage` 调整为 **`0.60`**。这并非降低标准，而是顺应 AirQualityBench 保留真实缺测模式（*authentic missingness*）的基准特性；这一发现也直接说明为什么模型特征中必须纳入缺失指示特征（`is_missing_t0`、`valid_ratio_*`、`hours_since_last_valid`），并且不能使用全时期汇总文件 `global_quality_stats.csv` 选站。

### 3. 为什么最终选定「Great Lakes Corridor（全部 20 站）」？
严格**仅依据 2021–2023 训练期**的 `masks` 覆盖率与地理聚类筛选区域（选站阶段完全不读取 2024–2025 数据）：

| 候选区域 | 覆盖率 `≥60%` 站数 | 训练期 PM2.5（p50 / p90 / p99, µg/m³） | 1–4月 / 5–8月 / 9–12月 超标占比 | 采纳结论 |
|---|---|---|---|---|
| **Great Lakes Corridor（密歇根 + 安大略西南部）** | **20 站** | **8.0 / 18.7 / 43.0**（2023 含山火烟羽 p99=64.5） | **26% / 44% / 30%** | **采纳（全部 20 站）**：覆盖率高（60.7%–73.0%）、贴近安大略本地、污染水平与事件丰富，且三个 4 个月窗口的超标事件最均衡 |
| Pacific Northwest（温哥华/西雅图） | 38 站 | 4.0 / 10.2 / 27.4 | 21% / 23% / 55% | 备选未用：基础空气偏干净（p90 仅 10.2 µg/m³），事件集中在秋冬季 |
| US Northeast（纽约–新泽西–宾州） | 19 站 | 7.4 / 17.7 / 41.6 | 22% / 37% / 41% | 备选未用：2021–2022 覆盖率略低于五大湖（约 51%–53% vs. 57%） |
| Central Europe / Bangkok | 16 / 12 站 | 11.9–20.0 / 32.5–40.0 | 51%/2%/47% 与 57%/1%/43% | **排除**：5–8 月几乎零超标事件（1%–2%），会导致 2024-Cal 校准段缺少高污染误差样本 |

**Great Lakes Corridor 选定地理范围**：`lat ∈ [41.2, 44.8]`，`lon ∈ [-86.2, -81.0]`，涵盖底特律–温莎–萨尼亚–伦敦–弗林特–兰辛–大急流城–克利夫兰–托莱多一带的 20 个高覆盖率监测站（包含安大略西南部与密歇根核心都市/工业带）。

### 4. 选定 20 个站点明细（严格基于 2021–2023 训练期计算）

| 排名 | `station_id` | 纬度 (`lat`) | 经度 (`lon`) | 2021–2023 覆盖率 | 2021 / 2022 / 2023 覆盖率 | 训练期有效小时 | 训练期中位数 | **训练期 p90 污染阈值 (µg/m³)** |
|---:|---|---:|---:|---:|---|---:|---:|---:|
| 1 | `1226` | 42.9847 | -85.6711 | 73.05% | 68.3% / 63.8% / 87.1% | 19,197 | 8.6 | **19.7** |
| 2 | `2026` | 43.0289 | -83.6694 | 72.31% | 68.5% / 66.0% / 82.5% | 19,004 | 7.0 | **15.1** |
| 3 | `2143` | 42.3042 | -83.1072 | 72.14% | 70.9% / 64.5% / 81.0% | 18,958 | 10.1 | **22.7** |
| 4 | `1102` | 44.3106 | -84.8919 | 72.04% | 66.9% / 62.6% / 86.6% | 18,932 | 8.0 | **15.0** |
| 5 | `868` | 42.2283 | -83.2092 | 71.92% | 68.7% / 60.2% / 86.8% | 18,900 | 8.3 | **18.6** |
| 6 | `7003` | 42.7614 | -84.5629 | 69.18% | 69.4% / 65.1% / 73.1% | 18,181 | 7.5 | **17.6** |
| 7 | `1147` | 42.2781 | -85.5419 | 68.32% | 61.6% / 63.6% / 79.8% | 17,955 | 8.6 | **20.4** |
| 8 | `7004` | 42.2617 | -83.1579 | 68.24% | 70.1% / 59.1% / 75.5% | 17,934 | 8.7 | **19.6** |
| 9 | `1106` | 42.7678 | -86.1486 | 68.09% | 63.7% / 62.0% / 78.5% | 17,893 | 6.8 | **16.1** |
| 10 | `1006` | 41.7268 | -81.2422 | 64.61% | 53.7% / 51.1% / 89.0% | 16,979 | 6.0 | **12.2** |
| 11 | `8817` | 42.9903 | -82.3953 | 63.25% | 50.9% / 53.4% / 85.5% | 16,623 | 7.0 | **17.0** |
| 12 | `834` | 42.8944 | -85.8528 | 62.98% | 48.3% / 55.3% / 85.3% | 16,550 | 8.0 | **18.4** |
| 13 | `1788` | 41.4770 | -81.6824 | 62.36% | 47.6% / 50.9% / 88.6% | 16,389 | 9.4 | **21.1** |
| 14 | `907` | 42.9533 | -82.4564 | 62.14% | 47.8% / 50.9% / 87.7% | 16,330 | 7.9 | **18.0** |
| 15 | `7001` | 42.3122 | -83.0919 | 62.05% | 47.9% / 50.7% / 87.6% | 16,308 | 10.2 | **22.3** |
| 16 | `1535` | 42.9745 | -81.2009 | 61.62% | 52.2% / 50.2% / 82.4% | 16,193 | 8.0 | **17.0** |
| 17 | `7000` | 42.2958 | -83.1294 | 61.25% | 47.2% / 50.5% / 86.1% | 16,096 | 11.4 | **25.1** |
| 18 | `1345` | 43.5714 | -83.8908 | 61.24% | 46.5% / 50.0% / 87.2% | 16,093 | 6.9 | **15.6** |
| 19 | `2194` | 42.3860 | -83.2663 | 60.96% | 36.3% / 61.7% / 84.9% | 16,020 | 10.1 | **21.0** |
| 20 | `2162` | 41.6441 | -83.5463 | 60.65% | 52.2% / 49.9% / 79.9% | 15,940 | 6.9 | **14.8** |

---

## 二、防数据泄漏时序切分设计及原因（Leakage-Free Split Rationale）

### 1. 五段严格时间顺序切分总览
`src/data_prep.py` 生成了 **684,372 条有效 6 小时峰值样本**（要求 `[t+1, t+6]` 至少有 4 小时有效观测），严格按时间先后分为 5 段：

| 数据段 (`split`) | 预测起点 `t` 范围 | 目标窗口最晚覆盖时刻 | 有效样本数 | `y_true_peak6h` 中位数 / p90 | 用途（严格职责分离） |
|---|---|---|---:|---:|---|
| `train` | `2021-01-01 00:00` – `2023-12-31 17:00` | `2023-12-31 23:00` | 348,893 | 11.00 / 23.70 | 选站、计算各站 p90 阈值、训练基线与 LightGBM 模型 |
| `val_model` | `2024-01-01 06:00` – `2024-04-30 17:00` | `2024-04-30 23:00` | 55,429 | 9.00 / 19.90 | 模型超参数调优与模型选择（早停、特征/树结构验证） |
| `val_cal` | `2024-05-01 06:00` – `2024-08-31 17:00` | `2024-08-31 23:00` | 55,723 | 9.20 / 17.70 | **仅用于 RQ2**：Conformalized Quantile Regression（CQR）区间校准 |
| `val_alert` | `2024-09-01 06:00` – `2024-12-31 17:00` | `2024-12-31 23:00` | 57,098 | 8.80 / 17.50 | **仅用于 RQ1**：对齐点预测与区间预警的误报预算、锁定告警阈值 |
| `test_2025` | `2025-01-01 06:00` – `2025-12-31 17:00` | `2025-12-31 23:00` | 167,229 | 8.90 / 22.00 | **最终锁定测试集**：一次性评估 RQ1 / RQ2 / RQ3 与回放看板 |

### 2. 为什么要这样切分？（四个核心防泄漏机制）

#### (1) 为什么不能随机切分（Random Split）？
小时级 PM2.5 具有极强的**时间自相关性（temporal autocorrelation）**：`10:00` 和 `11:00` 的浓度往往非常接近，而且两次相邻预测的目标窗口 `[11:00..16:00]` 与 `[12:00..17:00]` 有 **5 小时完全重叠**。如果随机打乱划分训练/测试集，模型相当于“偷看了紧邻的未来时刻”，测试误差会被严重低估，完全不能反映真实预警能力（对应文献 `[9]` Cerqueira et al.）。

#### (2) 为什么 2024 要拆成三段独立时间窗（`val_model` / `val_cal` / `val_alert`）？
本项目包含三个依次依赖的决策步骤：
1. **选模型/调超参**（`val_model`）→
2. **用模型残差做共形校准 CQR**（`val_cal`）→
3. **基于校准后的区间调告警规则以对齐误报预算**（`val_alert`）。

如果把这三步放在**同一份验证集**上做：
- 在调过参的验证集上做 CQR，该段残差会比真实未见数据偏小，导致校准后的区间**偏窄、测试集覆盖率不足**（违反文献 `[6]`、`[8]` 要求的独立校准集原则）；
- 在做过校准的同一段数据上调告警阈值，会导致误报率估计偏乐观，到了 2025 测试集可能误报失控。
- 因此将 2024 拆分为三段各 4 个月、每段约 5.5 万样本的独立时间窗，确保每一步决策都面对“未被上一步用过的新数据”。

#### (3) 为什么要「段末截断在 17:00 + 段首延迟到次日 06:00（6 小时 Embargo 隔离带）」？
因为我们的预测目标是未来 6 小时峰值 `y_true_peak6h = max(PM2.5[t+1 ... t+6])`，跨段边界如果不做处理，就会发生**目标窗口跨段泄漏（target-window boundary leakage）**：

```text
假设不做边界隔离（错误做法）：
  train 最后起点 t = 2023-12-31 23:00  ──► 其目标窗口 [t+1..t+6] = 2024-01-01 00:00..05:00  ❌ 偷看了 2024 验证集数据！

我们的双保险隔离做法（当前实现）：
  train 最后起点 t = 2023-12-31 17:00  ──► 其目标窗口 [t+1..t+6] = 2023-12-31 18:00..23:00  ✅ 严格停在 2023 年内
  [Embargo 隔离带] 2024-01-01 00:00 .. 05:00（共 6 小时，不作为任何段的预测起点）
  val_model 首个起点 t = 2024-01-01 06:00 ──► 与上一段目标末尾相隔 7 小时，起点相隔 13 小时   ✅ 零目标重叠、零脉冲共享
```

同样地，`test_2025` 截止于 `2025-12-31 17:00`，保证每条测试样本在 2025 年内都拥有完整的 6 小时未来观测窗口（`18:00..23:00`）。

#### (4) 为什么特征计算、选站与阈值计算也做到了零泄漏？
- **选站零泄漏**：只统计 2021–2023 训练期的 `masks` 覆盖率，不读 `global_quality_stats.csv`，也不看 2024–2025 覆盖率。
- **污染阈值零泄漏**：`threshold_p90`（同时作为特征 `station_train_p90` 与 RQ1 污染事件定义阈值）**仅用 2021–2023 训练期有效观测**计算。
- **掩码安全隔离**：加载原始数据时，所有 `mask == False` 的点立刻置为 `NaN`，防止 pandas 滚动统计误读无效占位值。
- **单向历史特征（Causal Features）**：所有滞后特征（`lag 1..72h`）、差分（`diff 1..24h`）、滚动统计（`rolling 3..72h`）与缺失率指标，全部**严格只使用 `≤ t` 的历史数据**。
  > **初学者常见疑问澄清**：当 `val_model` 在 `2024-01-01 06:00` 做预测时，它的 `pm25_lag_24h` 或 `roll_mean_72h` 会读到 `2023-12-31` 的历史真实观测，这算数据泄漏吗？  
  > **不算！** 在真实业务上线场景中，到了 2024 年 1 月 1 日 06:00，过去 24–72 小时已经发生过的观测本来就是已知输入（历史信息流向未来是完全合法的）。数据泄漏是指**未来信息流向过去**，或**训练/校准/调参使用了测试期信息**，而我们的设计已经彻底堵死了这两种泄漏。

---

## 三、基础建模与验证集（`val_model`）关键发现与解读（Stage 2 Base Modelling Insights）

本节所有指标均严格在 **`val_model`（2024.01.01 06:00 – 2024.04.30 17:00，共 55,429 条样本）** 上评估；`val_cal`、`val_alert` 与 `test_2025` 在此阶段仅生成标准化预测表，**不读取其测试指标**。

### 1. 基线对比与验证汇总（`val_model`）

| 模型 | 选定配置 | MAE (µg/m³) | RMSE (µg/m³) | Pinball (q05) | Pinball (q95) | 未校准 90% 覆盖率 | 平均宽度 (µg/m³) | Interval Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Persistence Baseline** | `last_valid_24h_fallback` | 3.5861 | 5.8519 | — | — | — | — | — |
| **LightGBM（点预测 + 5%/95% 分位数）** | 三模型均选中 `cfg4_strong_regularization` | **2.9666** | **4.5717** | **0.2705** | **0.5604** | **86.18%** | 10.8387 | 16.6183 |

### 2. 五条核心实验洞察（Insights）

1. **LightGBM 显著战胜 Persistence，且对高污染峰值的改善更突出**：
   - 相比 Persistence 基线，LightGBM 点预测将 MAE 从 `3.5861` 降至 `2.9666`（**-17.3%**），RMSE 从 `5.8519` 降至 `4.5717`（**-21.9%**）。
   - **解读**：RMSE 对大误差更敏感，其降幅明显大于 MAE，说明 LightGBM 结合滚动统计、短期变化率与周期时间特征后，在捕捉 PM2.5 快速爬坡与 6 小时峰值上远优于简单延续当前值。
2. **三组模型（点预测 / `q05` / `q95`）一致选中强正则配置（`cfg4_strong_regularization`）**：
   - `cfg4` 使用更浅的树（`num_leaves=31`）、更大的最小叶样本数（`min_child_samples=200`）、70% 行列采样和更强的 L1/L2 正则（`reg_alpha=2.0`, `reg_lambda=10.0`），通过早停稳定收敛在 369–584 棵树。
   - **解读**：2021–2023 训练期包含 2023 年加拿大山火烟羽等极端尖峰（p99 = 64.5），高容量深树（如 `cfg3` 的 127 叶）容易过拟合训练期偶发极值导致跨年验证退化；强正则有效抑制了方差，提升跨年泛化。
3. **未校准 90% 预测区间出现明显欠覆盖（`86.18%` vs. 名义 `90.0%`）——直接引出 RQ2 校准价值**：
   - 直接由 LightGBM 分位数回归输出的 5%–95% 区间在 `val_model` 上仅覆盖 **`86.18%`**（低于名义目标约 3.8 个百分点），Winkler Interval Score 为 `16.6183`（越低越好；漏覆盖会受到 `2/α = 20` 倍的惩罚）。
   - **解读**：树模型分位数在未见年份上偏自信、区间偏窄，这为后续 **RQ2（Fuyuan 在独立校准集 `val_cal` 上实施 Conformalized Quantile Regression）** 提供了清晰的实验动机。
4. **上下尾非对称性与零分位数交叉**：
   - `q95` 的 Pinball Loss（`0.5604`）约为 `q05`（`0.2705`）的两倍，这源于 PM2.5 浓度的**右偏长尾特性**（下界受限于 0 波动小，而高污染突发峰值的上尾方差显著更大）。
   - *指标说明*：分位数模型的 MAE（`q05` 约 4.26、`q95` 约 7.16）天然高于点预测（2.97），因为它们刻意拟合分布的 5% 与 95% 尾部而非均值，选型应严格以 Pinball Loss 为准。
   - **输出质量验证**：在横跨 `val_model`、`val_cal`、`val_alert`、`test_2025` 的全部 **335,479 条评估样本**中，分位数交叉（`q05 > q95`）数量为 **`0`（0.000%）**，且所有 9 个标准输出字段均无 NaN。
5. **特征重要性洞察（基于 `lgbm_feature_importance.csv` 增益占比）**：
   - 点预测模型前五大驱动特征依次为：`pm25_t0`（29.5%）、`pm25_last_valid`（26.9%）、`roll_max_24h`（8.7%）、`roll_mean_24h`（5.5%）与 `hour`（2.2%），说明近期实测水平（含缺失回退值）、过去 24 小时峰值背景与昼夜节律共同主导未来 6 小时峰值。
   - 值得关注的是：**`station_id` 在分位数模型中的增益占比明显高于点预测**（`q05` 为 **8.6%**、`q95` 为 **4.8%**，而点预测仅 **1.6%**），表明不同监测站的局部不确定性宽度存在显著差异——这一发现与 **RQ3（跨站点稳定性分析）** 高度呼应。

---

## 四、写报告 Section 3 & 4.1 可参考的要点（Canadian English, IELTS 6.5–7）

> 以下为要点笔记，正式写入论文时请结合正文叙事自行润色，保持 100% 自主撰写。

- **Authentic Missingness & Station Filtering:** Because `AirQualityBench` preserves raw OpenAQ reporting gaps rather than applying imputation, a global missingness ceiling in 2022 limits single-station 2022 coverage to at most 67.8%. Consequently, no station globally reaches 85% coverage over 2021–2023. Using training-period (2021–2023) masks exclusively, we set a realistic 60% coverage threshold and selected all 20 qualifying stations in the Great Lakes Corridor (Michigan and Southwestern Ontario), achieving 60.7%–73.0% training coverage with zero negative readings and balanced seasonal exceedances (26% Jan–Apr, 44% May–Aug, 30% Sep–Dec).
- **Leakage-Free Chronological Protocol:** To prevent temporal leakage and over-optimistic calibration or alert tuning, we split the five-year record chronologically into training (2021–2023), three separate 2024 validation segments for model selection (`val_model`), conformal calibration (`val_cal`), and alert-budget alignment (`val_alert`), and a held-out 2025 test set (`test_2025`). Each segment ends at `17:00` on its final day so the six-hour peak target window `[t+1, t+6]` stops at `23:00` without crossing into the next segment, followed by a six-hour embargo before the next segment begins at `06:00`. All station thresholds and selection criteria are derived strictly from 2021–2023 data, and all engineered features rely solely on observations available at or before forecast origin `t`.
- **Base Modelling & Motivation for Calibration (Section 4.1):** On the `val_model` segment (Jan–Apr 2024), all three LightGBM models (point, 5th, and 95th percentiles) consistently favoured the strongly regularized shallow-tree configuration, reflecting the need to control variance across multi-year distribution shifts such as the 2023 wildfire smoke episodes. LightGBM reduced point-forecast MAE by 17.3% (3.59 to 2.97 µg/m³) and RMSE by 21.9% (5.85 to 4.57 µg/m³) relative to the persistence baseline, with zero quantile crossings across all 335,479 evaluation forecasts. However, the uncalibrated nominal 90% interval achieved only 86.2% empirical coverage on `val_model` (mean width 10.84 µg/m³, interval score 16.62), demonstrating mild under-coverage and motivating separate conformal calibration on `val_cal` (RQ2). Gain-based importance further showed that station identity contributed a larger share to quantile bounds (8.6% for `q05`, 4.8% for `q95`) than to point predictions (1.6%), pointing to site-level heterogeneity in forecast uncertainty (RQ3).
