# 关键数据发现与防泄漏时序切分说明 / Key Data Findings & Leakage-Free Split Rationale

**课程 / Course:** MITS 6800G — Machine Learning (Fall 2026)  
**项目 / Project:** Uncertainty-Aware Early Warning of PM2.5 Pollution (Group 1)  
**对应配置 / Config:** `configs/experiment_config.yaml`  
**对应代码 / Scripts:**
1. `src/explore_and_select_stations.py`（复现本文第一部分全部数据核查、覆盖率审计与区域对比，输出 `outputs/metrics/region_selection_audit.csv` 与 `outputs/metrics/great_lakes_20stations_audit.csv`）
2. `src/data_prep.py`（复现本文第二部分防泄漏切分与特征工程，输出 `data/processed/` 下 3 个文件）
3. `src/base_modelling.py`（复现本文第三部分基线对比、LightGBM 调参与未校准区间分析，输出 `outputs/predictions/*.parquet` 及 `outputs/metrics/val_model_*.csv`、`lgbm_feature_importance.csv`）
4. `src/rq1_alerts.py`（复现本文第四部分与第七部分：RQ1 污染事件聚合、固定冷却窗口误报合并、`val_alert` 预算对齐，以及接入 CQR 后的 `test_2025` 最终评估与告警日志导出）  
5. `src/rq2_cqr.py`（第六部分：CQR 校准、验证指标核对及最终区间评价；交接与测试命令见 §六.5）。  
**一键复现顺序 / Reproducibility Order:** `python src/explore_and_select_stations.py` → `python src/data_prep.py` → `python src/base_modelling.py` → `python src/rq2_cqr.py --run-test` → `python src/rq1_alerts.py --predictions-file="outputs/predictions/cqr_predictions_all_eval.parquet" --run-test`  
**用途 / Purpose:** 记录 Stage 1–3 的原始数据核查结论、20 站点选择依据、防泄漏切分设计、基础建模验证结论、RQ2 CQR 校准结果、RQ1 2025 最终预警评估结论，以及交付给 Role C（RQ3 + Dashboard）的数据字典，供全组对齐及撰写最终报告 **Section 3–7** 直接参考。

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

## 四、RQ1 预警规则开发日志：关键 Bug 复盘与修复（Alert-Merging Bug & Fix）

在首次于 `val_alert`（2024 年 9–12 月，646 起污染事件，2,379.1 站·天）测试 `src/rq1_alerts.py` 时，通过结果表与权衡图交叉检查发现并修复了一个重要的评估逻辑 Bug：

### 1. Bug 现象
- 在 `target_budget = 0.50`（次/站·天）档位，`lgbm_upper_uncal` 异常选中了极度宽松的乘数 `k = 0.50`，账面呈现出虚假极高指标：`event_recall = 99.85%`、`mean_lead_time = 5.983h`，而合并误报率却只有 `0.3796` 次/站·天；
- 同时，权衡图 `(a)` 在 `FA/day > 0.37` 区间出现剧烈锯齿状折线（recall 在 `0.83` 与 `1.00` 之间反复跳动）。

### 2. 根本原因（Root Cause）
1. **无界链式合并（Unbounded Consecutive-Gap Chaining）破坏单调性**：
   - 初版代码采用 `np.diff(fa_arr) > 6` 来合并重复误报——只要相邻两条误报间隔 `≤ 6` 小时就归入同一条误报。
   - 当阈值乘数降到很低（如 `k = 0.50`）时，模型几乎**全天候每小时都在报警**；此时成百上千个小时的连续误报首尾相接，被链式融合成了「1 次超级大误报」。
   - 结果导致 `false_alarms_per_station_day` 随 `k` 减小先上升（`0 → 0.8+`），随后反而**倒折下降回 `0.38`**，诱骗预算匹配函数选中了“全天候狂响”的退化点。
2. **绘图排序方式放大了倒折锯齿**：
   - 初版绘图按 `false_alarms_per_station_day` 升序连线，把正常阈值分支与倒折回来的狂响分支交错相连，形成锯齿。

### 3. 修复方案（Implemented Fix）
1. **改用固定 6 小时冷却窗口合并（Fixed Cooldown Merging）**：
   - 在 `src/rq1_alerts.py` 中新增 `count_merged_false_alarms(false_alarm_origins, cooldown_hours=6)`：当某站在时刻 `t` 触发一次误报后，抑制同一 6 小时预报窗口 `[t, t + 5]` 内的重复误报（归并计为 1 次）；若在 `t + 6` 及之后仍触发误报，则开启新的一次误报并重新开始 6 小时冷却。
   - **验证性质**：短时 2–6 小时的误报波动依然合理合并为 1 次，而全天候 24 小时狂响会被诚实计为 **4 次/站·天**（每 6 小时窗口 1 次），保证误报率随阈值放宽严格单调递增，彻底消除回折陷阱。
2. **绘图严格按阈值乘数 `multiplier_k` 降序连线**：
   - 图 `(a)` 改为 `grp.sort_values("multiplier_k", ascending=False)`，沿“从严格阈值到宽松阈值”的真实路径平滑绘制。

> **方法论启示（可写入报告 Section 4.3）**：在早期预警评估中，对误报的重复告警去重必须采用**有界固定冷却窗口（bounded cooldown window）**，而不能使用无界链式连通分量合并，否则在低阈值区会出现“报警越多、合并后误报反而越少”的退化现象。

### 4. 修复后的 `val_alert` 验证结果与初步洞察（Sep–Dec 2024，共 646 起事件 / 2,379.1 站·天）

> 注：下表为接入 Fuyuan 校准区间（`cal_q95`）前的 `val_alert` 验证结果（`test_2025` 仍处于严格锁定状态），对应图表 `outputs/figures/rq1_tradeoff_val_alert.png`。

| 目标误报预算 (FA/站·天) | 告警规则 (`rule`) | 锁定乘数 `k*` | 实测误报率 (FA/站·天) | 事件召回率 (`event_recall`) | 严格提前预警率 (`advance_recall`) | 平均提前量 (`mean_lead_time`) |
|---:|---|---:|---:|---:|---:|---:|
| **0.05** | `persistence` | 1.24 | 0.0500 | 34.98% | 8.98% | 1.221 h |
| **0.05** | `lgbm_point` | 1.24 | 0.0462 | **37.62%** | **16.25%** | **1.959 h** |
| **0.05** | `lgbm_upper_uncal` | 1.88 | 0.0496 | 27.09% | 12.54% | 1.937 h |
| **0.05** | `lgbm_hybrid_uncal` | 1.54 | 0.0458 | 32.66% | 14.24% | 1.844 h |
| **0.10** | `persistence` | 1.12 | 0.0908 | 50.46% | 15.94% | 1.482 h |
| **0.10** | `lgbm_point` | 1.14 | 0.0954 | **52.63%** | **28.02%** | 2.294 h |
| **0.10** | `lgbm_upper_uncal` | 1.70 | 0.0954 | 40.87% | 22.29% | **2.413 h** |
| **0.10** | `lgbm_hybrid_uncal` | 1.42 | 0.0912 | 44.12% | 22.91% | 2.277 h |
| **0.20** | `persistence` | 1.02 | 0.1845 | 62.23% | 23.99% | 1.756 h |
| **0.20** | `lgbm_point` | 1.06 | 0.1786 | **66.56%** | **42.41%** | 2.733 h |
| **0.20** | `lgbm_upper_uncal` | 1.54 | 0.1921 | 57.89% | 38.85% | 2.848 h |
| **0.20** | `lgbm_hybrid_uncal` | 1.28 | 0.1887 | 63.47% | 41.95% | **2.861 h** |
| **0.30** | `persistence` | 0.92 | 0.2783 | 73.99% | 49.07% | 2.408 h |
| **0.30** | `lgbm_point` | 1.00 | 0.2652 | 74.30% | 54.02% | 3.081 h |
| **0.30** | `lgbm_upper_uncal` | 1.46 | 0.2795 | 67.49% | 50.77% | 3.296 h |
| **0.30** | `lgbm_hybrid_uncal` | 1.20 | 0.2968 | **75.08%** | **56.04%** | **3.330 h** |
| **0.50** | `persistence` | 0.78 | 0.4994 | 84.83% | 69.35% | 3.212 h |
| **0.50** | `lgbm_point` | 0.90 | 0.4699 | **85.14%** | **73.22%** | 3.755 h |
| **0.50** | `lgbm_upper_uncal` | 1.34 | 0.4939 | 82.51% | 69.97% | **3.852 h** |
| **0.50** | `lgbm_hybrid_uncal` | 1.12 | 0.4552 | 84.52% | 72.60% | 3.758 h |

**关键解读（`val_alert` 阶段）：**
1. **单调性验证完全通过**：修复后图 `(a)` 四条曲线全程平滑、严格单调上升，无任何锯齿或倒折；`0.50` 档的 `lgbm_upper_uncal` 恢复合理乘数（`k = 1.34`, `FA/day = 0.4939`, `recall = 82.51%`）。
2. **LightGBM 相比 Persistence 的预警提前量优势显著**：在全部 5 档预算下，LightGBM 系列比 Persistence 平均多提前 **0.6–1.1 小时**发出预警；例如在 `0.20` 次/站·天预算下，严格提前预警率（`advance_recall`）从 `24.0%` 提升至 **`42.4%`**，平均提前量从 `1.76h` 增至 **`2.73–2.86h`**。
3. **点预测 vs. 未校准区间规则的核心权衡**：
   - **纯 95% 上界（`lgbm_upper_uncal`）**：在 `0.10–0.50` 档稳定提供更早的平均提前量（较 `lgbm_point` 早约 `0.10–0.21h`），但因上界方差较高，为压入相同误报预算必须抬高乘数 `k`，导致其连续召回曲线始终略低于点预测；
   - **点预测 + 上界折中（`lgbm_hybrid_uncal`）**：在 `0.20–0.50` 中等误报预算区间，连续召回曲线基本贴合并追平 `lgbm_point`，同时保持了更早的预警提前量（如 `0.20` 档 `2.86h vs. 2.73h`，`0.30` 档 `3.33h vs. 3.08h`）。
   - *网格步长注记*：在 `0.30` 档表中，`lgbm_point` 因 `0.02` 离散步长实际误报为 `0.2652`、`hybrid` 为 `0.2968`，故解读召回差异时应以图 `(a)` 的连续权衡曲线为准。后续接入 Fuyuan 在 `val_cal` 上产出的 CQR 校准区间（`cal_q95`）后，将在 `test_2025` 上给出最终 RQ1 结论。

---

## 五、写报告 Section 3、4.1 & 4.3 可参考的要点（Canadian English, IELTS 6.5–7）

> 以下为要点笔记，正式写入论文时请结合正文叙事自行润色，保持 100% 自主撰写。

- **Authentic Missingness & Station Filtering:** Because `AirQualityBench` preserves raw OpenAQ reporting gaps rather than applying imputation, a global missingness ceiling in 2022 limits single-station 2022 coverage to at most 67.8%. Consequently, no station globally reaches 85% coverage over 2021–2023. Using training-period (2021–2023) masks exclusively, we set a realistic 60% coverage threshold and selected all 20 qualifying stations in the Great Lakes Corridor (Michigan and Southwestern Ontario), achieving 60.7%–73.0% training coverage with zero negative readings and balanced seasonal exceedances (26% Jan–Apr, 44% May–Aug, 30% Sep–Dec).
- **Leakage-Free Chronological Protocol:** To prevent temporal leakage and over-optimistic calibration or alert tuning, we split the five-year record chronologically into training (2021–2023), three separate 2024 validation segments for model selection (`val_model`), conformal calibration (`val_cal`), and alert-budget alignment (`val_alert`), and a held-out 2025 test set (`test_2025`). Each segment ends at `17:00` on its final day so the six-hour peak target window `[t+1, t+6]` stops at `23:00` without crossing into the next segment, followed by a six-hour embargo before the next segment begins at `06:00`. All station thresholds and selection criteria are derived strictly from 2021–2023 data, and all engineered features rely solely on observations available at or before forecast origin `t`.
- **Base Modelling & Motivation for Calibration (Section 4.1):** On the `val_model` segment (Jan–Apr 2024), all three LightGBM models (point, 5th, and 95th percentiles) consistently favoured the strongly regularized shallow-tree configuration, reflecting the need to control variance across multi-year distribution shifts such as the 2023 wildfire smoke episodes. LightGBM reduced point-forecast MAE by 17.3% (3.59 to 2.97 µg/m³) and RMSE by 21.9% (5.85 to 4.57 µg/m³) relative to the persistence baseline, with zero quantile crossings across all 335,479 evaluation forecasts. However, the uncalibrated nominal 90% interval achieved only 86.2% empirical coverage on `val_model` (mean width 10.84 µg/m³, interval score 16.62), demonstrating mild under-coverage and motivating separate conformal calibration on `val_cal` (RQ2). Gain-based importance further showed that station identity contributed a larger share to quantile bounds (8.6% for `q05`, 4.8% for `q95`) than to point predictions (1.6%), pointing to site-level heterogeneity in forecast uncertainty (RQ3).
- **Bounded Cooldown Alert Merging & Preliminary `val_alert` Trade-Off (Section 4.3):** To deduplicate repeated false alerts without introducing threshold-monotonicity artefacts, we merge false-alarm hours using a fixed six-hour cooldown window matching our forecast horizon rather than unbounded consecutive-gap chaining. On `val_alert` (646 episodes across 2,379.1 station-days), all LightGBM alert rules substantially outperformed persistence, adding 0.6–1.1 hours of mean warning lead time across budgets of 0.05–0.50 false alarms per station-day. Comparing point and uncalibrated interval rules revealed a clear operational trade-off: relying solely on the 95th-percentile upper bound slightly extended mean lead time (by ~0.10–0.21 hours) but sacrificed episode recall under strict false-alarm budgets due to higher upper-tail variance, whereas a point-plus-upper hybrid preserved near-point recall at moderate budgets (0.20–0.50 FA/station-day) while retaining earlier warnings. Final evaluation on `test_2025` awaits integration of the CQR-calibrated intervals from `val_cal`.

---

## 六、RQ2：六小时 PM2.5 峰值的区间校准 / Calibrating six-hour peak intervals

### 1. 已有证据：2024 年 1–4 月模型选择段

在同一批 55,429 个站点小时上，持久性基线的 MAE / RMSE 为 3.5861 / 5.8519 µg/m³，LightGBM 为 2.9666 / 4.5717 µg/m³，分别降低 17.3% 和 21.9%。核对四套候选参数的选择指标后，`cfg4_strong_regularization` 在三个模型中均排第一：点预测的 RMSE 为 4.5717，第 5 和第 95 分位数的 pinball loss 分别为 0.2705 和 0.5604。对应的第二名分别为 4.5850、0.2713 和 0.5651；模型选择依据与仓库汇总表一致。参见[调参记录](../outputs/metrics/val_model_tuning_results.csv)与[验证汇总表](../outputs/metrics/val_model_summary_metrics.csv)。

| 2024-Val 原始 90% 区间 | 数值 | RQ2 解读 |
|---|---:|---|
| 覆盖率 | 86.18% | 比 90% 目标低 3.82 个百分点。13.82% 的站点小时落在区间外。 |
| 平均宽度 | 10.8387 µg/m³ | 模型对六小时峰值给出的浓度范围，按所有站点小时取平均。 |
| 平均区间评分 | 16.6183 µg/m³ | 比平均宽度多出 5.7796 分，来自上下两端所有越界的距离惩罚。 |

从这三个汇总值还能估算**一次漏覆盖通常差多远**。把平均惩罚 5.7796 除以 20，再除以漏覆盖频率 0.1382，得到越界样本到最近端点的平均距离约 **2.09 µg/m³**。这个数包括向上和向下两种越界。判断模型是否特别容易低估高峰，需要逐行统计多少次实际值高于上界；判断污染事件是否漏报，还要使用 RQ1 的站点阈值、告警规则和事件匹配。该估计取自已发布的四舍五入验证表。逐行复算的 9 项指标均在原表精度内吻合。见[验证指标审计](../outputs/metrics/rq2_val_model_audit.csv)。

### 2. Related work for Section 2

Pérez Vasseur and Aznarte [2] compared hourly nitrogen dioxide forecasts in Madrid. Their gradient-boosted quantile model achieved the lowest average continuous ranked probability score in their comparison. They also examined how often the predicted probabilities agreed with the observations. Our target is the maximum PM2.5 concentration over the next six hours, so we evaluate the calibration of those peak intervals directly. [Pérez Vasseur & Aznarte (2021), Table 1 and Fig. 4](https://doi.org/10.1038/s41598-021-90063-3)

Romano, Patterson and Candès [6] proposed using held-out observations to adjust the endpoints of a quantile model. Different forecasts retain their own starting widths, which allows the model to express greater uncertainty at some stations or hours. Their finite-sample coverage result concerns a randomly drawn observation under exchangeability. Adjacent six-hour peaks in our data can share five hourly readings, and several stations can experience the same pollution event. These features make it important to measure how well a correction learned in summer 2024 carries into later periods. [Romano et al. (2019), Sec. 4](https://proceedings.neurips.cc/paper_files/paper/2019/file/5103c3584b063c431bd1268e9b5e76fb-Paper.pdf)

Gneiting and Raftery [7] give an interval score that combines the width of a forecast range with the distance of observations outside that range. This suits an early-warning application because a forecast range that captures almost everything can still be too wide to guide decisions. We report the score alongside coverage and width to show the cost of gaining coverage. [Gneiting & Raftery (2007), Sec. 6.2, eq. 43](https://doi.org/10.1198/016214506000001437)

### 3. Section 4.2 · Calibration and scoring

At each forecast origin, $y_i$ is the maximum of the available PM2.5 readings over the next six hours. The project requires at least four valid readings. The base models supply the fifth and 95th percentile forecasts, $L_i$ and $U_i$. Using only May–August 2024 (`val_cal`), we pool the eligible station-hours and measure how far each observation lies from the nearest boundary. The signed score is positive for a miss, zero at a boundary and negative for an interior observation.

$$
s_i=\max(L_i-y_i,\ y_i-U_i),\qquad
k=\lceil(n+1)\,0.90\rceil,\qquad \hat q=s_{(k)}.
$$

We take the $k$-th smallest score, with ranks starting at one. For the documented 55,723 calibration rows, the rank is 50,152. This gives a reproducible correction in concentration units without interpolating between scores. We apply $[L_i-\hat q,\ U_i+\hat q]$ to each forecast. A positive correction expands the range and a negative correction shrinks it. The lower endpoint is bounded at zero because concentrations are nonnegative. When shrinkage would make the endpoints cross, the implementation returns the original midpoint as a zero-width interval. The original forecasts and point predictions are preserved. The calibrated endpoints describe a central interval with a 90% target. Separate calibration of each tail would be needed to target its miss rate independently.

For the raw and calibrated ranges we evaluate identical station-hours. Coverage counts both endpoints as inside the interval. With $\alpha=0.10$ and $(z)_+=\max(z,0)$, the score for a forecast is

$$
\mathrm{IS}_{\alpha}(L,U;y)=(U-L)+\frac{2}{\alpha}(L-y)_+
                         +\frac{2}{\alpha}(y-U)_+ .
$$

A peak outside either boundary adds 20 times its distance beyond that boundary. A wider interval therefore earns a better average score only when the reduction in missed-distance penalties outweighs the added width. We also count misses separately below and above the range. Pooled coverage weights each eligible station-hour equally, so stations with more valid observations contribute more. Seasonal or station-specific coverage can differ from the pooled figure.

### 4. Section 6 · Held-out results and interpretation

On 55,723 eligible station-hours in May–August 2024, rank 50,152 yielded a correction of **+0.1606 µg/m³** per endpoint. The resulting coverage of 90.00% describes the data used to estimate that correction. With the same correction, September–December coverage reached 88.35%. We then scored the frozen intervals on all 167,229 eligible station-hours in 2025. [Calibration record](../outputs/metrics/rq2_calibration.csv) · [2024 validation results](../outputs/metrics/rq2_validation_intervals.csv)

| Period and use | Eligible station-hours | Coverage, raw → CQR | Mean width, raw → CQR (µg/m³) | Mean interval score, raw → CQR (µg/m³) |
|---|---:|---:|---:|---:|
| May–Aug 2024 · fit the correction | 55,723 | 88.05% → 90.00% | 13.14 → 13.46 | 22.08 → 22.05 |
| Sep–Dec 2024 · later validation and RQ1 alert tuning | 57,098 | 86.42% → 88.35% | 10.53 → 10.85 | 16.45 → 16.36 |
| Jan–Dec 2025 · held-out test | 167,229 | 84.88% → 87.07% | 12.37 → 12.69 | 20.42 → 20.29 |

**Coverage and width.** Calibration brought 3,666 additional observed peaks inside the 2025 intervals. Coverage gained 2.19 percentage points and finished 2.93 points below the 90% target. The mean interval widened by 0.3211 µg/m³. This added width reduced the mean miss penalty from 8.0516 to 7.6021 µg/m³, a reduction of 0.4495. The saving exceeded the added width, so the mean interval score improved by 0.1283 µg/m³ (0.63%). Calibration therefore improved both pooled coverage and the score in this test year, at the cost of a slightly wider interval. [Paired test metrics](../outputs/metrics/rq2_test_2025_intervals.csv) · [Figure](../outputs/figures/rq2_test_2025_intervals.png) · [Generated results](../outputs/metrics/rq2_test_2025_results.md)

**Which observations gained coverage?** Before calibration, 15,879 peaks fell below the lower bound and 9,405 exceeded the upper bound. The corresponding counts after calibration were 12,635 and 8,983. Of the 3,666 additional covered station-hours, 3,244 (88.5%) came from lowering the lower bound and 422 (11.5%) came from raising the upper bound. Thus most of the coverage gain was for peaks the model had placed too high. Upper-bound misses also fell, from 5.62% to 5.37%. These are counts of station-hours. Several consecutive misses can belong to the same pollution episode, and an alert can still be issued even if the realised peak exceeds its predicted upper bound. RQ1 uses the station-specific threshold and episode matching to measure actual missed warnings.

**中文解读。** 校准让 2025 年的实际覆盖率从 **84.88%** 提高到 **87.07%**，平均宽度增加 **0.32 µg/m³**，平均评分降低 **0.13 µg/m³**。新增覆盖的 3,666 个站点小时中，有 3,244 个原先低于预测下界，422 个原先高于预测上界。也就是说，观测峰值低于模型下界的情形贡献了大部分覆盖率改善。校准段、后续验证段与次年的覆盖率依次为 90.00%、88.35%、87.07%，说明夏季估计的统一修正量在较晚时期仍有收益，但未达到全年的覆盖目标。分季节、分站点的差异和具体漏报事件可分别用 RQ3、RQ1 的结果检验。

### 5. 复现、核对与交接 / Reproduction and handoff

本次使用仓库版本 `ff4e3a4` 的预处理与基础建模代码，从公开的 AirQualityBench 年度 HDF5 文件重建了 20 站预测表。数据版本为 `xuxing123/AirQualityBench@bbdcdd257bc7aed69598d423ca034d03f7ce015e`。重建环境采用 pandas 3.1.2、LightGBM 4.7.0 和 NumPy 2.3.5。输出的 `base_predictions_all_eval.parquet` 的 SHA-256 为 `7a4eace4f0c9f435b7551575e032e00e8635d3fe80be4a31c674b493c859cd0b`。12 条候选模型调参记录和 9 个 `val_model` 指标均与仓库记录在公布精度内吻合。团队原始预测文件此次未提供，无法逐字节比对两份文件。[数据版本](https://huggingface.co/datasets/xuxing123/AirQualityBench/tree/bbdcdd257bc7aed69598d423ca034d03f7ce015e) · [验证指标审计](../outputs/metrics/rq2_val_model_audit.csv)

1. 若已有组内共享的标准预测表，将 `base_predictions_all_eval.parquet` 放入 `outputs/predictions/`。从原始数据复现时，按项目说明准备数据，依次运行 `python src/data_prep.py` 和 `python src/base_modelling.py`。可先用 `python -m unittest discover -s tests -p "test_rq2_cqr.py"` 检查校准、交接与测试标签隔离。
2. 运行 `python src/rq2_cqr.py`。脚本以 `val_model` 复算公布指标，以 `val_cal` 估计修正量，向原预测行添加 `cal_q05`、`cal_q95`。将 `outputs/predictions/cqr_predictions_all_eval.parquet` 通过组内共享盘交给 Andrew 和 Qingyuan，用于告警、分组评估与看板。
3. 在读取 2025 年评价结果前，使用仓库原有脚本 `python src/rq1_alerts.py --predictions-file outputs/predictions/cqr_predictions_all_eval.parquet` 在 `val_alert` 上选择预算匹配的乘数。六类规则和五档预算共确定 30 个工作点；原先四类规则的 20 个乘数全部与已提交的表一致。记录见[冻结工作点](../outputs/metrics/rq2_val_alert_freeze.csv)。
4. 模型、CQR 修正量与告警乘数固定后，运行 `python src/rq2_cqr.py --run-test` 生成本节的 2025 对比表、图及英文解读。本次只评估了 RQ2。Andrew 的 RQ1 测试有单独的 `--run-test` 开关。

---

## 七、RQ1 阶段三闭环：`test_2025` 最终预警评估与 RQ3 / Dashboard 交接说明

### 1. 接入 CQR 校准区间后的 `val_alert` 30 个冻结工作点核对

在合入 Fuyuan 的 `src/rq2_cqr.py` 并生成含 `cal_q05`、`cal_q95` 的 `outputs/predictions/cqr_predictions_all_eval.parquet` 后，运行：

```powershell
python src/rq1_alerts.py --predictions-file="outputs/predictions/cqr_predictions_all_eval.parquet" --run-test
```

脚本自动启用 6 类告警规则（`persistence`、`lgbm_point`、`lgbm_upper_uncal`、`lgbm_hybrid_uncal`、`lgbm_upper_cal`、`lgbm_hybrid_cal`）。在 `val_alert`（2024 年 9–12 月，646 起污染事件 / 2,379.1 站·天）上锁定的 6 类规则 × 5 档预算共 **30 个冻结乘数 `k*`**（见 [`outputs/metrics/rq1_val_alert_budget_table.csv`](../outputs/metrics/rq1_val_alert_budget_table.csv) 与更新后的 [`outputs/figures/rq1_tradeoff_val_alert.png`](../outputs/figures/rq1_tradeoff_val_alert.png)）与 §六.5 审计表 [`outputs/metrics/rq2_val_alert_freeze.csv`](../outputs/metrics/rq2_val_alert_freeze.csv) **100% 吻合**。

### 2. 留出测试集 `test_2025` 最终评估结果（2,617 起事件 / 6,967.9 站·天）

2025 全年 20 个监测站共发生 **2,617 起超 p90 污染事件**（持续时长中位数 `2.0 h`、均值 `5.19 h`、最长 `97 h`；事件峰值 PM2.5 中位数 `23.10 µg/m³`、第 90 分位 `41.14 µg/m³`、最高 `174.50 µg/m³`）。直接应用 `val_alert` 锁定的冻结乘数 `k*` 在 `test_2025` 上一次性评估，完整结果保存在 [`outputs/metrics/rq1_test_2025_budget_table.csv`](../outputs/metrics/rq1_test_2025_budget_table.csv)、[`outputs/metrics/rq1_test_2025_sweep.csv`](../outputs/metrics/rq1_test_2025_sweep.csv) 与 [`outputs/figures/rq1_tradeoff_test_2025.png`](../outputs/figures/rq1_tradeoff_test_2025.png)：

| 目标预算 (FA/站·天) | 告警规则 (`rule`) | 冻结乘数 `k*` | 2025 实测误报 (FA/站·天) | 事件总召回 (`event_recall`) | 严格提前预警率 (`advance_recall`, ≥1h) | 平均提前量 (`mean_lead_time`) | **中位提前量 (`median_lead_time`)** |
|---:|---|---:|---:|---:|---:|---:|---:|
| **0.05** | `persistence` | 1.24 | 0.0664 | 47.00% | 17.62% | 1.969 h | **0.0 h** |
| **0.05** | `lgbm_point` | 1.24 | 0.1073 | **55.02%** | 33.47% | 3.074 h | **3.0 h** |
| **0.05** | `lgbm_upper_cal` | 1.90 | 0.1352 | 46.16% | 31.26% | **3.488 h** | **5.0 h** |
| **0.05** | `lgbm_hybrid_cal` | 1.54 | 0.1320 | 51.28% | **33.74%** | 3.331 h | **4.0 h** |
| **0.10** | `persistence` | 1.12 | 0.1216 | 59.72% | 23.96% | 2.067 h | **0.0 h** |
| **0.10** | `lgbm_point` | 1.14 | 0.1856 | **67.63%** | **45.32%** | 3.288 h | **4.0 h** |
| **0.10** | `lgbm_upper_cal` | 1.72 | 0.2137 | 58.88% | 41.99% | **3.617 h** | **5.0 h** |
| **0.10** | `lgbm_hybrid_cal` | 1.42 | 0.1946 | 63.05% | 43.18% | 3.486 h | **5.0 h** |
| **0.20（主工作点）** | `persistence` | 1.02 | 0.2239 | 72.95% | 33.70% | 2.322 h | **0.0 h** |
| **0.20（主工作点）** | `lgbm_point` | 1.06 | 0.2763 | 76.50% | 56.44% | 3.614 h | **5.0 h** |
| **0.20（主工作点）** | `lgbm_upper_uncal` | 1.54 | 0.3360 | 73.56% | 56.86% | 3.882 h | **6.0 h** |
| **0.20（主工作点）** | `lgbm_hybrid_uncal` | 1.28 | 0.3261 | 76.61% | 58.58% | 3.799 h | **5.0 h** |
| **0.20（主工作点）** | `lgbm_upper_cal` | 1.54 | 0.3463 | 74.09% | 57.59% | **3.920 h** | **6.0 h** |
| **0.20（主工作点）** | `lgbm_hybrid_cal` | 1.28 | 0.3330 | **76.96%** | **59.50%** | 3.824 h | **5.0 h** |
| **0.30** | `persistence` | 0.92 | 0.3116 | 81.39% | 54.64% | 2.841 h | 2.0 h |
| **0.30** | `lgbm_point` | 1.00 | 0.3650 | 81.81% | 65.92% | 3.857 h | 5.0 h |
| **0.30** | `lgbm_upper_cal` | 1.46 | 0.4402 | 80.02% | 66.41% | **4.135 h** | **6.0 h** |
| **0.30** | `lgbm_hybrid_cal` | 1.22 | 0.4093 | **82.31%** | **67.10%** | 3.999 h | **6.0 h** |
| **0.50** | `persistence` | 0.78 | 0.4861 | **89.30%** | 72.98% | 3.494 h | 4.0 h |
| **0.50** | `lgbm_point` | 0.90 | 0.5517 | 88.96% | 78.64% | 4.262 h | 6.0 h |
| **0.50** | `lgbm_upper_cal` | 1.36 | 0.6091 | 87.81% | 78.41% | **4.445 h** | **6.0 h** |
| **0.50** | `lgbm_hybrid_cal` | 1.12 | 0.5932 | 89.22% | **80.21%** | 4.402 h | **6.0 h** |

> **严格等实测误报对照（基于 `rq1_test_2025_sweep.csv`，控制 2025 实测 `FA ≤ 0.20` 次/站·天）**：  
> 当直接按 2025 实测误报对齐在 `≤ 0.20` 时，`persistence`（`FA=0.170`）总召回 `67.60%`、严格提前率仅 **`28.89%`**（均值 `2.18 h`）；`lgbm_point`（`FA=0.186`）总召回 **`67.63%`**、严格提前率跃升至 **`45.32%`**（均值 `3.29 h`）；`lgbm_hybrid_cal`（`FA=0.195`）总召回 `63.05%`、严格提前率 `43.18%`、均值提升至 **`3.49 h`**；`lgbm_upper_cal`（`FA=0.193`）总召回 `55.71%`，但均值进一步延长至 **`3.56 h`**。

### 3. 四条核心实验洞察（供报告 Section 5 撰写直接参考）

1. **揭示 Persistence 的「滞后跟报假象」——提前预警率与中位提前量拉开代差**：
   - 在图 `(a)` 的任意重叠总召回（`event_recall`）上，Persistence 表面上与树模型接近，原因在于只要污染持续 `≥ 2` 小时，站点一旦在时刻 `t` 已经超标，Persistence 就会在事件发生后发出 `lead_time = 0 h` 的滞后报警。
   - 一旦考察真正的早期预警指标，差距立刻显现：在 `0.05`、`0.10`、`0.20` 三档预算下，**Persistence 的中位提前量均为 `0.0 h`**（超过一半检出属于事后跟报）；而 LightGBM 点预测中位提前量达 **`3.0–5.0 h`**，`lgbm_hybrid_cal` 达 **`4.0–5.0 h`**，`lgbm_upper_cal` 更高达 **`5.0–6.0 h`**。在主工作点 `0.20` 下，`lgbm_hybrid_cal` 将严格提前预警率从基线的 `33.70%` 提升至 **`59.50%`**（+25.8 个百分点），平均提前量从 `2.32 h` 增至 **`3.82 h`**（多争取 `1.50` 小时响应窗口）。
2. **正面回答 RQ1——区间上界带来更早预警，折中规则兼顾召回与提前量**：
   - **纯 95% 上界规则（`lgbm_upper_cal`）**在全部五档预算与连续曲线上始终提供**最早的预警提前量**（较 `lgbm_point` 平均再提前 `0.28–0.41 h`，`0.20` 档中位提前量拉满至 `6.0 h`），说明当未来 6 小时存在快速冲高风险时，上分位数比条件均值更早抬头。但代价是上尾预测方差更大，为控制在相同误报预算内必须设定更高的乘数 `k*`，因此在严格预算（`0.05–0.20`）下等误报总召回率低于点预测。
   - **点预测 + 校准上界折中规则（`lgbm_hybrid_cal`）**有效平衡了均值稳定性与尾部敏感性：在 `0.20` 冻结工作点下同时取得最高总召回（`76.96%` vs. 点预测 `76.50%`）、最高严格提前预警率（`59.50%` vs. `56.44%`）以及更长的平均提前量（`3.82 h` vs. `3.61 h`）。
3. **串联 RQ2 与 RQ1 的方法学洞察——为什么全局 Split CQR 校准后告警权衡曲线几乎重合？**
   - 在图 `(a)` 中，`lgbm_upper_cal` 与 `lgbm_upper_uncal`（以及 `lgbm_hybrid_cal` 与 `lgbm_hybrid_uncal`）几乎完全贴合。这是因为全局 Split CQR 对所有站点统一施加了常数加性修正（`+0.1606 µg/m³`）；而在 RQ1 中，每条告警规则都会在 `val_alert` 上重新搜索阈值乘数 `k` 以对齐目标误报预算，常数平移在阈值重标定过程中绝大部分被吸收（仅因各站 `threshold_p90` 在 `12.2–25.1 µg/m³` 间不同而产生极轻微相对权重变化）。
   - **论文讨论价值**：这一现象精准区分了**概率区间校准（RQ2）**与**预算受限决策排序（RQ1）**的不同作用机制——全局 CQR 实打实地修复了区间覆盖率（`84.88% → 87.07%`）与 Interval Score（`20.42 → 20.29`），而若要进一步改变等误报下的事件检出排序，则需要按站点或季节自适应的局部校准，这恰好指向 RQ3。
4. **跨年分布漂移（`val_alert` → `test_2025`）自然引出 RQ3 稳定性分析**：
   - 2025 测试集污染事件发生频率高于 2024 秋冬验证段（`0.376` vs. `0.272` 起/站·天，`y_true_peak6h` 的 p90 从 `17.5` 升至 `22.0 µg/m³`），导致 `val_alert` 锁定的固定阈值在 2025 年实测误报温和上浮（如 `0.20` 档实测为 `0.28–0.35` 次/站·天）。这也说明跨季节与高污染状态下的表现差异必须在 **RQ3** 中分层检验。

**Section 5 English Drafting Notes (Canadian English, IELTS 6.5–7):**
- **Reactive Baseline vs. Proactive Early Warning:** On the held-out `test_2025` split (2,617 episodes across 6,967.9 station-days), overall overlap recall alone masks a critical operational flaw of the persistence baseline: at target budgets of 0.05–0.20 false alarms per station-day, persistence yields a **median lead time of 0.0 hours** because over half of its detections occur only after PM2.5 has already exceeded the station threshold. In contrast, all LightGBM rules provide genuine advance warnings with median lead times of **3.0–6.0 hours**. At the primary 0.20 budget, the CQR-calibrated hybrid rule (`lgbm_hybrid_cal`) raises strict advance recall ($\ge 1$ hour before onset) from 33.7% (persistence) and 56.4% (`lgbm_point`) to **59.5%**, while extending mean lead time from 2.32 hours to **3.82 hours**.
- **Interval-Informed Trade-Off & Invariance to Constant CQR Shifts:** Relying purely on the calibrated 95th-percentile bound (`lgbm_upper_cal`) consistently achieves the earliest warnings across every budget (3.49–4.45 hours mean lead time; 6.0 hours median at the 0.20 budget), confirming that upper quantiles react earlier to emerging pollution spikes, though higher upper-tail variance lowers recall when strict false-alarm caps are enforced. Combining the point forecast with the calibrated upper bound (`lgbm_hybrid_cal`) offers a practical operational compromise at moderate budgets (0.20–0.50 FA/station-day). Notably, CQR-calibrated and uncalibrated alert curves nearly overlap because a pooled additive shift (+0.1606 µg/m³) is largely absorbed when threshold multipliers are recalibrated to match a fixed false-alarm budget; thus, pooled CQR primarily improves probabilistic interval validity (RQ2) rather than alert ranking (RQ1), motivating subgroup analysis across stations, seasons, and pollution regimes (RQ3).

---

### 4. 给 Qingyuan（Role C：RQ3 稳定性 + Dashboard）的现成数据清单与字段字典

> **好消息**：`.gitignore` 已取消对 `data/processed/`、`outputs/predictions/`、`outputs/models/` 的屏蔽（仅继续忽略 >170 MB 的原始 `.h5`）。Qingyuan 只需 `git pull origin main`，即可直接在本地读取以下全部现成文件开发 `src/rq3_stability.py` 与 `src/dashboard.py`：

| 用途 | 文件相对路径 | 规模 | 主键 / 关联键 | 核心字段说明 |
|---|---|---:|---|---|
| **1. 核心预测与校准区间表**<br>（RQ3 点误差/区间分组 + Dashboard 主数据源） | `outputs/predictions/cqr_predictions_all_eval.parquet` | `335,479 × 11`<br>（其中 `test_2025` 为 `167,229` 行） | `(station_id, timestamp)` | `split`（筛选 `'test_2025'`）、`y_true_peak6h`、`valid_future_hours`、`pred_persistence`、`pred_lgbm_point`、未校准 `pred_lgbm_q05`/`pred_lgbm_q95`、**CQR 校准后 `cal_q05`/`cal_q95`** |
| **2. 2025 真实污染事件表**<br>（RQ3 事件统计 + Dashboard 典型事件选择器） | `outputs/predictions/rq1_test_2025_episodes.parquet` | `2,617 × 7` | `episode_id` | `station_id`、`onset_time`（事件开始时刻）、`end_time`（结束时刻）、`duration_hours`、`peak_pm25`（事件最高实测浓度）、`threshold_p90` |
| **3. 2025 告警匹配日志（0.20 主预算）**<br>（RQ3 按站点/季节/污染等级算 Recall & Lead Time） | `outputs/predictions/rq1_test_2025_alert_logs_budget020.parquet` | `15,702 × 13`<br>（`2,617` 事件 × `6` 规则） | `(episode_id, rule)` | `station_id`、`rule`（推荐重点对比 `persistence`、`lgbm_point`、`lgbm_upper_cal`、`lgbm_hybrid_cal`）、`multiplier_k`、`detected`（是否检出）、`advance_detected`（是否提前 ≥1h 预警）、`lead_time_hours`（未检出为 `NaN`）、`merged_alert_count`、以及合并好的事件 `onset_time`/`duration_hours`/`peak_pm25`/`threshold_p90` |
| **4. 20 站点元数据与污染阈值**<br>（RQ3 区域站点地图 + Dashboard 阈值线/优先级） | `data/processed/stations_metadata.csv` | `20 × 10` | `station_id`（注意统一转 `str`） | `latitude`、`longitude`、`train_coverage`、`train_median_pm25`、`threshold_p90`（各站 2021–2023 训练期第 90 分位阈值） |
| **5. 20 站逐小时清洗实测序列**<br>（Dashboard 回放背景实测曲线可选） | `data/processed/hourly_pm25_20stations.parquet` | `876,480 × 6` | `(station_id, timestamp)` | `pm25`（无效掩码已置 `NaN`）、`is_valid`、`year` |

**Dashboard 监测优先级排序指标建议（供 `src/dashboard.py` 参考）**：
- 在任一选定回放时刻 `t`，可直接用校准上界相对站点阈值的超标比值 `priority_score = cal_q95 / threshold_p90`（或折中比值 `0.5 * (pred_lgbm_point + cal_q95) / threshold_p90`）对全部 20 个站点降序排列，既直观反映「未来 6 小时潜在峰值突破本站污染阈值的紧迫程度」，又与 RQ1 的告警触发准则完全一致。
