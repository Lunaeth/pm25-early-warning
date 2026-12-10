### 1. Project Overview
This repository contains the reproducible codebase, shared configuration, and team documentation for our MITS 6800G final project on **AirQualityBench (2021–2025)**. At each forecast origin `t`, our system predicts the highest hourly PM2.5 concentration over the next six hours (`t+1` to `t+6`) along with a nominal **90% prediction interval** (5th and 95th quantiles), and evaluates three research questions:

- **RQ1 (Andrew Yin):** At comparable false-alarm budgets, do interval-informed alerts detect more pollution episodes or provide earlier warnings than point-based alerts?
- **RQ2 (Fuyuan Cui):** How does interval calibration affect empirical coverage, interval width, and interval score for six-hour peak forecasts?
- **RQ3 (Qingyuan Xue):** How stable are prediction accuracy, uncertainty estimation, and warning performance across stations, seasons, and high-pollution conditions?

> See [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) for the full milestone timeline, 12-page ACM report budget, and 10-paper review split (Fuyuan and Qingyuan are welcome to swap Role B and Role C if preferred).


### 2. Quick Setup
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

### 3. Leakage-Free Split Protocol & Standardized Interface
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
