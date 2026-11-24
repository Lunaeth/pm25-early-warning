# Uncertainty-Aware Early Warning of PM2.5 Pollution

**Course:** MITS 6800G — Machine Learning (Fall 2026, Ontario Tech University)  
**Group:** Final Project Group 1 — Andrew Yin, Fuyuan Cui, Qingyuan Xue

## Project Overview

This repository holds the reproducible code and shared configuration for our final project on **AirQualityBench (2021–2025)**. At each forecast time `t`, the system predicts the highest hourly PM2.5 concentration over the next six hours (`t+1` to `t+6`) together with a nominal 90% prediction interval (5th and 95th quantiles), then evaluates how uncertainty estimates support pollution early warning.

### Research Questions
- **RQ1 (Andrew Yin):** At comparable false-alarm budgets, do interval-informed alerts detect more pollution episodes or provide earlier warnings than point-based alerts?
- **RQ2 (Fuyuan Cui):** How does interval calibration affect empirical coverage and interval width for forecasts of the six-hour peak concentration?
- **RQ3 (Qingyuan Xue):** How stable are prediction accuracy, uncertainty estimation, and warning performance across stations, seasons, and high-pollution conditions?

## Repository Structure

```text
pm25-early-warning/
├── .gitignore                      # Ignores raw .h5 datasets, large outputs, and local envs
├── README.md                       # Setup instructions and team workflow
├── requirements.txt                # Shared Python dependencies
├── configs/
│   └── experiment_config.yaml      # Shared stations, split dates, and global parameters
├── data/                           # Local dataset directory (raw HDF5 files are git-ignored)
├── outputs/                        # Generated tables, metrics, and figures
└── src/
    ├── data_prep.py                # Andrew: station selection, 6h peak target, feature pipeline
    ├── base_modelling.py           # Andrew: Persistence + LightGBM point & quantile models
    ├── rq1_alerts.py               # Andrew: episode grouping, alert merging, budget matching
    ├── rq2_cqr.py                  # Fuyuan: CQR calibration, coverage, width, interval score
    ├── rq3_stability.py            # Qingyuan: station, season, and regime stability analysis
    └── dashboard.py                # Qingyuan: historical replay dashboard (Streamlit/Plotly)
```

## Quick Setup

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
3. Place raw `AirQualityBench` files (`aq_compact_2021.h5` – `aq_compact_2025.h5` and metadata CSVs) in `data/raw/`, or place the shared regional subset parquet files in `data/processed/`. **Never commit `.h5` or large `.parquet` files to Git.**

## Chronological Split Protocol (Leakage-Free)

- **Train (`2021–2023`):** Station selection (based only on training-period PM2.5 mask coverage), station-specific 90th-percentile pollution thresholds, and model training.
- **Validation (`2024`, three separate chronological segments with 6-hour boundary gaps):**
  1. `2024-Val`: Model and hyperparameter selection.
  2. `2024-Cal`: Interval calibration (RQ2 — Conformalized Quantile Regression).
  3. `2024-Alert`: Alert-rule tuning to comparable false-alarm budgets (RQ1).
- **Final Test (`2025`):** Held-out evaluation set for RQ1, RQ2, RQ3, and the historical replay dashboard.

## Shared Prediction Table Interface

To allow RQ1, RQ2, RQ3, and the dashboard to run smoothly in parallel, `src/base_modelling.py` exports standardized prediction files (`outputs/predictions/*.parquet`) with the following core columns:

| Column | Description |
|---|---|
| `timestamp` | Forecast origin timestamp `t` (UTC / dataset hourly index) |
| `station_id` | Station identifier from AirQualityBench |
| `split` | One of `val_model`, `val_cal`, `val_alert`, `test_2025` |
| `y_true_peak6h` | Observed maximum valid PM2.5 across `t+1` to `t+6` |
| `valid_future_hours` | Count of valid mask hours in `t+1` to `t+6` |
| `pred_persistence` | Persistence baseline point forecast |
| `pred_lgbm_point` | LightGBM point forecast |
| `pred_lgbm_q05` | Uncalibrated LightGBM 5th-percentile forecast |
| `pred_lgbm_q95` | Uncalibrated LightGBM 95th-percentile forecast |

`src/rq2_cqr.py` appends calibrated bounds (`cal_q05`, `cal_q95`) for downstream use by `src/rq1_alerts.py`, `src/rq3_stability.py`, and `src/dashboard.py`.

## Team Git Workflow

- Keep this repository **Private** until the course finishes.
- Each member edits their assigned files under `src/` to minimize merge conflicts.
- Pull the latest `main` before starting new work, and commit small, clear updates.
