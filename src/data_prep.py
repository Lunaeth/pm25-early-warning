"""Data loading, regional station extraction, target construction, and feature engineering.

Owner: Andrew Yin
Pipeline Overview (step by step):
    1. Read shared settings from configs/experiment_config.yaml.
    2. Load 2021-2025 hourly PM2.5 values and authentic validity masks from HDF5 files
       for the 20 selected Great Lakes stations.
    3. Verify training-period (2021-2023) coverage and compute each station's 90th-percentile
       pollution threshold using training data only (strictly preventing data leakage).
    4. Build the six-hour peak target (maximum valid PM2.5 across t+1 to t+6) and count
       how many future hours have valid observations.
    5. Build leakage-free features using only observations at or before time t:
       lags, short-term differences, rolling statistics, missingness indicators,
       calendar cycles, and station metadata.
    6. Assign each forecast origin t to one of the five chronological splits
       (train, val_model, val_cal, val_alert, test_2025), dropping embargo hours and
       samples without enough valid future observations.
    7. Save clean output files under data/processed/ for downstream modelling and RQ1-RQ3.

"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import yaml


# Years available in AirQualityBench (2021-2023 train, 2024 validation, 2025 test)
ALL_YEARS = [2021, 2022, 2023, 2024, 2025]
TRAIN_YEARS = [2021, 2022, 2023]


def load_config(config_path: Path) -> dict:
    """Load the shared YAML experiment configuration file."""
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_raw_data_dir(config: dict, cli_raw_dir: str | None, repo_root: Path) -> Path:
    """Determine where the raw AirQualityBench HDF5 files are located.

    Priority order:
        1. --raw-dir command-line argument
        2. AQB_RAW_DIR environment variable
        3. paths.raw_data_dir from experiment_config.yaml
    """
    if cli_raw_dir:
        raw_dir = Path(cli_raw_dir)
    elif os.environ.get("AQB_RAW_DIR"):
        raw_dir = Path(os.environ["AQB_RAW_DIR"])
    else:
        raw_dir = repo_root / config["paths"]["raw_data_dir"]

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_dir}\n"
            "Pass --raw-dir or set the AQB_RAW_DIR environment variable to your AirQualityBench folder."
        )
    return raw_dir


def load_hourly_pm25_for_stations(
    raw_dir: Path,
    station_ids: List[str],
    years: List[int],
) -> pd.DataFrame:
    """Load hourly PM2.5 values and masks for the selected stations across all years.

    Important design choice:
        Whenever the authentic observation mask is False, we replace the PM2.5 value
        with NaN. That way, pandas lag and rolling calculations never accidentally
        read invalid placeholder numbers.
    """
    yearly_frames: List[pd.DataFrame] = []

    for year in years:
        h5_path = raw_dir / f"aq_compact_{year}.h5"
        if not h5_path.exists():
            raise FileNotFoundError(f"Missing yearly HDF5 file: {h5_path}")

        with h5py.File(h5_path, "r") as h5_file:
            # Decode byte strings into normal Python strings
            params = [
                p.decode("utf-8") if isinstance(p, bytes) else str(p)
                for p in h5_file["params"][:]
            ]
            if "pm25" not in params:
                raise ValueError(f"'pm25' not found in params of {h5_path}: {params}")
            pm25_channel = params.index("pm25")

            all_station_ids = [
                s.decode("utf-8") if isinstance(s, bytes) else str(s)
                for s in h5_file["station_ids"][:]
            ]
            station_to_index = {sid: idx for idx, sid in enumerate(all_station_ids)}

            # Locate the column index for each of our 20 selected stations
            missing_ids = [sid for sid in station_ids if sid not in station_to_index]
            if missing_ids:
                raise ValueError(f"Station IDs missing in {h5_path}: {missing_ids}")
            selected_indices = [station_to_index[sid] for sid in station_ids]

            # Read only the PM2.5 channel for the 20 selected stations
            # Shape after slicing: (num_hours_in_year, num_selected_stations)
            values_year = h5_file["values"][:, :, pm25_channel][:, selected_indices]
            masks_year = h5_file["masks"][:, :, pm25_channel][:, selected_indices].astype(bool)

        # Build the exact hourly timestamp sequence for this calendar year
        num_hours = values_year.shape[0]
        timestamps = pd.date_range(start=f"{year}-01-01 00:00:00", periods=num_hours, freq="h")

        # Replace unmasked (invalid) observations with NaN to avoid using bogus values
        clean_values = np.where(masks_year, values_year, np.nan).astype(np.float32)

        # Convert the 2D array into a clean long-format table (one row per timestamp & station)
        station_frames = []
        for col_idx, sid in enumerate(station_ids):
            station_frames.append(
                pd.DataFrame(
                    {
                        "timestamp": timestamps,
                        "station_id": sid,
                        "pm25": clean_values[:, col_idx],
                        "is_valid": masks_year[:, col_idx],
                    }
                )
            )
        yearly_frames.append(pd.concat(station_frames, ignore_index=True))

    hourly_df = pd.concat(yearly_frames, ignore_index=True)
    hourly_df = hourly_df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)
    return hourly_df


def build_station_metadata_and_thresholds(
    hourly_df: pd.DataFrame,
    raw_dir: Path,
    station_ids: List[str],
    min_train_coverage: float,
    threshold_quantile: float,
) -> pd.DataFrame:
    """Compute training-period (2021-2023) coverage and 90th-percentile thresholds per station.

    Strictly uses 2021-2023 data only so that 2024 validation and 2025 test sets
    never influence station statistics or pollution thresholds.
    """
    coords_df = pd.read_csv(raw_dir / "selected_nodes_metadata.csv")
    coords_df["station_id"] = coords_df["station_id"].astype(str)
    coords_lookup = coords_df.set_index("station_id")[["lat", "lon"]]

    # Restrict strictly to the 2021-2023 training years
    train_hourly = hourly_df[hourly_df["timestamp"].dt.year.isin(TRAIN_YEARS)].copy()

    rows = []
    for sid in station_ids:
        sub = train_hourly[train_hourly["station_id"] == sid]
        valid_pm25 = sub.loc[sub["is_valid"], "pm25"].to_numpy()

        cov_2021 = sub.loc[sub["timestamp"].dt.year == 2021, "is_valid"].mean()
        cov_2022 = sub.loc[sub["timestamp"].dt.year == 2022, "is_valid"].mean()
        cov_2023 = sub.loc[sub["timestamp"].dt.year == 2023, "is_valid"].mean()
        cov_21_23 = sub["is_valid"].mean()

        if cov_21_23 < min_train_coverage:
            raise ValueError(
                f"Station {sid} has 2021-2023 coverage {cov_21_23:.4f}, "
                f"below min_train_coverage={min_train_coverage:.2f}."
            )

        rows.append(
            {
                "station_id": sid,
                # pyrefly: ignore [bad-argument-type]
                "lat": float(coords_lookup.loc[sid, "lat"]),
                # pyrefly: ignore [bad-argument-type]
                "lon": float(coords_lookup.loc[sid, "lon"]),
                "train_cov_21_23": round(cov_21_23, 6),
                "train_cov_2021": round(cov_2021, 6),
                "train_cov_2022": round(cov_2022, 6),
                "train_cov_2023": round(cov_2023, 6),
                "train_valid_hours": len(valid_pm25),
                "train_mean_pm25": round(float(np.mean(valid_pm25)), 4),
                "train_median_pm25": round(float(np.median(valid_pm25)), 4),
                "threshold_p90": round(float(np.quantile(valid_pm25, threshold_quantile)), 4),
                "train_p95_pm25": round(float(np.quantile(valid_pm25, 0.95)), 4),
                "train_p99_pm25": round(float(np.quantile(valid_pm25, 0.99)), 4),
            }
        )

    return pd.DataFrame(rows)


def compute_hours_since_last_valid(is_valid_series: pd.Series, max_cap: int = 168) -> np.ndarray:
    """Count how many hours have elapsed since the most recent valid PM2.5 reading.

    Examples:
        - If hour t is valid -> 0
        - If hour t is missing, but t-1 was valid -> 1
        - Capped at max_cap (default 168 hours = 7 days) to keep values bounded.
    """
    valid_flags = is_valid_series.to_numpy(dtype=bool)
    result = np.full(len(valid_flags), max_cap, dtype=np.float32)

    hours_since = max_cap
    for i, flag in enumerate(valid_flags):
        if flag:
            hours_since = 0
        else:
            hours_since = min(hours_since + 1, max_cap)
        result[i] = hours_since
    return result


def engineer_station_features_and_target(
    station_df: pd.DataFrame,
    horizon_hours: int,
    min_valid_future_hours: int,
) -> pd.DataFrame:
    """Build the 6-hour peak target and leakage-free features for a single station.

    Leakage rule:
        - Target (y_true_peak6h): uses ONLY future hours [t+1, ..., t+horizon_hours].
        - Features: use ONLY current and past hours [..., t-2, t-1, t].
    """
    df = station_df.sort_values("timestamp").reset_index(drop=True).copy()
    pm25 = df["pm25"]
    valid_float = df["is_valid"].astype(np.float32)

    # ------------------------------------------------------------------
    # 1. Construct the future 6-hour peak target: max valid PM2.5 in [t+1, t+6]
    # ------------------------------------------------------------------
    future_cols = [pm25.shift(-step).to_numpy(dtype=np.float32) for step in range(1, horizon_hours + 1)]
    future_matrix = np.column_stack(future_cols)  # Shape: (T, 6)

    valid_future_hours = np.sum(~np.isnan(future_matrix), axis=1).astype(np.int16)
    y_true_peak6h = np.full(len(df), np.nan, dtype=np.float32)

    # Only compute the maximum when at least min_valid_future_hours are present
    enough_future = valid_future_hours >= min_valid_future_hours
    if np.any(enough_future):
        y_true_peak6h[enough_future] = np.nanmax(future_matrix[enough_future], axis=1)

    df["valid_future_hours"] = valid_future_hours
    df["y_true_peak6h"] = y_true_peak6h

    # ------------------------------------------------------------------
    # 2. Past PM2.5 lag features (all strictly <= t)
    # ------------------------------------------------------------------
    df["pm25_t0"] = pm25
    # Most recent valid PM2.5 within the past 24 hours (useful for persistence & missing t0)
    df["pm25_last_valid"] = pm25.ffill(limit=24)

    for lag in [1, 2, 3, 6, 12, 24, 48, 72]:
        df[f"pm25_lag_{lag}h"] = pm25.shift(lag)

    # Short-term concentration changes (how quickly PM2.5 is rising or falling)
    df["pm25_diff_1h"] = df["pm25_t0"] - df["pm25_lag_1h"]
    df["pm25_diff_3h"] = df["pm25_t0"] - df["pm25_lag_3h"]
    df["pm25_diff_6h"] = df["pm25_t0"] - df["pm25_lag_6h"]
    df["pm25_diff_24h"] = df["pm25_t0"] - df["pm25_lag_24h"]

    # ------------------------------------------------------------------
    # 3. Past rolling statistics (windows ending at t, inclusive of t)
    # ------------------------------------------------------------------
    for window in [3, 6, 12, 24, 72]:
        rolling_obj = pm25.rolling(window=window, min_periods=1)
        df[f"roll_mean_{window}h"] = rolling_obj.mean().astype(np.float32)
        df[f"roll_max_{window}h"] = rolling_obj.max().astype(np.float32)
        df[f"roll_min_{window}h"] = rolling_obj.min().astype(np.float32)
        df[f"roll_std_{window}h"] = pm25.rolling(window=window, min_periods=2).std().astype(np.float32)

    # ------------------------------------------------------------------
    # 4. Authentic missing-value indicators (strictly <= t)
    # ------------------------------------------------------------------
    df["is_missing_t0"] = (~df["is_valid"]).astype(np.int8)
    for window in [6, 24, 72]:
        df[f"valid_ratio_{window}h"] = (
            valid_float.rolling(window=window, min_periods=1).mean().astype(np.float32)
        )
    df["hours_since_last_valid"] = compute_hours_since_last_valid(df["is_valid"], max_cap=168)

    # ------------------------------------------------------------------
    # 5. Calendar / cyclical time features (known at forecast origin t)
    # ------------------------------------------------------------------
    hour = df["timestamp"].dt.hour
    day_of_week = df["timestamp"].dt.dayofweek
    month = df["timestamp"].dt.month
    day_of_year = df["timestamp"].dt.dayofyear

    df["hour"] = hour.astype(np.int8)
    df["day_of_week"] = day_of_week.astype(np.int8)
    df["month"] = month.astype(np.int8)
    df["day_of_year"] = day_of_year.astype(np.int16)

    # Sine/cosine pairs let tree models capture smooth circular time (e.g., 23:00 near 00:00)
    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
    df["dow_sin"] = np.sin(2.0 * np.pi * day_of_week / 7.0).astype(np.float32)
    df["dow_cos"] = np.cos(2.0 * np.pi * day_of_week / 7.0).astype(np.float32)
    df["month_sin"] = np.sin(2.0 * np.pi * (month - 1) / 12.0).astype(np.float32)
    df["month_cos"] = np.cos(2.0 * np.pi * (month - 1) / 12.0).astype(np.float32)

    return df


def assign_chronological_splits(df: pd.DataFrame, splits_cfg: Dict[str, dict]) -> pd.Series:
    """Assign each timestamp to one of the five non-overlapping chronological splits.

    Rows that fall inside the 6-hour boundary embargo windows receive None and are
    excluded from modelling to guarantee zero target-window overlap across splits.
    """
    split_labels = pd.Series(index=df.index, dtype="object")
    split_names = ["train", "val_model", "val_cal", "val_alert", "test_2025"]

    for split_name in split_names:
        start_ts = pd.Timestamp(splits_cfg[split_name]["start"])
        end_ts = pd.Timestamp(splits_cfg[split_name]["end"])
        in_split = (df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)
        split_labels.loc[in_split] = split_name

    return split_labels


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare leakage-free regional PM2.5 dataset and features."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to the YAML configuration file (relative to repo root or absolute).",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Optional path to raw AirQualityBench directory (overrides config and AQB_RAW_DIR).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for preparing the regional dataset and feature tables."""
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path

    config = load_config(config_path)
    raw_dir = resolve_raw_data_dir(config, args.raw_dir, repo_root)
    processed_dir = repo_root / config["paths"]["processed_data_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    station_ids = [str(sid) for sid in config["station_selection"]["station_ids"]]
    min_train_coverage = float(config["station_selection"]["min_train_coverage"])
    horizon_hours = int(config["project"]["forecast_horizon_hours"])
    min_valid_future_hours = int(config["target_and_events"]["min_valid_future_hours"])
    threshold_quantile = float(config["target_and_events"]["station_threshold_quantile"])

    print(f"[1/5] Loading 2021-2025 hourly PM2.5 for {len(station_ids)} stations from:\n      {raw_dir}")
    hourly_df = load_hourly_pm25_for_stations(raw_dir, station_ids, ALL_YEARS)
    print(f"      Loaded {len(hourly_df):,} station-hour rows.")

    print("[2/5] Computing 2021-2023 training-period coverage and 90th-percentile thresholds...")
    station_meta_df = build_station_metadata_and_thresholds(
        hourly_df=hourly_df,
        raw_dir=raw_dir,
        station_ids=station_ids,
        min_train_coverage=min_train_coverage,
        threshold_quantile=threshold_quantile,
    )
    meta_out = processed_dir / "stations_metadata.csv"
    station_meta_df.to_csv(meta_out, index=False)
    print(f"      Saved station metadata & thresholds -> {meta_out}")

    print("[3/5] Saving clean 2021-2025 hourly PM2.5 table (for RQ1 episodes & dashboard)...")
    hourly_out = processed_dir / "hourly_pm25_20stations.parquet"
    hourly_df.to_parquet(hourly_out, index=False)
    print(f"      Saved hourly table -> {hourly_out}")

    print("[4/5] Building 6-hour peak targets and leakage-free features per station...")
    feature_frames = []
    for sid, station_group in hourly_df.groupby("station_id", sort=False):
        engineered = engineer_station_features_and_target(
            station_df=station_group,
            horizon_hours=horizon_hours,
            min_valid_future_hours=min_valid_future_hours,
        )
        feature_frames.append(engineered)

    full_df = pd.concat(feature_frames, ignore_index=True)

    # Attach static station metadata computed strictly from coordinates & 2021-2023 training data
    static_cols = station_meta_df[["station_id", "lat", "lon", "threshold_p90"]].rename(
        columns={"threshold_p90": "station_train_p90"}
    )
    full_df = full_df.merge(static_cols, on="station_id", how="left")

    print("[5/5] Assigning chronological splits (with embargo gaps) and filtering valid targets...")
    full_df["split"] = assign_chronological_splits(full_df, config["splits"])

    # Keep only rows that belong to a split AND have a valid 6-hour peak target
    in_any_split = full_df["split"].notna()
    has_valid_target = full_df["y_true_peak6h"].notna()
    modelling_df = full_df[in_any_split & has_valid_target].copy()

    # Sort cleanly by timestamp then station_id for consistent downstream processing
    modelling_df = modelling_df.sort_values(["timestamp", "station_id"]).reset_index(drop=True)

    # Drop raw hourly columns that duplicate pm25_t0 / is_missing_t0
    modelling_df = modelling_df.drop(columns=["pm25", "is_valid"])

    modelling_out = processed_dir / "modelling_dataset.parquet"
    modelling_df.to_parquet(modelling_out, index=False)
    print(f"      Saved modelling dataset -> {modelling_out}")

    # Print a beginner-friendly verification summary
    print("\n=== Dataset Preparation Summary ===")
    print(f"Region        : {config['station_selection']['region_name']}")
    print(f"Stations      : {len(station_ids)}")
    print(f"Total rows    : {len(modelling_df):,} (columns: {modelling_df.shape[1]})")
    print("\nRows & target summary by split:")
    split_order = ["train", "val_model", "val_cal", "val_alert", "test_2025"]
    for split_name in split_order:
        sub = modelling_df[modelling_df["split"] == split_name]
        print(
            f"  {split_name:10s} | rows={len(sub):7,d} | "
            f"start={sub['timestamp'].min()} | end={sub['timestamp'].max()} | "
            f"y_peak6h median={sub['y_true_peak6h'].median():5.2f}, p90={sub['y_true_peak6h'].quantile(0.90):5.2f}"
        )


if __name__ == "__main__":
    main()
