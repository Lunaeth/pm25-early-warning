"""Calibrate PM2.5 peak intervals on val_cal and export bounds for RQ1 and RQ3.

Use --run-test to score the frozen intervals on test_2025. The default run carries
its target column through to the shared export without inspecting its outcomes.
"""

import argparse
from contextlib import ExitStack
from fractions import Fraction
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

if __package__:
    from .rq2_reporting import write_test_outputs
    from .rq2_validation import check_val_model
else:
    from rq2_reporting import write_test_outputs
    from rq2_validation import check_val_model


SPLITS = ("val_model", "val_cal", "val_alert", "test_2025")
TARGET = "y_true_peak6h"
RAW = ("pred_lgbm_q05", "pred_lgbm_q95")
CALIBRATED = ("cal_q05", "cal_q95")
POINTS = ("pred_persistence", "pred_lgbm_point")


def nonnegative_values(frame, column):
    """Read a validated numeric column on exactly the rows passed by the caller."""
    dtype = frame[column].dtype
    if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        raise ValueError(f"{column} must be numeric.")
    values = frame[column].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{column} contains missing, infinite or negative values.")
    return values


def validate_inputs(frame, config):
    """Check the upstream schema and chronological partitions without reading targets."""
    required = {"timestamp", "station_id", "split", "valid_future_hours", TARGET, *POINTS, *RAW}
    missing = required.difference(frame.columns)
    if missing or not frame.columns.is_unique:
        raise ValueError(f"Standard prediction columns must be unique. Missing: {sorted(missing)}")
    if set(CALIBRATED).intersection(frame.columns):
        raise ValueError("Expected base predictions. The input already contains calibrated bounds.")
    if frame["split"].isna().any() or set(frame["split"].unique()) != set(SPLITS):
        raise ValueError(f"Expected the combined base table with all four splits: {SPLITS}")

    station = frame["station_id"].astype("string")
    if not station.isin([str(s) for s in config["station_selection"]["station_ids"]]).all():
        raise ValueError("station_id is missing or is outside the configured station list.")
    times = pd.to_datetime(frame["timestamp"], errors="raise")
    if times.dt.tz is not None or times.isna().any() or (times != times.dt.floor("h")).any():
        raise ValueError("Expected timezone-naive hourly timestamps from data_prep.py.")
    if pd.DataFrame({"station": station, "time": times}).duplicated().any():
        raise ValueError("Duplicate station/timestamp forecast origins in base predictions.")
    horizon = config["project"]["forecast_horizon_hours"]
    gap = pd.Timedelta(hours=horizon + config["splits"]["embargo_hours"])
    previous_end = pd.Timestamp(config["splits"]["train"]["end"])
    for split in SPLITS:
        window = config["splits"][split]
        start, end = pd.Timestamp(window["start"]), pd.Timestamp(window["end"])
        if start <= previous_end + gap or end < start:
            raise ValueError(f"{split} violates the target-window embargo or has invalid dates.")
        origins = times[frame["split"] == split]
        if not origins.between(start, end).all():
            raise ValueError(f"Some {split} timestamps are outside the configured origin window.")
        previous_end = end
    hours = nonnegative_values(frame, "valid_future_hours")
    minimum = config["target_and_events"]["min_valid_future_hours"]
    if ((hours % 1 != 0) | (hours < minimum) | (hours > horizon)).any():
        raise ValueError("valid_future_hours must be an integer within the configured label limits.")
    for name in (*POINTS, *RAW):
        nonnegative_values(frame, name)
    if (frame[RAW[0]] > frame[RAW[1]]).any():
        raise ValueError("Raw quantiles cross. Use the repaired export from base_modelling.py.")


def fit_cqr(calibration_rows, coverage):
    """Return the pooled signed CQR order statistic, using a one-based rank."""
    if not 0 < coverage < 1:
        raise ValueError("Nominal coverage must be strictly between 0 and 1.")
    if calibration_rows.empty or not calibration_rows["split"].eq("val_cal").all():
        raise ValueError("CQR fitting requires only nonempty val_cal rows.")
    y = nonnegative_values(calibration_rows, TARGET)
    lower, upper = (nonnegative_values(calibration_rows, name) for name in RAW)
    # A positive score is the distance outside the interval. Interior peaks have negative scores,
    # so a negative calibration correction can shrink both endpoints inward.
    scores = np.maximum(lower - y, y - upper)
    # The configured decimal can lie exactly on an integer rank boundary.
    rank = ceil((len(scores) + 1) * Fraction(str(coverage)))
    if rank > len(scores):
        raise ValueError(f"{len(scores)} calibration scores are too few for finite rank {rank}.")
    return float(np.partition(scores, rank - 1)[rank - 1]), rank


def add_calibrated_bounds(frame, correction):
    """Append bounds in row order. Return floor and empty-set projection counts."""
    lower = frame[RAW[0]].to_numpy(dtype=np.float64)
    upper = frame[RAW[1]].to_numpy(dtype=np.float64)
    cal_lower, cal_upper = lower - correction, upper + correction
    # If shrinkage makes an empty set, the smallest relaxation of the common
    # shrinkage giving a nonempty interval is a singleton at the raw midpoint.
    empty = cal_lower > cal_upper
    midpoint = lower[empty] + (upper[empty] - lower[empty]) / 2
    cal_lower[empty], cal_upper[empty] = midpoint, midpoint
    floored = cal_lower < 0
    frame[CALIBRATED[0]] = np.maximum(cal_lower, 0)
    frame[CALIBRATED[1]] = cal_upper
    return int(floored.sum()), int(empty.sum())


def interval_summary(frame, split, coverage):
    """Compare both methods on identical origins, counting observations on bounds as covered."""
    rows = frame.loc[frame["split"] == split]
    y = nonnegative_values(rows, TARGET)
    metrics = []
    for method, columns in [("raw", RAW), ("calibrated", CALIBRATED)]:
        lower, upper = (rows[name].to_numpy(dtype=np.float64) for name in columns)
        low, high = y < lower, y > upper
        width = upper - lower
        distance = np.maximum(lower - y, 0) + np.maximum(y - upper, 0)
        # At 90% coverage, each unit missed outside either bound adds 20 units to the width penalty.
        score = width + 2 / (1 - coverage) * distance
        metrics.append({
            "split": split, "method": method, "n": len(y),
            "lower_misses": int(low.sum()), "upper_misses": int(high.sum()),
            "coverage": float((~(low | high)).mean()), "mean_width": float(width.mean()),
            "mean_interval_score": float(score.mean()),
        })
    return pd.DataFrame(metrics)


def main():
    """Calibrate on val_cal and export bounds for all splits. Use --run-test to score 2025."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--predictions-file", help="Combined standardized base predictions Parquet.")
    parser.add_argument("--run-test", action="store_true", help="Score the locked 2025 test outcomes.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with (root / args.config).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    paths = config["paths"]
    predictions_dir = root / paths["predictions_dir"]
    metrics_dir = root / paths["metrics_dir"]
    figures_dir = root / paths["figures_dir"]
    source = predictions_dir / "base_predictions_all_eval.parquet"
    if args.predictions_file:
        source = root / args.predictions_file
    destination = predictions_dir / "cqr_predictions_all_eval.parquet"
    if source.resolve() == destination.resolve():
        raise ValueError("Select the base prediction table as input to protect the original predictions.")
    project = config["project"]
    coverage = float(project["nominal_coverage"])
    levels = [project["lower_quantile"], project["upper_quantile"]]
    if not np.allclose(levels, [0.05, 0.95]) or not np.isclose(coverage, 0.90):
        raise ValueError("The fixed q05/q95 export schema requires a nominal central 90% interval.")
    if not source.is_file():
        raise FileNotFoundError(f'Missing standardized base predictions: {source}')
    frame = pd.read_parquet(source)
    validate_inputs(frame, config)
    calibration = frame.loc[frame["split"] == "val_cal"]
    correction, rank = fit_cqr(calibration, coverage)
    n_cal = len(calibration)
    floored, projected = add_calibrated_bounds(frame, correction)
    calibration_record = pd.DataFrame([{
        "split": "val_cal", "n_cal": n_cal, "nominal_coverage": coverage, "rank": rank,
        "correction": correction, "n_lower_floored": floored, "n_empty_projected": projected,
    }])
    validation = pd.concat(
        [interval_summary(frame, split, coverage) for split in ("val_cal", "val_alert")],
        ignore_index=True,
    )

    # Stage all artifacts on their destination filesystems. A failed audit,
    # figure render or Parquet write leaves the previous deliverables in place.
    output_dirs = [predictions_dir, metrics_dir] + ([figures_dir] if args.run_test else [])
    with ExitStack() as stack:
        staging = {}
        for directory in dict.fromkeys(output_dirs):
            directory.mkdir(parents=True, exist_ok=True)
            staging[directory] = Path(stack.enter_context(TemporaryDirectory(dir=directory)))
        metrics_tmp = staging[metrics_dir]
        check_val_model(frame.loc[frame["split"] == "val_model"], config, metrics_tmp)
        calibration_record.to_csv(metrics_tmp / "rq2_calibration.csv", index=False)
        validation.to_csv(metrics_tmp / "rq2_validation_intervals.csv", index=False)
        if args.run_test:
            test = interval_summary(frame, "test_2025", coverage)
            test.to_csv(metrics_tmp / "rq2_test_2025_intervals.csv", index=False)
            write_test_outputs(test, correction, n_cal, coverage, metrics_tmp, staging[figures_dir])
        frame.to_parquet(staging[predictions_dir] / destination.name, index=False)
        for directory, temporary in staging.items():
            for artifact in temporary.iterdir():
                artifact.replace(directory / artifact.name)
    print(f'Fitted val_cal correction {correction:.6f} on {n_cal:,} rows (rank {rank:,}).')
    print(f'Calibrated predictions: {destination}\nRQ2 metrics: {metrics_dir}')
    if not args.run_test:
        print("Validation complete. Pass --run-test for the frozen 2025 evaluation.")


if __name__ == "__main__":
    main()
