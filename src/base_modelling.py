"""Baseline and LightGBM models for point and quantile six-hour peak PM2.5 forecasting.

Owner: Andrew Yin (with validation verification support from Fuyuan Cui)
Pipeline Overview (step by step):
    1. Load shared settings from configs/experiment_config.yaml and the prepared
       feature table from data/processed/modelling_dataset.parquet.
    2. Build the Persistence baseline (uses current pm25_t0, falling back to
       pm25_last_valid within 24h, and finally the station's training median).
    3. Tune three LightGBM models strictly on train (2021-2023) -> val_model (Jan-Apr 2024):
       - Point forecast model (L2 regression -> pred_lgbm_point)
       - Lower 5th-percentile quantile model (alpha=0.05 -> pred_lgbm_q05)
       - Upper 95th-percentile quantile model (alpha=0.95 -> pred_lgbm_q95)
    4. Lock the best configuration per target (lowest val_model RMSE for point,
       lowest val_model pinball loss for quantiles), save models and feature importance,
       and record val_model verification metrics (without peeking at test_2025 scores).
    5. Generate standardized prediction tables for val_model, val_cal, val_alert,
       and test_2025 with physical non-negative clipping and quantile-crossing repair.
    6. Export standardized .parquet files under outputs/predictions/ for RQ1, RQ2,
       RQ3, and the Historical Replay Dashboard.

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml


# Columns that are identifiers, targets, or metadata (NOT input features for LightGBM)
NON_FEATURE_COLUMNS = {
    "timestamp",
    "split",
    "y_true_peak6h",
    "valid_future_hours",
}

# Evaluation splits exported to downstream modules (RQ1, RQ2, RQ3, Dashboard)
EVAL_SPLITS = ["val_model", "val_cal", "val_alert", "test_2025"]

# Exact standardized output column order agreed in README.md
STANDARD_PREDICTION_COLUMNS = [
    "timestamp",
    "station_id",
    "split",
    "y_true_peak6h",
    "valid_future_hours",
    "pred_persistence",
    "pred_lgbm_point",
    "pred_lgbm_q05",
    "pred_lgbm_q95",
]


def load_config(config_path: Path) -> dict:
    """Load the shared YAML experiment configuration file."""
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_candidate_hyperparameters(random_seed: int) -> List[Tuple[str, dict]]:
    """Define a compact, readable set of LightGBM hyperparameter candidates.

    Every candidate uses early stopping on val_model so training automatically
    stops when validation performance stops improving.
    """
    common = {
        "n_estimators": 2000,
        "random_state": random_seed,
        "n_jobs": -1,
        "verbose": -1,
    }

    return [
        (
            "cfg1_shallow_regularized",
            {
                **common,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": 100,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
            },
        ),
        (
            "cfg2_balanced_medium",
            {
                **common,
                "learning_rate": 0.03,
                "num_leaves": 63,
                "min_child_samples": 80,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.5,
                "reg_lambda": 2.0,
            },
        ),
        (
            "cfg3_deeper_high_capacity",
            {
                **common,
                "learning_rate": 0.03,
                "num_leaves": 127,
                "min_child_samples": 60,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
            },
        ),
        (
            "cfg4_strong_regularization",
            {
                **common,
                "learning_rate": 0.03,
                "num_leaves": 31,
                "min_child_samples": 200,
                "subsample": 0.7,
                "subsample_freq": 1,
                "colsample_bytree": 0.7,
                "reg_alpha": 2.0,
                "reg_lambda": 10.0,
            },
        ),
    ]


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error (MAE)."""
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error (RMSE)."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Compute quantile (pinball) loss for a target quantile alpha in (0, 1)."""
    error = y_true - y_pred
    return float(np.mean(np.maximum(alpha * error, (alpha - 1.0) * error)))


def compute_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    nominal_coverage: float = 0.90,
) -> Dict[str, float]:
    """Compute empirical coverage, mean width, and Winkler interval score.

    Interval score (Gneiting & Raftery, 2007) penalizes wide intervals as well as
    observations that fall below the lower bound or above the upper bound:
        IS = (u - l) + (2 / alpha) * (l - y) * I(y < l) + (2 / alpha) * (y - u) * I(y > u)
    where alpha = 1 - nominal_coverage (0.10 for a 90% interval).
    """
    alpha = 1.0 - nominal_coverage
    covered = (y_true >= lower) & (y_true <= upper)
    width = upper - lower

    below_penalty = (2.0 / alpha) * np.maximum(lower - y_true, 0.0)
    above_penalty = (2.0 / alpha) * np.maximum(y_true - upper, 0.0)
    interval_score = width + below_penalty + above_penalty

    return {
        "empirical_coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(width)),
        "interval_score": float(np.mean(interval_score)),
    }


def prepare_feature_matrix(
    df: pd.DataFrame,
    feature_columns: List[str],
    station_categories: List[str],
) -> pd.DataFrame:
    """Extract LightGBM features with a consistent categorical dtype for station_id."""
    x_df = df[feature_columns].copy()
    if "station_id" in x_df.columns:
        x_df["station_id"] = pd.Categorical(
            x_df["station_id"].astype(str),
            categories=station_categories,
        )
    return x_df


def build_persistence_predictions(
    df: pd.DataFrame,
    train_station_medians: Dict[str, float],
) -> np.ndarray:
    """Generate the Persistence baseline prediction for the six-hour peak target.

    Logic:
        1. Use the current hourly reading pm25_t0 if valid.
        2. If pm25_t0 is missing, use the most recent valid reading within 24 hours
           (pm25_last_valid).
        3. If the entire past 24 hours are missing, fall back to that station's
           2021-2023 training-period median so no NaN predictions remain.
    """
    pred = df["pm25_t0"].copy()
    pred = pred.fillna(df["pm25_last_valid"])
    fallback = df["station_id"].astype(str).map(train_station_medians)
    pred = pred.fillna(fallback)
    return np.clip(pred.to_numpy(dtype=np.float32), 0.0, None)


def tune_and_select_lgbm(
    model_role: str,
    objective: str,
    alpha: float | None,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    candidates: List[Tuple[str, dict]],
) -> Tuple[lgb.LGBMRegressor, str, List[dict]]:
    """Train all hyperparameter candidates on train and pick the best on val_model.

    Selection criterion:
        - Point model ('point'): lowest RMSE on val_model.
        - Quantile models ('q05', 'q95'): lowest pinball loss on val_model.
    """
    best_model: lgb.LGBMRegressor | None = None
    best_name = ""
    best_score = float("inf")
    tuning_records: List[dict] = []

    for cfg_name, base_params in candidates:
        params = dict(base_params)
        params["objective"] = objective
        if alpha is not None:
            params["alpha"] = alpha

        eval_metric = "rmse" if objective == "regression" else "quantile"
        model = lgb.LGBMRegressor(**params)
        model.fit(
            x_train,
            y_train,
            eval_X=x_val,
            eval_y=y_val,
            eval_metric=eval_metric,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        # Clip predictions to physical non-negative PM2.5 values before scoring
        val_pred = np.clip(model.predict(x_val), 0.0, None)

        val_mae = compute_mae(y_val, val_pred)
        val_rmse = compute_rmse(y_val, val_pred)
        val_pinball = compute_pinball_loss(y_val, val_pred, alpha) if alpha is not None else np.nan
        selection_score = val_rmse if objective == "regression" else val_pinball

        record = {
            "model_role": model_role,
            "config_name": cfg_name,
            "objective": objective,
            "alpha": alpha if alpha is not None else np.nan,
            "best_iteration": int(model.best_iteration_),
            "val_model_mae": round(val_mae, 4),
            "val_model_rmse": round(val_rmse, 4),
            "val_model_pinball": round(val_pinball, 4) if alpha is not None else np.nan,
            "selection_metric": "rmse" if objective == "regression" else f"pinball_{alpha:.2f}",
            "selection_score": round(selection_score, 4),
            "is_selected": False,
        }
        tuning_records.append(record)

        print(
            f"    [{model_role:5s}] {cfg_name:28s} | best_iter={model.best_iteration_:4d} | "
            f"MAE={val_mae:6.3f} | RMSE={val_rmse:6.3f}"
            + (f" | Pinball={val_pinball:6.4f}" if alpha is not None else "")
        )

        if selection_score < best_score:
            best_score = selection_score
            best_model = model
            best_name = cfg_name

    # Mark the winning configuration in the tuning log
    for record in tuning_records:
        if record["config_name"] == best_name:
            record["is_selected"] = True

    assert best_model is not None
    print(f"    --> Selected [{model_role}]: {best_name} (score={best_score:.4f})")
    return best_model, best_name, tuning_records


def repair_quantile_crossings(
    q_low: np.ndarray,
    q_high: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Ensure lower quantile <= upper quantile via simple monotone rearrangement.

    Because q05 and q95 are trained as separate gradient boosting models, rare
    edge cases can produce q05 > q95. Swapping those pairs preserves valid intervals
    while we transparently log the exact crossing count.
    """
    crossing_mask = q_low > q_high
    num_crossings = int(np.sum(crossing_mask))
    fixed_low = np.minimum(q_low, q_high)
    fixed_high = np.maximum(q_low, q_high)
    return fixed_low, fixed_high, num_crossings


def export_feature_importance(
    models: Dict[str, lgb.LGBMRegressor],
    feature_columns: List[str],
    out_path: Path,
) -> None:
    """Save LightGBM gain-based feature importance for the three selected models."""
    importance_df = pd.DataFrame({"feature": feature_columns})
    for role, model in models.items():
        gain = model.booster_.feature_importance(importance_type="gain")
        gain_share = gain / max(float(np.sum(gain)), 1e-12)
        importance_df[f"{role}_gain"] = np.round(gain, 2)
        importance_df[f"{role}_gain_share"] = np.round(gain_share, 5)

    importance_df = importance_df.sort_values("point_gain_share", ascending=False).reset_index(
        drop=True
    )
    importance_df.to_csv(out_path, index=False)


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train Persistence and LightGBM base models and export standardized predictions."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to experiment_config.yaml.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for training base models and exporting standardized predictions."""
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    config = load_config(config_path)

    random_seed = int(config["project"]["random_seed"])
    q_low_alpha = float(config["project"]["lower_quantile"])
    q_high_alpha = float(config["project"]["upper_quantile"])
    nominal_coverage = float(config["project"]["nominal_coverage"])
    station_ids = [str(sid) for sid in config["station_selection"]["station_ids"]]

    processed_dir = repo_root / config["paths"]["processed_data_dir"]
    predictions_dir = repo_root / config["paths"]["predictions_dir"]
    metrics_dir = repo_root / config["paths"]["metrics_dir"]
    models_dir = repo_root / "outputs" / "models"

    predictions_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load prepared modelling dataset
    # ------------------------------------------------------------------
    dataset_path = processed_dir / "modelling_dataset.parquet"
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found: {dataset_path}\n"
            "Run `python src/data_prep.py` first."
        )

    print(f"[1/5] Loading modelling dataset from {dataset_path}...")
    df = pd.read_parquet(dataset_path)
    df["station_id"] = df["station_id"].astype(str)

    feature_columns = [col for col in df.columns if col not in NON_FEATURE_COLUMNS]
    print(f"      Loaded {len(df):,} total rows | {len(feature_columns)} input features.")

    train_df = df[df["split"] == "train"].copy()
    val_model_df = df[df["split"] == "val_model"].copy()
    print(f"      train rows: {len(train_df):,} | val_model rows: {len(val_model_df):,}")

    # Station medians computed strictly on train (used only as rare 24h-gap persistence fallback)
    train_station_medians = (
        train_df.groupby("station_id")["pm25_t0"].median().to_dict()
    )

    x_train = prepare_feature_matrix(train_df, feature_columns, station_ids)
    y_train = train_df["y_true_peak6h"].to_numpy(dtype=np.float32)

    x_val = prepare_feature_matrix(val_model_df, feature_columns, station_ids)
    y_val = val_model_df["y_true_peak6h"].to_numpy(dtype=np.float32)

    # ------------------------------------------------------------------
    # 2. Tune LightGBM point, 5th-percentile, and 95th-percentile models
    # ------------------------------------------------------------------
    candidates = get_candidate_hyperparameters(random_seed)
    all_tuning_records: List[dict] = []

    print("\n[2/5] Tuning LightGBM models (train: 2021-2023 -> select on: val_model)...")
    print("  -- Point forecast model (L2 regression) --")
    point_model, point_cfg, point_records = tune_and_select_lgbm(
        model_role="point",
        objective="regression",
        alpha=None,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        candidates=candidates,
    )
    all_tuning_records.extend(point_records)

    print("\n  -- Lower quantile model (alpha = 0.05) --")
    q05_model, q05_cfg, q05_records = tune_and_select_lgbm(
        model_role="q05",
        objective="quantile",
        alpha=q_low_alpha,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        candidates=candidates,
    )
    all_tuning_records.extend(q05_records)

    print("\n  -- Upper quantile model (alpha = 0.95) --")
    q95_model, q95_cfg, q95_records = tune_and_select_lgbm(
        model_role="q95",
        objective="quantile",
        alpha=q_high_alpha,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        candidates=candidates,
    )
    all_tuning_records.extend(q95_records)

    # Save tuning log and trained LightGBM boosters
    tuning_df = pd.DataFrame(all_tuning_records)
    tuning_csv = metrics_dir / "val_model_tuning_results.csv"
    tuning_df.to_csv(tuning_csv, index=False)

    point_model.booster_.save_model(str(models_dir / "lgbm_point.txt"))
    q05_model.booster_.save_model(str(models_dir / "lgbm_q05.txt"))
    q95_model.booster_.save_model(str(models_dir / "lgbm_q95.txt"))

    importance_csv = metrics_dir / "lgbm_feature_importance.csv"
    export_feature_importance(
        models={"point": point_model, "q05": q05_model, "q95": q95_model},
        feature_columns=feature_columns,
        out_path=importance_csv,
    )

    # ------------------------------------------------------------------
    # 3. Generate standardized predictions across all evaluation splits
    # ------------------------------------------------------------------
    print("\n[3/5] Generating standardized predictions for val_model, val_cal, val_alert, test_2025...")
    eval_df = df[df["split"].isin(EVAL_SPLITS)].copy()
    x_eval = prepare_feature_matrix(eval_df, feature_columns, station_ids)

    pred_persistence = build_persistence_predictions(eval_df, train_station_medians)
    pred_point = np.clip(point_model.predict(x_eval), 0.0, None).astype(np.float32)
    raw_q05 = np.clip(q05_model.predict(x_eval), 0.0, None).astype(np.float32)
    raw_q95 = np.clip(q95_model.predict(x_eval), 0.0, None).astype(np.float32)

    pred_q05, pred_q95, num_crossings = repair_quantile_crossings(raw_q05, raw_q95)
    crossing_rate = 100.0 * num_crossings / len(eval_df)
    print(
        f"      Quantile crossings repaired across {len(eval_df):,} eval rows: "
        f"{num_crossings:,} ({crossing_rate:.3f}%)"
    )

    predictions_df = pd.DataFrame(
        {
            "timestamp": eval_df["timestamp"].to_numpy(),
            "station_id": eval_df["station_id"].to_numpy(),
            "split": eval_df["split"].to_numpy(),
            "y_true_peak6h": eval_df["y_true_peak6h"].to_numpy(dtype=np.float32),
            "valid_future_hours": eval_df["valid_future_hours"].to_numpy(dtype=np.int16),
            "pred_persistence": pred_persistence,
            "pred_lgbm_point": pred_point,
            "pred_lgbm_q05": pred_q05,
            "pred_lgbm_q95": pred_q95,
        }
    )[STANDARD_PREDICTION_COLUMNS]

    # Sanity check: ensure zero missing values in any exported column
    null_counts = predictions_df.isna().sum()
    if int(null_counts.sum()) > 0:
        raise ValueError(f"Found unexpected NaNs in standardized predictions:\n{null_counts}")

    # ------------------------------------------------------------------
    # 4. Save standardized prediction tables (combined + per-split)
    # ------------------------------------------------------------------
    print("\n[4/5] Exporting standardized prediction parquet files...")
    combined_out = predictions_dir / "base_predictions_all_eval.parquet"
    predictions_df.to_parquet(combined_out, index=False)
    print(f"      Saved combined table -> {combined_out} ({len(predictions_df):,} rows)")

    for split_name in EVAL_SPLITS:
        split_df = predictions_df[predictions_df["split"] == split_name].reset_index(drop=True)
        split_out = predictions_dir / f"predictions_{split_name}.parquet"
        split_df.to_parquet(split_out, index=False)
        print(f"      Saved {split_name:9s} table -> {split_out} ({len(split_df):,} rows)")

    # ------------------------------------------------------------------
    # 5. Compute and save val_model verification summary (NO test_2025 peeking)
    # ------------------------------------------------------------------
    print("\n[5/5] Computing val_model verification metrics (test_2025 remains locked)...")
    vm = predictions_df[predictions_df["split"] == "val_model"]
    y_vm = vm["y_true_peak6h"].to_numpy()
    p_pers = vm["pred_persistence"].to_numpy()
    p_lgbm = vm["pred_lgbm_point"].to_numpy()
    p_q05 = vm["pred_lgbm_q05"].to_numpy()
    p_q95 = vm["pred_lgbm_q95"].to_numpy()

    interval_vm = compute_interval_metrics(y_vm, p_q05, p_q95, nominal_coverage=nominal_coverage)

    summary_rows = [
        {
            "split": "val_model",
            "model": "Persistence Baseline",
            "selected_config": "last_valid_24h_fallback",
            "mae": round(compute_mae(y_vm, p_pers), 4),
            "rmse": round(compute_rmse(y_vm, p_pers), 4),
            "pinball_q05": np.nan,
            "pinball_q95": np.nan,
            "uncalibrated_coverage_90": np.nan,
            "uncalibrated_mean_width": np.nan,
            "uncalibrated_interval_score": np.nan,
        },
        {
            "split": "val_model",
            "model": "LightGBM (Point + Uncalibrated 5%/95%)",
            "selected_config": f"point={point_cfg}; q05={q05_cfg}; q95={q95_cfg}",
            "mae": round(compute_mae(y_vm, p_lgbm), 4),
            "rmse": round(compute_rmse(y_vm, p_lgbm), 4),
            "pinball_q05": round(compute_pinball_loss(y_vm, p_q05, q_low_alpha), 4),
            "pinball_q95": round(compute_pinball_loss(y_vm, p_q95, q_high_alpha), 4),
            "uncalibrated_coverage_90": round(interval_vm["empirical_coverage"], 4),
            "uncalibrated_mean_width": round(interval_vm["mean_width"], 4),
            "uncalibrated_interval_score": round(interval_vm["interval_score"], 4),
        },
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = metrics_dir / "val_model_summary_metrics.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n=== Validation Summary on val_model (Jan-Apr 2024) ===")
    print(summary_df.to_string(index=False))
    print("\nSaved metrics & artefacts:")
    print(f"  - {tuning_csv}")
    print(f"  - {summary_csv}")
    print(f"  - {importance_csv}")
    print(f"  - {models_dir} (3 LightGBM model files)")


if __name__ == "__main__":
    main()
