"""Reconcile the published January–April 2024 metrics with the base predictions."""

from pathlib import Path

import numpy as np
import pandas as pd


PERSISTENCE = "Persistence Baseline"
LIGHTGBM = "LightGBM (Point + Uncalibrated 5%/95%)"


def check_val_model(df_val_model, config, metrics_dir, *, summary_path=None):
    """Write nine row-level metric checks and return the audit table.

    The modelling pipeline reports four decimals from float32 predictions. This
    audit accumulates in float64 and allows half a reported decimal unit plus
    float32 arithmetic tolerance. The optional reference path supports separate
    input and output directories.
    """
    metrics_dir = Path(metrics_dir)
    if summary_path is None:
        summary_path = metrics_dir / "val_model_summary_metrics.csv"
        if not summary_path.is_file():
            repo = Path(__file__).resolve().parents[1]
            summary_path = repo / config["paths"]["metrics_dir"] / summary_path.name

    if df_val_model.empty or not df_val_model["split"].eq("val_model").all():
        raise ValueError("The validation audit requires a nonempty val_model split only.")
    cols = ["y_true_peak6h", "pred_persistence", "pred_lgbm_point", "pred_lgbm_q05", "pred_lgbm_q95"]
    values = df_val_model[cols].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite observations or predictions in the val_model audit.")
    y, persistence, point, lower, upper = values.T
    if (lower > upper).any():
        raise ValueError("Crossed raw quantiles in the val_model audit.")

    project = config["project"]
    if not np.allclose(
        [project["nominal_coverage"], project["lower_quantile"], project["upper_quantile"]],
        [0.90, 0.05, 0.95], rtol=0, atol=1e-12,
    ):
        raise ValueError("The published validation table uses 90% coverage and 5%/95% quantiles.")
    checks = {}
    for model, prediction in [(PERSISTENCE, persistence), (LIGHTGBM, point)]:
        error = y - prediction
        checks[model, "mae"] = np.mean(np.abs(error))
        checks[model, "rmse"] = np.sqrt(np.mean(np.square(error)))

    # A positive error means the observation exceeds the proposed quantile.
    # The 95th percentile penalizes this miss more heavily than the 5th percentile.
    for name, bound, tau in [("pinball_q05", lower, 0.05), ("pinball_q95", upper, 0.95)]:
        error = y - bound
        checks[LIGHTGBM, name] = np.mean(np.where(error >= 0, tau * error, (tau - 1) * error))
    checks[LIGHTGBM, "uncalibrated_coverage_90"] = np.mean((lower <= y) & (y <= upper))
    checks[LIGHTGBM, "uncalibrated_mean_width"] = np.mean(upper - lower)
    # Equivalent to the width-plus-miss-penalties score in base_modelling.py.
    checks[LIGHTGBM, "uncalibrated_interval_score"] = 20 * (
        checks[LIGHTGBM, "pinball_q05"] + checks[LIGHTGBM, "pinball_q95"]
    )

    reference = pd.read_csv(summary_path)
    reference = reference.loc[reference["split"] == "val_model"].set_index("model", verify_integrity=True)
    missing_models = {PERSISTENCE, LIGHTGBM} - set(reference.index)
    missing_metrics = {metric for _, metric in checks} - set(reference.columns)
    if missing_models or missing_metrics:
        raise ValueError(f"Incomplete validation reference {summary_path}: "
                         f"missing models {sorted(missing_models)}, metrics {sorted(missing_metrics)}.")
    rows = []
    for (model, metric), actual in checks.items():
        published = float(reference.at[model, metric])
        rows.append({
            "split": "val_model", "n": len(y), "model": model, "metric": metric,
            "published": published, "recomputed": actual, "difference": actual - published,
            "matches": np.isclose(actual, published, atol=0.00005, rtol=3 * np.finfo(np.float32).eps),
        })
    result = pd.DataFrame(rows)
    mismatches = result.loc[~result["matches"], ["model", "metric", "published", "recomputed"]]
    if not mismatches.empty:
        raise ValueError(f"val_model predictions disagree with {summary_path}:\n"
                         + mismatches.to_string(index=False))
    metrics_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(metrics_dir / "rq2_val_model_audit.csv", index=False)
    return result
