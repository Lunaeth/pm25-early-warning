"""Summarize frozen 2025 forecasts, episode matches and false alarms by subgroup.

Run from the repository with python src/rq3_stability.py. No model is fitted.
Pollution bins compare observed peaks with station-specific training-hour quantiles.
See docs/RQ3_METHODS.md for denominators and interpretation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

if __package__:
    from . import rq1_alerts, rq2_cqr
    from .rq3_figures import plot_results
else:
    import rq1_alerts
    import rq2_cqr
    from rq3_figures import plot_results

ROOT = Path(__file__).resolve().parents[1]
SEASONS = ["DJF", "MAM", "JJA", "SON"]
REGIMES = ["<=P90", "(P90,P95]", "(P95,P99]", ">P99"]
BUDGET = 0.20


def season(times):
    """Group December through February as DJF, followed by MAM, JJA and SON."""
    return pd.Categorical.from_codes((times.dt.month.to_numpy() % 12) // 3, SEASONS, ordered=True)


def label_groups(frame, meta, timestamp, peak):
    """Use station training percentiles to label observed forecast-window or episode peaks."""
    frame = frame.copy()
    frame["station_id"] = frame["station_id"].astype(str)
    if not frame["station_id"].isin(meta.index).all():
        raise ValueError("A station has no training thresholds.")
    frame["station"] = frame["station_id"]
    frame["season"] = season(frame[timestamp])
    # The hourly measurements (including episode peaks exported as doubles) were
    # recorded as float32. Compare with thresholds at that same precision as RQ1.
    values = frame[peak].to_numpy(dtype=np.float32)
    limits = meta.loc[frame["station_id"], ["threshold_p90", "train_p95_pm25", "train_p99_pm25"]]
    # The number of cutoffs strictly below the peak is its bin index (0 to 3).
    codes = (values[:, None] > limits.to_numpy(dtype=np.float32)).sum(axis=1)
    frame["regime"] = pd.Categorical.from_codes(codes, REGIMES, ordered=True)
    return frame


def partitions(frame, dimensions=("station", "season", "regime")):
    """Yield all rows first, then split the same population separately by each dimension."""
    yield "overall", "All", frame
    for dimension in dimensions:
        for group, rows in frame.groupby(dimension, observed=True, sort=True):
            yield dimension, str(group), rows


def forecast_metrics(pred, nominal_coverage):
    """Weight each eligible station-hour once when evaluating point errors and interval coverage."""
    points, intervals = [], []
    for dimension, group, rows in partitions(pred):
        keys = {"dimension": dimension, "group": group}
        target = rows[rq2_cqr.TARGET].to_numpy(dtype=float)
        for method, col in [("persistence", "pred_persistence"), ("lgbm_point", "pred_lgbm_point")]:
            error = rows[col].to_numpy(dtype=float) - target
            points.append(dict(**keys, method=method, n=len(rows), mae=np.abs(error).mean(),
                               rmse=np.sqrt(np.square(error).mean()), mean_error=error.mean()))
        scores = rq2_cqr.interval_summary(rows, "test_2025", nominal_coverage)
        intervals.extend({**keys, **row} for row in scores.drop(columns="split").to_dict("records"))
    return pd.DataFrame(points), pd.DataFrame(intervals)


def event_metrics(logs):
    """Compute recall over all episodes for each rule and lead time over detected episodes."""
    summaries = []
    for dimension, group, rows in partitions(logs):
        for rule, events in rows.groupby("rule", sort=True):
            n = len(events)
            detected = int(events["detected"].sum())
            advance = int(events["advance_detected"].sum())
            lead = events.loc[events["detected"], "lead_time_hours"]
            summaries.append(dict(dimension=dimension, group=group, rule=rule, target_budget=BUDGET,
                                  multiplier_k=events["multiplier_k"].iloc[0], total_episodes=n,
                                  detected_episodes=detected, advance_detected_episodes=advance,
                                  event_recall=detected / n, advance_recall=advance / n,
                                  mean_lead_time_hours=lead.mean(), median_lead_time_hours=lead.median()))
    return pd.DataFrame(summaries)


def false_alarm_metrics(pred, episodes, meta, multipliers, horizon):
    """Attribute each fixed-cooldown alarm to the station and season of its first origin."""
    thresholds = meta["threshold_p90"].to_dict()
    scored, rules = rq1_alerts.build_alert_score_columns(pred, thresholds)
    stations = rq1_alerts.precompute_station_structures(scored, episodes)
    if set(rules) != set(multipliers.index):
        raise ValueError("Prediction rules differ from the frozen validation rules.")
    records = []
    for sid, station in stations.items():
        hours = station["origin_hours"]
        # Find first episode ending at or after the first forecast hour. If it
        # starts after the last forecast hour, no episode intersects the window.
        ends, onsets = station["ep_ends"], station["ep_onsets"]
        i = ends.searchsorted(hours + 1, side="left")
        hit = np.zeros(len(hours), dtype=bool)
        candidate = i < len(ends)
        hit[candidate] = onsets[i[candidate]] <= hours[candidate] + horizon
        for rule in rules:
            false_hours = hours[(station["scores"][rule] >= float(multipliers[rule])) & ~hit]
            next_allowed = -np.inf
            for hour in false_hours:
                if hour >= next_allowed:
                    records.append((sid, rule, int(hour)))
                    next_allowed = hour + rq1_alerts.FALSE_ALARM_COOLDOWN_HOURS
    alarms = pd.DataFrame(records, columns=["station", "rule", "hour"])
    alarms["season"] = season(pd.Timestamp("2021-01-01") + pd.to_timedelta(alarms["hour"], unit="h"))
    rows = []
    for dimension, group, origins in partitions(pred, ("station", "season")):
        subset = alarms if dimension == "overall" else alarms[alarms[dimension] == group]
        counts = subset["rule"].value_counts()
        # Each eligible row contributes one station-hour of exposure, including across stations.
        eligible_days = len(origins) / 24.0
        for rule in rules:
            count = int(counts.get(rule, 0))
            rows.append(dict(dimension=dimension, group=group, rule=rule, target_budget=BUDGET,
                             multiplier_k=multipliers[rule], eligible_origins=len(origins),
                             eligible_station_days=eligible_days, merged_false_alarms=count,
                             false_alarms_per_station_day=count / eligible_days))
    return pd.DataFrame(rows)


def validate_inputs(pred, episodes, logs, meta, multipliers, config):
    """Check held-out forecast rows and require one matching log per episode and frozen rule."""
    stations = set(str(s) for s in config["station_selection"]["station_ids"])
    if set(meta.index) != stations or set(pred["station_id"]) != stations:
        raise ValueError("Station mismatch between config, metadata and test predictions.")
    quantiles = meta[["threshold_p90", "train_p95_pm25", "train_p99_pm25"]].to_numpy()
    if not np.isfinite(quantiles).all() or (np.diff(quantiles, axis=1) < 0).any():
        raise ValueError("Training quantiles are missing or unordered.")
    if pred.duplicated(["station_id", "timestamp"]).any():
        raise ValueError("Duplicate station and origin timestamp.")
    window = config["splits"]["test_2025"]
    if not pred["timestamp"].between(pd.Timestamp(window["start"]), pd.Timestamp(window["end"])).all():
        raise ValueError("Origin outside held-out test window.")
    horizon = config["project"]["forecast_horizon_hours"]
    minimum = config["target_and_events"]["min_valid_future_hours"]
    if not pred["valid_future_hours"].between(minimum, horizon).all():
        raise ValueError("Invalid future-hour count for a test origin.")
    for column in (rq2_cqr.TARGET, *rq2_cqr.POINTS, *rq2_cqr.RAW, *rq2_cqr.CALIBRATED):
        rq2_cqr.nonnegative_values(pred, column)
    for low, high in (rq2_cqr.RAW, rq2_cqr.CALIBRATED):
        if (pred[low] > pred[high]).any():
            raise ValueError("Reversed prediction interval.")
    ep = episodes.set_index("episode_id")
    keys = logs.set_index(["episode_id", "rule"]).index
    if not ep.index.is_unique or not keys.is_unique:
        raise ValueError("Duplicate episode or warning record.")
    expected = pd.MultiIndex.from_product([ep.index, multipliers.index], names=keys.names)
    if not keys.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected one warning record for each episode and frozen rule.")
    for col in ("station_id", "onset_time", "end_time", "peak_pm25", "duration_hours", "threshold_p90"):
        if not logs[col].eq(logs["episode_id"].map(ep[col])).all():
            raise ValueError(f"Episode mismatch for {col}.")
    if not logs["multiplier_k"].eq(logs["rule"].map(multipliers)).all():
        raise ValueError("Alert log multipliers differ from frozen val_alert settings.")
    lead = logs["lead_time_hours"]
    if not (logs["detected"].eq(lead.notna()).all()
            and lead.dropna().between(0, horizon).all()
            and logs["advance_detected"].eq(lead.ge(1)).all()):
        raise ValueError("Inconsistent event leads and detection flags.")


def reconcile(intervals, warnings, false_alarms, metrics_dir):
    """Require pooled results to reproduce the published RQ1 and RQ2 calculations."""
    reference = pd.read_csv(metrics_dir / "rq2_test_2025_intervals.csv").set_index("method")
    found = intervals[intervals.dimension == "overall"].set_index("method")
    cols = ["n", "lower_misses", "upper_misses", "coverage", "mean_width", "mean_interval_score"]
    np.testing.assert_allclose(found.loc[reference.index, cols], reference[cols], rtol=1e-10)
    reference = pd.read_csv(metrics_dir / "rq1_test_2025_budget_table.csv")
    reference = reference[reference.target_budget == BUDGET].set_index("rule")
    for table, exact, decimals in [
        (warnings, ["total_episodes", "detected_episodes"],
         {"event_recall": 4, "advance_recall": 4, "mean_lead_time_hours": 3, "median_lead_time_hours": 3}),
        (false_alarms, ["merged_false_alarms"], {"false_alarms_per_station_day": 4})
    ]:
        found = table[table.dimension == "overall"].set_index("rule").loc[reference.index]
        np.testing.assert_array_equal(found[exact], reference[exact])
        for column, places in decimals.items():
            np.testing.assert_allclose(found[column], reference[column], atol=0.5 * 10**-places + 1e-10, rtol=0)


def main():
    """Read the archived test results, reconcile pooled metrics, and export subgroup tables and figures."""
    config = yaml.safe_load((ROOT / "configs/experiment_config.yaml").read_text(encoding="utf-8"))
    paths = {k: ROOT / v for k, v in config["paths"].items()}
    predictions, metrics = paths["predictions_dir"], paths["metrics_dir"]
    pred = pd.read_parquet(predictions / "cqr_predictions_all_eval.parquet", filters=[("split", "==", "test_2025")])
    episodes = pd.read_parquet(predictions / "rq1_test_2025_episodes.parquet")
    logs = pd.read_parquet(predictions / "rq1_test_2025_alert_logs_budget020.parquet")
    meta = pd.read_csv(paths["processed_data_dir"] / "stations_metadata.csv", dtype={"station_id": str})
    meta = meta.set_index("station_id")
    locked = pd.read_csv(metrics / "rq1_val_alert_budget_table.csv")
    multipliers = locked[locked.target_budget == BUDGET].set_index("rule")["multiplier_k"]
    if not meta.index.is_unique or not multipliers.index.is_unique:
        raise ValueError("Duplicate station metadata or validation multiplier.")
    for frame in (pred, episodes, logs):
        frame["station_id"] = frame["station_id"].astype(str)
    validate_inputs(pred, episodes, logs, meta, multipliers, config)
    pred = label_groups(pred, meta, "timestamp", "y_true_peak6h")
    logs = label_groups(logs, meta, "onset_time", "peak_pm25")
    if (logs["regime"] == REGIMES[0]).any():
        raise ValueError("Episode peak at or below the RQ1 exceedance threshold.")
    points, intervals = forecast_metrics(pred, config["project"]["nominal_coverage"])
    warnings = event_metrics(logs)
    false_alarms = false_alarm_metrics(pred, episodes, meta, multipliers, config["project"]["forecast_horizon_hours"])
    reconcile(intervals, warnings, false_alarms, metrics)
    for name, table in [("points", points), ("intervals", intervals),
                        ("episodes", warnings), ("false_alarms", false_alarms)]:
        table.to_csv(metrics / f"rq3_test_2025_{name}.csv", index=False)
    plot_results(points, intervals, warnings, meta, paths["processed_data_dir"], paths["figures_dir"])
    print(f"RQ3 verified {len(pred):,} eligible origins, {len(episodes):,} episodes and "
          f"{len(meta)} stations against the pooled RQ1/RQ2 handoffs.")


if __name__ == "__main__":
    main()
