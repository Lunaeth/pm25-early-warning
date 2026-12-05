"""RQ1: Pollution episode detection, alert merging, and matched false-alarm evaluation.

Owner: Andrew Yin
Research Question (RQ1):
    At comparable false-alarm budgets, do interval-informed alerts detect more
    pollution episodes or provide earlier warnings than point-based alerts?

Pipeline Overview (step by step):
    1. Load station thresholds (2021-2023 training 90th percentile), clean hourly
       PM2.5 series, and standardized predictions (automatically supporting calibrated
       bounds cal_q05/cal_q95 when the RQ2 prediction table is supplied).
    2. Group consecutive hourly exceedances (PM2.5 > station threshold_p90) into
       discrete ground-truth pollution episodes per station.
    3. Define point-based and interval-informed alert rules using a threshold
       multiplier k relative to each station's training p90 threshold:
         - persistence              : pred_persistence >= k * threshold_p90
         - lgbm_point               : pred_lgbm_point  >= k * threshold_p90
         - lgbm_upper_uncal           : pred_lgbm_q95    >= k * threshold_p90
         - lgbm_hybrid_uncal          : 0.5 * (pred_lgbm_point + pred_lgbm_q95) >= k * threshold_p90
       (Plus calibrated versions automatically when cal_q95 is present in the input file.)
    4. Match alerts issued at origin t (covering [t+1, t+6]) to ground-truth episodes,
       merge repeated alerts for the same episode and repeated false alarms within a
       6-hour cooldown window, and compute:
         - Event Recall (overall and strictly advance >= 1h before onset)
         - False Alarms per Station-Day
         - Warning Lead Time before Event Onset (mean & median hours)
    5. Sweep multipliers k strictly on val_alert (Sep-Dec 2024) to lock the best k*
       for each target false-alarm budget (0.05, 0.10, 0.20, 0.30, 0.50 FA/station-day).
    6. By default, evaluate ONLY on val_alert (keeping test_2025 strictly locked).
       Once calibrated intervals are ready in Stage 3, pass `--run-test` to evaluate
       the frozen val_alert thresholds once on test_2025 and export alert logs for RQ3.

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


# Target false-alarm budgets (merged false alarms per station-day) tuned on val_alert
TARGET_BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50]

# Grid of threshold multipliers k applied to each station's training-period p90 threshold
MULTIPLIER_GRID = np.round(np.arange(0.50, 2.51, 0.02), 2)

# Fixed cooldown window (hours) for merging repeated false alarms (matches 6h forecast horizon)
FALSE_ALARM_COOLDOWN_HOURS = 6


def load_config(config_path: Path) -> dict:
    """Load the shared YAML experiment configuration file."""
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def extract_pollution_episodes(
    hourly_df: pd.DataFrame,
    thresholds: Dict[str, float],
    split_start: pd.Timestamp,
    split_end: pd.Timestamp,
    horizon_hours: int = 6,
) -> pd.DataFrame:
    """Group consecutive exceedance hours (PM2.5 > station p90) into discrete episodes.

    How an episode is defined:
        - At station s, an hour is an exceedance hour if is_valid == True and
          pm25 > threshold_p90[s].
        - Consecutive exceedance hours (1-hour spacing) belong to the same episode.
        - We keep episodes whose onset falls in [split_start + 1h, split_end + horizon_hours],
          so every ground-truth episode had at least one forecast origin inside this split.
    """
    window_start = split_start + pd.Timedelta(hours=1)
    window_end = split_end + pd.Timedelta(hours=horizon_hours)

    # Read slightly beyond window_end so an episode starting before window_end gets its true end_time
    read_end = window_end + pd.Timedelta(hours=48)
    sub = hourly_df[
        (hourly_df["timestamp"] >= window_start) & (hourly_df["timestamp"] <= read_end)
    ].copy()

    episode_rows: List[dict] = []
    episode_counter = 0

    for station_id, grp in sub.groupby("station_id", sort=True):
        sid = str(station_id)
        thresh = thresholds[sid]

        grp = grp.sort_values("timestamp")
        exceed_df = grp[grp["is_valid"] & (grp["pm25"] > thresh)].copy()
        if exceed_df.empty:
            continue

        # Start a new episode whenever the gap from the previous exceedance hour is > 1 hour
        time_diff_hours = exceed_df["timestamp"].diff().dt.total_seconds() / 3600.0
        new_ep_flag = time_diff_hours.isna() | (time_diff_hours > 1.0)
        exceed_df["local_ep_id"] = new_ep_flag.cumsum()

        for _, ep_grp in exceed_df.groupby("local_ep_id"):
            onset_time = ep_grp["timestamp"].iloc[0]
            end_time = ep_grp["timestamp"].iloc[-1]

            # Keep only episodes whose onset lies inside this split's forecastable horizon
            if onset_time < window_start or onset_time > window_end:
                continue

            episode_counter += 1
            episode_rows.append(
                {
                    "episode_id": episode_counter,
                    "station_id": sid,
                    "onset_time": onset_time,
                    "end_time": end_time,
                    "duration_hours": int(len(ep_grp)),
                    "peak_pm25": float(ep_grp["pm25"].max()),
                    "threshold_p90": float(thresh),
                }
            )

    episodes_df = pd.DataFrame(episode_rows)
    if episodes_df.empty:
        return pd.DataFrame(
            columns=[
                "episode_id",
                "station_id",
                "onset_time",
                "end_time",
                "duration_hours",
                "peak_pm25",
                "threshold_p90",
            ]
        )
    return episodes_df.sort_values(["station_id", "onset_time"]).reset_index(drop=True)


def build_alert_score_columns(pred_df: pd.DataFrame, thresholds: Dict[str, float]) -> Tuple[pd.DataFrame, List[str]]:
    """Compute normalized alert scores (forecast / station_threshold_p90) for each rule.

    Expressing each rule as a ratio to the station's training p90 threshold lets a
    single multiplier k apply consistently across all 20 stations:
        alert_triggered <=> score >= k
    """
    df = pred_df.copy()
    df["station_id"] = df["station_id"].astype(str)
    df["threshold_p90"] = df["station_id"].map(thresholds).astype(np.float32)

    rule_names: List[str] = []

    # 1. Persistence baseline alert rule
    df["score_persistence"] = df["pred_persistence"] / df["threshold_p90"]
    rule_names.append("persistence")

    # 2. Point-based LightGBM alert rule
    df["score_lgbm_point"] = df["pred_lgbm_point"] / df["threshold_p90"]
    rule_names.append("lgbm_point")

    # 3. Uncalibrated interval-informed alert rules (upper bound & point+upper hybrid)
    df["score_lgbm_upper_uncal"] = df["pred_lgbm_q95"] / df["threshold_p90"]
    rule_names.append("lgbm_upper_uncal")

    df["score_lgbm_hybrid_uncal"] = (
        0.5 * (df["pred_lgbm_point"] + df["pred_lgbm_q95"]) / df["threshold_p90"]
    )
    rule_names.append("lgbm_hybrid_uncal")

    # 4. Calibrated interval-informed alert rules (auto-enabled once RQ2 adds cal_q95)
    if "cal_q95" in df.columns:
        df["score_lgbm_upper_cal"] = df["cal_q95"] / df["threshold_p90"]
        rule_names.append("lgbm_upper_cal")

        df["score_lgbm_hybrid_cal"] = (
            0.5 * (df["pred_lgbm_point"] + df["cal_q95"]) / df["threshold_p90"]
        )
        rule_names.append("lgbm_hybrid_cal")

    return df, rule_names


def precompute_station_structures(
    split_df: pd.DataFrame,
    episodes_df: pd.DataFrame,
) -> Dict[str, dict]:
    """Convert timestamps to integer hours per station for fast, exact episode matching."""
    epoch = pd.Timestamp("2021-01-01 00:00:00")
    station_data: Dict[str, dict] = {}

    for station_id, grp in split_df.groupby("station_id", sort=True):
        sid = str(station_id)
        grp = grp.sort_values("timestamp")
        origin_hours = ((grp["timestamp"] - epoch).dt.total_seconds() // 3600).to_numpy(dtype=np.int64)

        ep_sub = episodes_df[episodes_df["station_id"] == sid].sort_values("onset_time")
        if ep_sub.empty:
            ep_ids = np.array([], dtype=np.int64)
            ep_onsets = np.array([], dtype=np.int64)
            ep_ends = np.array([], dtype=np.int64)
        else:
            ep_ids = ep_sub["episode_id"].to_numpy(dtype=np.int64)
            ep_onsets = ((ep_sub["onset_time"] - epoch).dt.total_seconds() // 3600).to_numpy(dtype=np.int64)
            ep_ends = ((ep_sub["end_time"] - epoch).dt.total_seconds() // 3600).to_numpy(dtype=np.int64)

        scores = {
            col.replace("score_", ""): grp[col].to_numpy(dtype=np.float32)
            for col in grp.columns
            if col.startswith("score_")
        }

        station_data[sid] = {
            "origin_hours": origin_hours,
            "ep_ids": ep_ids,
            "ep_onsets": ep_onsets,
            "ep_ends": ep_ends,
            "scores": scores,
        }

    return station_data


def count_merged_false_alarms(false_alarm_origins: List[int], cooldown_hours: int) -> int:
    """Merge repeated false-alarm hours using a fixed cooldown window.

    Why fixed cooldown instead of consecutive-gap chaining:
        If a very loose threshold triggers alerts every hour, chaining adjacent gaps
        (diff <= 6h) fuses days of non-stop false alarms into a single merged alarm,
        causing the false-alarm rate to drop artificially at loose thresholds.
        With a fixed cooldown of `cooldown_hours` (6h), an alarm at hour t suppresses
        duplicates during [t, t + 5], and the next false alert at or after t + 6 starts
        a new false alarm. Continuous 24h alarming therefore counts honestly as 4/day.
    """
    if not false_alarm_origins:
        return 0

    merged_count = 0
    next_allowed_t = -1
    for t in false_alarm_origins:
        if t >= next_allowed_t:
            merged_count += 1
            next_allowed_t = t + cooldown_hours
    return merged_count


def evaluate_alert_rule(
    station_data: Dict[str, dict],
    rule_name: str,
    multiplier_k: float,
    total_station_days: float,
    horizon_hours: int = 6,
    cooldown_hours: int = FALSE_ALARM_COOLDOWN_HOURS,
    return_episode_logs: bool = False,
) -> Tuple[dict, List[dict]]:
    """Evaluate one (rule, multiplier k) pair with episode matching and alert merging.

    Matching and merging rules:
        - An alert issued at origin t warns about hours [t+1, t+horizon_hours].
        - It matches an episode [onset, end] if [t+1, t+horizon_hours] overlaps [onset, end].
        - Repeated alerts hitting the SAME episode are merged into one detection,
          using the earliest matching alert to calculate warning lead time:
              lead_time = max(0, onset - earliest_alert_t).
        - An alert matching NO episode is a false-alarm hour. Repeated false-alarm hours
          within a fixed `cooldown_hours` window are merged into one discrete false alarm.
    """
    total_episodes = 0
    detected_episodes = 0
    advance_detected_episodes = 0  # Strictly detected >= 1h before episode onset
    lead_times_all_detected: List[int] = []
    lead_times_advance_only: List[int] = []

    raw_alert_hours = 0
    raw_false_alarm_hours = 0
    merged_false_alarms = 0

    episode_logs: List[dict] = []

    for sid, sdata in station_data.items():
        origins = sdata["origin_hours"]
        ep_ids = sdata["ep_ids"]
        ep_onsets = sdata["ep_onsets"]
        ep_ends = sdata["ep_ends"]
        scores = sdata["scores"][rule_name]

        num_ep = len(ep_ids)
        total_episodes += num_ep

        alert_mask = scores >= multiplier_k
        alert_origins = origins[alert_mask]
        raw_alert_hours += int(len(alert_origins))

        # Track whether each episode was detected and its earliest matching alert hour
        ep_first_alert = np.full(num_ep, -1, dtype=np.int64)
        ep_alert_count = np.zeros(num_ep, dtype=np.int32)

        false_alarm_origins: List[int] = []

        for t in alert_origins:
            win_start = t + 1
            win_end = t + horizon_hours

            if num_ep == 0:
                false_alarm_origins.append(int(t))
                continue

            # Overlap test between forecast window [t+1, t+6] and episode [onset, end]
            hits = (win_start <= ep_ends) & (win_end >= ep_onsets)
            if np.any(hits):
                hit_indices = np.where(hits)[0]
                for idx in hit_indices:
                    ep_alert_count[idx] += 1
                    if ep_first_alert[idx] == -1 or t < ep_first_alert[idx]:
                        ep_first_alert[idx] = t
            else:
                false_alarm_origins.append(int(t))

        # Summarize episode detection & lead times for this station
        for idx in range(num_ep):
            first_t = int(ep_first_alert[idx])
            was_detected = first_t != -1
            if was_detected:
                detected_episodes += 1
                raw_lead = int(ep_onsets[idx] - first_t)
                lead_clamped = max(0, raw_lead)
                lead_times_all_detected.append(lead_clamped)
                if raw_lead >= 1:
                    advance_detected_episodes += 1
                    lead_times_advance_only.append(raw_lead)
            else:
                lead_clamped = -1

            if return_episode_logs:
                episode_logs.append(
                    {
                        "episode_id": int(ep_ids[idx]),
                        "station_id": sid,
                        "rule": rule_name,
                        "multiplier_k": float(multiplier_k),
                        "detected": bool(was_detected),
                        "advance_detected": bool(was_detected and (ep_onsets[idx] - first_t) >= 1),
                        "lead_time_hours": lead_clamped if was_detected else np.nan,
                        "merged_alert_count": int(ep_alert_count[idx]),
                    }
                )

        # Merge repeated false-alarm hours using a fixed cooldown window (no infinite chaining)
        raw_false_alarm_hours += len(false_alarm_origins)
        merged_false_alarms += count_merged_false_alarms(false_alarm_origins, cooldown_hours)

    event_recall = detected_episodes / max(total_episodes, 1)
    advance_recall = advance_detected_episodes / max(total_episodes, 1)
    fa_per_station_day = merged_false_alarms / max(total_station_days, 1e-9)

    mean_lead_all = float(np.mean(lead_times_all_detected)) if lead_times_all_detected else np.nan
    median_lead_all = float(np.median(lead_times_all_detected)) if lead_times_all_detected else np.nan
    mean_lead_adv = float(np.mean(lead_times_advance_only)) if lead_times_advance_only else np.nan

    metrics = {
        "rule": rule_name,
        "multiplier_k": float(multiplier_k),
        "total_episodes": int(total_episodes),
        "detected_episodes": int(detected_episodes),
        "advance_detected_episodes": int(advance_detected_episodes),
        "event_recall": round(event_recall, 4),
        "advance_recall": round(advance_recall, 4),
        "merged_false_alarms": int(merged_false_alarms),
        "raw_false_alarm_hours": int(raw_false_alarm_hours),
        "raw_alert_hours": int(raw_alert_hours),
        "station_days": round(total_station_days, 2),
        "false_alarms_per_station_day": round(fa_per_station_day, 4),
        "mean_lead_time_hours": round(mean_lead_all, 3) if not np.isnan(mean_lead_all) else np.nan,
        "median_lead_time_hours": round(median_lead_all, 3) if not np.isnan(median_lead_all) else np.nan,
        "mean_advance_lead_hours": round(mean_lead_adv, 3) if not np.isnan(mean_lead_adv) else np.nan,
    }
    return metrics, episode_logs


def select_multiplier_for_budget(
    rule_sweep_df: pd.DataFrame,
    target_budget: float,
) -> pd.Series:
    """Choose multiplier k* on val_alert that maximizes recall within target false-alarm budget.

    If no grid point stays at or below target_budget, pick the grid point with the
    lowest false alarms per station-day.
    """
    within_budget = rule_sweep_df[rule_sweep_df["false_alarms_per_station_day"] <= target_budget]
    if not within_budget.empty:
        # Among feasible choices, prefer higher recall, then higher advance recall, then longer mean lead.
        # If all three tie, use the most of the remaining false-alarm budget.
        ranked = within_budget.sort_values(
            by=["event_recall", "advance_recall", "mean_lead_time_hours", "false_alarms_per_station_day"],
            ascending=[False, False, False, False],
        )
        return ranked.iloc[0]

    # Fallback if even the strictest multiplier exceeds the target budget
    return rule_sweep_df.sort_values("false_alarms_per_station_day", ascending=True).iloc[0]


def plot_rq1_tradeoff(
    sweep_df: pd.DataFrame,
    budget_df: pd.DataFrame,
    split_label: str,
    out_path: Path,
) -> None:
    """Create a clean two-panel RQ1 figure: Event Recall vs. FA/Station-Day & Lead Time."""
    style_map = {
        "persistence": ("Persistence Baseline", "#64748B", "--", "s"),
        "lgbm_point": ("LightGBM Point", "#003C71", "-", "o"),
        "lgbm_upper_uncal": ("LightGBM 95% Upper (Uncal.)", "#E75D2A", "-.", "^"),
        "lgbm_hybrid_uncal": ("LightGBM Point+Upper Hybrid (Uncal.)", "#0077CA", ":", "D"),
        "lgbm_upper_cal": ("LightGBM 95% Upper (CQR Cal.)", "#0D9488", "-", "^"),
        "lgbm_hybrid_cal": ("LightGBM Point+Upper Hybrid (CQR Cal.)", "#7C3AED", "-", "D"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)

    # Panel A: Full trade-off curve (ordered from strictest to loosest multiplier k)
    ax0 = axes[0]
    for rule_name, grp in sweep_df.groupby("rule", sort=False):
        label, colour, linestyle, marker = style_map.get(
            rule_name, (rule_name, "#333333", "-", "o")
        )
        grp_sorted = grp.sort_values("multiplier_k", ascending=False)
        ax0.plot(
            grp_sorted["false_alarms_per_station_day"],
            grp_sorted["event_recall"],
            label=label,
            color=colour,
            linestyle=linestyle,
            linewidth=2.0,
        )

    for b in TARGET_BUDGETS:
        ax0.axvline(b, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=0)

    ax0.set_xlim(0.0, 0.65)
    ax0.set_ylim(0.0, 1.02)
    ax0.set_xlabel("False Alarms per Station-Day (Merged)", fontsize=10.5)
    ax0.set_ylabel("Pollution Event Recall", fontsize=10.5)
    ax0.set_title(f"(a) Event Recall vs. False-Alarm Budget ({split_label})", fontsize=11, fontweight="bold")
    ax0.grid(True, alpha=0.25)
    ax0.legend(fontsize=8.5, loc="lower right", frameon=True)

    # Panel B: Mean Warning Lead Time across matched budgets
    ax1 = axes[1]
    for rule_name, grp in budget_df.groupby("rule", sort=False):
        label, colour, linestyle, marker = style_map.get(
            rule_name, (rule_name, "#333333", "-", "o")
        )
        grp_sorted = grp.sort_values("target_budget")
        ax1.plot(
            grp_sorted["target_budget"],
            grp_sorted["mean_lead_time_hours"],
            label=label,
            color=colour,
            linestyle=linestyle,
            marker=marker,
            linewidth=2.0,
            markersize=6,
        )

    ax1.set_xticks(TARGET_BUDGETS)
    ax1.set_xlabel("Target False-Alarm Budget (FA / Station-Day)", fontsize=10.5)
    ax1.set_ylabel("Mean Warning Lead Time Before Onset (Hours)", fontsize=10.5)
    ax1.set_title(f"(b) Warning Lead Time at Matched Budgets ({split_label})", fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments."""
    parser = argparse.ArgumentParser(
        description="RQ1: Tune alert rules on val_alert and optionally evaluate on test_2025."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to experiment_config.yaml.",
    )
    parser.add_argument(
        "--predictions-file",
        type=str,
        default="outputs/predictions/base_predictions_all_eval.parquet",
        help="Path to standardized predictions parquet (base or CQR-calibrated).",
    )
    parser.add_argument(
        "--run-test",
        action="store_true",
        help="Unlock and evaluate frozen val_alert alert thresholds on test_2025 (use in Stage 3).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for RQ1 alert-rule tuning on val_alert and optional test_2025 evaluation."""
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    config = load_config(config_path)

    horizon_hours = int(config["project"]["forecast_horizon_hours"])
    processed_dir = repo_root / config["paths"]["processed_data_dir"]
    metrics_dir = repo_root / config["paths"]["metrics_dir"]
    figures_dir = repo_root / config["paths"]["figures_dir"]
    predictions_dir = repo_root / config["paths"]["predictions_dir"]

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    pred_path = Path(args.predictions_file)
    if not pred_path.is_absolute():
        pred_path = repo_root / pred_path
    if not pred_path.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {pred_path}\n"
            "Run `python src/base_modelling.py` (or RQ2 calibration) first."
        )

    # ------------------------------------------------------------------
    # 1. Load station thresholds, clean hourly PM2.5, and predictions
    # ------------------------------------------------------------------
    print(f"[1/5] Loading thresholds, hourly PM2.5, and predictions from:\n      {pred_path}")
    station_meta = pd.read_csv(processed_dir / "stations_metadata.csv")
    station_meta["station_id"] = station_meta["station_id"].astype(str)
    thresholds = dict(zip(station_meta["station_id"], station_meta["threshold_p90"]))

    hourly_df = pd.read_parquet(processed_dir / "hourly_pm25_20stations.parquet")
    hourly_df["station_id"] = hourly_df["station_id"].astype(str)

    pred_df = pd.read_parquet(pred_path)
    pred_df, rule_names = build_alert_score_columns(pred_df, thresholds)
    has_calibrated = "cal_q95" in pred_df.columns
    print(f"      Alert rules detected ({len(rule_names)}): {rule_names}")
    print(f"      Calibrated bounds (cal_q95) available: {has_calibrated}")

    # ------------------------------------------------------------------
    # 2. Extract ground-truth pollution episodes on val_alert
    # ------------------------------------------------------------------
    val_alert_df = pred_df[pred_df["split"] == "val_alert"].copy()
    val_start = pd.Timestamp(config["splits"]["val_alert"]["start"])
    val_end = pd.Timestamp(config["splits"]["val_alert"]["end"])
    val_station_days = len(val_alert_df) / 24.0

    print("\n[2/5] Extracting ground-truth pollution episodes on val_alert (Sep-Dec 2024)...")
    val_episodes = extract_pollution_episodes(
        hourly_df=hourly_df,
        thresholds=thresholds,
        split_start=val_start,
        split_end=val_end,
        horizon_hours=horizon_hours,
    )
    print(
        f"      val_alert episodes: {len(val_episodes):,} across {val_episodes['station_id'].nunique()} stations "
        f"(median duration={val_episodes['duration_hours'].median():.1f}h, "
        f"mean duration={val_episodes['duration_hours'].mean():.2f}h, "
        f"station-days={val_station_days:.1f})"
    )

    val_station_data = precompute_station_structures(val_alert_df, val_episodes)

    # ------------------------------------------------------------------
    # 3. Sweep threshold multipliers on val_alert to match false-alarm budgets
    # ------------------------------------------------------------------
    print("\n[3/5] Sweeping threshold multipliers on val_alert to build trade-off curves...")
    sweep_rows: List[dict] = []
    for rule_name in rule_names:
        for k in MULTIPLIER_GRID:
            metrics, _ = evaluate_alert_rule(
                station_data=val_station_data,
                rule_name=rule_name,
                multiplier_k=float(k),
                total_station_days=val_station_days,
                horizon_hours=horizon_hours,
            )
            sweep_rows.append(metrics)

    val_sweep_df = pd.DataFrame(sweep_rows)
    val_sweep_csv = metrics_dir / "rq1_val_alert_sweep.csv"
    val_sweep_df.to_csv(val_sweep_csv, index=False)

    # Lock the best multiplier k* for each (rule, target_budget) pair on val_alert
    locked_budget_rows: List[dict] = []
    locked_multipliers: Dict[Tuple[str, float], float] = {}

    for target_budget in TARGET_BUDGETS:
        for rule_name in rule_names:
            sub = val_sweep_df[val_sweep_df["rule"] == rule_name]
            chosen = select_multiplier_for_budget(sub, target_budget)
            row_dict = chosen.to_dict()
            row_dict["target_budget"] = target_budget
            locked_budget_rows.append(row_dict)
            locked_multipliers[(rule_name, target_budget)] = float(chosen["multiplier_k"])

    val_budget_df = pd.DataFrame(locked_budget_rows)
    col_order = [
        "target_budget",
        "rule",
        "multiplier_k",
        "false_alarms_per_station_day",
        "event_recall",
        "advance_recall",
        "mean_lead_time_hours",
        "median_lead_time_hours",
        "mean_advance_lead_hours",
        "detected_episodes",
        "total_episodes",
        "merged_false_alarms",
    ]
    val_budget_df = val_budget_df[col_order]
    val_budget_csv = metrics_dir / "rq1_val_alert_budget_table.csv"
    val_budget_df.to_csv(val_budget_csv, index=False)

    val_fig_path = figures_dir / "rq1_tradeoff_val_alert.png"
    plot_rq1_tradeoff(val_sweep_df, val_budget_df, "val_alert: Sep-Dec 2024", val_fig_path)

    print("\n=== RQ1 Matched-Budget Summary on val_alert (Sep-Dec 2024) ===")
    print(
        val_budget_df[
            [
                "target_budget",
                "rule",
                "multiplier_k",
                "false_alarms_per_station_day",
                "event_recall",
                "advance_recall",
                "mean_lead_time_hours",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved val_alert outputs:\n  - {val_sweep_csv}\n  - {val_budget_csv}\n  - {val_fig_path}")

    # ------------------------------------------------------------------
    # 4. Stop here unless --run-test is explicitly passed (protect test_2025!)
    # ------------------------------------------------------------------
    if not args.run_test:
        print(
            "\n[4/5] Skipping test_2025 evaluation (--run-test not set).\n"
            "      test_2025 remains locked until calibrated bounds from RQ2 are plugged in."
        )
        return

    # ------------------------------------------------------------------
    # 5. Evaluate FROZEN val_alert multipliers once on test_2025 + export logs for RQ3
    # ------------------------------------------------------------------
    print("\n[4/5] Evaluating FROZEN val_alert multipliers on held-out test_2025...")
    test_df = pred_df[pred_df["split"] == "test_2025"].copy()
    test_start = pd.Timestamp(config["splits"]["test_2025"]["start"])
    test_end = pd.Timestamp(config["splits"]["test_2025"]["end"])
    test_station_days = len(test_df) / 24.0

    test_episodes = extract_pollution_episodes(
        hourly_df=hourly_df,
        thresholds=thresholds,
        split_start=test_start,
        split_end=test_end,
        horizon_hours=horizon_hours,
    )
    print(
        f"      test_2025 episodes: {len(test_episodes):,} across {test_episodes['station_id'].nunique()} stations "
        f"(station-days={test_station_days:.1f})"
    )

    test_station_data = precompute_station_structures(test_df, test_episodes)

    # Also compute full test_2025 curve for plotting (strictly descriptive; operating points are frozen!)
    test_sweep_rows = []
    for rule_name in rule_names:
        for k in MULTIPLIER_GRID:
            m, _ = evaluate_alert_rule(
                station_data=test_station_data,
                rule_name=rule_name,
                multiplier_k=float(k),
                total_station_days=test_station_days,
                horizon_hours=horizon_hours,
            )
            test_sweep_rows.append(m)
    test_sweep_df = pd.DataFrame(test_sweep_rows)
    test_sweep_df.to_csv(metrics_dir / "rq1_test_2025_sweep.csv", index=False)

    test_budget_rows: List[dict] = []
    all_episode_logs: List[dict] = []

    for target_budget in TARGET_BUDGETS:
        for rule_name in rule_names:
            frozen_k = locked_multipliers[(rule_name, target_budget)]
            # Export detailed per-episode detection logs at the primary operational budget (0.20 FA/day)
            collect_logs = abs(target_budget - 0.20) < 1e-9
            metrics, ep_logs = evaluate_alert_rule(
                station_data=test_station_data,
                rule_name=rule_name,
                multiplier_k=frozen_k,
                total_station_days=test_station_days,
                horizon_hours=horizon_hours,
                return_episode_logs=collect_logs,
            )
            metrics["target_budget"] = target_budget
            test_budget_rows.append(metrics)
            if collect_logs:
                all_episode_logs.extend(ep_logs)

    test_budget_df = pd.DataFrame(test_budget_rows)[col_order]
    test_budget_csv = metrics_dir / "rq1_test_2025_budget_table.csv"
    test_budget_df.to_csv(test_budget_csv, index=False)

    test_fig_path = figures_dir / "rq1_tradeoff_test_2025.png"
    plot_rq1_tradeoff(test_sweep_df, test_budget_df, "test_2025: Held-Out Year", test_fig_path)

    # Save episode ground truth & alert logs for Qingyuan (RQ3 stability & Dashboard)
    print("\n[5/5] Exporting test_2025 pollution episodes and alert logs for RQ3 & Dashboard...")
    episodes_out = predictions_dir / "rq1_test_2025_episodes.parquet"
    test_episodes.to_parquet(episodes_out, index=False)

    logs_df = pd.DataFrame(all_episode_logs)
    logs_df = logs_df.merge(
        test_episodes[["episode_id", "onset_time", "end_time", "duration_hours", "peak_pm25", "threshold_p90"]],
        on="episode_id",
        how="left",
    )
    logs_out = predictions_dir / "rq1_test_2025_alert_logs_budget020.parquet"
    logs_df.to_parquet(logs_out, index=False)

    print("\n=== RQ1 Held-Out Test Summary on test_2025 (Frozen val_alert Multipliers) ===")
    print(
        test_budget_df[
            [
                "target_budget",
                "rule",
                "multiplier_k",
                "false_alarms_per_station_day",
                "event_recall",
                "advance_recall",
                "mean_lead_time_hours",
            ]
        ].to_string(index=False)
    )
    print(
        f"\nSaved test_2025 outputs:\n  - {test_budget_csv}\n  - {test_fig_path}\n"
        f"  - {episodes_out}\n  - {logs_out}"
    )


if __name__ == "__main__":
    main()
