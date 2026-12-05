"""Replay the locked 2025 forecasts. Launch with streamlit run src/dashboard.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

if __package__:
    from .rq1_alerts import build_alert_score_columns
else:
    from rq1_alerts import build_alert_score_columns


ROOT = Path(__file__).resolve().parents[1]
RULES = {
    "lgbm_hybrid_cal": "Hybrid · point and CQR upper",
    "lgbm_upper_cal": "CQR upper bound",
    "lgbm_point": "LightGBM point",
    "persistence": "Persistence",
}
RATIO_DEFINITION = {
    "lgbm_hybrid_cal": "mean of the point forecast and CQR upper bound",
    "lgbm_upper_cal": "CQR upper bound",
    "lgbm_point": "LightGBM point forecast",
    "persistence": "persistence forecast",
}
HORIZON = pd.Timedelta(hours=6)
HOUR = pd.Timedelta(hours=1)
PRED = "pred_lgbm_point"


# Display names from https://explore.openaq.org/locations/{station_id}, with the
# state or province from the station coordinates. Keep the archive IDs for joins.
STATION_LOCATIONS = {
    "834": "Jenison, MI",
    "868": "Allen Park, MI",
    "907": "Port Huron, MI",
    "1006": "Painesville, OH",
    "1102": "Houghton Lake, MI",
    "1106": "Holland, MI",
    "1147": "Kalamazoo, MI",
    "1226": "Grand Rapids - Monro, MI",
    "1345": "Bay City, MI",
    "1535": "London, ON",
    "1788": "St Theodosius, OH",
    "2026": "Flint, MI",
    "2143": "Detroit-Southwest, MI",
    "2162": "Erie, OH",
    "2194": "Eliza Howell - Near, MI",
    "7000": "Detroit-Trinity, MI",
    "7001": "Detroit-DP4th, MI",
    "7003": "Lansing, MI",
    "7004": "Detroit-NMH48217, MI",
    "8817": "Sarnia, ON",
}


def station_label(station_id: str) -> str:
    """Show the monitoring site and archive ID together, including for new stations."""
    place = STATION_LOCATIONS.get(station_id)
    return f"{place} (#{station_id})" if place else f"Station {station_id}"


@st.cache_resource(show_spinner="Opening the 2025 replay…")
def load_replay():
    """Keep source rows read-only across Streamlit reruns."""
    predictions_dir = ROOT / "outputs/predictions"
    stations = pd.read_csv(ROOT / "data/processed/stations_metadata.csv",
                           dtype={"station_id": str}).set_index("station_id", verify_integrity=True)
    predictions = pd.read_parquet(predictions_dir / "cqr_predictions_all_eval.parquet",
                                  filters=[("split", "=", "test_2025")])
    scored, _ = build_alert_score_columns(predictions, stations["threshold_p90"].to_dict())
    if scored["threshold_p90"].isna().any() or (scored["threshold_p90"] <= 0).any():
        raise ValueError("Every forecast needs a positive station threshold.")
    scored = scored.set_index(["station_id", "timestamp"], verify_integrity=True).sort_index()
    episodes = pd.read_parquet(predictions_dir / "rq1_test_2025_episodes.parquet")
    episodes["station_id"] = episodes["station_id"].astype(str)
    episodes = episodes.set_index("episode_id", verify_integrity=True)
    logs = pd.read_parquet(predictions_dir / "rq1_test_2025_alert_logs_budget020.parquet")
    logs = logs.set_index(["episode_id", "rule"], verify_integrity=True)
    frozen = pd.read_csv(ROOT / "outputs/metrics/rq1_val_alert_budget_table.csv")
    factors = frozen.loc[frozen["target_budget"] == 0.20].set_index("rule", verify_integrity=True)["multiplier_k"]
    return scored, stations, episodes, logs, factors


def rank_stations(scored, stations, origin, rule, factor):
    """Rank only available forecasts at the replay hour. Missing stations stay visible."""
    cols = [PRED, "cal_q05", "cal_q95", f"score_{rule}"]
    at_origin = scored.loc[scored.index.get_level_values("timestamp") == origin, cols].droplevel("timestamp")
    ranking = stations[["threshold_p90"]].join(at_origin).rename(columns={f"score_{rule}": "score"})
    # rq1_alerts evaluates float32 scores against frozen k. Recreate its raw trigger
    # at each forecast origin, before retrospective episode matching and merging.
    ranking["score"] = ranking["score"].astype(np.float32)
    ranking["issued"] = ranking["score"] >= factor
    return ranking.sort_values("score", ascending=False, kind="stable", na_position="last")


def make_history(scored, station, origin):
    """Build a 48-hour view ending at the replay clock, masking any peak still in the future."""
    # Forecasts at time t refer to the peak across t+1,...,t+6. A realised
    # six-hour target is exposed only when its complete window has elapsed.
    grid = pd.date_range(origin - 47 * HOUR, origin, freq="h")
    history = scored.loc[station].reindex(grid)[[PRED, "cal_q05", "cal_q95", "y_true_peak6h"]].copy()
    history.loc[history.index + HORIZON > origin, "y_true_peak6h"] = np.nan
    return history


def trend_figure(history, threshold):
    """Plot forecasts and verified peaks, with gaps wherever archived forecasts are missing."""
    fig = go.Figure()
    # Draw each uninterrupted CQR interval as its own closed polygon. This
    # prevents a filled band from bridging hours absent in the archived data.
    complete = history[["cal_q05", "cal_q95"]].notna().all(axis=1)
    for i, (_, block) in enumerate(history[complete].groupby((~complete).cumsum()[complete])):
        x = block.index.to_list()
        fig.add_scatter(x=x + x[::-1], y=block["cal_q95"].tolist() + block["cal_q05"].tolist()[::-1],
                        mode="lines", fill="toself", fillcolor="rgba(39,151,146,0.19)",
                        line=dict(width=0), name="90% CQR interval", legendgroup="interval",
                        showlegend=i == 0, hoverinfo="skip")
    for col, label, color, dash in [
        (PRED, "Predicted peak", "#07746f", "solid"),
        ("y_true_peak6h", "Verified peak", "#536584", "dot"),
    ]:
        fig.add_scatter(x=history.index, y=history[col], name=label, mode="lines+markers",
                        line=dict(color=color, width=2.5, dash=dash), marker=dict(size=3),
                        connectgaps=False, hovertemplate="%{y:.1f} µg/m³<extra>%{fullData.name}</extra>")
    fig.add_scatter(x=[history.index[0], history.index[-1]], y=[threshold, threshold], mode="lines",
                    line=dict(color="#ae5c21", width=1.7, dash="dash"), name="Station p90",
                    hovertemplate="%{y:.1f} µg/m³<extra>Station p90</extra>")
    fig.update_layout(
        template="plotly_white", height=348, margin=dict(l=4, r=10, t=10, b=4), hovermode="x unified",
        font=dict(family="Arial, sans-serif"), legend=dict(orientation="h", y=-0.26, x=0),
        xaxis=dict(title="Forecast origin · dataset time", range=[history.index[0], history.index[-1]],
                   tickformat="%b %d<br>%H:%M", nticks=6, showgrid=False),
        yaxis=dict(title="PM2.5 (µg/m³)", rangemode="tozero", gridcolor="rgba(120,143,155,0.22)"),
    )
    return fig


def choose_context(scored, stations, episodes):
    """Return a station, replay hour and optional retrospective episode selected in the sidebar."""
    origins = scored.index.get_level_values("timestamp")
    first, last = origins.min(), origins.max()
    mode = st.sidebar.radio("Browse by", ["Historical episode", "Calendar hour"], horizontal=True)
    # Open on the strongest sustained episode (at least one forecast horizon).
    sustained = episodes.loc[episodes["duration_hours"] >= 6]
    exemplar = sustained.loc[sustained["peak_pm25"].idxmax()]
    ids = sorted(stations.index, key=int)
    station = st.sidebar.selectbox("Station", ids, index=ids.index(exemplar["station_id"]),
                                   format_func=station_label)
    if mode == "Calendar hour":
        day = st.sidebar.date_input("Replay date", value=exemplar["onset_time"].date(),
                                    min_value=first.date(), max_value=last.date())
        midnight = pd.Timestamp(day)
        low = first.hour if day == first.date() else 0
        high = last.hour if day == last.date() else 23
        hour = st.sidebar.slider("Forecast origin hour", low, high, min(max(12, low), high))
        return station, midnight + hour * HOUR, None

    cases = episodes.loc[episodes["station_id"] == station].sort_values("onset_time")
    if cases.empty:
        st.warning("This station has no labelled episode. Choose a calendar hour.")
        st.stop()
    case_ids = cases.index.to_list()
    default_case = exemplar.name if station == exemplar["station_id"] else cases["peak_pm25"].idxmax()
    case = st.sidebar.selectbox(
        "Episode onset · retrospective", case_ids, index=case_ids.index(default_case),
        format_func=lambda key: f"{cases.at[key, 'onset_time']:%b %d, %H:%M} · #{key}",
    )
    onset = cases.at[case, "onset_time"]
    min_offset = max(-24, int((first - onset) / HOUR))
    max_offset = min(int(cases.at[case, "duration_hours"]) + 12, int((last - onset) / HOUR))
    # A case late on December 31 can have no origins at/after its onset.
    default_offset = min(max(-6, min_offset), max_offset)
    offset = st.sidebar.slider("Hours from episode onset", min_offset, max_offset, default_offset)
    return station, onset + offset * HOUR, case


def main():
    """Render the selected station history and the station ranking at the same replay hour."""
    st.set_page_config(page_title="PM2.5 | Great Lakes replay", page_icon="🌫️", layout="wide")
    st.sidebar.header("Replay controls")
    scored, stations, episodes, logs, factors = load_replay()
    station, origin, case_id = choose_context(scored, stations, episodes)
    rule = st.sidebar.selectbox("Warning rule", list(RULES), format_func=RULES.__getitem__)
    factor = float(factors[rule])
    st.sidebar.caption("Dates use the archive’s hourly clock. The source timestamps have no timezone label.")
    ranking = rank_stations(scored, stations, origin, rule, factor)
    current = ranking.loc[station]
    available = ranking["score"].notna()
    total = len(stations)
    signalled = int(ranking["issued"].sum())

    st.caption("GREAT LAKES CORRIDOR   /   2025 HELD-OUT REPLAY")
    st.title("PM2.5 early warning")
    st.markdown(f"**{origin:%d %B %Y · %H:%M}**　|　Six-hour forecast window "
                f"**{(origin + HOUR):%d %b %H:%M} – {(origin + HORIZON):%d %b %H:%M}**")
    st.divider()
    location = ranking.index.get_loc(station) + 1
    focus_title = station_label(station)
    if available[station]:
        focus_title += f" · Priority {location} of {int(available.sum())}"
    st.subheader(focus_title)
    point, band, limit, signal = st.columns([1, 1.5, 1, 1.2])
    point.metric("Predicted peak · µg/m³", f"{current[PRED]:.1f}" if available[station] else "—")
    band.metric("90% CQR interval · µg/m³", f"{current.cal_q05:.1f} – {current.cal_q95:.1f}"
                if available[station] else "—")
    limit.metric("Station p90 · µg/m³", f"{current.threshold_p90:.1f}")
    state = "No forecast" if not available[station] else ("Triggered" if current.issued else "Below cutoff")
    signal.metric("Warning at this hour", state)

    chart, queue = st.columns([1.6, 1])
    with chart:
        st.subheader("Forecast history")
        history = make_history(scored, station, origin)
        st.plotly_chart(trend_figure(history, current.threshold_p90), use_container_width=True,
                        config={"displayModeBar": False}, theme=None)
        st.caption("Each point predicts the next six-hour peak. Verified peaks end six hours before the "
                   "replay clock. The archive includes only origins with at least four of six future "
                   "readings. Forecast availability is known retrospectively and may differ in live use.")
    with queue:
        st.subheader("Monitoring priority")
        st.caption(f"{int(available.sum())} of {total} stations available · {signalled} triggered · cutoff {factor:.2f}×")
        table = ranking[["score"]].rename(columns={"score": "Score"}).reset_index(names="Station")
        table["Station"] = table["Station"].map(station_label)
        table.insert(0, "Rank", pd.array([i + 1 if ok else None for i, ok in enumerate(available)], dtype="Int64"))
        table["Signal"] = np.where(~available, "No forecast", np.where(ranking["issued"], "Triggered", "Below cutoff"))
        st.dataframe(table, hide_index=True, use_container_width=True, height=306,
                     column_config={"Score": st.column_config.NumberColumn("Score (×)", format="%.2f")})
        st.caption(f"Score = {RATIO_DEFINITION[rule]} divided by station p90. The frozen cutoff uses "
                   "the 2024 validation budget of 0.20 false alarms per station-day.")

    if case_id is not None:
        with st.expander("Archived episode outcome · retrospective"):
            case = episodes.loc[case_id]
            outcome = logs.loc[(case_id, rule)]
            st.write(f"Episode #{case_id} at {station_label(station)} lasted {case.duration_hours:.0f} h "
                     f"and reached {case.peak_pm25:.1f} µg/m³.")
            if outcome.detected:
                st.write(f"The RQ1 log records {int(outcome.merged_alert_count)} matching origin-hour "
                         f"alerts and {outcome.lead_time_hours:.0f} h of lead time. A lead of 0 h includes "
                         "detections at or after onset.")
            else:
                st.write("The RQ1 log records no matching alert for the selected rule.")
            st.caption("Outcome and case selection use observations collected after issue time. "
                       "The queue and hourly warning use only archived forecasts and training thresholds.")


if __name__ == "__main__":
    main()
