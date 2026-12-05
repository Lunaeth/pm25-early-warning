# RQ3 · 2025 results and historical replay

## Run the experiment or open the dashboard

Run these commands from the repository root with Python 3.11 in an activated environment. The feature branch includes the forecast tables, episode logs, training thresholds and shoreline coordinates.

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/rq3_stability.py
python -m streamlit run src/dashboard.py --server.address 127.0.0.1
```

The experiment regenerates four CSV tables and two publication figures in both PDF and PNG. The dashboard reads the team’s archived forecasts directly. Changing the replay time or warning rule updates the selected station and the ranking.

## Evidence for Section 7

Each row below groups forecasts by the **observed maximum over the next six hours** relative to the station's 2021–2023 hourly percentiles. Error and width are in µg/m³. The regional result pools all eligible forecast origins.

| Observed six-hour peak | Forecasts | LightGBM MAE | 90% CQR coverage | Mean CQR width |
|---|---:|---:|---:|---:|
| At or below P90 | 143,083 | 2.82 | 88.93% | 11.17 |
| Above P90 to P95 | 9,950 | 4.84 | 80.59% | 16.11 |
| Above P95 to P99 | 10,554 | 7.31 | 75.62% | 22.10 |
| Above P99 | 3,642 | 17.15 | 64.83% | 35.95 |
| **All eligible origins** | **167,229** | **3.54** | **87.07%** | **12.69** |

- **Station comparison.** Station 1102 had the lowest calibrated coverage (81.97%, 7,931 forecasts). Station 1345 had the highest (91.17%, 8,639). Three of 20 reached 90%. Station 2026 contributed only 4,011 forecasts, so an average across sites gives it a different weight from the pooled result. [Station map and coverage plot](../outputs/figures/rq3_station_coverage.pdf)
- **Season comparison.** Summer had higher coverage than spring (89.00% versus 86.14%) alongside wider intervals (18.23 versus 10.31 µg/m³) and higher point MAE (5.08 versus 2.96 µg/m³). Compare the costs of width and missed peaks before judging which season was easier. [Point errors](../outputs/metrics/rq3_test_2025_points.csv) · [Interval scores](../outputs/metrics/rq3_test_2025_intervals.csv)
- **Pollution events.** The most severe group comprises 252 episodes when classified by their **whole-episode maximum**. The hybrid rule detected 243 of them (96.43%) and warned at least one hour before onset for 198 (78.57%). Six-hour interval coverage uses the 3,642 forecast origins in the table. The two percentages measure different outcomes. [Season and severity plot](../outputs/figures/rq3_season_regime.pdf) · [Episode counts and lead times](../outputs/metrics/rq3_test_2025_episodes.csv)
- **Cost of earlier warning.** At the same frozen hybrid operating point, 871 of 1,032 summer episodes and 94 of 323 spring episodes received advance warning. Merged false alarms per eligible station-day were 0.685 in summer and 0.165 in spring. The 0.20 budget was used to choose the cutoff on 2024 validation data. The achieved 2025 rate was 0.333 (2,320 merged alarms in 6,967.875 eligible station-days). [False alarms and exposure](../outputs/metrics/rq3_test_2025_false_alarms.csv)

**Discussion questions.** How much does the regional average hide about extreme peaks? Does wider summer coverage compensate for its higher point error and false-alarm rate? A single test year, overlapping six-hour targets and retrospectively selected severity groups limit how broadly the observed differences can be generalized. [Metric and grouping definitions](RQ3_METHODS.md)

## Replay example for Section 8

1. Select **Historical episode**, station **2194**, and episode **1680**. Choose the **Hybrid** rule and the origin **6 hours before onset**. The archive clock reads July 4, 2025 at 21:00.
2. Read the forecast issued then. The point forecast is **37.4 µg/m³**, the nominal 90% CQR interval is **12.3–75.4 µg/m³**, and the station's P90 is **21.0 µg/m³**. The hybrid score is the mean of the point prediction and upper bound divided by P90. Its value of **2.69** triggers the frozen **1.28** cutoff. Station **1345** has the highest score at that hour, **4.52**.
3. Advance the clock six hours. The observed peak for the original 22:00–03:00 target window was **27.0 µg/m³**. The archived episode began at 03:00, lasted 11 hours and peaked at **116.0 µg/m³**. That last value covers the full episode. The RQ1 log records a six-hour lead.

The default episode is the largest observed peak among episodes lasting at least six hours. This retrospective selection illustrates the display. Use the full-year results above to describe performance. The queue uses forecasts available in the archive at the selected origin, and a verified six-hour target appears only once its window has elapsed. The archived sample requires at least four observed target hours, so displayed station availability also reflects retrospective data completeness. [Full-resolution replay screenshot](../outputs/figures/rq3_dashboard_replay.png)

For the related-work contribution, connect the evaluation design to exchangeability, time-ordered testing and interval scoring. [Worksheet and primary papers 8–10](rq3_literature_notes.md)
