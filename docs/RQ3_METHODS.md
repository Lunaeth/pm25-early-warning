# RQ3 subgroup metric definitions

Run the following command at the repository root after the frozen RQ1 and RQ2 handoffs are present. The script reads the checked-in predictions, episode logs, station metadata and validation operating points. No raw HDF5, internet connection or model training is needed.

```sh
python src/rq3_stability.py
```

## Inputs and grouping

- **Held-out origins.** One row is one station and forecast timestamp in `test_2025`. The target is the highest observed PM2.5 concentration over the next six hours. It requires at least four valid future hours. Consecutive targets can share up to five observations.
- **Season.** DJF covers December, January and February within 2025, MAM covers March–May, JJA covers June–August and SON covers September–November. Forecasts use the origin timestamp. Events use their first exceedance hour. All timestamps retain the dataset clock.
- **Peak level.** Each station supplies its 2021–2023 observed hourly P90, P95 and P99 cutoffs from `stations_metadata.csv`. The bins end inclusively at P90, P95 and P99, followed by an open-ended upper bin. These are local training-distribution percentiles, without any regulatory interpretation. RQ3 applies them to the realized six-hour target or to the maximum observed over a whole pollution episode. These retrospective labels are unavailable at forecast issue time.
- **Spatial scope.** The 20 selected sites appear in both training and test. The station comparison concerns 2025 performance at these sites. Extended gaps, unmeasured peaks and other regions can yield different results.

## Metric files

All four CSVs reside in `outputs/metrics/`. Within each file, `dimension` identifies a separate partition of the same population. Use one dimension and one method or rule at a time. The `overall` row weights each eligible origin or episode once, including sites with more observations.

| Filename | Unit of analysis | Measures |
|---|---|---|
| `rq3_test_2025_points.csv` | Eligible forecast origin, separately for persistence and LightGBM | Count, mean absolute error, root mean squared error, signed mean error (forecast minus observed). Concentration units are µg/m³. |
| `rq3_test_2025_intervals.csv` | The same origins for raw and CQR bounds | Inclusive empirical coverage, counts below and above the interval, mean width and mean interval score. For 90% intervals, the score is width plus 20 times the distance outside the interval. Lower scores are better. |
| `rq3_test_2025_episodes.csv` | One matched-log row per distinct episode and rule | Detection and strictly early-warning counts, each divided by all episodes in the subgroup for its recall. Lead time is averaged or medianed among detected events, with zero for detections at or after onset. Each eligible event contains at least one observed hourly exceedance above the local P90. The lowest level has zero episodes, so its recall and lead time are undefined. |
| `rq3_test_2025_false_alarms.csv` | Fixed six-hour cooldown false alarm, with exposure measured in eligible origins divided by 24 | Number of merged false alarms and merged false alarms per eligible station-day. Groups use the first unmatched origin of each merged alarm. The cooldown runs continuously across seasonal boundaries. False alarms have no matched episode severity. |

All warning rules use their own multiplier frozen at the **0.20 merged false alarms per eligible station-day validation budget**. A triggered alert is matched when its next-six-hour window overlaps any part of a same-station episode. Achieved test false-alarm rates can vary by rule and subgroup. Interval coverage, episode recall and advance recall have different denominators. The 90% nominal target refers to interval forecasts. The grouped estimates are descriptive and the test year spans only one seasonal cycle.

## Figures

- `outputs/figures/rq3_station_coverage.{pdf,png}` maps each station at its recorded coordinates and compares raw and calibrated coverage at those sites. Dense marks in the Detroit–Windsor area overlap geographically. The right panel displays every station ID separately.
- `outputs/figures/rq3_season_regime.{pdf,png}` compares point MAE, interval coverage and strictly early episode recall. Each pair shares the same denominator within its panel and subgroup. The dashed line marks 90% coverage.

The station map is rendered locally from the project coordinates. The four lake outlines come from Natural Earth at 1:50 million scale, stored in `data/processed/great_lakes_shorelines.geojson`. [Natural Earth lakes](https://www.naturalearthdata.com/downloads/50m-physical-vectors/50m-lakes-reservoirs/)

## Validation

The script verifies station and origin keys, timestamps, label validity, interval ordering and episode-log coverage. Before writing results, it reconciles all six pooled rules with the frozen RQ1 test table, including merged false-alarm counts, and both pooled interval summaries with RQ2.
