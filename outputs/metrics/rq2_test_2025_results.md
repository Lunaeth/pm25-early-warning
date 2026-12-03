# RQ2 results for six-hour PM2.5 peaks

The target coverage was 90%. Both intervals were scored on the same 167,229 eligible station-hours in `test_2025`.

| Forecast | Coverage | Peak below lower bound | Peak above upper bound | Mean width (µg/m³) | Mean interval score (µg/m³) |
|---|---:|---:|---:|---:|---:|
| Raw quantiles | 84.88% | 15,879 (9.50%) | 9,405 (5.62%) | 12.37 | 20.42 |
| After CQR | 87.07% | 12,635 (7.56%) | 8,983 (5.37%) | 12.69 | 20.29 |

## Interpretation

The absolute gap to 90% coverage decreased by 2.19 percentage points. It was 5.12 points before calibration and 2.93 points afterward.

Mean width increased by 0.32 µg/m³. Mean interval score decreased by 0.13 µg/m³. The score charges for the full width and adds 20 times the distance that an observed peak falls outside. Lower scores are better.

Peaks exceeded the upper bound in 9,405 raw and 8,983 calibrated forecasts. Measuring missed pollution warnings also requires the station's alert threshold and the event-matching rule from RQ1.

## Calibration and scope

We estimated a single signed endpoint correction of +0.1606 µg/m³ using 55,723 eligible station-hours in `val_cal`. We froze it before scoring 2025. We subtract the correction from the lower bound and add it to the upper bound. The lower bound has a physical floor of zero. If a negative correction would reverse the two bounds, they meet at the midpoint.

Successive peak targets can share up to five hourly observations. The reported coverage describes the pooled 2025 station-hours. Coverage within a station or season can differ, and later years can have a different distribution.
