# RQ3 literature worksheet

The numbers below follow page 2 of the [approved proposal](Project_Proposal_Group1.pdf). Use the reading questions to develop the group's own argument for Sections 2, 7 and 8.

### [8] Angelopoulos and Bates (2023) · What does 90% coverage promise?

- **Reading.** A. N. Angelopoulos and S. Bates, *Conformal Prediction: A Gentle Introduction*, Foundations and Trends in Machine Learning 16(4), 494–591. Focus on marginal coverage and evaluation across groups. [Published article](https://doi.org/10.1561/2200000101) · [Authors' open version](https://arxiv.org/abs/2107.07511)
- **Paper evidence.** Exchangeability allows the calibration scores and the next score to be ranked together. Split conformal calibration then gives a coverage bound averaged over draws. A group of difficult cases can still have low coverage.
- **Project check.** One adjustment was fitted across stations in May–August 2024. Adjacent six-hour peak targets share as many as five hourly observations. Using the frozen bands, which 2025 stations or seasons fall furthest below the nominal level, and how many forecasts support each estimate? [Calibration record](../outputs/metrics/rq2_calibration.csv)
- **Interpretation.** Station and calendar season are known when issuing a forecast. Grouping by the *realised* future peak answers a retrospective question about difficult outcomes. Keep that distinction when discussing the high-pollution results.

### [9] Cerqueira and colleagues (2017) · Why test on a later year?

- **Reading.** V. Cerqueira, L. Torgo, J. Smailović and I. Mozetič, *A Comparative Study of Performance Estimation Methods for Time Series Forecasting*, IEEE DSAA, 529–538. [Published paper](https://doi.org/10.1109/DSAA.2017.7) · [Open full text](https://dirros.openscience.si/Dokument.php?id=10006&lang=eng)
- **Paper evidence.** The authors compared ten ways to estimate future error on 53 real series and three simulated series. Evaluating later observations gave the most accurate estimates on the real series. Cross-validation was competitive on stationary simulated data.
- **Project check.** Trace one forecast near a split boundary from its origin through its sixth target hour. Which observations may influence training, calibration, alert tuning and final evaluation? The split dates and boundary exclusions are choices made for this project. [Experiment configuration](../configs/experiment_config.yaml)
- **Interpretation.** The test follows the same selected stations through one later year. Which claims about other regions, new stations or future years would require additional held-out data?

### [10] Bracher and colleagues (2021) · What does a wider band buy?

- **Reading.** J. Bracher, E. L. Ray, T. Gneiting and N. G. Reich, *Evaluating epidemic forecasts in an interval format*, PLOS Computational Biology 17(2), e1008618, Section 2.2. [Published paper and equations](https://doi.org/10.1371/journal.pcbi.1008618)
- **Paper evidence.** For a single central interval, its score adds the width and a penalty for the distance an observation falls beyond either endpoint. At 90%, every unit of missed distance adds 20 units. Lower scores are better. Multiple central intervals and a median support the paper's weighted interval score. The PM2.5 experiment reports the score for one level.
- **Project check.** Across the same 167,229 forecasts, calibration raised coverage from 84.88% to 87.07%, widened the average band from 12.37 to 12.69 µg/m³, and lowered the mean score from 20.42 to 20.29 µg/m³. Which subgroup saw a different trade-off? [Held-out results](../outputs/metrics/rq2_test_2025_intervals.csv)
- **Discussion prompt.** How often did a rule warn *before* an episode started? An interval score uses forecast origins as observations. Early-warning recall uses distinct episodes, so that question needs the matched alert records. [Episode and alert definitions](DATA_NOTES_AND_SPLIT.md)
