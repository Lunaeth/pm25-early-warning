import unittest

import numpy as np
import pandas as pd

from src.dashboard import make_history, rank_stations
from src.rq3_stability import label_groups


class RQ3ReplayTests(unittest.TestCase):
    def test_peak_cutoff_equality_and_calendar_boundary(self):
        """Exact percentile cutoffs stay in the lower bin, while March starts the spring group."""
        metadata = pd.DataFrame(
            {"threshold_p90": [15.1], "train_p95_pm25": [20.0], "train_p99_pm25": [31.4]},
            index=["A"],
        )
        cases = pd.DataFrame({
            "station_id": ["A"] * 4,
            "date": pd.date_range("2025-02-28 23:00", periods=4, freq="h"),
            "peak": np.array([15.1, 20.0, 31.4, 32.0], dtype=np.float32),
        })
        labelled = label_groups(cases, metadata, "date", "peak")
        self.assertEqual(labelled["regime"].tolist(), ["<=P90", "(P90,P95]", "(P95,P99]", ">P99"])
        self.assertEqual(labelled["season"].tolist(), ["DJF", "MAM", "MAM", "MAM"])

    def test_replay_delays_observations_and_never_backfills_the_queue(self):
        """At noon only the 06:00 peak is verified. An older forecast cannot trigger a current alert."""
        past, recent, origin = pd.to_datetime(["2025-04-01 06:00", "2025-04-01 07:00", "2025-04-01 12:00"])
        forecasts = pd.DataFrame({
            "station_id": ["A", "A", "A", "B"],
            "timestamp": [past, recent, origin, recent],
            "pred_lgbm_point": [8, 9, 10, 20],
            "cal_q05": [3, 4, 5, 15],
            "cal_q95": [13, 14, 15, 25],
            "y_true_peak6h": [11, 115, 200, 350],
            "score_lgbm_point": [0.8, 0.9, 1.0, 2.0],
        }).set_index(["station_id", "timestamp"]).sort_index()
        stations = pd.DataFrame({"threshold_p90": [10, 10]}, index=["A", "B"])
        history = make_history(forecasts, "A", origin)
        self.assertEqual(history.loc[past, "y_true_peak6h"], 11)
        self.assertTrue(history.loc[recent:, "y_true_peak6h"].isna().all())
        self.assertEqual(history.loc[origin, "pred_lgbm_point"], 10)
        queue = rank_stations(forecasts, stations, origin, "lgbm_point", 1.0)
        self.assertEqual(queue.index.tolist(), ["A", "B"])
        self.assertTrue(queue.loc["A", "issued"])
        self.assertTrue(pd.isna(queue.loc["B", "score"]))
        self.assertFalse(queue.loc["B", "issued"])
