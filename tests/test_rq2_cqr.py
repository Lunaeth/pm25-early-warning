"""Run from the repository root with python -m unittest discover -s tests."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


class RQ2PipelineTests(unittest.TestCase):
    def setUp(self):
        """Build temporary prediction files with known calibration scores and validation metrics."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.metrics = self.root / "metrics"
        self.metrics.mkdir()
        self.figures = self.root / "figures"
        self.pred = self.root / "predictions"
        self.pred.mkdir()
        self.input = self.pred / "base_predictions_all_eval.parquet"
        self.config_path = self.root / "config.yaml"
        config = yaml.safe_load((ROOT / "configs/experiment_config.yaml").read_text(encoding="utf-8"))
        config["paths"].update(metrics_dir=str(self.metrics), figures_dir=str(self.figures),
                                predictions_dir=str(self.pred))
        self.config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

        # All raw intervals are [12, 20]. With ten calibration scores 0,...,9,
        # the finite-sample 90% rank is 10, so the correction must be 9.
        examples = {"val_model": [10, 12, 16, 20, 22],
                    "val_cal": list(range(20, 30)), "val_alert": [10, 22],
                    "test_2025": [3, 29, 33]}
        rows = []
        for split, observations in examples.items():
            start = pd.Timestamp(config["splits"][split]["start"])
            for i, y in enumerate(observations):
                rows.append(dict(timestamp=start + pd.Timedelta(hours=i), station_id="1226",
                                 split=split, y_true_peak6h=float(y), valid_future_hours=6,
                                 pred_persistence=16.0, pred_lgbm_point=16.0,
                                 pred_lgbm_q05=12.0, pred_lgbm_q95=20.0, source_key=len(rows)))
        self.frame = pd.DataFrame(rows)
        self.frame.to_parquet(self.input, index=False)

        # Independent hand check for y=(10,12,16,20,22): point errors (6,4,0,4,6),
        # 3/5 coverage, raw interval scores (48,8,8,8,48).
        summary = [
            dict(model=name, split="val_model", mae=4.0, rmse=round(np.sqrt(20.8), 4))
            for name in ("Persistence Baseline", "LightGBM (Point + Uncalibrated 5%/95%)")
        ]
        summary[1].update(pinball_q05=.6, pinball_q95=.6, uncalibrated_coverage_90=.6,
                          uncalibrated_mean_width=8., uncalibrated_interval_score=24.)
        pd.DataFrame(summary).to_csv(self.metrics / "val_model_summary_metrics.csv", index=False)

    def run_rq2(self, *flags, module=False):
        """Invoke the script or module entry point against the temporary experiment configuration."""
        entry = ["-m", "src.rq2_cqr"] if module else [str(ROOT / "src/rq2_cqr.py")]
        return subprocess.run([sys.executable, *entry, "--config", str(self.config_path), *flags],
                              cwd=ROOT, env={**os.environ, "MPLBACKEND": "Agg"},
                              capture_output=True, text=True)

    def test_calibration_handoff_and_held_out_scores(self):
        """Check that calibration preserves input rows and only the explicit test run writes held-out scores."""
        first = self.run_rq2()
        self.assertEqual(first.returncode, 0, first.stderr)
        saved = pd.read_parquet(self.pred / "cqr_predictions_all_eval.parquet")
        pd.testing.assert_frame_equal(saved[self.frame.columns], self.frame)
        self.assertTrue(saved["cal_q05"].eq(3).all())
        self.assertTrue(saved["cal_q95"].eq(29).all())
        audit = pd.read_csv(self.metrics / "rq2_val_model_audit.csv")
        self.assertEqual(len(audit), 9)
        self.assertTrue(audit["matches"].all())
        self.assertFalse((self.metrics / "rq2_test_2025_intervals.csv").exists())
        self.assertFalse((self.figures / "rq2_test_2025_intervals.png").exists())

        final = self.run_rq2("--run-test", module=True)
        self.assertEqual(final.returncode, 0, final.stderr)
        table = pd.read_csv(self.metrics / "rq2_test_2025_intervals.csv").set_index("method")
        self.assertEqual(table.at["raw", "lower_misses"], 1)
        self.assertEqual(table.at["raw", "upper_misses"], 2)
        row = table.loc["calibrated"]
        self.assertEqual(row["n"], 3)
        self.assertAlmostEqual(row["coverage"], 2 / 3)
        self.assertEqual(row["mean_width"], 26)
        self.assertAlmostEqual(row["mean_interval_score"], (26 * 3 + 4 * 20) / 3)
        self.assertTrue((self.metrics / "rq2_test_2025_results.md").is_file())
        self.assertTrue((self.figures / "rq2_test_2025_intervals.png").is_file())

    def test_labels_from_test_split_do_not_influence_handoff(self):
        """Missing test targets allow calibration and block held-out scoring."""
        self.frame.loc[self.frame.split == "test_2025", "y_true_peak6h"] = np.nan
        self.frame.to_parquet(self.input, index=False)
        handoff = self.run_rq2()
        self.assertEqual(handoff.returncode, 0, handoff.stderr)
        saved = pd.read_parquet(self.pred / "cqr_predictions_all_eval.parquet")
        self.assertTrue(saved["cal_q95"].eq(29).all())
        final = self.run_rq2("--run-test")
        self.assertNotEqual(final.returncode, 0)
        self.assertFalse((self.metrics / "rq2_test_2025_intervals.csv").exists())


if __name__ == "__main__":
    unittest.main()
