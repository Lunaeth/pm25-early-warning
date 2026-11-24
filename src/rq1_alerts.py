"""RQ1: Pollution episode detection, alert merging, and matched false-alarm evaluation.

Owner: Andrew Yin
Responsibilities:
    - Compute per-station training-period 90th-percentile PM2.5 pollution thresholds.
    - Group consecutive exceedance hours into discrete pollution episodes and merge repeated alerts.
    - Tune point-based and interval-informed alert rules on the 2024 alert-selection segment
      to comparable false-alarm budgets (false alarms per station-day).
    - Evaluate event recall, false alarms per station-day, and warning lead time on 2025 test data.
"""


def main() -> None:
    """Entry point for RQ1 alert-rule tuning and test evaluation."""
    raise NotImplementedError("RQ1 early-warning module will be implemented in Stage 2-3.")


if __name__ == "__main__":
    main()
