"""Baseline and gradient boosting models for point and quantile PM2.5 peak forecasting.

Owner: Andrew Yin (with validation verification support from Fuyuan Cui)
Responsibilities:
    - Run the persistence baseline on the six-hour peak target.
    - Train LightGBM point and quantile (5th and 95th percentile) models on 2021-2023 data.
    - Tune model hyperparameters on the 2024 model-selection segment.
    - Export standardized prediction tables for RQ1, RQ2, RQ3, and the replay dashboard.
"""


def main() -> None:
    """Entry point for training base models and exporting standardized predictions."""
    raise NotImplementedError("Base modelling pipeline will be implemented in Stage 2.")


if __name__ == "__main__":
    main()
