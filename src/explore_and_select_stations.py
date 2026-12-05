"""Stage 1 Data Audit and Leakage-Free Regional Station Selection.

Owner: Andrew Yin
Purpose:
    Reproduce every data finding documented in docs/DATA_NOTES_AND_SPLIT.md so that
    our station selection and coverage threshold decisions are 100% transparent and
    reproducible from the raw AirQualityBench HDF5 files.

Pipeline Overview (4 beginner-friendly steps):
    1. Inspect HDF5 file structure (2021-2025 shapes, pollutant list, and station ID alignment).
       Note: For 2024 and 2025, we ONLY check metadata/shapes and NEVER read values or masks.
    2. Audit global 2021-2023 training-period PM2.5 coverage across all 3,720 stations
       to document the 2022 benchmark-wide missingness ceiling and justify min_train_coverage = 0.60.
    3. Compare candidate geographic regions strictly on 2021-2023 training data
       (station count, coverage range, PM2.5 quantiles, negative-value check, and
       seasonal exceedance balance across Jan-Apr / May-Aug / Sep-Dec).
    4. Extract and verify the final 20 Great Lakes Corridor stations, check alignment with
       configs/experiment_config.yaml, and export audit CSV tables under outputs/metrics/.

"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import yaml


ALL_YEARS = [2021, 2022, 2023, 2024, 2025]
TRAIN_YEARS = [2021, 2022, 2023]

# Candidate regions compared during Stage 1 station selection
# Format: region_name -> (lat_min, lat_max, lon_min, lon_max, max_stations_to_summarize)
CANDIDATE_REGIONS: Dict[str, Tuple[float, float, float, float, int]] = {
    "Great Lakes Corridor (MI & SW ON)": (41.2, 44.8, -86.2, -81.0, 20),
    "Pacific Northwest (BC & WA)": (46.8, 49.5, -124.8, -121.8, 20),
    "US Northeast (NYC-NJ-PA-CT)": (39.5, 42.0, -76.5, -72.5, 20),
    "Central Europe (Poland/Czech/Austria)": (47.5, 52.5, 13.0, 22.0, 15),
    "Bangkok Metro (Central Thailand)": (12.5, 15.0, 99.5, 101.8, 12),
}


def load_config(config_path: Path) -> dict:
    """Load the shared YAML experiment configuration."""
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_raw_data_dir(config: dict, cli_raw_dir: str | None, repo_root: Path) -> Path:
    """Locate the raw AirQualityBench folder (CLI flag -> env var -> config default)."""
    if cli_raw_dir:
        raw_dir = Path(cli_raw_dir)
    elif os.environ.get("AQB_RAW_DIR"):
        raw_dir = Path(os.environ["AQB_RAW_DIR"])
    else:
        raw_dir = repo_root / config["paths"]["raw_data_dir"]

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_dir}\n"
            "Place AirQualityBench files in data/raw/ or pass --raw-dir."
        )
    return raw_dir


def step1_inspect_h5_structure(raw_dir: Path) -> Tuple[pd.DataFrame, List[str]]:
    """Verify shapes, pollutant channels, and station ID ordering across 2021-2025.

    Only reads lightweight metadata arrays (shapes, params, station_ids) so that
    2024-2025 measurements are never inspected during station selection.
    """
    print("=" * 72)
    print("STEP 1: AirQualityBench HDF5 Structure & Station ID Alignment Check")
    print("=" * 72)

    meta = pd.read_csv(raw_dir / "selected_nodes_metadata.csv")
    meta["station_id"] = meta["station_id"].astype(str)

    reference_ids: List[str] | None = None
    reference_params: List[str] | None = None

    for year in ALL_YEARS:
        h5_path = raw_dir / f"aq_compact_{year}.h5"
        with h5py.File(h5_path, "r") as h5_file:
            values_shape = h5_file["values"].shape
            masks_shape = h5_file["masks"].shape
            params = [
                p.decode("utf-8") if isinstance(p, bytes) else str(p)
                for p in h5_file["params"][:]
            ]
            station_ids = [
                s.decode("utf-8") if isinstance(s, bytes) else str(s)
                for s in h5_file["station_ids"][:]
            ]

        print(
            f"  {year}: values={values_shape}, masks={masks_shape}, "
            f"hours={values_shape[0]} ({values_shape[0] // 24} days)"
        )

        if reference_ids is None:
            reference_ids = station_ids
            reference_params = params
        else:
            if station_ids != reference_ids:
                raise ValueError(f"Station ID ordering mismatch in {year}!")
            if params != reference_params:
                raise ValueError(f"Pollutant channel mismatch in {year}!")

    matches_metadata = reference_ids == list(meta["station_id"])
    # pyrefly: ignore [missing-attribute]
    print(f"  Pollutant channels : {reference_params} (pm25 is index {reference_params.index('pm25')})")
    # pyrefly: ignore [bad-argument-type]
    print(f"  Station count      : {len(reference_ids)} (identical ordering across all 5 years)")
    print(f"  Matches metadata CSV ordering: {matches_metadata}")
    if not matches_metadata:
        raise ValueError("station_ids order in HDF5 does not match selected_nodes_metadata.csv!")

    # pyrefly: ignore [bad-return]
    return meta, reference_ids


def step2_audit_training_coverage(
    raw_dir: Path,
    meta: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Audit global PM2.5 coverage strictly using 2021-2023 training-period masks.

    This explains why the original placeholder threshold (0.85) yields 0 stations
    and why min_train_coverage was revised to 0.60.
    """
    print("\n" + "=" * 72)
    print("STEP 2: Global 2021-2023 Training-Period PM2.5 Coverage Audit")
    print("=" * 72)

    pm25_by_year: Dict[int, np.ndarray] = {}
    mask_by_year: Dict[int, np.ndarray] = {}
    cov_by_year: Dict[int, np.ndarray] = {}

    for year in TRAIN_YEARS:
        h5_path = raw_dir / f"aq_compact_{year}.h5"
        with h5py.File(h5_path, "r") as h5_file:
            # This AirQualityBench release stores PM2.5 in channel 0. The mask distinguishes
            # unobserved hours from valid readings of zero.
            values = h5_file["values"][:, :, 0]
            masks = h5_file["masks"][:, :, 0].astype(bool)

        pm25_by_year[year] = values
        mask_by_year[year] = masks
        cov_by_year[year] = masks.mean(axis=0)

        hours_with_any_valid = masks.any(axis=1).mean()
        print(
            f"  {year}: overall_mean_cov={masks.mean():.4f} | "
            f"hours_with_>=1_valid_station={hours_with_any_valid:.4f} | "
            f"max_single_station_cov={cov_by_year[year].max():.4f}"
        )

    # All three training years have 8,760 hours, so the 3-year coverage is their exact mean
    meta = meta.copy()
    meta["cov_2021"] = cov_by_year[2021]
    meta["cov_2022"] = cov_by_year[2022]
    meta["cov_2023"] = cov_by_year[2023]
    meta["cov_21_23"] = (cov_by_year[2021] + cov_by_year[2022] + cov_by_year[2023]) / 3.0

    print(f"\n  Global maximum 2021-2023 station coverage: {meta['cov_21_23'].max():.4f}")
    print("  Number of stations worldwide reaching each 3-year coverage threshold:")
    for threshold in [0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.50]:
        count = (meta["cov_21_23"] >= threshold).sum()
        print(f"    coverage >= {threshold:.2f} : {count:4d} stations")

    return meta, pm25_by_year, mask_by_year


def step3_compare_candidate_regions(
    meta: pd.DataFrame,
    pm25_by_year: Dict[int, np.ndarray],
    mask_by_year: Dict[int, np.ndarray],
    min_train_coverage: float,
) -> pd.DataFrame:
    """Compare candidate geographic regions strictly on 2021-2023 training data.

    Checks four criteria for each region:
        1. How many stations pass cov_21_23 >= min_train_coverage.
        2. PM2.5 concentration range (p50, p90, p99) and zero negative readings.
        3. Seasonal balance of exceedance hours (above per-station 90th percentile)
           across the three 4-month calendar windows (Jan-Apr, May-Aug, Sep-Dec),
           matching our three 2024 chronological validation segments.
    """
    print("\n" + "=" * 72)
    print(f"STEP 3: Candidate Region Comparison (2021-2023 only, cov >= {min_train_coverage:.2f})")
    print("=" * 72)

    # Concatenate 2021-2023 into one continuous training array
    pm25_train = np.concatenate([pm25_by_year[y] for y in TRAIN_YEARS], axis=0)
    mask_train = np.concatenate([mask_by_year[y] for y in TRAIN_YEARS], axis=0)

    timestamps_train = pd.date_range("2021-01-01 00:00:00", periods=pm25_train.shape[0], freq="h")
    months_train = timestamps_train.month.to_numpy()

    eligible = meta[meta["cov_21_23"] >= min_train_coverage].copy()
    audit_rows = []

    for region_name, (lat_min, lat_max, lon_min, lon_max, max_k) in CANDIDATE_REGIONS.items():
        in_box = eligible[
            (eligible["lat"] >= lat_min)
            & (eligible["lat"] <= lat_max)
            & (eligible["lon"] >= lon_min)
            & (eligible["lon"] <= lon_max)
        ].sort_values("cov_21_23", ascending=False)

        top_subset = in_box.head(min(max_k, len(in_box)))
        station_indices = top_subset.index.to_numpy()

        vals = pm25_train[:, station_indices]
        msks = mask_train[:, station_indices]
        valid_vals = vals[msks]

        p50, p90, p99 = np.percentile(valid_vals, [50, 90, 99])
        neg_count = int((valid_vals < 0).sum())

        # Compute each station's training-period 90th percentile and check seasonal exceedance share
        station_p90 = np.array(
            [np.percentile(vals[:, i][msks[:, i]], 90) for i in range(len(station_indices))]
        )
        exceedances = msks & (vals > station_p90[None, :])

        jan_apr = int(exceedances[months_train <= 4].sum())
        may_aug = int(exceedances[(months_train >= 5) & (months_train <= 8)].sum())
        sep_dec = int(exceedances[months_train >= 9].sum())
        total_exc = max(jan_apr + may_aug + sep_dec, 1)

        row = {
            "region": region_name,
            "eligible_stations": len(in_box),
            "evaluated_top_n": len(top_subset),
            "cov_min": round(float(top_subset["cov_21_23"].min()), 4),
            "cov_max": round(float(top_subset["cov_21_23"].max()), 4),
            "pm25_p50": round(float(p50), 2),
            "pm25_p90": round(float(p90), 2),
            "pm25_p99": round(float(p99), 2),
            "negative_readings": neg_count,
            "exc_share_jan_apr": round(jan_apr / total_exc, 4),
            "exc_share_may_aug": round(may_aug / total_exc, 4),
            "exc_share_sep_dec": round(sep_dec / total_exc, 4),
        }
        audit_rows.append(row)

        print(
            f"  {region_name:38s} | n={len(in_box):2d} (top {len(top_subset):2d}) | "
            f"cov={row['cov_min']:.3f}-{row['cov_max']:.3f} | "
            f"p50/p90/p99={row['pm25_p50']:4.1f}/{row['pm25_p90']:4.1f}/{row['pm25_p99']:5.1f} | "
            f"exc(J-A/M-A/S-D)={row['exc_share_jan_apr']:.0%}/{row['exc_share_may_aug']:.0%}/{row['exc_share_sep_dec']:.0%} | "
            f"neg={neg_count}"
        )

    return pd.DataFrame(audit_rows)


def step4_audit_selected_great_lakes(
    meta: pd.DataFrame,
    pm25_by_year: Dict[int, np.ndarray],
    mask_by_year: Dict[int, np.ndarray],
    config: dict,
) -> pd.DataFrame:
    """Verify the selected Great Lakes 20 stations and print year-by-year training stats."""
    print("\n" + "=" * 72)
    print("STEP 4: Final Great Lakes 20-Station Verification (2021-2023)")
    print("=" * 72)

    bbox = config["station_selection"]["bounding_box"]
    min_cov = float(config["station_selection"]["min_train_coverage"])

    selected = meta[
        (meta["cov_21_23"] >= min_cov)
        & (meta["lat"] >= bbox["lat_min"])
        & (meta["lat"] <= bbox["lat_max"])
        & (meta["lon"] >= bbox["lon_min"])
        & (meta["lon"] <= bbox["lon_max"])
    ].sort_values("cov_21_23", ascending=False).copy()

    # Check exact match with frozen station_ids in configs/experiment_config.yaml
    config_ids = [str(sid) for sid in config["station_selection"]["station_ids"]]
    selected_ids = list(selected["station_id"])
    print(f"  Stations found by rule : {len(selected_ids)}")
    print(f"  Matches experiment_config.yaml exactly: {selected_ids == config_ids}")
    if selected_ids != config_ids:
        raise ValueError("Selected station IDs do not match configs/experiment_config.yaml!")

    # Year-by-year summary (2021, 2022, 2023) for the 20 selected stations
    indices = selected.index.to_numpy()
    print("\n  Year-by-year training summary across the 20 Great Lakes stations:")
    for year in TRAIN_YEARS:
        vals = pm25_by_year[year][:, indices]
        msks = mask_by_year[year][:, indices]
        valid_vals = vals[msks]
        p50, p90, p99 = np.percentile(valid_vals, [50, 90, 99])
        print(
            f"    {year}: mean_cov={msks.mean():.4f} | "
            f"p50={p50:5.1f}, p90={p90:5.1f}, p99={p99:5.1f}, "
            f"min={valid_vals.min():.2f}, max={valid_vals.max():.1f}, neg={(valid_vals < 0).sum()}"
        )

    # Per-station training p90 threshold table
    pm25_train = np.concatenate([pm25_by_year[y][:, indices] for y in TRAIN_YEARS], axis=0)
    mask_train = np.concatenate([mask_by_year[y][:, indices] for y in TRAIN_YEARS], axis=0)

    p50_list, p90_list, valid_hours_list = [], [], []
    for col_idx in range(len(indices)):
        valid_vals = pm25_train[:, col_idx][mask_train[:, col_idx]]
        valid_hours_list.append(len(valid_vals))
        p50_list.append(round(float(np.median(valid_vals)), 2))
        p90_list.append(round(float(np.quantile(valid_vals, 0.90)), 2))

    selected["train_valid_hours"] = valid_hours_list
    selected["train_median_pm25"] = p50_list
    selected["threshold_p90"] = p90_list

    display_cols = [
        "station_id",
        "lat",
        "lon",
        "cov_21_23",
        "cov_2021",
        "cov_2022",
        "cov_2023",
        "train_valid_hours",
        "train_median_pm25",
        "threshold_p90",
    ]
    print("\n  Selected 20 Great Lakes stations (ranked by 2021-2023 coverage):")
    print(selected[display_cols].to_string(index=False))

    return selected[display_cols]


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Reproduce Stage 1 AirQualityBench data audit and station selection."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to experiment_config.yaml.",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Optional override for raw AirQualityBench directory.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full 4-step Stage 1 data audit and export CSV summary tables."""
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path

    config = load_config(config_path)
    raw_dir = resolve_raw_data_dir(config, args.raw_dir, repo_root)
    metrics_dir = repo_root / config["paths"]["metrics_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)

    meta, _ = step1_inspect_h5_structure(raw_dir)
    meta, pm25_by_year, mask_by_year = step2_audit_training_coverage(raw_dir, meta)

    min_train_coverage = float(config["station_selection"]["min_train_coverage"])
    region_audit_df = step3_compare_candidate_regions(
        meta=meta,
        pm25_by_year=pm25_by_year,
        mask_by_year=mask_by_year,
        min_train_coverage=min_train_coverage,
    )
    selected_audit_df = step4_audit_selected_great_lakes(
        meta=meta,
        pm25_by_year=pm25_by_year,
        mask_by_year=mask_by_year,
        config=config,
    )

    region_csv = metrics_dir / "region_selection_audit.csv"
    stations_csv = metrics_dir / "great_lakes_20stations_audit.csv"
    region_audit_df.to_csv(region_csv, index=False)
    selected_audit_df.to_csv(stations_csv, index=False)

    print("\nSaved audit tables:")
    print(f"  - {region_csv}")
    print(f"  - {stations_csv}")


if __name__ == "__main__":
    main()
