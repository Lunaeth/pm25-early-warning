"""Create the held-out RQ2 comparison figure and its numerical interpretation."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


UNITS = "µg/m³"
METHOD_NAMES = ("Raw quantiles", "After CQR")


def _change(before: float, after: float, unit: str) -> str:
    """Format a directional change and preserve differences smaller than the displayed precision."""
    if math.isclose(before, after, rel_tol=1e-12, abs_tol=1e-12):
        return "was unchanged"
    difference = abs(after - before)
    amount = "less than 0.01" if difference < 0.005 else f"{difference:.2f}"
    direction = "increased" if after > before else "decreased"
    return f"{direction} by {amount} {unit}"


def _write_figure(rows: pd.DataFrame, coverage: float, output: Path) -> None:
    """Compare raw and CQR coverage, width and interval score on the same held-out origins."""
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.4), layout="constrained")
    panels = [
        ("Coverage", 100 * rows["coverage"], "Station-hours (%)"),
        ("Mean width", rows["mean_width"], UNITS),
        ("Mean interval score", rows["mean_interval_score"], UNITS),
    ]
    try:
        for ax, (title, values, ylabel) in zip(axes, panels):
            bars = ax.bar(["Raw", "CQR"], values, color=["#246889", "#944118"], width=0.58)
            ax.set(title=title, ylabel=ylabel)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dddddd", linewidth=0.7)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_ylim(0, 109 if title == "Coverage" else max(1.0, 1.2 * values.max()))
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9,
                         bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3})
        axes[0].axhline(100 * coverage, color="#333333", ls="--", lw=1,
                        label=f"{coverage:.0%} target")
        axes[0].legend(loc="lower center", fontsize=8)
        fig.suptitle(f"Six-hour PM2.5 peaks in 2025 · {int(rows.iloc[0]['n']):,} station-hours")
        fig.savefig(output, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def write_test_outputs(test_summary: pd.DataFrame, correction: float, n_cal: int,
                       coverage: float, metrics_dir: Path, figures_dir: Path) -> None:
    """Write RQ2 results for two methods evaluated on identical test_2025 rows."""
    if set(test_summary["split"]) != {"test_2025"}:
        raise ValueError("The held-out report expects only test_2025 metrics")
    rows = test_summary.set_index("method", verify_integrity=True).loc[["raw", "calibrated"]]
    raw, cal = rows.loc["raw"], rows.loc["calibrated"]
    n = int(raw["n"])
    if n <= 0 or n != cal["n"]:
        raise ValueError("Both methods must use the same positive test sample count")
    raw_gap = 100 * abs(raw.coverage - coverage)
    cal_gap = 100 * abs(cal.coverage - coverage)
    lines = [
        "# RQ2 results for six-hour PM2.5 peaks", "",
        f"The target coverage was {coverage:.0%}. Both intervals were scored on the same "
        f"{n:,} eligible station-hours in `test_2025`.", "",
        "| Forecast | Coverage | Peak below lower bound | Peak above upper bound | "
        f"Mean width ({UNITS}) | Mean interval score ({UNITS}) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in zip(METHOD_NAMES, (raw, cal)):
        low, high = int(row.lower_misses), int(row.upper_misses)
        lines.append(
            f"| {name} | {row.coverage:.2%} | {low:,} ({low/n:.2%}) | "
            f"{high:,} ({high/n:.2%}) | {row.mean_width:.2f} | {row.mean_interval_score:.2f} |"
        )
    lines += [
        "", "## Interpretation", "",
        f"The absolute gap to {coverage:.0%} coverage {_change(raw_gap, cal_gap, 'percentage points')}. "
        f"It was {raw_gap:.2f} points before calibration and {cal_gap:.2f} points afterward.",
        "",
        f"Mean width {_change(raw.mean_width, cal.mean_width, UNITS)}. "
        f"Mean interval score {_change(raw.mean_interval_score, cal.mean_interval_score, UNITS)}. "
        f"The score charges for the full width and adds {2/(1-coverage):g} times the distance "
        "that an observed peak falls outside. Lower scores are better.",
        "",
        f"Peaks exceeded the upper bound in {int(raw.upper_misses):,} raw and "
        f"{int(cal.upper_misses):,} calibrated forecasts. Measuring missed pollution warnings "
        "also requires the station's alert threshold and the event-matching rule from RQ1.",
        "", "## Calibration and scope", "",
        f"We estimated a single signed endpoint correction of {correction:+.4g} {UNITS} "
        f"using {n_cal:,} eligible station-hours in `val_cal`. We froze it before scoring "
        "2025. We subtract the correction from the lower bound and add it to the upper "
        "bound. The lower bound has a physical floor of zero. If a negative correction "
        "would reverse the two bounds, they meet at the midpoint.",
        "",
        "Successive peak targets can share up to five hourly observations. The reported "
        "coverage describes the pooled 2025 station-hours. Coverage within a station or "
        "season can differ, and later years can have a different distribution.", "",
    ]
    metrics_dir, figures_dir = Path(metrics_dir), Path(figures_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    _write_figure(rows, coverage, figures_dir / "rq2_test_2025_intervals.png")
    (metrics_dir / "rq2_test_2025_results.md").write_text("\n".join(lines), encoding="utf-8")
