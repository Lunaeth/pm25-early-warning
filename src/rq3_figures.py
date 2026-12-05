"""Report figures for the RQ3 held-out subgroup summaries."""

import json

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


BLUE, ORANGE = "#246889", "#944118"
INK, GRID = "#26383e", "#dce4e5"
REGIMES = ["<=P90", "(P90,P95]", "(P95,P99]", ">P99"]


def save(fig, folder, name):
    """Export raster and vector copies of the same figure for the report."""
    for extension in ["png", "pdf"]:
        fig.savefig(folder / f"{name}.{extension}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def reference(ax):
    """Style the horizontal scale shared by the paired comparison plots."""
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, color=INK)


def plot_station_map(intervals, meta, data_dir, folder):
    """Map calibrated coverage and compare it with raw coverage for the same stations."""
    rows = intervals[intervals.dimension == "station"]
    by_station = rows.pivot(index="group", columns="method", values="coverage").join(meta)
    by_station = by_station.sort_values("calibrated", ascending=False)
    fig, (geo, dots) = plt.subplots(1, 2, figsize=(10.1, 5.45), width_ratios=[1.4, 1], layout="constrained")
    norm = Normalize(vmin=np.floor(by_station.calibrated.min() * 100), vmax=np.ceil(by_station.calibrated.max() * 100))
    with (data_dir / "great_lakes_shorelines.geojson").open(encoding="utf-8") as fh:
        lakes = json.load(fh)
    geo.set_facecolor("#f5f3ed")
    for lake in lakes["features"]:
        rings = [Path(np.asarray(ring), closed=True) for ring in lake["geometry"]["coordinates"]]
        geo.add_patch(PathPatch(Path.make_compound_path(*rings), fc="#dcecf0", ec="#a7c9d2", lw=0.65))
    for name, x, y, angle in [("Lake Michigan", -86.65, 43.5, 76), ("Lake Huron", -81.96, 44.23, 0),
                               ("Lake Erie", -81.7, 41.97, 13)]:
        geo.text(x, y, name, va="center", ha="center", rotation=angle, color="#486e79", fontstyle="italic", fontsize=8)
    geo.set(xlim=(-86.95, -80.7), ylim=(41.19, 44.67), xlabel="Longitude", ylabel="Latitude",
            title="(a)  Great Lakes monitoring stations")
    geo.set_aspect(1 / np.cos(np.deg2rad(43)))
    geo.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    geo.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):.0f}°W"))
    geo.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    geo.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}°N"))
    marks = geo.scatter(by_station.lon, by_station.lat, c=100 * by_station.calibrated, cmap="viridis",
                        norm=norm, s=49, ec="white", lw=0.9, zorder=4)
    for idx, offset in [(0, (7, 11)), (-1, (9, -13))]:
        row = by_station.iloc[idx]
        geo.annotate(row.name, (row.lon, row.lat), xytext=offset, textcoords="offset points",
                     fontsize=8, fontweight="bold", zorder=6,
                     bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=.9))
    bar = fig.colorbar(marks, ax=geo, orientation="horizontal", pad=0.06, shrink=.78, aspect=35)
    bar.set_label("CQR coverage (%)")
    geo.text(0.01, .985, "Shorelines · Natural Earth", transform=geo.transAxes, ha="left", va="top",
             fontsize=7, color="#465b60")
    y = np.arange(len(by_station))
    reference(dots)
    dots.hlines(y, 100 * by_station.raw, 100 * by_station.calibrated, color="#9cabae", lw=1.4)
    dots.scatter(100 * by_station.raw, y, s=21, facecolor="white", edgecolor=BLUE, label="Raw quantiles", zorder=3)
    dots.scatter(100 * by_station.calibrated, y, s=22, c=ORANGE, marker="D", label="CQR", zorder=3)
    dots.axvline(90, color=INK, lw=.9, ls="--", label="90% target")
    dots.set(yticks=y, yticklabels=by_station.index, xlabel="Observed peak inside interval (%)", ylabel="Station ID",
             title="(b)  Raw and calibrated coverage")
    dots.invert_yaxis()
    dots.legend(loc="upper center", bbox_to_anchor=(.49, -.14), fontsize=8, ncol=3,
                handlelength=1.1, columnspacing=.9, frameon=False)
    save(fig, folder, "rq3_station_coverage")


def subgroup_pairs(ax, table, dimension, groups, metric, series_key, models, labels, percent=False):
    """Pair two estimates within each group, keeping the requested display order."""
    s = table[table.dimension == dimension].pivot(index="group", columns=series_key, values=metric)
    pair = s.reindex(groups)[models].to_numpy() * (100 if percent else 1)
    y = np.arange(len(groups))
    reference(ax)
    ax.hlines(y, pair[:, 0], pair[:, 1], color="#acb8ba", lw=1.8)
    for j, (color, marker) in enumerate([(BLUE, "o"), (ORANGE, "D")]):
        ax.scatter(pair[:, j], y, s=34, c=color, marker=marker, label=labels[j], zorder=3,
                   edgecolor="white", linewidth=.5)
    ax.set_ylim(len(groups) - .4, -.55)
    ax.set_yticks(y)
    ax.tick_params(axis="y", labelleft=False)
    return ax


def plot_subgroups(points, intervals, warnings, folder):
    """Compare point error, coverage and advance recall by season and observed peak level."""
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 4.9), layout="constrained", sharex="col",
                             gridspec_kw={"hspace":.08, "wspace":.08})
    for i, (dimension, groups) in enumerate([("season", ["DJF", "MAM", "JJA", "SON"]), ("regime", REGIMES)]):
        aa, ab, ac = axes[i]
        subgroup_pairs(aa, points, dimension, groups, "mae", "method",
                       ["persistence", "lgbm_point"], ["Persistence", "LightGBM"])
        subgroup_pairs(ab, intervals, dimension, groups, "coverage", "method",
                       ["raw", "calibrated"], ["Raw", "CQR"], percent=True)
        subgroup_pairs(ac, warnings, dimension, groups, "advance_recall", "rule",
                       ["lgbm_point", "lgbm_hybrid_cal"], ["Point alert", "CQR hybrid"], percent=True)
        ab.axvline(90, color=INK, lw=.9, ls="--")
        if dimension == "regime":
            ac.text(3, 0, "No qualifying episodes", va="center", fontsize=8, color="#58656a")
        aa.tick_params(axis="y", labelleft=True)
        aa.set_yticks(range(4), groups if dimension == "season" else ["≤ P90", "P90–P95", "P95–P99", "> P99"])
        aa.set_ylabel("Season" if dimension == "season" else "Observed peak level")
    for ax, title in zip(axes[0], ["(a)  Absolute point error", "(b)  Interval coverage", "(c)  Advance warning"]):
        ax.set_title(title)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.18), ncol=2, frameon=False,
                  fontsize=8, handlelength=1.0, columnspacing=.85, borderaxespad=0)
    for ax, xlabel in zip(axes[-1], ["Mean absolute error (µg/m³)", "Eligible forecasts covered (%)", "Episodes warned ≥1 h early (%)"]):
        ax.set_xlabel(xlabel)
    axes[-1, 0].set_xlim(left=0)
    axes[-1, 1].set_xlim(0, 100)
    axes[-1, 2].set_xlim(0, 100)
    save(fig, folder, "rq3_season_regime")


def plot_results(points, intervals, warnings, meta, data_dir, folder):
    """Render the station and subgroup figures using a shared, temporary plotting style."""
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size":9, "axes.titlesize":10.5, "axes.titleweight":"semibold",
                         "axes.labelcolor":INK, "text.color":INK, "pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False}):
        plot_station_map(intervals, meta, data_dir, folder)
        plot_subgroups(points, intervals, warnings, folder)
