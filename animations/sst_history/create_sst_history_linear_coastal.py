from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt

import create_sst_history_radial_coastal as coastal

TITLE = "UK Coastal Surface Sea Temperature"
SUBTITLE = "Linear monthly comparison by year"
OUTPUT_PNG = coastal.RESULTS_DIR / "uk_sst_linear_yearly_comparison_coastal.png"


def _build_processed_series(output_paths: dict[str, Path], progress: coastal.ProgressMonitor):
    my_file = coastal._find_latest_raw(coastal.MY_DATASET_ID)
    nrt_file = coastal._find_latest_raw(coastal.NRT_DATASET_ID)
    progress.step("Located latest MY and NRT raw NetCDF files")

    print(f"Using MY history file: {my_file}")
    print(f"Using NRT overlap file: {nrt_file}")

    ds_my = xr.open_dataset(my_file, decode_times=True)
    ds_nrt = xr.open_dataset(nrt_file, decode_times=True)
    progress.step("Opened MY and NRT datasets")

    my_var = coastal._to_celsius(ds_my[coastal.VARIABLE_NAME])
    nrt_var = coastal._to_celsius(ds_nrt[coastal.VARIABLE_NAME])
    progress.step("Prepared SST variables")

    polygons = coastal._load_boundary_polygons(coastal.BOUNDARIES_DIR)
    progress.step("Loaded coastline polygons")

    my_coastal_mask = coastal._build_coastal_selection_mask(my_var, polygons)
    nrt_coastal_mask = coastal._build_coastal_selection_mask(nrt_var, polygons)
    progress.step("Built coastal selection masks")

    coastal._plot_selected_cells(my_coastal_mask, nrt_coastal_mask, output_paths["selected_cells_plot"])
    progress.step("Rendered coastal selected-cells map")

    my_series, my_mask_meta = coastal._uk_area_mean_series(my_var, my_coastal_mask)
    nrt_series, nrt_mask_meta = coastal._uk_area_mean_series(nrt_var, nrt_coastal_mask)
    progress.step("Computed coastal area-mean time series")

    my_monthly = coastal._to_monthly_mean(my_series)
    nrt_monthly = coastal._to_monthly_mean(nrt_series)
    monthly_continuous, bias_c, overlap_count, source_diagnostics = coastal._stitch_continuous_monthly_series(
        my_monthly,
        nrt_monthly,
    )
    progress.step("Built stitched monthly MY+NRT series")

    climatology = coastal._monthly_climatology(monthly_continuous)
    years, annual_means = coastal._annual_means(monthly_continuous)
    progress.step("Calculated climatology and annual means")

    monthly_continuous.to_netcdf(output_paths["monthly"])
    climatology.to_netcdf(output_paths["climatology"])
    pd.DataFrame({
        "year": years,
        "annual_mean_degC": annual_means,
    }).to_csv(output_paths["annual"], index=False)

    source_diagnostics["coastal_distance_cells"] = int(coastal.COASTAL_DISTANCE_CELLS)
    source_diagnostics["my_selected_cell_count"] = int(my_mask_meta["selected_cell_count"])
    source_diagnostics["nrt_selected_cell_count"] = int(nrt_mask_meta["selected_cell_count"])
    source_diagnostics["my_selected_weight_sum"] = float(my_mask_meta["selected_weight_sum"])
    source_diagnostics["nrt_selected_weight_sum"] = float(nrt_mask_meta["selected_weight_sum"])
    pd.DataFrame([source_diagnostics]).to_csv(output_paths["diagnostics_csv"], index=False)
    output_paths["diagnostics_txt"].write_text(json.dumps(source_diagnostics, indent=2), encoding="utf-8")
    progress.step("Wrote processed outputs and diagnostics")

    return monthly_continuous, source_diagnostics, output_paths, False


def _load_or_build_processed_series(progress: coastal.ProgressMonitor):
    coastal.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    coastal.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_paths = coastal._processed_output_paths()
    cache_available = coastal._processed_cache_available(output_paths)
    progress.step("Checked output folders and processed-data cache")

    if cache_available:
        monthly_continuous, _bias_c, _overlap_count, source_diagnostics = coastal._load_cached_processed_outputs(
            output_paths["monthly"],
            output_paths["diagnostics_txt"],
        )
        progress.step("Loaded cached monthly coastal SST series")
        print(f"Using cached processed monthly series: {output_paths['monthly']}")
        print(f"Using cached diagnostics: {output_paths['diagnostics_txt']}")
        return monthly_continuous, source_diagnostics, output_paths, True

    progress.step("Processed-data cache missing; rebuilding coastal monthly series")
    return _build_processed_series(output_paths, progress)


def _yearly_monthly_table(monthly_series: xr.DataArray) -> pd.DataFrame:
    df = monthly_series.to_dataframe(name="sst_c").reset_index()
    df["year"] = pd.to_datetime(df["time"]).dt.year
    df["month"] = pd.to_datetime(df["time"]).dt.month
    table = df.pivot(index="month", columns="year", values="sst_c").sort_index(axis=1)
    return table.reindex(index=np.arange(1, 13, dtype=np.int32))


def _render_linear_plot(monthly_series: xr.DataArray, output_png: Path) -> None:
    table = _yearly_monthly_table(monthly_series)
    years = table.columns.to_list()
    current_year = years[-1]
    previous_years = years[:-1]

    month_positions = np.arange(1, 13, dtype=np.int32)
    month_labels = [pd.Timestamp(2001, month, 1).strftime("%b") for month in month_positions]

    fig, ax = plt.subplots(figsize=(12.0, 7.2), dpi=180)
    fig.patch.set_facecolor("#f6f3eb")
    ax.set_facecolor("#fcfaf4")

    blue_faded = np.array([0.72, 0.86, 0.97, 0.24], dtype=np.float64)
    blue_deep = np.array([0.08, 0.35, 0.78, 0.90], dtype=np.float64)
    red_line = np.array([0.84, 0.10, 0.14, 0.98], dtype=np.float64)

    prev_count = len(previous_years)
    for idx, year in enumerate(previous_years):
        t = idx / max(1, prev_count - 1)
        line_color = blue_faded + (blue_deep - blue_faded) * t
        linewidth = 1.1 + 0.5 * t
        zorder = 2 + t
        ax.plot(
            month_positions,
            table[year].to_numpy(dtype=np.float64),
            color=line_color,
            linewidth=linewidth,
            solid_capstyle="round",
            zorder=zorder,
        )

    current_values = table[current_year].to_numpy(dtype=np.float64)
    ax.plot(
        month_positions,
        current_values,
        color=np.array([1.0, 0.62, 0.66, 0.22], dtype=np.float64),
        linewidth=6.0,
        solid_capstyle="round",
        zorder=5,
    )
    ax.plot(
        month_positions,
        current_values,
        color=red_line,
        linewidth=2.8,
        solid_capstyle="round",
        zorder=6,
    )

    valid_current = np.where(np.isfinite(current_values))[0]
    if valid_current.size:
        end_idx = int(valid_current[-1])
        ax.scatter(
            [month_positions[end_idx]],
            [current_values[end_idx]],
            color=red_line,
            edgecolors="white",
            linewidths=0.8,
            s=60,
            zorder=7,
        )

    ax.set_xlim(1, 12)
    ax.set_xticks(month_positions)
    ax.set_xticklabels(month_labels, fontsize=11, color="#425466")
    ax.tick_params(axis="y", labelsize=10, colors="#5f6f7f")
    ax.grid(axis="y", color="#c5ced6", alpha=0.45, linewidth=0.9)
    ax.grid(axis="x", color="#d8dfe5", alpha=0.22, linewidth=0.6)

    for spine_name in ["top", "right"]:
        ax.spines[spine_name].set_visible(False)
    ax.spines["left"].set_color("#cad3db")
    ax.spines["bottom"].set_color("#cad3db")

    ax.set_ylabel("SST (degC)", fontsize=11, color="#425466")
    ax.set_title(f"{TITLE}\n{SUBTITLE}", fontsize=18, fontweight="bold", color="#243648", pad=18)

    ax.text(
        0.99,
        -0.12,
        "Previous years fade from deep blue (recent) to lighter blue (older)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color="#5f6f7f",
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    progress = coastal.ProgressMonitor(total_steps=13, label="SST Coastal Linear Comparison")
    monthly_continuous, source_diagnostics, output_paths, cache_hit = _load_or_build_processed_series(progress)
    progress.step("Prepared monthly coastal SST series for linear comparison")

    _render_linear_plot(monthly_continuous, OUTPUT_PNG)
    progress.step("Rendered linear coastal SST comparison plot")

    print("\nOutputs:")
    print(f"  Linear plot: {OUTPUT_PNG}")
    print(f"  Monthly series: {output_paths['monthly']}")
    if not cache_hit:
        print(f"  Coastal selection plot: {output_paths['selected_cells_plot']}")

    first_nrt = source_diagnostics.get("first_nrt_month_used")
    if first_nrt is None:
        print("  Dataset switch point: NRT not used in stitched series (MY covers full range)")
    else:
        print(f"  Dataset switch point: first NRT month used = {first_nrt}")


if __name__ == "__main__":
    main()