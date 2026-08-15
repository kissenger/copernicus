from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt

import create_sst_history_radial_coastal as coastal

try:
    from scipy.ndimage import distance_transform_edt
except Exception as exc:  # pragma: no cover - import guard for runtime environments without scipy
    distance_transform_edt = None
    _SCIPY_IMPORT_ERROR = exc
else:
    _SCIPY_IMPORT_ERROR = None

TITLE = "UK Coastal SST Coastal-Cell Sensitivity"
SUBTITLE = "Effect of coastal-distance threshold on the stitched monthly series"
OUTPUT_DIR = coastal.RESULTS_DIR / "coastal_cell_sensitivity"
SUMMARY_CSV = OUTPUT_DIR / "coastal_cell_sensitivity_summary.csv"
DETAILS_JSON = OUTPUT_DIR / "coastal_cell_sensitivity_summary.json"
PLOT_PNG = OUTPUT_DIR / "coastal_cell_sensitivity_summary.png"
DEFAULT_DISTANCE_VALUES = tuple(range(0, 9))


@dataclass(frozen=True)
class SensitivityRow:
    distance_cells: int
    my_selected_cell_count: int
    nrt_selected_cell_count: int
    my_selected_weight_sum: float
    nrt_selected_weight_sum: float
    overlap_month_count: int
    bias_correction_degC: float
    stitched_start: str
    stitched_end: str
    stitched_mean_degC: float
    stitched_std_degC: float
    july_mean_degC: float
    july_sample_count: int
    delta_mean_vs_baseline_degC: float
    delta_july_mean_vs_baseline_degC: float


def _require_scipy() -> None:
    if distance_transform_edt is None:
        raise RuntimeError(
            "scipy is required for the coastal-cell sensitivity script. "
            "Install scipy or run in the project environment that already includes it."
        ) from _SCIPY_IMPORT_ERROR


def _build_coastal_selection_mask_for_distance(data_array: xr.DataArray, polygons: list[np.ndarray], distance_cells: int) -> xr.DataArray:
    lat_dim = coastal._find_dim_name(data_array, "lat")
    lon_dim = coastal._find_dim_name(data_array, "lon")
    time_dim = coastal._find_dim_name(data_array, "time")

    lats = data_array[lat_dim].values
    lons = data_array[lon_dim].values

    land_mask = coastal._build_land_mask(polygons, lats, lons)
    ocean_mask = ~land_mask
    distance_to_land = distance_transform_edt(ocean_mask)
    coastal_mask = ocean_mask & (distance_to_land <= float(distance_cells))
    valid_any = data_array.notnull().any(dim=time_dim).values
    selected = coastal_mask & valid_any

    return xr.DataArray(
        selected,
        dims=(lat_dim, lon_dim),
        coords={lat_dim: data_array[lat_dim], lon_dim: data_array[lon_dim]},
        name="coastal_selected_mask",
    )


def _area_mean_series_low_memory(data_array: xr.DataArray, selection_mask: xr.DataArray) -> tuple[xr.DataArray, dict]:
    time_dim = coastal._find_dim_name(data_array, "time")
    lat_dim = coastal._find_dim_name(data_array, "lat")
    lon_dim = coastal._find_dim_name(data_array, "lon")

    latitudes = np.asarray(data_array[lat_dim].values, dtype=np.float32)
    mask_vals = np.asarray(selection_mask.values, dtype=bool)
    lat_weights = np.cos(np.deg2rad(latitudes)).astype(np.float32)
    area_weights_vals = lat_weights[:, None] * mask_vals.astype(np.float32)
    weight_sum = float(np.sum(area_weights_vals, dtype=np.float64))

    time_values = pd.to_datetime(data_array[time_dim].values)
    values = np.full(time_values.shape[0], np.nan, dtype=np.float32)

    for time_idx in range(time_values.shape[0]):
        slice_vals = np.asarray(data_array.isel({time_dim: time_idx}).values, dtype=np.float32)
        valid = np.isfinite(slice_vals) & mask_vals
        if not np.any(valid):
            continue
        slice_weights = area_weights_vals[valid]
        if slice_weights.size == 0:
            continue
        values[time_idx] = float(np.sum(slice_vals[valid] * slice_weights, dtype=np.float64) / np.sum(slice_weights, dtype=np.float64))

    mean_series = xr.DataArray(
        values,
        dims=(time_dim,),
        coords={time_dim: data_array[time_dim]},
        name="coastal_mean_degC",
    )

    meta = {
        "selected_cell_count": int(np.sum(mask_vals)),
        "selected_weight_sum": weight_sum,
    }
    return mean_series, meta


def _stitch_continuous_monthly_series_relaxed(
    my_monthly: xr.DataArray,
    nrt_monthly: xr.DataArray,
) -> tuple[xr.DataArray, float, int, dict]:
    overlap = xr.merge(
        [my_monthly.rename("my"), nrt_monthly.rename("nrt")],
        join="inner",
        compat="override",
    )

    overlap_valid = overlap.dropna(dim="time", how="any")
    overlap_count = int(overlap_valid.sizes.get("time", 0))

    if overlap_count >= 12 and np.nanstd(overlap_valid["nrt"].values) > 1e-9:
        slope, intercept = np.polyfit(
            overlap_valid["nrt"].values.astype(np.float64),
            overlap_valid["my"].values.astype(np.float64),
            deg=1,
        )
    elif overlap_count >= 1:
        slope = 1.0
        intercept = float(np.nanmean(overlap_valid["my"].values - overlap_valid["nrt"].values))
    else:
        slope = 1.0
        intercept = 0.0

    nrt_bias_corrected = nrt_monthly * float(slope) + float(intercept)
    bias_c = float(np.nanmean(overlap_valid["nrt"].values - overlap_valid["my"].values)) if overlap_count >= 1 else float("nan")

    stitched = my_monthly.combine_first(nrt_bias_corrected)

    start = pd.Timestamp(stitched["time"].values.min()).to_period("M").to_timestamp()
    end = pd.Timestamp(stitched["time"].values.max()).to_period("M").to_timestamp()
    full_time = pd.date_range(start=start, end=end, freq="MS")
    stitched = stitched.reindex(time=full_time)

    if bool(stitched.isnull().any()):
        stitched = stitched.interpolate_na(dim="time", method="linear", fill_value="extrapolate")

    stitched.attrs["units"] = "degC"
    stitched.attrs["nrt_bias_correction_degC"] = bias_c
    stitched.attrs["overlap_month_count"] = overlap_count
    stitched.name = "uk_sst_monthly_mean_continuous_degC"

    source_diagnostics = {
        "stitched_start_month": pd.Timestamp(full_time[0]).strftime("%Y-%m"),
        "stitched_end_month": pd.Timestamp(full_time[-1]).strftime("%Y-%m"),
        "total_months": int(stitched.sizes.get("time", 0)),
        "my_months_available": int(my_monthly.count().item()),
        "nrt_months_used": int(nrt_monthly.count().item()),
        "overlap_months_available": overlap_count,
        "first_nrt_month_used": None,
        "last_nrt_month_used": None,
        "nrt_bias_correction_degC": bias_c,
        "nrt_to_my_correction_slope": float(slope),
        "nrt_to_my_correction_intercept_degC": float(intercept),
        "bias_overlap_month_count": overlap_count,
    }
    return stitched, bias_c, overlap_count, source_diagnostics


def _build_monthly_series_for_distance(
    my_var: xr.DataArray,
    nrt_var: xr.DataArray,
    polygons: list[np.ndarray],
    distance_cells: int,
) -> tuple[xr.DataArray, dict]:
    my_mask = _build_coastal_selection_mask_for_distance(my_var, polygons, distance_cells)
    nrt_mask = _build_coastal_selection_mask_for_distance(nrt_var, polygons, distance_cells)

    my_series, my_meta = _area_mean_series_low_memory(my_var, my_mask)
    nrt_series, nrt_meta = _area_mean_series_low_memory(nrt_var, nrt_mask)

    my_monthly = coastal._to_monthly_mean(my_series)
    nrt_monthly = coastal._to_monthly_mean(nrt_series)
    monthly_continuous, bias_c, overlap_count, source_diagnostics = _stitch_continuous_monthly_series_relaxed(
        my_monthly,
        nrt_monthly,
    )

    july_series = monthly_continuous.where(monthly_continuous["time"].dt.month == 7, drop=True)

    summary = {
        "distance_cells": int(distance_cells),
        "my_selected_cell_count": int(my_meta["selected_cell_count"]),
        "nrt_selected_cell_count": int(nrt_meta["selected_cell_count"]),
        "my_selected_weight_sum": float(my_meta["selected_weight_sum"]),
        "nrt_selected_weight_sum": float(nrt_meta["selected_weight_sum"]),
        "overlap_month_count": int(overlap_count),
        "bias_correction_degC": float(bias_c),
        "stitched_start": pd.Timestamp(monthly_continuous["time"].values.min()).strftime("%Y-%m"),
        "stitched_end": pd.Timestamp(monthly_continuous["time"].values.max()).strftime("%Y-%m"),
        "stitched_mean_degC": float(monthly_continuous.mean(skipna=True).item()),
        "stitched_std_degC": float(monthly_continuous.std(skipna=True).item()),
        "july_mean_degC": float(july_series.mean(skipna=True).item()),
        "july_sample_count": int(july_series.count().item()),
        "source_diagnostics": source_diagnostics,
    }
    return monthly_continuous, summary


def _summarize_distance_sensitivity(
    monthly_by_distance: dict[int, xr.DataArray],
    summary_rows: list[SensitivityRow],
    output_dir: Path,
) -> None:
    rows = pd.DataFrame([asdict(row) for row in summary_rows]).sort_values("distance_cells")

    valid_baseline = rows[
        rows["stitched_mean_degC"].notna()
        & rows["july_mean_degC"].notna()
        & (rows["my_selected_cell_count"] > 0)
        & (rows["nrt_selected_cell_count"] > 0)
    ]
    if valid_baseline.empty:
        raise RuntimeError("No valid sensitivity rows were produced; cannot compute baseline deltas.")

    baseline_distance = int(valid_baseline["distance_cells"].iloc[0])
    baseline_mean = float(valid_baseline["stitched_mean_degC"].iloc[0])
    baseline_july_mean = float(valid_baseline["july_mean_degC"].iloc[0])

    rows["delta_mean_vs_baseline_degC"] = rows["stitched_mean_degC"] - baseline_mean
    rows["delta_july_mean_vs_baseline_degC"] = rows["july_mean_degC"] - baseline_july_mean

    rows.to_csv(output_dir / SUMMARY_CSV.name, index=False)

    month_index = pd.to_datetime(monthly_by_distance[baseline_distance]["time"].values)
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 10.0), dpi=180, constrained_layout=True)
    fig.patch.set_facecolor("#f6f3eb")

    ax0, ax1 = axes
    ax0.set_facecolor("#fcfaf4")
    ax1.set_facecolor("#fcfaf4")

    ax0.plot(rows["distance_cells"], rows["my_selected_cell_count"], marker="o", color="#2f5c8a", linewidth=2.0, label="MY cell count")
    ax0.plot(rows["distance_cells"], rows["nrt_selected_cell_count"], marker="o", color="#b24a4a", linewidth=2.0, label="NRT cell count")
    ax0.set_xlabel("Coastal distance threshold (grid cells)")
    ax0.set_ylabel("Selected coastal cell count")
    ax0.set_title("Selected-cell sensitivity")
    ax0.grid(alpha=0.25)
    ax0.legend(frameon=False)

    ax1.plot(rows["distance_cells"], rows["stitched_mean_degC"], marker="o", color="#d14e5a", linewidth=2.0, label="Stitched mean")
    ax1.plot(rows["distance_cells"], rows["july_mean_degC"], marker="o", color="#de8b4e", linewidth=2.0, label="July mean")
    ax1.axhline(baseline_mean, color="#7c8a96", linestyle="--", linewidth=1.2, label="Baseline mean")
    ax1.set_xlabel("Coastal distance threshold (grid cells)")
    ax1.set_ylabel("Temperature (degC)")
    ax1.set_title("Mean temperature sensitivity")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False)

    fig.suptitle(f"{TITLE}\n{SUBTITLE}", fontsize=17, fontweight="bold", color="#243648")
    fig.savefig(output_dir / PLOT_PNG.name, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    report = {
        "baseline_distance_cells": baseline_distance,
        "distance_values": rows["distance_cells"].tolist(),
        "max_selected_cell_count": int(rows[["my_selected_cell_count", "nrt_selected_cell_count"]].to_numpy().max()),
        "min_selected_cell_count": int(rows[["my_selected_cell_count", "nrt_selected_cell_count"]].to_numpy().min()),
        "max_mean_delta_degC": float(rows["delta_mean_vs_baseline_degC"].abs().max()),
        "max_july_delta_degC": float(rows["delta_july_mean_vs_baseline_degC"].abs().max()),
        "baseline_months": [pd.Timestamp(m).strftime("%Y-%m") for m in month_index[:3]],
    }
    (output_dir / DETAILS_JSON.name).write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    _require_scipy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    progress = coastal.ProgressMonitor(total_steps=len(DEFAULT_DISTANCE_VALUES) + 5, label="SST Coastal Cell Sensitivity")

    my_file = coastal._find_latest_raw(coastal.MY_DATASET_ID)
    nrt_file = coastal._find_latest_raw(coastal.NRT_DATASET_ID)
    progress.step("Located latest MY and NRT raw NetCDF files")

    ds_my = xr.open_dataset(my_file, decode_times=True)
    ds_nrt = xr.open_dataset(nrt_file, decode_times=True)
    progress.step("Opened MY and NRT datasets")

    my_var = coastal._to_celsius(ds_my[coastal.VARIABLE_NAME])
    nrt_var = coastal._to_celsius(ds_nrt[coastal.VARIABLE_NAME])
    progress.step("Prepared SST variables")

    polygons = coastal._load_boundary_polygons(coastal.BOUNDARIES_DIR)
    progress.step("Loaded coastline polygons")

    monthly_by_distance: dict[int, xr.DataArray] = {}
    summary_rows: list[SensitivityRow] = []

    for distance_cells in DEFAULT_DISTANCE_VALUES:
        monthly_continuous, summary = _build_monthly_series_for_distance(my_var, nrt_var, polygons, distance_cells)
        monthly_by_distance[distance_cells] = monthly_continuous
        summary_rows.append(
            SensitivityRow(
                distance_cells=summary["distance_cells"],
                my_selected_cell_count=summary["my_selected_cell_count"],
                nrt_selected_cell_count=summary["nrt_selected_cell_count"],
                my_selected_weight_sum=summary["my_selected_weight_sum"],
                nrt_selected_weight_sum=summary["nrt_selected_weight_sum"],
                overlap_month_count=summary["overlap_month_count"],
                bias_correction_degC=summary["bias_correction_degC"],
                stitched_start=summary["stitched_start"],
                stitched_end=summary["stitched_end"],
                stitched_mean_degC=summary["stitched_mean_degC"],
                stitched_std_degC=summary["stitched_std_degC"],
                july_mean_degC=summary["july_mean_degC"],
                july_sample_count=summary["july_sample_count"],
                delta_mean_vs_baseline_degC=float("nan"),
                delta_july_mean_vs_baseline_degC=float("nan"),
            )
        )
        print(
            f"distance={distance_cells}: cells MY={summary['my_selected_cell_count']}, NRT={summary['nrt_selected_cell_count']}, "
            f"overlap={summary['overlap_month_count']}, bias={summary['bias_correction_degC']:.3f}C, "
            f"mean={summary['stitched_mean_degC']:.3f}C"
        )
        progress.step(f"Processed distance threshold {distance_cells}")

    _summarize_distance_sensitivity(monthly_by_distance, summary_rows, OUTPUT_DIR)
    progress.step("Wrote sensitivity summary outputs")

    print("\nOutputs:")
    print(f"  Summary CSV: {OUTPUT_DIR / SUMMARY_CSV.name}")
    print(f"  Summary JSON: {OUTPUT_DIR / DETAILS_JSON.name}")
    print(f"  Summary plot: {OUTPUT_DIR / PLOT_PNG.name}")


if __name__ == "__main__":
    main()