from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import copernicusmarine
import numpy as np
import pandas as pd
import xarray as xr
from dotenv import load_dotenv
from matplotlib.path import Path as MplPath
from scipy.ndimage import distance_transform_edt


SERVER_DIR = Path(__file__).resolve().parent
SST_HISTORY_DIR = SERVER_DIR.parent
BASE_DIR = SST_HISTORY_DIR.parent.parent
BOUNDARIES_DIR = BASE_DIR / "_mapdata" / "boundaries"
PROCESSED_FILE = SERVER_DIR / "uk_sst_monthly_continuous_series__degc.nc"
DIAGNOSTICS_FILE = SERVER_DIR / "incremental_update_diagnostics.json"

MY_DATASET_ID = "cmems_obs-sst_atl_phy_my_l3s_P1D-m"
NRT_DATASET_ID = "cmems_obs-sst_atl_phy_nrt_l3s_P1D-m"
VARIABLE_NAME = "sea_surface_temperature"

MINIMUM_LONGITUDE = -12.0
MAXIMUM_LONGITUDE = 4.0
MINIMUM_LATITUDE = 48.0
MAXIMUM_LATITUDE = 62.5

COASTAL_DISTANCE_CELLS = 2
INITIAL_LOOKBACK_MONTHS = 18
LOOKBACK_GROWTH_STEP_MONTHS = 6
MAX_LOOKBACK_MONTHS = 60
MIN_OVERLAP_MONTHS = 6


def _env_float(name: str, fallback: float) -> float:
    value = os.getenv(name)
    return float(value) if value is not None else fallback


def _find_dim_name(data_array: xr.DataArray, key: str) -> str:
    for dim in data_array.dims:
        if key in dim.lower():
            return dim
    raise ValueError(f"Could not find '{key}' dimension in {data_array.dims}")


def _to_celsius(data_array: xr.DataArray) -> xr.DataArray:
    units = str(data_array.attrs.get("units", "")).strip().lower()
    if units in {"k", "kelvin"}:
        out = data_array - np.float32(273.15)
        out.attrs["units"] = "degC"
        return out
    return data_array


def _load_boundary_polygons(boundaries_dir: Path) -> list[np.ndarray]:
    import shapefile

    boundary_files = [
        boundaries_dir / "Great Britain" / "gb.shp",
        boundaries_dir / "Ireland" / "ie.shp",
    ]

    polygons: list[np.ndarray] = []
    for shp_path in boundary_files:
        if not shp_path.exists():
            continue
        reader = shapefile.Reader(str(shp_path))
        for shape in reader.shapes():
            points = np.asarray(shape.points, dtype=np.float64)
            if points.size == 0:
                continue
            parts = list(shape.parts) + [len(points)]
            for idx in range(len(parts) - 1):
                ring = points[parts[idx]:parts[idx + 1]]
                if ring.shape[0] >= 3:
                    polygons.append(ring)
    if not polygons:
        raise FileNotFoundError(f"No valid boundary polygons loaded from {boundaries_dir}")
    return polygons


def _build_land_mask(polygons: list[np.ndarray], lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    mesh_lons, mesh_lats = np.meshgrid(lons, lats)
    points = np.column_stack([mesh_lons.ravel(), mesh_lats.ravel()])

    land_flat = np.zeros(points.shape[0], dtype=bool)
    for polygon in polygons:
        path = MplPath(polygon)
        land_flat |= path.contains_points(points)

    return land_flat.reshape(mesh_lats.shape)


def _build_coastal_selection_mask(data_array: xr.DataArray, polygons: list[np.ndarray], distance_cells: int) -> xr.DataArray:
    lat_dim = _find_dim_name(data_array, "lat")
    lon_dim = _find_dim_name(data_array, "lon")
    time_dim = _find_dim_name(data_array, "time")

    lats = data_array[lat_dim].values
    lons = data_array[lon_dim].values

    land_mask = _build_land_mask(polygons, lats, lons)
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


def _area_mean_series_low_memory(data_array: xr.DataArray, selection_mask: xr.DataArray) -> xr.DataArray:
    time_dim = _find_dim_name(data_array, "time")
    lat_dim = _find_dim_name(data_array, "lat")

    latitudes = np.asarray(data_array[lat_dim].values, dtype=np.float32)
    mask_vals = np.asarray(selection_mask.values, dtype=bool)
    lat_weights = np.cos(np.deg2rad(latitudes)).astype(np.float32)
    area_weights_vals = lat_weights[:, None] * mask_vals.astype(np.float32)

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
        values[time_idx] = float(
            np.sum(slice_vals[valid] * slice_weights, dtype=np.float64)
            / np.sum(slice_weights, dtype=np.float64)
        )

    return xr.DataArray(
        values,
        dims=(time_dim,),
        coords={time_dim: data_array[time_dim]},
        name="coastal_mean_degC",
    )


def _to_monthly_mean(series_c: xr.DataArray) -> xr.DataArray:
    monthly = series_c.resample(time="MS").mean(skipna=True)
    if monthly.sizes.get("time", 0) < 1:
        raise ValueError("No monthly means available in downloaded window.")
    return monthly


def _stitch_monthly(my_monthly: xr.DataArray, nrt_monthly: xr.DataArray) -> tuple[xr.DataArray, dict]:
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

    nrt_corrected = nrt_monthly * float(slope) + float(intercept)
    stitched = my_monthly.combine_first(nrt_corrected)

    start = pd.Timestamp(stitched["time"].values.min()).to_period("M").to_timestamp()
    end = pd.Timestamp(stitched["time"].values.max()).to_period("M").to_timestamp()
    full_time = pd.date_range(start=start, end=end, freq="MS")
    stitched = stitched.reindex(time=full_time)

    if bool(stitched.isnull().any()):
        stitched = stitched.interpolate_na(dim="time", method="linear", fill_value="extrapolate")

    stitched.attrs["units"] = "degC"
    stitched.name = "uk_sst_monthly_mean_continuous_degC"

    diagnostics = {
        "overlap_month_count": overlap_count,
        "correction_slope": float(slope),
        "correction_intercept_degC": float(intercept),
        "stitched_start_month": pd.Timestamp(full_time[0]).strftime("%Y-%m"),
        "stitched_end_month": pd.Timestamp(full_time[-1]).strftime("%Y-%m"),
    }
    return stitched, diagnostics


def _download_subset_to_file(
    dataset_id: str,
    output_file: Path,
    start_dt: str,
    end_dt: str,
    bounds: dict[str, float],
) -> None:
    copernicusmarine.subset(
        dataset_id=dataset_id,
        variables=[VARIABLE_NAME],
        minimum_longitude=bounds["minimum_longitude"],
        maximum_longitude=bounds["maximum_longitude"],
        minimum_latitude=bounds["minimum_latitude"],
        maximum_latitude=bounds["maximum_latitude"],
        start_datetime=start_dt,
        end_datetime=end_dt,
        output_filename=output_file.name,
        output_directory=str(output_file.parent),
    )


def _login() -> None:
    if not copernicusmarine.login(check_credentials_valid=True):
        copernicusmarine.login(
            username=os.getenv("USRNAME"),
            password=os.getenv("PASSWD"),
        )


def _merge_with_existing(existing: xr.DataArray, refreshed_tail: xr.DataArray) -> xr.DataArray:
    tail_start = pd.Timestamp(refreshed_tail["time"].values.min()).to_period("M").to_timestamp()
    head = existing.where(existing["time"] < np.datetime64(tail_start), drop=True)
    merged = refreshed_tail.combine_first(head).sortby("time")

    start = pd.Timestamp(merged["time"].values.min()).to_period("M").to_timestamp()
    end = pd.Timestamp(merged["time"].values.max()).to_period("M").to_timestamp()
    merged = merged.reindex(time=pd.date_range(start=start, end=end, freq="MS"))

    if bool(merged.isnull().any()):
        merged = merged.interpolate_na(dim="time", method="linear", fill_value="extrapolate")

    merged.attrs["units"] = "degC"
    merged.name = "uk_sst_monthly_mean_continuous_degC"
    return merged


def _run_refresh_window(
    my_start: pd.Timestamp,
    end_month: pd.Timestamp,
    bounds: dict[str, float],
    polygons: list[np.ndarray],
) -> tuple[xr.DataArray, dict]:
    with tempfile.TemporaryDirectory(prefix="sst_server_update_") as tmp:
        tmp_dir = Path(tmp)
        my_file = tmp_dir / "my.nc"
        nrt_file = tmp_dir / "nrt.nc"

        start_str = my_start.strftime("%Y-%m-01T00:00:00")
        end_str = end_month.strftime("%Y-%m-%dT23:59:59")

        _download_subset_to_file(MY_DATASET_ID, my_file, start_str, end_str, bounds)
        _download_subset_to_file(NRT_DATASET_ID, nrt_file, start_str, end_str, bounds)

        ds_my = xr.open_dataset(my_file, decode_times=True)
        ds_nrt = xr.open_dataset(nrt_file, decode_times=True)
        my_var = _to_celsius(ds_my[VARIABLE_NAME])
        nrt_var = _to_celsius(ds_nrt[VARIABLE_NAME])

        my_mask = _build_coastal_selection_mask(my_var, polygons, COASTAL_DISTANCE_CELLS)
        nrt_mask = _build_coastal_selection_mask(nrt_var, polygons, COASTAL_DISTANCE_CELLS)

        my_series = _area_mean_series_low_memory(my_var, my_mask)
        nrt_series = _area_mean_series_low_memory(nrt_var, nrt_mask)

        my_monthly = _to_monthly_mean(my_series)
        nrt_monthly = _to_monthly_mean(nrt_series)
        stitched_tail, diag = _stitch_monthly(my_monthly, nrt_monthly)
        return stitched_tail, diag


def main() -> None:
    load_dotenv(BASE_DIR / ".env")

    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(
            f"Processed monthly series not found at {PROCESSED_FILE}. "
            "Copy uk_sst_monthly_continuous_series__degc.nc into server_script first."
        )

    existing = xr.open_dataarray(PROCESSED_FILE).load()
    existing_start = pd.Timestamp(existing["time"].values.min()).to_period("M").to_timestamp()
    existing_end = pd.Timestamp(existing["time"].values.max()).to_period("M").to_timestamp()

    bounds = {
        "minimum_longitude": _env_float("SST_MIN_LON", MINIMUM_LONGITUDE),
        "maximum_longitude": _env_float("SST_MAX_LON", MAXIMUM_LONGITUDE),
        "minimum_latitude": _env_float("SST_MIN_LAT", MINIMUM_LATITUDE),
        "maximum_latitude": _env_float("SST_MAX_LAT", MAXIMUM_LATITUDE),
    }

    end_month = pd.Timestamp.utcnow().to_period("M").to_timestamp() + pd.offsets.MonthEnd(0)

    _login()
    polygons = _load_boundary_polygons(BOUNDARIES_DIR)

    attempt_diag: dict[str, object] = {}
    stitched_tail: xr.DataArray | None = None

    lookback = INITIAL_LOOKBACK_MONTHS
    while lookback <= MAX_LOOKBACK_MONTHS:
        refresh_start = max(existing_start, existing_end - pd.DateOffset(months=lookback))
        tail, diag = _run_refresh_window(refresh_start, end_month, bounds, polygons)
        overlap_count = int(diag["overlap_month_count"])

        attempt_diag = {
            "lookback_months": int(lookback),
            "refresh_start": refresh_start.strftime("%Y-%m"),
            "refresh_end": end_month.strftime("%Y-%m"),
            **diag,
        }

        stitched_tail = tail
        if overlap_count >= MIN_OVERLAP_MONTHS:
            break
        lookback += LOOKBACK_GROWTH_STEP_MONTHS

    if stitched_tail is None:
        raise RuntimeError("Incremental refresh failed to produce any stitched tail series.")

    updated = _merge_with_existing(existing, stitched_tail)
    updated.to_netcdf(PROCESSED_FILE)

    diagnostics = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "processed_file": str(PROCESSED_FILE),
        "existing_start": existing_start.strftime("%Y-%m"),
        "existing_end_before_update": existing_end.strftime("%Y-%m"),
        "updated_end_after_update": pd.Timestamp(updated["time"].values.max()).strftime("%Y-%m"),
        "coastal_distance_cells": int(COASTAL_DISTANCE_CELLS),
        "bounds": bounds,
        "window_attempt": attempt_diag,
    }
    DIAGNOSTICS_FILE.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    print("Incremental SST update complete")
    print(f"  Processed series: {PROCESSED_FILE}")
    print(f"  Diagnostics: {DIAGNOSTICS_FILE}")
    print(f"  Window used: {attempt_diag.get('refresh_start')} -> {attempt_diag.get('refresh_end')}")
    print(f"  Overlap months: {attempt_diag.get('overlap_month_count')}")


if __name__ == "__main__":
    main()
