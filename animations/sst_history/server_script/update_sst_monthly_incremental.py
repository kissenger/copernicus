from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import hashlib

import copernicusmarine
import numpy as np
import pandas as pd
import xarray as xr
from dotenv import load_dotenv


SERVER_DIR = Path(__file__).resolve().parent
PROCESSED_FILE = SERVER_DIR / "uk_sst_monthly_continuous_series__degc.nc"
DIAGNOSTICS_FILE = SERVER_DIR / "incremental_update_diagnostics.json"
MASK_CACHE_FILE = SERVER_DIR / "coastal_masks.npz"

MY_DATASET_ID = "cmems-IFREMER-ATL-SST-L4-REP-OBS_FULL_TIME_SERIE"
NRT_DATASET_ID = "IFREMER-ATL-SST-L4-NRT-OBS_FULL_TIME_SERIE"
VARIABLE_NAME = "sea_surface_temperature"

MINIMUM_LONGITUDE = -12.0
MAXIMUM_LONGITUDE = 4.0
MINIMUM_LATITUDE = 48.0
MAXIMUM_LATITUDE = 62.5

COASTAL_DISTANCE_CELLS = 2
INITIAL_LOOKBACK_MONTHS = 12
LOOKBACK_GROWTH_STEP_MONTHS = 3
MAX_LOOKBACK_MONTHS = 36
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


def _grid_signature(data_array: xr.DataArray, distance_cells: int) -> str:
    lat_dim = _find_dim_name(data_array, "lat")
    lon_dim = _find_dim_name(data_array, "lon")
    lats = np.asarray(data_array[lat_dim].values, dtype=np.float64)
    lons = np.asarray(data_array[lon_dim].values, dtype=np.float64)
    payload = (
        f"d={int(distance_cells)}|"
        f"lat={lats.size}:{float(lats[0]):.8f}:{float(lats[-1]):.8f}|"
        f"lon={lons.size}:{float(lons[0]):.8f}:{float(lons[-1]):.8f}"
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _load_mask_from_cache(signature: str) -> np.ndarray | None:
    if not MASK_CACHE_FILE.exists():
        return None
    try:
        with np.load(MASK_CACHE_FILE, allow_pickle=False) as cache:
            key = f"mask_{signature}"
            if key not in cache:
                return None
            return cache[key].astype(bool)
    except Exception:
        return None


def _get_coastal_selection_mask_from_cache(data_array: xr.DataArray, distance_cells: int) -> tuple[xr.DataArray, str]:
    lat_dim = _find_dim_name(data_array, "lat")
    lon_dim = _find_dim_name(data_array, "lon")
    signature = _grid_signature(data_array, distance_cells)
    cached_mask = _load_mask_from_cache(signature)
    if cached_mask is None:
        raise FileNotFoundError(
            f"No cached coastal mask for grid signature {signature}. "
            f"Build {MASK_CACHE_FILE.name} first using build_coastal_mask_cache.py."
        )

    if cached_mask.shape != (data_array.sizes[lat_dim], data_array.sizes[lon_dim]):
        raise ValueError(
            f"Cached mask shape {cached_mask.shape} does not match data grid "
            f"({data_array.sizes[lat_dim]}, {data_array.sizes[lon_dim]})."
        )

    mask_da = xr.DataArray(
        cached_mask.astype(bool),
        dims=(lat_dim, lon_dim),
        coords={lat_dim: data_array[lat_dim], lon_dim: data_array[lon_dim]},
        name="coastal_selected_mask",
    )
    return mask_da, signature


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


def _save_processed_monthly(monthly: xr.DataArray, output_path: Path) -> None:
    arr = monthly.astype(np.float32)
    arr.attrs["units"] = "degC"
    arr.name = "uk_sst_monthly_mean_continuous_degC"
    arr.to_netcdf(
        output_path,
        encoding={
            arr.name: {
                "dtype": "float32",
                "zlib": True,
                "complevel": 4,
                "shuffle": True,
            }
        },
    )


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

        my_mask, my_mask_signature = _get_coastal_selection_mask_from_cache(my_var, COASTAL_DISTANCE_CELLS)
        nrt_mask, nrt_mask_signature = _get_coastal_selection_mask_from_cache(nrt_var, COASTAL_DISTANCE_CELLS)

        my_series = _area_mean_series_low_memory(my_var, my_mask)
        nrt_series = _area_mean_series_low_memory(nrt_var, nrt_mask)

        my_monthly = _to_monthly_mean(my_series)
        nrt_monthly = _to_monthly_mean(nrt_series)
        stitched_tail, diag = _stitch_monthly(my_monthly, nrt_monthly)
        diag["my_mask_signature"] = my_mask_signature
        diag["nrt_mask_signature"] = nrt_mask_signature
        diag["mask_cache_file"] = str(MASK_CACHE_FILE)
        return stitched_tail, diag


def main() -> None:
    load_dotenv()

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

    if not MASK_CACHE_FILE.exists():
        raise FileNotFoundError(
            f"Missing {MASK_CACHE_FILE}. Build it first using build_coastal_mask_cache.py."
        )

    attempt_diag: dict[str, object] = {}
    stitched_tail: xr.DataArray | None = None

    lookback = INITIAL_LOOKBACK_MONTHS
    while lookback <= MAX_LOOKBACK_MONTHS:
        refresh_start = max(existing_start, existing_end - pd.DateOffset(months=lookback))
        tail, diag = _run_refresh_window(refresh_start, end_month, bounds)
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
    _save_processed_monthly(updated, PROCESSED_FILE)

    diagnostics = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "processed_file": str(PROCESSED_FILE),
        "existing_start": existing_start.strftime("%Y-%m"),
        "existing_end_before_update": existing_end.strftime("%Y-%m"),
        "updated_end_after_update": pd.Timestamp(updated["time"].values.max()).strftime("%Y-%m"),
        "coastal_distance_cells": int(COASTAL_DISTANCE_CELLS),
        "mask_cache_file": str(MASK_CACHE_FILE),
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
