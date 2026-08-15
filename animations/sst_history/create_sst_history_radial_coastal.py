from __future__ import annotations

from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.path import Path as MplPath
from scipy.ndimage import distance_transform_edt

RAW_DIR = Path(__file__).resolve().parent / "_raw"
PROCESSED_DIR = Path(__file__).resolve().parent / "_processed"
RESULTS_DIR = Path(__file__).resolve().parent / "_results"

MY_DATASET_ID = "cmems-IFREMER-ATL-SST-L4-REP-OBS_FULL_TIME_SERIE"
NRT_DATASET_ID = "IFREMER-ATL-SST-L4-NRT-OBS_FULL_TIME_SERIE"
VARIABLE_NAME = "analysed_sst"

TITLE = "UK Coastal Surface Sea Temperature History (1982-present)"
SUBTITLE = "Continuous monthly trajectory (MY + NRT overlap-adjusted)"
HIGHLIGHT_RECENT_MONTHS = 12
COASTAL_DISTANCE_CELLS = 1


class ProgressMonitor:
    def __init__(self, total_steps: int, label: str = "Progress") -> None:
        self.total_steps = max(1, int(total_steps))
        self.label = label
        self.current_step = 0
        self.started_at = perf_counter()
        print(f"[{self.label}] starting ({self.total_steps} steps)")

    def step(self, message: str) -> None:
        self.current_step = min(self.total_steps, self.current_step + 1)
        progress_pct = (self.current_step / self.total_steps) * 100.0
        elapsed_s = perf_counter() - self.started_at
        print(
            f"[{self.label}] {self.current_step:02d}/{self.total_steps:02d} "
            f"({progress_pct:5.1f}%) {message} | elapsed {elapsed_s:6.1f}s"
        )


def _find_base_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    for candidate in [script_dir] + list(script_dir.parents):
        if (candidate / "_mapdata").exists() and (candidate / "_assets").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root from script path. Expected '_mapdata' and '_assets' folders."
    )


BASE_DIR = _find_base_dir()
BOUNDARIES_DIR = BASE_DIR / "_mapdata" / "boundaries"
LOGO_PATH = BASE_DIR / "_assets" / "snround.png"
LOGO_ANCHOR = (0.03, 0.03)
LOGO_SIZE = 0.12


def _find_latest_raw(dataset_id: str) -> Path:
    matches = sorted(RAW_DIR.glob(f"*{dataset_id}*.nc"))
    if not matches:
        raise FileNotFoundError(
            f"No raw NetCDF found for dataset '{dataset_id}' in {RAW_DIR}. Run get_raw.py first."
        )
    return matches[-1]


def _add_logo_bottom_left(fig: plt.Figure) -> None:
    if not LOGO_PATH.exists():
        return
    try:
        logo_img = plt.imread(str(LOGO_PATH))
    except Exception:
        return

    logo_ax = fig.add_axes([LOGO_ANCHOR[0], LOGO_ANCHOR[1], LOGO_SIZE, LOGO_SIZE], zorder=20)
    logo_ax.imshow(logo_img)
    logo_ax.axis("off")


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
    try:
        import shapefile
    except ImportError as exc:
        raise ImportError("pyshp is required for coastline masking. Install with: pip install pyshp") from exc

    if not boundaries_dir.exists():
        raise FileNotFoundError(f"Boundary folder not found: {boundaries_dir}")

    polygons: list[np.ndarray] = []
    for shp_path in sorted(boundaries_dir.rglob("*.shp")):
        reader = shapefile.Reader(str(shp_path))
        for shape in reader.shapes():
            points = shape.points
            if not points:
                continue
            parts = list(shape.parts) + [len(points)]
            for idx in range(len(parts) - 1):
                start = parts[idx]
                end = parts[idx + 1]
                polygon = np.asarray(points[start:end], dtype=np.float64)
                if polygon.shape[0] < 3:
                    continue
                polygons.append(polygon)
    if not polygons:
        raise ValueError(f"No polygons loaded from {boundaries_dir}")
    return polygons


def _build_land_mask(polygons: list[np.ndarray], lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    mesh_lons, mesh_lats = np.meshgrid(lons, lats)
    points = np.column_stack([mesh_lons.ravel(), mesh_lats.ravel()])

    land_flat = np.zeros(points.shape[0], dtype=bool)
    for polygon in polygons:
        path = MplPath(polygon)
        land_flat |= path.contains_points(points)

    return land_flat.reshape(mesh_lats.shape)


def _build_coastal_selection_mask(data_array: xr.DataArray, polygons: list[np.ndarray]) -> xr.DataArray:
    lat_dim = _find_dim_name(data_array, "lat")
    lon_dim = _find_dim_name(data_array, "lon")
    time_dim = _find_dim_name(data_array, "time")

    lats = data_array[lat_dim].values
    lons = data_array[lon_dim].values

    land_mask = _build_land_mask(polygons, lats, lons)
    ocean_mask = ~land_mask

    # Distance in grid cells from each ocean cell to nearest land cell.
    distance_to_land = distance_transform_edt(ocean_mask)
    coastal_mask = ocean_mask & (distance_to_land <= float(COASTAL_DISTANCE_CELLS))

    # Ensure selected cells contain valid SST values in at least one timestep.
    valid_any = data_array.notnull().any(dim=time_dim).values
    selected = coastal_mask & valid_any

    return xr.DataArray(
        selected,
        dims=(lat_dim, lon_dim),
        coords={lat_dim: data_array[lat_dim], lon_dim: data_array[lon_dim]},
        name="coastal_selected_mask",
    )


def _uk_area_mean_series(data_array: xr.DataArray, selection_mask: xr.DataArray) -> tuple[xr.DataArray, dict]:
    time_dim = _find_dim_name(data_array, "time")
    lat_dim = _find_dim_name(data_array, "lat")
    latitudes = np.asarray(data_array[lat_dim].values, dtype=np.float32)
    mask_vals = np.asarray(selection_mask.values, dtype=bool)
    lat_weights = np.cos(np.deg2rad(latitudes)).astype(np.float32)
    area_weights_vals = lat_weights[:, None] * mask_vals.astype(np.float32)

    time_values = pd.to_datetime(data_array[time_dim].values)
    values = np.full(time_values.shape[0], np.nan, dtype=np.float32)

    # Compute weighted means one timestep at a time to avoid multi-GB temporaries.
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

    mean_series = xr.DataArray(
        values,
        dims=(time_dim,),
        coords={time_dim: data_array[time_dim]},
        name="coastal_mean_degC",
    )

    meta = {
        "selected_cell_count": int(np.sum(mask_vals)),
        "selected_weight_sum": float(np.sum(area_weights_vals, dtype=np.float64)),
    }
    return mean_series, meta

def _plot_selected_cells(my_mask: xr.DataArray, nrt_mask: xr.DataArray, output_path: Path) -> None:
    my_lat_dim = _find_dim_name(my_mask, "lat")
    my_lon_dim = _find_dim_name(my_mask, "lon")
    nrt_lat_dim = _find_dim_name(nrt_mask, "lat")
    nrt_lon_dim = _find_dim_name(nrt_mask, "lon")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.0), dpi=160)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], my_mask, my_lat_dim, my_lon_dim, "MY coastal-selected cells"),
        (axes[1], nrt_mask, nrt_lat_dim, nrt_lon_dim, "NRT coastal-selected cells"),
    ]

    for ax, mask, lat_dim, lon_dim, title in panels:
        lats = mask[lat_dim].values
        lons = mask[lon_dim].values
        mesh_lons, mesh_lats = np.meshgrid(lons, lats)

        ax.pcolormesh(
            mesh_lons,
            mesh_lats,
            mask.values.astype(np.float32),
            cmap="Blues",
            shading="nearest",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"Coastal cells used for SST averaging (distance <= {COASTAL_DISTANCE_CELLS} grid cells from coastline)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _monthly_climatology(series_c: xr.DataArray) -> xr.DataArray:
    return series_c.groupby("time.month").mean(skipna=True)


def _to_monthly_mean(series_c: xr.DataArray) -> xr.DataArray:
    monthly = series_c.resample(time="MS").mean(skipna=True)
    if monthly.sizes.get("time", 0) < 1:
        raise ValueError("No monthly means available.")
    return monthly


def _processed_output_paths() -> dict[str, Path]:
    return {
        "climatology": PROCESSED_DIR / "uk_sst_monthly_climatology__continuous__degc.nc",
        "monthly": PROCESSED_DIR / "uk_sst_monthly_continuous_series__degc.nc",
        "annual": PROCESSED_DIR / "uk_sst_annual_means__degc.csv",
        "diagnostics_csv": PROCESSED_DIR / "uk_sst_source_stitch_diagnostics.csv",
        "diagnostics_txt": PROCESSED_DIR / "uk_sst_source_stitch_diagnostics.txt",
        "selected_cells_plot": RESULTS_DIR / "uk_sst_coastal_selected_cells.png",
        "radial_plot": RESULTS_DIR / "uk_sst_radial_continuous_timeline.png",
    }


def _processed_cache_available(output_paths: dict[str, Path]) -> bool:
    required_keys = ("monthly", "diagnostics_txt")
    return all(output_paths[key].exists() for key in required_keys)


def _load_cached_processed_outputs(
    monthly_file: Path,
    diagnostics_txt_file: Path,
) -> tuple[xr.DataArray, float, int, dict]:
    monthly_series = xr.open_dataarray(monthly_file).load()
    source_diagnostics = json.loads(diagnostics_txt_file.read_text(encoding="utf-8"))
    bias_c = float(source_diagnostics.get("nrt_bias_correction_degC", 0.0))
    overlap_count = int(source_diagnostics.get("bias_overlap_month_count", 0))
    return monthly_series, bias_c, overlap_count, source_diagnostics


def _month_name(month_index: int) -> str:
    return datetime(2001, month_index, 1).strftime("%B")


def _stitch_continuous_monthly_series(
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
    if overlap_count < 6:
        raise ValueError(
            "Insufficient MY/NRT overlap for bias correction. "
            "Increase NRT overlap range in get_raw.py."
        )

    overlap_my_vals = overlap_valid["my"].values.astype(np.float64)
    overlap_nrt_vals = overlap_valid["nrt"].values.astype(np.float64)

    if overlap_count >= 12 and np.nanstd(overlap_nrt_vals) > 1e-9:
        # Affine correction handles both offset and scale differences caused by
        # differing coastal cell footprints/resolutions between products.
        slope, intercept = np.polyfit(overlap_nrt_vals, overlap_my_vals, deg=1)
    else:
        slope = 1.0
        intercept = float(np.nanmean(overlap_my_vals - overlap_nrt_vals))

    nrt_bias_corrected = nrt_monthly * float(slope) + float(intercept)
    bias_c = float(np.nanmean(overlap_nrt_vals - overlap_my_vals))

    # Prefer MY where present, then extend and patch with bias-corrected NRT.
    stitched = my_monthly.combine_first(nrt_bias_corrected)

    start = pd.Timestamp(stitched["time"].values.min()).to_period("M").to_timestamp()
    end = pd.Timestamp(stitched["time"].values.max()).to_period("M").to_timestamp()
    full_time = pd.date_range(start=start, end=end, freq="MS")
    stitched = stitched.reindex(time=full_time)

    my_full = my_monthly.reindex(time=full_time)
    nrt_full = nrt_bias_corrected.reindex(time=full_time)
    nrt_used_mask = my_full.isnull() & nrt_full.notnull()
    my_used_mask = my_full.notnull()
    overlap_available_mask = my_full.notnull() & nrt_full.notnull()

    nrt_used_count = int(nrt_used_mask.sum().item())
    my_used_count = int(my_used_mask.sum().item())
    overlap_available_count = int(overlap_available_mask.sum().item())
    total_months = int(stitched.sizes.get("time", 0))

    if nrt_used_count > 0:
        first_nrt_time = pd.Timestamp(nrt_used_mask.time.where(nrt_used_mask, drop=True).values[0]).strftime("%Y-%m")
        last_nrt_time = pd.Timestamp(nrt_used_mask.time.where(nrt_used_mask, drop=True).values[-1]).strftime("%Y-%m")
    else:
        first_nrt_time = None
        last_nrt_time = None

    if bool(stitched.isnull().any()):
        stitched = stitched.interpolate_na(dim="time", method="linear", fill_value="extrapolate")

    stitched.attrs["units"] = "degC"
    stitched.attrs["nrt_bias_correction_degC"] = bias_c
    stitched.attrs["overlap_month_count"] = overlap_count
    stitched.name = "uk_sst_monthly_mean_continuous_degC"

    source_diagnostics = {
        "stitched_start_month": pd.Timestamp(full_time[0]).strftime("%Y-%m"),
        "stitched_end_month": pd.Timestamp(full_time[-1]).strftime("%Y-%m"),
        "total_months": total_months,
        "my_months_available": my_used_count,
        "nrt_months_used": nrt_used_count,
        "overlap_months_available": overlap_available_count,
        "first_nrt_month_used": first_nrt_time,
        "last_nrt_month_used": last_nrt_time,
        "nrt_bias_correction_degC": bias_c,
        "nrt_to_my_correction_slope": float(slope),
        "nrt_to_my_correction_intercept_degC": float(intercept),
        "bias_overlap_month_count": overlap_count,
    }
    return stitched, bias_c, overlap_count, source_diagnostics


def _annual_means(series_monthly: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    df = series_monthly.to_dataframe(name="sst_c").reset_index()
    df["year"] = pd.to_datetime(df["time"]).dt.year
    annual = df.groupby("year", as_index=True)["sst_c"].mean()
    return annual.index.to_numpy(dtype=np.int32), annual.to_numpy(dtype=np.float64)


def _render_radial_plot(
    years: np.ndarray,
    annual_means: np.ndarray,
    monthly_series: xr.DataArray,
    bias_c: float,
    overlap_count: int,
    output_png: Path,
) -> None:
    months = np.arange(1, 13, dtype=np.int32)
    theta = np.linspace(0.0, 2.0 * np.pi, len(months), endpoint=False)

    fig = plt.figure(figsize=(8.5, 8.5), dpi=160)
    ax = fig.add_subplot(111, projection="polar")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fcfcf9")

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    month_labels = [datetime(2001, m, 1).strftime("%b") for m in months]
    ax.set_xticks(theta)
    ax.set_xticklabels(month_labels, fontsize=12)

    # Build one continuous path across all available monthly means, including partial latest year.
    time_values = pd.to_datetime(monthly_series["time"].values)
    radial_values = np.asarray(monthly_series.values, dtype=np.float64)
    month_numbers = time_values.month.to_numpy(dtype=np.int32)
    year_numbers = time_values.year.to_numpy(dtype=np.int32)
    base_year = int(year_numbers[0])

    theta_unwrapped = ((month_numbers - 1) * (2.0 * np.pi / 12.0)) + (year_numbers - base_year) * (2.0 * np.pi)

    blue_start = np.array([0.55, 0.78, 0.95, 0.22], dtype=np.float64)  # faint older blue
    blue_end = np.array([0.08, 0.35, 0.78, 0.92], dtype=np.float64)    # stronger newer blue
    recent_line = np.array([0.84, 0.10, 0.14, 1.00], dtype=np.float64)  # red for last 12 months
    segment_count = len(radial_values) - 1

    recent_start_idx = max(0, segment_count - HIGHLIGHT_RECENT_MONTHS)
    historical_count = max(1, recent_start_idx)

    # Historical trajectory in progressively more solid blues.
    for idx in range(recent_start_idx):
        t = idx / max(1, historical_count - 1)
        segment_blue = blue_start + (blue_end - blue_start) * t
        ax.plot(
            theta_unwrapped[idx:idx + 2],
            radial_values[idx:idx + 2],
            color=segment_blue,
            linewidth=1.3,
            solid_capstyle="round",
            zorder=3,
        )

    # Recent 12 months on top in red only for strong focus.
    for idx in range(recent_start_idx, segment_count):
        ax.plot(
            theta_unwrapped[idx:idx + 2],
            radial_values[idx:idx + 2],
            color=recent_line,
            linewidth=2.0,
            solid_capstyle="round",
            zorder=5,
        )

    ax.scatter(
        [theta_unwrapped[-1]],
        [radial_values[-1]],
        color=recent_line,
        edgecolors="white",
        linewidths=0.7,
        s=55,
        zorder=6,
    )

    # Legend styling cues for historical vs recent data.
    ax.plot([], [], color=blue_end, linewidth=1.3, label="Historical years (blue gradient)")
    ax.plot([], [], color=recent_line, linewidth=2.0, label=f"Last {HIGHLIGHT_RECENT_MONTHS} months (red)")

    radial_min = float(np.floor(np.nanmin(radial_values) - 1.0))
    radial_max = float(np.ceil(np.nanmax(radial_values) + 1.0))
    ax.set_ylim(6.0, 18.0)
    radial_ticks = np.array([6.0, 10.0, 14.0, 18.0], dtype=np.float64)
    ax.set_rticks(radial_ticks)
    ax.set_yticklabels([f"{int(tick)}C" for tick in radial_ticks], fontsize=11, color="#5f6f7f")
    ax.set_rlabel_position(82)

    ax.grid(color="#b8c2cc", alpha=0.7)

    ax.set_title(TITLE, fontsize=14, fontweight="bold", pad=22)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#333333",
        framealpha=0.9,
    )

    _add_logo_bottom_left(fig)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _main_static() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_paths = _processed_output_paths()
    cache_available = _processed_cache_available(output_paths)
    progress = ProgressMonitor(total_steps=5 if cache_available else 13, label="SST Coastal Radial")
    progress.step("Checked output folders and processed-data cache")

    selected_cells_plot = output_paths["selected_cells_plot"]
    climatology_file = output_paths["climatology"]
    monthly_file = output_paths["monthly"]
    annual_file = output_paths["annual"]
    diagnostics_csv_file = output_paths["diagnostics_csv"]
    diagnostics_txt_file = output_paths["diagnostics_txt"]
    output_png = output_paths["radial_plot"]

    if cache_available:
        monthly_continuous, bias_c, overlap_count, source_diagnostics = _load_cached_processed_outputs(
            monthly_file,
            diagnostics_txt_file,
        )
        progress.step("Loaded cached monthly coastal SST series")

        climatology = _monthly_climatology(monthly_continuous)
        years, annual_means = _annual_means(monthly_continuous)
        progress.step("Rebuilt plotting summaries from cached series")

        annual_df = pd.DataFrame({
            "year": years,
            "annual_mean_degC": annual_means,
        })
        if not climatology_file.exists():
            climatology.to_netcdf(climatology_file)
        if not annual_file.exists():
            annual_df.to_csv(annual_file, index=False)
        if not diagnostics_csv_file.exists():
            pd.DataFrame([source_diagnostics]).to_csv(diagnostics_csv_file, index=False)
        progress.step("Verified cached processed outputs are present")

        print(f"Using cached processed monthly series: {monthly_file}")
        print(f"Using cached diagnostics: {diagnostics_txt_file}")
    else:
        my_file = _find_latest_raw(MY_DATASET_ID)
        nrt_file = _find_latest_raw(NRT_DATASET_ID)
        progress.step("Located latest MY and NRT raw NetCDF files")

        print(f"Using MY history file: {my_file}")
        print(f"Using NRT overlap file: {nrt_file}")

        ds_my = xr.open_dataset(my_file, decode_times=True)
        ds_nrt = xr.open_dataset(nrt_file, decode_times=True)
        progress.step("Opened MY and NRT datasets")

        my_var = _to_celsius(ds_my[VARIABLE_NAME])
        nrt_var = _to_celsius(ds_nrt[VARIABLE_NAME])
        progress.step("Prepared SST variables")

        polygons = _load_boundary_polygons(BOUNDARIES_DIR)
        progress.step("Loaded coastline polygons")

        my_coastal_mask = _build_coastal_selection_mask(my_var, polygons)
        nrt_coastal_mask = _build_coastal_selection_mask(nrt_var, polygons)
        progress.step("Built coastal selection masks")

        _plot_selected_cells(my_coastal_mask, nrt_coastal_mask, selected_cells_plot)
        progress.step("Rendered coastal selected-cells map")

        my_series, my_mask_meta = _uk_area_mean_series(my_var, my_coastal_mask)
        nrt_series, nrt_mask_meta = _uk_area_mean_series(nrt_var, nrt_coastal_mask)
        progress.step("Computed coastal area-mean time series")

        my_monthly = _to_monthly_mean(my_series)
        nrt_monthly = _to_monthly_mean(nrt_series)
        monthly_continuous, bias_c, overlap_count, source_diagnostics = _stitch_continuous_monthly_series(
            my_monthly,
            nrt_monthly,
        )
        progress.step("Built stitched monthly MY+NRT series")

        climatology = _monthly_climatology(monthly_continuous)
        years, annual_means = _annual_means(monthly_continuous)
        progress.step("Calculated climatology and annual means")

        monthly_continuous.to_netcdf(monthly_file)
        climatology.to_netcdf(climatology_file)

        annual_df = pd.DataFrame({
            "year": years,
            "annual_mean_degC": annual_means,
        })
        annual_df.to_csv(annual_file, index=False)

        source_diagnostics["coastal_distance_cells"] = int(COASTAL_DISTANCE_CELLS)
        source_diagnostics["my_selected_cell_count"] = int(my_mask_meta["selected_cell_count"])
        source_diagnostics["nrt_selected_cell_count"] = int(nrt_mask_meta["selected_cell_count"])
        source_diagnostics["my_selected_weight_sum"] = float(my_mask_meta["selected_weight_sum"])
        source_diagnostics["nrt_selected_weight_sum"] = float(nrt_mask_meta["selected_weight_sum"])
        pd.DataFrame([source_diagnostics]).to_csv(diagnostics_csv_file, index=False)
        diagnostics_txt_file.write_text(json.dumps(source_diagnostics, indent=2), encoding="utf-8")
        progress.step("Wrote processed outputs and diagnostics")

    _render_radial_plot(
        years,
        annual_means,
        monthly_continuous,
        bias_c,
        overlap_count,
        output_png,
    )
    progress.step("Rendered radial SST timeline plot")

    print("\nOutputs:")
    print(f"  Climatology: {climatology_file}")
    print(f"  Continuous monthly series: {monthly_file}")
    print(f"  Annual means CSV: {annual_file}")
    print(f"  Source diagnostics CSV: {diagnostics_csv_file}")
    print(f"  Source diagnostics TXT: {diagnostics_txt_file}")
    print(f"  Coastal selection plot: {selected_cells_plot}")
    print(f"  Radial plot: {output_png}")

    first_nrt = source_diagnostics["first_nrt_month_used"]
    if first_nrt is None:
        print("  Dataset switch point: NRT not used in stitched series (MY covers full range)")
    else:
        print(f"  Dataset switch point: first NRT month used = {first_nrt}")


ANIM_FPS = 12
ANIM_DURATION_SECONDS = 20
ANIM_FINAL_RANK_SETTLE_SECONDS = 1.5
ANIM_RED_TO_BLUE_TRANSITION_SEGMENTS = 5
ANIM_FIGURE_WIDTH_IN = 7.2
ANIM_FIGURE_HEIGHT_IN = 12.8
ANIM_PLOT_AXES_RECT = [0.08, 0.34, 0.84, 0.50]
ANIM_RANKING_AXES_RECT = [0.5, 0.06, 0.42, 0.24]
ANIM_TITLE_Y = 0.92
ANIM_LOGO_ANCHOR = (0.07, 0.06)
ANIM_LOGO_SIZE = 0.24
ANIM_SOURCE_FOOTER_Y = 0.035
ANIM_SOURCE_REFERENCE = (
    "Source datasets: IFREMER ATL SST L4 REP (doi: 10.48670/moi-00153) | "
    "NRT (doi: 10.48670/moi-00152)"
)
ANIM_MP4_MACRO_BLOCK_SIZE = 1
ANIM_MP4_FFMPEG_PARAMS = [
    "-vf", "setsar=1",
    "-metadata:s:v:0", "rotate=0",
    "-movflags", "+faststart",
]
ANIM_OUTER_RING_LINEWIDTH = 1.0
ANIM_RANK_SLOT_Y = [0.69, 0.55, 0.41, 0.27, 0.16]
ANIM_RANK_PANEL_X = 0.0
ANIM_RANK_PANEL_Y = 0.06
ANIM_RANK_PANEL_W = 1.0
ANIM_RANK_PANEL_H = 0.88
ANIM_RANK_CARD_EXIT_Y = 0.04
ANIM_OUTPUT_MP4 = RESULTS_DIR / "uk_sst_radial_continuous_timeline_coastal_animated.mp4"
ANIM_OUTPUT_INPUTS_JSON = RESULTS_DIR / "uk_sst_radial_continuous_timeline_coastal_animated.inputs.json"


def _build_frame_indices(segment_count: int) -> list[int]:
    total_frames = max(2, int(ANIM_FPS * ANIM_DURATION_SECONDS))
    settle_frames = max(0, int(ANIM_FPS * ANIM_FINAL_RANK_SETTLE_SECONDS))
    indices = np.rint(np.linspace(-1, segment_count - 1, total_frames)).astype(np.int32).tolist()
    if settle_frames > 0:
        indices.extend([segment_count - 1] * settle_frames)
    return indices


def _add_logo_bottom_left_animated(fig: plt.Figure) -> None:
    if not LOGO_PATH.exists():
        return
    try:
        logo_img = plt.imread(str(LOGO_PATH))
    except Exception:
        return

    logo_ax = fig.add_axes([ANIM_LOGO_ANCHOR[0], ANIM_LOGO_ANCHOR[1], ANIM_LOGO_SIZE, ANIM_LOGO_SIZE], zorder=20)
    logo_ax.imshow(logo_img)
    logo_ax.axis("off")


def _hex_to_rgb01(color: str) -> np.ndarray:
    color = color.lstrip("#")
    return np.array(
        [int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)],
        dtype=np.float64,
    ) / 255.0


@lru_cache(maxsize=1)
def _load_britain_ireland_outline_segments() -> list[np.ndarray]:
    try:
        import shapefile
    except Exception:
        return []

    try:
        from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
        from shapely.ops import unary_union
    except Exception:
        return []

    outline_files = [
        BOUNDARIES_DIR / "Great Britain" / "gb.shp",
        BOUNDARIES_DIR / "Ireland" / "ie.shp",
    ]

    polygons: list[Polygon] = []
    for shp_path in outline_files:
        if not shp_path.exists():
            continue
        try:
            reader = shapefile.Reader(str(shp_path))
        except Exception:
            continue
        for shape in reader.shapes():
            points = np.asarray(shape.points, dtype=np.float64)
            if points.size == 0:
                continue
            parts = list(shape.parts) + [len(points)]
            for idx in range(len(parts) - 1):
                start = parts[idx]
                end = parts[idx + 1]
                ring = points[start:end]
                if ring.shape[0] < 3:
                    continue
                if not np.allclose(ring[0], ring[-1]):
                    ring = np.vstack([ring, ring[0]])
                polygon = Polygon(ring)
                if polygon.is_valid and not polygon.is_empty:
                    polygons.append(polygon)

    if not polygons:
        return []

    dissolved = unary_union(polygons)
    segments: list[np.ndarray] = []

    def _append_exteriors(geometry) -> None:
        if geometry.is_empty:
            return
        if isinstance(geometry, Polygon):
            coords = np.asarray(geometry.exterior.coords, dtype=np.float64)
            if coords.shape[0] >= 2:
                segments.append(coords)
            return
        if isinstance(geometry, (MultiPolygon, GeometryCollection)):
            for part in geometry.geoms:
                _append_exteriors(part)

    _append_exteriors(dissolved)
    return segments


def _add_cinematic_ocean_background(fig: plt.Figure) -> None:
    h, w = 1600, 1000
    y = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float64)[None, :]

    top = _hex_to_rgb01("#F3F9FF")
    mid = _hex_to_rgb01("#E2F0FF")
    bottom = _hex_to_rgb01("#CFE3F8")

    top_mix = np.clip((y / 0.55), 0.0, 1.0)[:, :, None]
    low_mix = np.clip(((y - 0.40) / 0.60), 0.0, 1.0)[:, :, None]
    gradient_rgb = (1.0 - top_mix) * top[None, None, :] + top_mix * mid[None, None, :]
    gradient_rgb = (1.0 - low_mix) * gradient_rgb + low_mix * bottom[None, None, :]
    gradient_rgb = np.broadcast_to(gradient_rgb, (h, w, 3)).copy()

    cx, cy = 0.50, 0.44
    rx, ry = 0.42, 0.32
    r2 = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
    glow = np.exp(-r2 * 2.6)
    glow_rgb = _hex_to_rgb01("#F9FCFF")
    gradient_rgb += glow[:, :, None] * glow_rgb[None, None, :] * 0.08

    vignette = np.clip(((x - 0.5) / 0.58) ** 2 + ((y - 0.5) / 0.80) ** 2, 0.0, 1.0)
    vignette_strength = 0.06 * vignette
    gradient_rgb *= (1.0 - vignette_strength[:, :, None])

    texture = (
        0.5 * np.sin(2.0 * np.pi * (x * 7.0 + y * 3.3))
        + 0.5 * np.sin(2.0 * np.pi * (x * 11.0 - y * 5.2))
    )
    gradient_rgb += texture[:, :, None] * 0.0025

    gradient_rgb = np.clip(gradient_rgb, 0.0, 1.0)

    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    bg_ax.imshow(gradient_rgb, origin="upper", aspect="auto", extent=(0.0, 1.0, 1.0, 0.0))
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(1.0, 0.0)

    lon_min, lon_max = -12.0, 4.0
    lat_min, lat_max = 49.0, 61.5
    map_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=1)
    map_ax.set_facecolor((0.0, 0.0, 0.0, 0.0))

    lat_span = lat_max - lat_min
    mean_lat = 0.5 * (lat_min + lat_max)
    lon_lat_aspect = 1.0 / np.cos(np.deg2rad(mean_lat))
    frame_ratio = ANIM_FIGURE_WIDTH_IN / ANIM_FIGURE_HEIGHT_IN
    target_lon_span = lat_span * frame_ratio * lon_lat_aspect
    lon_center = 0.5 * (lon_min + lon_max)

    map_ax.set_xlim(lon_center - 0.5 * target_lon_span, lon_center + 0.5 * target_lon_span)
    map_ax.set_ylim(lat_min, lat_max)
    map_ax.set_aspect("auto")
    map_ax.axis("off")
    for segment in _load_britain_ireland_outline_segments():
        xs = segment[:, 0]
        ys = segment[:, 1]
        valid = np.isfinite(xs) & np.isfinite(ys)
        if np.count_nonzero(valid) < 2:
            continue
        map_ax.plot(xs[valid], ys[valid], color="#5b7591", linewidth=1.2, alpha=0.32, zorder=2)

    bg_ax.axis("off")


def _segment_color_animation(
    segment_idx: int,
    current_end_idx: int,
    highlight_recent_months: int,
) -> tuple[np.ndarray, float]:
    blue_deep = np.array([0.08, 0.35, 0.78, 0.95], dtype=np.float64)
    blue_faded = np.array([0.72, 0.86, 0.97, 0.18], dtype=np.float64)
    red_start = np.array([0.92, 0.42, 0.48, 0.72], dtype=np.float64)
    red_end = np.array([0.84, 0.10, 0.14, 1.00], dtype=np.float64)
    segment_age = current_end_idx - segment_idx
    recent_span = max(1, highlight_recent_months - 1)

    if segment_age < highlight_recent_months:
        red_t = 1.0 - (segment_age / recent_span)
        red_color = red_start + (red_end - red_start) * red_t
        return red_color, 2.0

    transition_age = segment_age - highlight_recent_months
    if transition_age < ANIM_RED_TO_BLUE_TRANSITION_SEGMENTS:
        transition_t = (transition_age + 1) / (ANIM_RED_TO_BLUE_TRANSITION_SEGMENTS + 1)
        blend_color = red_start + (blue_deep - red_start) * transition_t
        linewidth = 2.0 - 0.7 * transition_t
        return blend_color, linewidth

    historical_age = segment_age - highlight_recent_months - ANIM_RED_TO_BLUE_TRANSITION_SEGMENTS
    max_historical_age = max(1, current_end_idx - highlight_recent_months - ANIM_RED_TO_BLUE_TRANSITION_SEGMENTS)
    blue_t = historical_age / max_historical_age
    blue_color = blue_deep + (blue_faded - blue_deep) * blue_t
    return blue_color, 1.3


def _collect_july_entries(
    year_numbers: np.ndarray,
    month_numbers: np.ndarray,
    radial_values: np.ndarray,
) -> list[tuple[int, int, float]]:
    july_entries: list[tuple[int, int, float]] = []
    for point_idx, (year, month, temp_c) in enumerate(zip(year_numbers, month_numbers, radial_values)):
        if int(month) == 7 and np.isfinite(temp_c):
            july_entries.append((int(year), int(point_idx), float(temp_c)))
    return july_entries


def _live_july_top5(
    current_point_idx: int,
    july_entries: list[tuple[int, int, float]],
) -> list[tuple[int, float]]:
    revealed = [(year, temp_c) for year, point_idx, temp_c in july_entries if point_idx <= current_point_idx]
    if not revealed:
        return []
    return sorted(revealed, key=lambda item: item[1], reverse=True)[:5]


def _blend_rgb(color_a: np.ndarray, color_b: np.ndarray, t: float) -> np.ndarray:
    return color_a * (1.0 - t) + color_b * t


def _update_rank_state(
    rank_state: dict[int, dict[str, float | int | None]],
    top5: list[tuple[int, float]],
) -> None:
    target_years = {year for year, _ in top5}

    for rank_idx, (year, temp_c) in enumerate(top5, start=1):
        if year not in rank_state:
            rank_state[year] = {
                "y": 1.05,
                "target_y": ANIM_RANK_SLOT_Y[rank_idx - 1],
                "alpha": 0.0,
                "target_alpha": 1.0,
                "rank": rank_idx,
                "temp_c": temp_c,
            }
        else:
            rank_state[year]["target_y"] = ANIM_RANK_SLOT_Y[rank_idx - 1]
            rank_state[year]["target_alpha"] = 1.0
            rank_state[year]["rank"] = rank_idx
            rank_state[year]["temp_c"] = temp_c

    for year, state in rank_state.items():
        if year in target_years:
            continue
        state["target_y"] = -0.16
        state["target_alpha"] = 1.0
        state["rank"] = None

    for year in list(rank_state.keys()):
        state = rank_state[year]
        state["y"] = float(state["y"]) + (float(state["target_y"]) - float(state["y"])) * 0.36
        state["alpha"] = float(state["alpha"]) + (float(state["target_alpha"]) - float(state["alpha"])) * 0.30
        if state["rank"] is None and float(state["y"]) < ANIM_RANK_CARD_EXIT_Y:
            del rank_state[year]


def _draw_rank_panel(
    rank_ax: plt.Axes,
    rank_state: dict[int, dict[str, float | int | None]],
) -> None:
    rank_ax.cla()
    rank_ax.set_ylim(0.0, 1.0)
    rank_ax.axis("off")

    panel = FancyBboxPatch(
        (ANIM_RANK_PANEL_X, ANIM_RANK_PANEL_Y),
        ANIM_RANK_PANEL_W,
        ANIM_RANK_PANEL_H,
        boxstyle="round,pad=0.010,rounding_size=0.040",
        facecolor=(1.0, 0.99, 0.96, 0.30),
        edgecolor="#000000",
        linewidth=ANIM_OUTER_RING_LINEWIDTH,
        zorder=12,
        joinstyle="round",
        capstyle="round",
        antialiased=True,
        clip_on=False,
    )
    rank_ax.add_patch(panel)

    rank_ax.text(
        0.5,
        ANIM_RANK_PANEL_Y + ANIM_RANK_PANEL_H - 0.06,
        "Warmest July Years",
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        color="#3a2f25",
        zorder=20,
    )

    for idx, y in enumerate(ANIM_RANK_SLOT_Y, start=1):
        rank_ax.text(
            0.24,
            y,
            f"{idx}.",
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color="#4d5f4d",
            zorder=20,
        )

    if not rank_state:
        return

    rank_palette = [
        _hex_to_rgb01("#D14E5A"),
        _hex_to_rgb01("#DE6E60"),
        _hex_to_rgb01("#E68D69"),
        _hex_to_rgb01("#EAAA79"),
        _hex_to_rgb01("#EFCB9B"),
    ]
    white = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    entries = sorted(rank_state.items(), key=lambda item: float(item[1]["y"]), reverse=True)
    for year, state in entries:
        alpha = max(0.0, min(1.0, float(state["alpha"])))
        if alpha < 0.03:
            continue

        y = float(state["y"])
        temp_c = float(state["temp_c"])
        rank = state["rank"]
        rank_idx = int(rank) - 1 if isinstance(rank, int) and rank > 0 else 4
        box_rgb = _blend_rgb(rank_palette[rank_idx], white, 0.23)

        rank_ax.text(
            0.64,
            y,
            f"{year}   {temp_c:.1f}C",
            ha="center",
            va="center",
            fontsize=12.2,
            fontweight="bold",
            color="#2f251e",
            bbox={
                "boxstyle": "round,pad=0.70",
                "facecolor": (*box_rgb.tolist(), max(0.20, alpha * 0.92)),
                "edgecolor": (0.62, 0.47, 0.33, max(0.20, alpha * 0.95)),
                "linewidth": 1.0,
            },
            zorder=30,
            clip_on=True,
            clip_path=panel,
        )


def _capture_frame_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    frame_rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(height, width, 4)
    return frame_rgba[:, :, :3].copy()


def _write_mp4(frames: list[np.ndarray], output_path: Path) -> None:
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("imageio not installed; skipping MP4 output. Run: pip install imageio imageio-ffmpeg")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame_height, frame_width = frames[0].shape[:2]
    even_width = frame_width if frame_width % 2 == 0 else frame_width + 1
    even_height = frame_height if frame_height % 2 == 0 else frame_height + 1

    with imageio.get_writer(
        str(output_path),
        fps=ANIM_FPS,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=ANIM_MP4_MACRO_BLOCK_SIZE,
        ffmpeg_params=ANIM_MP4_FFMPEG_PARAMS,
    ) as writer:
        for frame in frames:
            if frame.shape[1] != even_width or frame.shape[0] != even_height:
                padded = np.full((even_height, even_width, 3), 255, dtype=np.uint8)
                padded[: frame.shape[0], : frame.shape[1], :] = frame
                writer.append_data(padded)
            else:
                writer.append_data(frame)


def _write_animation_inputs_json(
    monthly_series: xr.DataArray,
    source_diagnostics: dict,
    output_paths: dict[str, Path],
    cache_hit: bool,
) -> Path:
    time_values = pd.to_datetime(monthly_series["time"].values)

    payload = {
        "script": Path(__file__).name,
        "created_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "animated",
        "dataset_ids": {
            "my": MY_DATASET_ID,
            "nrt": NRT_DATASET_ID,
        },
        "variable_name": VARIABLE_NAME,
        "coastal_distance_cells": int(COASTAL_DISTANCE_CELLS),
        "animation_settings": {
            "fps": int(ANIM_FPS),
            "duration_seconds": int(ANIM_DURATION_SECONDS),
            "final_rank_settle_seconds": float(ANIM_FINAL_RANK_SETTLE_SECONDS),
            "highlight_recent_months": int(HIGHLIGHT_RECENT_MONTHS),
            "red_to_blue_transition_segments": int(ANIM_RED_TO_BLUE_TRANSITION_SEGMENTS),
        },
        "series_summary": {
            "start_month": pd.Timestamp(time_values.min()).strftime("%Y-%m"),
            "end_month": pd.Timestamp(time_values.max()).strftime("%Y-%m"),
            "month_count": int(monthly_series.sizes.get("time", 0)),
            "units": str(monthly_series.attrs.get("units", "degC")),
        },
        "source_diagnostics": source_diagnostics,
        "cache_hit": bool(cache_hit),
        "paths": {
            "monthly_series": str(output_paths["monthly"]),
            "diagnostics_txt": str(output_paths["diagnostics_txt"]),
            "diagnostics_csv": str(output_paths["diagnostics_csv"]),
            "animation_mp4": str(ANIM_OUTPUT_MP4),
        },
    }

    ANIM_OUTPUT_INPUTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    ANIM_OUTPUT_INPUTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return ANIM_OUTPUT_INPUTS_JSON


def _build_processed_series(output_paths: dict[str, Path], progress: ProgressMonitor):
    my_file = _find_latest_raw(MY_DATASET_ID)
    nrt_file = _find_latest_raw(NRT_DATASET_ID)
    progress.step("Located latest MY and NRT raw NetCDF files")

    print(f"Using MY history file: {my_file}")
    print(f"Using NRT overlap file: {nrt_file}")

    ds_my = xr.open_dataset(my_file, decode_times=True)
    ds_nrt = xr.open_dataset(nrt_file, decode_times=True)
    progress.step("Opened MY and NRT datasets")

    my_var = _to_celsius(ds_my[VARIABLE_NAME])
    nrt_var = _to_celsius(ds_nrt[VARIABLE_NAME])
    progress.step("Prepared SST variables")

    polygons = _load_boundary_polygons(BOUNDARIES_DIR)
    progress.step("Loaded coastline polygons")

    my_coastal_mask = _build_coastal_selection_mask(my_var, polygons)
    nrt_coastal_mask = _build_coastal_selection_mask(nrt_var, polygons)
    progress.step("Built coastal selection masks")

    _plot_selected_cells(my_coastal_mask, nrt_coastal_mask, output_paths["selected_cells_plot"])
    progress.step("Rendered coastal selected-cells map")

    my_series, my_mask_meta = _uk_area_mean_series(my_var, my_coastal_mask)
    nrt_series, nrt_mask_meta = _uk_area_mean_series(nrt_var, nrt_coastal_mask)
    progress.step("Computed coastal area-mean time series")

    my_monthly = _to_monthly_mean(my_series)
    nrt_monthly = _to_monthly_mean(nrt_series)
    monthly_continuous, bias_c, overlap_count, source_diagnostics = _stitch_continuous_monthly_series(
        my_monthly,
        nrt_monthly,
    )
    progress.step("Built stitched monthly MY+NRT series")

    climatology = _monthly_climatology(monthly_continuous)
    years, annual_means = _annual_means(monthly_continuous)
    progress.step("Calculated climatology and annual means")

    monthly_continuous.to_netcdf(output_paths["monthly"])
    climatology.to_netcdf(output_paths["climatology"])

    pd.DataFrame({
        "year": years,
        "annual_mean_degC": annual_means,
    }).to_csv(output_paths["annual"], index=False)

    source_diagnostics["coastal_distance_cells"] = int(COASTAL_DISTANCE_CELLS)
    source_diagnostics["my_selected_cell_count"] = int(my_mask_meta["selected_cell_count"])
    source_diagnostics["nrt_selected_cell_count"] = int(nrt_mask_meta["selected_cell_count"])
    source_diagnostics["my_selected_weight_sum"] = float(my_mask_meta["selected_weight_sum"])
    source_diagnostics["nrt_selected_weight_sum"] = float(nrt_mask_meta["selected_weight_sum"])
    pd.DataFrame([source_diagnostics]).to_csv(output_paths["diagnostics_csv"], index=False)
    output_paths["diagnostics_txt"].write_text(json.dumps(source_diagnostics, indent=2), encoding="utf-8")
    progress.step("Wrote processed outputs and diagnostics")

    return monthly_continuous, bias_c, overlap_count, source_diagnostics


def _load_or_build_processed_series(progress: ProgressMonitor):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_paths = _processed_output_paths()
    cache_available = _processed_cache_available(output_paths)
    progress.step("Checked output folders and processed-data cache")

    if cache_available:
        monthly_continuous, bias_c, overlap_count, source_diagnostics = _load_cached_processed_outputs(
            output_paths["monthly"],
            output_paths["diagnostics_txt"],
        )
        progress.step("Loaded cached monthly coastal SST series")
        print(f"Using cached processed monthly series: {output_paths['monthly']}")
        print(f"Using cached diagnostics: {output_paths['diagnostics_txt']}")
        return monthly_continuous, bias_c, overlap_count, source_diagnostics, output_paths, True

    progress.step("Processed-data cache missing; rebuilding coastal monthly series")
    monthly_continuous, bias_c, overlap_count, source_diagnostics = _build_processed_series(output_paths, progress)
    return monthly_continuous, bias_c, overlap_count, source_diagnostics, output_paths, False


def _render_animation_frames(monthly_series: xr.DataArray, progress: ProgressMonitor) -> list[np.ndarray]:
    months = np.arange(1, 13, dtype=np.int32)
    theta = np.linspace(0.0, 2.0 * np.pi, len(months), endpoint=False)

    time_values = pd.to_datetime(monthly_series["time"].values)
    radial_values = np.asarray(monthly_series.values, dtype=np.float64)
    month_numbers = time_values.month.to_numpy(dtype=np.int32)
    year_numbers = time_values.year.to_numpy(dtype=np.int32)
    base_year = int(year_numbers[0])
    theta_unwrapped = ((month_numbers - 1) * (2.0 * np.pi / 12.0)) + (year_numbers - base_year) * (2.0 * np.pi)

    segment_count = len(radial_values) - 1
    month_labels = [datetime(2001, m, 1).strftime("%b") for m in months]
    july_entries = _collect_july_entries(year_numbers, month_numbers, radial_values)

    fig = plt.figure(figsize=(ANIM_FIGURE_WIDTH_IN, ANIM_FIGURE_HEIGHT_IN), dpi=160)
    _add_cinematic_ocean_background(fig)
    ax = fig.add_axes(ANIM_PLOT_AXES_RECT, projection="polar")
    rank_ax = fig.add_axes(ANIM_RANKING_AXES_RECT, zorder=8)
    ax.set_zorder(5)
    fig.patch.set_facecolor("#ECF5FF")
    ax.set_facecolor((1.0, 0.99, 0.96, 0.30))
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(theta)
    ax.set_xticklabels(month_labels, fontsize=14, color="#4a4038", fontweight="bold")
    ax.set_ylim(6.0, 18.0)
    radial_ticks = np.array([6.0, 10.0, 14.0, 18.0], dtype=np.float64)
    ax.set_rticks(radial_ticks)
    ax.set_yticklabels([f"{int(tick)}C" for tick in radial_ticks], fontsize=12, color="#5c4f44", fontweight="bold")
    ax.set_rlabel_position(82)
    ax.tick_params(axis="x", pad=12)
    ax.grid(color="#9c7f63", alpha=0.22, linewidth=0.9)
    ax.spines["polar"].set_color("#9c7f63")
    ax.spines["polar"].set_linewidth(ANIM_OUTER_RING_LINEWIDTH)
    fig.text(
        0.5,
        ANIM_TITLE_Y,
        "Coastal Sea Surface Temperature\nTrend around Britain and Ireland\n(1982-present)",
        ha="center",
        va="center",
        fontsize=24,
        fontweight="bold",
        color="#3c3128",
    )
    fig.text(
        0.5,
        ANIM_SOURCE_FOOTER_Y,
        ANIM_SOURCE_REFERENCE,
        ha="center",
        va="center",
        fontsize=8.6,
        color="#6d7a86",
    )

    year_text = ax.text(
        0.5,
        0.76,
        str(year_numbers[0]),
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=42,
        fontweight="bold",
        color="#7d6856",
        alpha=0.26,
    )
    rank_state: dict[int, dict[str, float | int | None]] = {}
    _update_rank_state(rank_state, _live_july_top5(-1, july_entries))
    _draw_rank_panel(rank_ax, rank_state)

    _add_logo_bottom_left_animated(fig)

    frame_indices = _build_frame_indices(segment_count)
    total_frames = len(frame_indices)
    frames: list[np.ndarray] = []

    for frame_number, current_end_idx in enumerate(frame_indices, start=1):
        for line in list(ax.lines):
            line.remove()
        for collection in list(ax.collections):
            collection.remove()

        if current_end_idx < 0:
            year_text.set_text(str(year_numbers[0]))
            _update_rank_state(rank_state, _live_july_top5(-1, july_entries))
            _draw_rank_panel(rank_ax, rank_state)
            frames.append(_capture_frame_rgb(fig))
            if frame_number == 1 or frame_number == total_frames or frame_number % 60 == 0:
                progress.step(f"Rendered animation frame {frame_number}/{total_frames}")
            continue

        for segment_idx in range(current_end_idx + 1):
            segment_age = current_end_idx - segment_idx
            segment_color, linewidth = _segment_color_animation(
                segment_idx,
                current_end_idx,
                HIGHLIGHT_RECENT_MONTHS,
            )
            if segment_age < HIGHLIGHT_RECENT_MONTHS:
                glow_color = segment_color.copy()
                glow_color[3] = min(0.28, max(0.16, float(segment_color[3]) * 0.32))
                ax.plot(
                    theta_unwrapped[segment_idx:segment_idx + 2],
                    radial_values[segment_idx:segment_idx + 2],
                    color=glow_color,
                    linewidth=linewidth + 3.2,
                    solid_capstyle="round",
                    zorder=4,
                )
            ax.plot(
                theta_unwrapped[segment_idx:segment_idx + 2],
                radial_values[segment_idx:segment_idx + 2],
                color=segment_color,
                linewidth=linewidth,
                solid_capstyle="round",
                zorder=3 if linewidth < 2.0 else 6,
            )

        latest_point_idx = current_end_idx + 1
        latest_color, _ = _segment_color_animation(
            max(0, current_end_idx),
            current_end_idx,
            HIGHLIGHT_RECENT_MONTHS,
        )
        ax.scatter(
            [theta_unwrapped[latest_point_idx]],
            [radial_values[latest_point_idx]],
            color=latest_color,
            edgecolors="white",
            linewidths=0.7,
            s=55,
            zorder=6,
        )
        year_text.set_text(str(year_numbers[latest_point_idx]))
        _update_rank_state(rank_state, _live_july_top5(latest_point_idx, july_entries))
        _draw_rank_panel(rank_ax, rank_state)

        frames.append(_capture_frame_rgb(fig))
        if frame_number == 1 or frame_number == total_frames or frame_number % 60 == 0:
            progress.step(f"Rendered animation frame {frame_number}/{total_frames}")

    plt.close(fig)
    return frames


def _main_animated() -> None:
    progress = ProgressMonitor(total_steps=17, label="SST Coastal Radial Animation")
    monthly_continuous, _bias_c, _overlap_count, source_diagnostics, output_paths, cache_hit = _load_or_build_processed_series(progress)

    progress.step("Computed annual summaries for animated plot")

    frames = _render_animation_frames(monthly_continuous, progress)
    progress.step("Finished rendering animation frames")

    _write_mp4(frames, ANIM_OUTPUT_MP4)
    progress.step("Wrote animated coastal radial MP4")

    inputs_json_path = _write_animation_inputs_json(
        monthly_continuous,
        source_diagnostics,
        output_paths,
        cache_hit,
    )
    progress.step("Wrote animation inputs JSON")

    print("\nOutputs:")
    print(f"  Animated MP4: {ANIM_OUTPUT_MP4}")
    print(f"  Animation inputs JSON: {inputs_json_path}")
    print(f"  Monthly series: {output_paths['monthly']}")
    print(f"  Source diagnostics TXT: {output_paths['diagnostics_txt']}")
    if not cache_hit:
        print(f"  Coastal selection plot: {output_paths['selected_cells_plot']}")

    first_nrt = source_diagnostics.get("first_nrt_month_used")
    if first_nrt is None:
        print("  Dataset switch point: NRT not used in stitched series (MY covers full range)")
    else:
        print(f"  Dataset switch point: first NRT month used = {first_nrt}")


def main() -> None:
    _main_animated()


if __name__ == "__main__":
    main()
