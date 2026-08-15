from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
from matplotlib.path import Path as MplPath
from scipy.ndimage import distance_transform_edt

RAW_DIR = Path(__file__).resolve().parent / "_raw"
PROCESSED_DIR = Path(__file__).resolve().parent / "_processed"
RESULTS_DIR = Path(__file__).resolve().parent / "_results"

MY_DATASET_ID = "cmems_obs-sst_atl_phy_my_l3s_P1D-m"
NRT_DATASET_ID = "cmems_obs-sst_atl_phy_nrt_l3s_P1D-m"
VARIABLE_NAME = "sea_surface_temperature"

TITLE = "UK Coastal Surface Sea Temperature History"
SUBTITLE = "Continuous monthly trajectory (MY + NRT overlap-adjusted)"
HIGHLIGHT_RECENT_MONTHS = 12
COASTAL_DISTANCE_CELLS = 2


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
    lon_dim = _find_dim_name(data_array, "lon")

    latitudes = data_array[lat_dim].values
    mask_vals = selection_mask.values.astype(np.float64)
    lat_weights = np.cos(np.deg2rad(latitudes)).astype(np.float64)
    area_weights_vals = lat_weights[:, None] * mask_vals

    area_weights = xr.DataArray(
        area_weights_vals,
        dims=(lat_dim, lon_dim),
        coords={lat_dim: data_array[lat_dim], lon_dim: data_array[lon_dim]},
    )

    selected_data = data_array.where(selection_mask)
    mean_series = selected_data.weighted(area_weights).mean(dim=(lat_dim, lon_dim), skipna=True)

    meta = {
        "selected_cell_count": int(np.sum(mask_vals > 0.0)),
        "selected_weight_sum": float(np.sum(area_weights_vals)),
    }
    return mean_series.transpose(time_dim), meta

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


def main() -> None:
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


if __name__ == "__main__":
    main()
