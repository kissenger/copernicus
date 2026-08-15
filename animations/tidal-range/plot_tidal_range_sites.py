from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def _find_base_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    for candidate in [script_dir] + list(script_dir.parents):
        if (candidate / "_mapdata").exists() and (candidate / "_assets").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root from the script path. Expected '_mapdata' and '_assets' folders."
    )


BASE_DIR = _find_base_dir()
SCRIPT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = SCRIPT_DIR / "_processed"
RESULTS_DIR = SCRIPT_DIR / "_results"


LOCATIONS = {
    "Cardiff": (51.4816, -3.1791),
    "Penzance": (50.1180, -5.5370),
    "Swanage": (50.6090, -1.9620),
    "St Abbs": (55.9170, -2.1350),
    "Inverness": (57.4778, -4.2247),
    "Oban": (56.4120, -5.4720),
}


def _find_processed_file() -> Path:
    matches = list(PROCESSED_DIR.glob("uk_tidal_range_*_cm__*.nc"))
    if not matches:
        raise FileNotFoundError(
            f"No processed tidal range NetCDF found in {PROCESSED_DIR}. "
            "Run create_tidal_range.py first to generate one."
        )
    return max(matches, key=lambda p: p.stat().st_mtime)


def _find_coord_name(data_var: xr.DataArray, key: str) -> str:
    for dim in data_var.dims:
        if key in dim.lower():
            return dim
    raise ValueError(f"Could not find {key} dimension in {data_var.dims}")


def _normalize_lon_for_dataset(site_lon: float, lon_values: np.ndarray) -> float:
    lon_min = float(np.nanmin(lon_values))
    lon_max = float(np.nanmax(lon_values))

    if lon_max > 180.0 and site_lon < 0.0:
        return site_lon + 360.0
    if lon_min < 0.0 and site_lon > 180.0:
        return site_lon - 360.0
    return site_lon


def _extract_site_series(
    data_array: xr.DataArray,
    time_dim: str,
    lat_dim: str,
    lon_dim: str,
    site_lat: float,
    site_lon: float,
) -> xr.DataArray:
    lat_values = data_array[lat_dim].values
    lon_values = data_array[lon_dim].values
    lon_for_dataset = _normalize_lon_for_dataset(site_lon, lon_values)

    # Use the first time slice as a land/sea mask and find the closest wet grid point.
    valid_mask = np.isfinite(data_array.isel({time_dim: 0}).values)

    lat_grid, lon_grid = np.meshgrid(lat_values, lon_values, indexing="ij")
    lon_scale = np.cos(np.deg2rad(site_lat))
    distance = np.sqrt((lat_grid - site_lat) ** 2 + ((lon_grid - lon_for_dataset) * lon_scale) ** 2)
    distance[~valid_mask] = np.inf

    if not np.isfinite(distance).any():
        raise ValueError("No valid ocean grid points found in dataset for site extraction.")

    lat_idx, lon_idx = np.unravel_index(np.argmin(distance), distance.shape)
    return data_array.isel({lat_dim: int(lat_idx), lon_dim: int(lon_idx)})


def main() -> None:
    source_file = _find_processed_file()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ds = xr.open_dataset(source_file)
    var_name = "tidal_range_cm" if "tidal_range_cm" in ds.data_vars else list(ds.data_vars.keys())[0]
    tidal_range = ds[var_name]

    time_dim = _find_coord_name(tidal_range, "time")
    lat_dim = _find_coord_name(tidal_range, "lat")
    lon_dim = _find_coord_name(tidal_range, "lon")

    times = tidal_range[time_dim].values
    if len(times) > 1:
        dt_hours = float(np.nanmedian(np.diff(times).astype("timedelta64[s]").astype(np.float64) / 3600.0))
        cadence_label = f"{dt_hours:.1f}h"
    else:
        cadence_label = "unknown cadence"

    colors = plt.cm.tab10(np.linspace(0, 1, len(LOCATIONS)))

    fig, ax = plt.subplots(figsize=(14, 8))

    for (name, (lat, lon)), color in zip(LOCATIONS.items(), colors):
        series = _extract_site_series(tidal_range, time_dim, lat_dim, lon_dim, lat, lon)
        ax.plot(
            series[time_dim].values,
            series.values,
            label=name,
            color=color,
            linewidth=2.0,
        )

    ax.set_title(f"Tidal Range at Selected UK Coastal Locations ({cadence_label})", fontsize=15, fontweight="bold")
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Tidal Range (cm)", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Location", loc="upper left", frameon=True, ncol=2)

    fig.autofmt_xdate()
    fig.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = RESULTS_DIR / f"tidal_range_sites_timeseries__{source_file.stem}__{timestamp}.png"
    fig.savefig(output_file, dpi=180)
    plt.close(fig)

    print(f"Source: {source_file}")
    print(f"Saved:  {output_file}")


if __name__ == "__main__":
    main()
