from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


BASE_DIR = Path(__file__).resolve().parent
RAW_FILE = BASE_DIR / "_raw" / "tide_uk_15min__2025-03-28__2025-03-30__cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT15M-i.nc"
OUT_FILE = BASE_DIR / "_results" / "southampton_spring_tide_height_vs_time.png"

SOUTHAMPTON_LAT = 50.9097
SOUTHAMPTON_LON = -1.4043


def _find_coord_name(data_var, key):
    for dim in data_var.dims:
        if key in dim.lower():
            return dim
    raise ValueError(f"Could not find {key} dimension in {data_var.dims}")


def main():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Missing spring tide dataset: {RAW_FILE}")

    ds = xr.open_dataset(RAW_FILE, decode_times=True)
    var_name = "zos" if "zos" in ds.data_vars else list(ds.data_vars)[0]
    da = ds[var_name]

    time_dim = _find_coord_name(da, "time")
    lat_dim = _find_coord_name(da, "lat")
    lon_dim = _find_coord_name(da, "lon")

    lats = da[lat_dim].values
    lons = da[lon_dim].values
    values = da.transpose(time_dim, lat_dim, lon_dim).values
    valid_mask = np.any(np.isfinite(values), axis=0)
    if not np.any(valid_mask):
        raise RuntimeError("No valid ocean grid points found in dataset")

    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    lat_km = 111.32
    lon_km = 111.32 * np.cos(np.deg2rad(SOUTHAMPTON_LAT))
    distance_km = np.hypot(
        (lat_grid - SOUTHAMPTON_LAT) * lat_km,
        (lon_grid - SOUTHAMPTON_LON) * lon_km,
    )
    distance_km[~valid_mask] = np.inf
    lat_index, lon_index = np.unravel_index(np.argmin(distance_km), distance_km.shape)

    site_lat = float(lats[lat_index])
    site_lon = float(lons[lon_index])
    site_distance_km = float(distance_km[lat_index, lon_index])

    series_cm = da.isel({lat_dim: int(lat_index), lon_dim: int(lon_index)}).values * 100.0
    times = da[time_dim].values

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(11, 5), dpi=150)
    plt.plot(times, series_cm, color="#1f77b4", linewidth=2)
    plt.grid(True, alpha=0.3)
    plt.xlabel("Time")
    plt.ylabel("Tide height (cm)")
    plt.title(
        "Spring tide height vs time near Southampton\n"
        f"Grid point lat={site_lat:.4f}, lon={site_lon:.4f} | distance={site_distance_km:.2f} km"
    )
    plt.tight_layout()
    plt.savefig(OUT_FILE)
    plt.close()

    ds.close()

    print(f"DATA_FILE={RAW_FILE}")
    print(f"POINT_LAT={site_lat:.6f}")
    print(f"POINT_LON={site_lon:.6f}")
    print(f"DIST_KM={site_distance_km:.3f}")
    print(f"PLOT_FILE={OUT_FILE}")


if __name__ == "__main__":
    main()