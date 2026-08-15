from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import copernicusmarine
import numpy as np
import pandas as pd
import xarray as xr
from dotenv import load_dotenv
from matplotlib.path import Path as MplPath
from scipy.ndimage import distance_transform_edt


SERVER_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SERVER_DIR.parents[2]
DEFAULT_BOUNDARIES_DIR = SERVER_DIR / "_boundaries"
FALLBACK_BOUNDARIES_DIR = WORKSPACE_ROOT / "_mapdata" / "boundaries"
MASK_CACHE_FILE = SERVER_DIR / "coastal_masks.npz"

MY_DATASET_ID = "cmems-IFREMER-ATL-SST-L4-REP-OBS_FULL_TIME_SERIE"
NRT_DATASET_ID = "IFREMER-ATL-SST-L4-NRT-OBS_FULL_TIME_SERIE"
VARIABLE_NAME = "sea_surface_temperature"

MINIMUM_LONGITUDE = -12.0
MAXIMUM_LONGITUDE = 4.0
MINIMUM_LATITUDE = 48.0
MAXIMUM_LATITUDE = 62.5
COASTAL_DISTANCE_CELLS = 2


def _has_required_boundary_files(boundaries_dir: Path) -> bool:
    required = [
        boundaries_dir / "Great Britain" / "gb.shp",
        boundaries_dir / "Ireland" / "ie.shp",
    ]
    return all(path.exists() for path in required)


def _resolve_boundaries_dir() -> Path:
    env_override = os.getenv("SST_BOUNDARIES_DIR")
    candidates: list[Path] = []
    if env_override:
        candidates.append(Path(env_override).expanduser().resolve())
    candidates.extend([DEFAULT_BOUNDARIES_DIR, FALLBACK_BOUNDARIES_DIR])

    for candidate in candidates:
        if _has_required_boundary_files(candidate):
            return candidate

    searched = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not locate boundary shapefiles (gb.shp and ie.shp). Searched:\n"
        f"{searched}\n"
        "Set SST_BOUNDARIES_DIR to a folder containing Great Britain/gb.shp and Ireland/ie.shp."
    )


def _env_float(name: str, fallback: float) -> float:
    value = os.getenv(name)
    return float(value) if value is not None else fallback


def _find_dim_name(data_array: xr.DataArray, key: str) -> str:
    for dim in data_array.dims:
        if key in dim.lower():
            return dim
    raise ValueError(f"Could not find '{key}' dimension in {data_array.dims}")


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


def _build_coastal_mask_for_grid(data_array: xr.DataArray, polygons: list[np.ndarray], distance_cells: int) -> np.ndarray:
    lat_dim = _find_dim_name(data_array, "lat")
    lon_dim = _find_dim_name(data_array, "lon")

    lats = np.asarray(data_array[lat_dim].values, dtype=np.float64)
    lons = np.asarray(data_array[lon_dim].values, dtype=np.float64)

    land_mask = _build_land_mask(polygons, lats, lons)
    ocean_mask = ~land_mask
    distance_to_land = distance_transform_edt(ocean_mask)
    coastal_mask = ocean_mask & (distance_to_land <= float(distance_cells))
    return coastal_mask.astype(np.uint8)


def _login() -> None:
    if not copernicusmarine.login(check_credentials_valid=True):
        copernicusmarine.login(
            username=os.getenv("USRNAME"),
            password=os.getenv("PASSWD"),
        )


def _download_sample(dataset_id: str, bounds: dict[str, float]) -> xr.DataArray:
    # Small rolling window to retrieve current grid metadata and sample values.
    end_day = pd.Timestamp.utcnow().normalize()
    start_day = (end_day - pd.DateOffset(months=3)).replace(day=1)

    with tempfile.TemporaryDirectory(prefix="sst_mask_cache_") as tmp:
        out_dir = Path(tmp)
        filename = f"sample__{dataset_id}.nc"
        sample_path = out_dir / filename
        copernicusmarine.subset(
            dataset_id=dataset_id,
            variables=[VARIABLE_NAME],
            minimum_longitude=bounds["minimum_longitude"],
            maximum_longitude=bounds["maximum_longitude"],
            minimum_latitude=bounds["minimum_latitude"],
            maximum_latitude=bounds["maximum_latitude"],
            start_datetime=start_day.strftime("%Y-%m-%dT00:00:00"),
            end_datetime=end_day.strftime("%Y-%m-%dT23:59:59"),
            output_filename=filename,
            output_directory=str(out_dir),
        )
        # Load eagerly and close file handle so Windows can remove temp files.
        with xr.open_dataset(sample_path, decode_times=True) as ds:
            data = ds[VARIABLE_NAME].load()
        return data


def main() -> None:
    load_dotenv()
    boundaries_dir = _resolve_boundaries_dir()

    bounds = {
        "minimum_longitude": _env_float("SST_MIN_LON", MINIMUM_LONGITUDE),
        "maximum_longitude": _env_float("SST_MAX_LON", MAXIMUM_LONGITUDE),
        "minimum_latitude": _env_float("SST_MIN_LAT", MINIMUM_LATITUDE),
        "maximum_latitude": _env_float("SST_MAX_LAT", MAXIMUM_LATITUDE),
    }

    _login()
    polygons = _load_boundary_polygons(boundaries_dir)
    print(f"Using boundaries from: {boundaries_dir}")

    payload: dict[str, np.ndarray] = {}

    for dataset_id in (MY_DATASET_ID, NRT_DATASET_ID):
        data = _download_sample(dataset_id, bounds)
        signature = _grid_signature(data, COASTAL_DISTANCE_CELLS)
        mask = _build_coastal_mask_for_grid(data, polygons, COASTAL_DISTANCE_CELLS)
        payload[f"mask_{signature}"] = mask
        print(
            f"Cached mask for {dataset_id}: signature={signature}, shape={mask.shape}, selected={int(mask.sum())}"
        )

    np.savez_compressed(MASK_CACHE_FILE, **payload)
    print(f"Wrote mask cache: {MASK_CACHE_FILE}")


if __name__ == "__main__":
    main()
