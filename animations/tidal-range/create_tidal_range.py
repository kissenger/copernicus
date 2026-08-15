from pathlib import Path
from datetime import date, datetime
import threading
import time

import numpy as np
import xarray as xr
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle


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

# Script-local working folders
PROCESSED_DIR = SCRIPT_DIR / "_processed"
RESULTS_DIR = SCRIPT_DIR / "_results"
RAW_DIR = SCRIPT_DIR / "_raw"

# Project-level shared assets
BOUNDARIES_DIR = BASE_DIR / "_mapdata" / "boundaries"
ASSETS_DIR = BASE_DIR / "_assets"
LOGO_PATH = ASSETS_DIR / "snround.png"

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
FRAMES_ONLY = False

LOGO_SIZE_PX = 120
LOGO_MARGIN_X = 0.02
LOGO_MARGIN_Y = 0.02

FRAME_DURATION_MS = 150
SAVE_MP4 = True
MP4_FPS = 8
MP4_LOOP_REPEATS = 1
MP4_MACRO_BLOCK_SIZE = 1
MAX_RENDER_FRAMES = 1500
SKIP_EVERY_OTHER_FRAME = False
MP4_FFMPEG_PARAMS = [
    "-vf", "setsar=1",
    "-metadata:s:v:0", "rotate=0",
    "-movflags", "+faststart",
]

# Default file written by _raw/get_tidal_range_raw.py
# Dataset: 1 year of zos from CMEMS NWSHELF product
INPUT_FILE = RAW_DIR / "tidal_range_uk_15min__2025-01-01__2026-01-01__cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT15M-i.nc"

# Hardcoded variable
VARIABLE_NAME = "zos"

TITLE = "Satellite Measured Tidal Range\nAround the British Isles"
FONT_SIZE = 12
TITLE_FONT_SIZE = FONT_SIZE + 6
BOUNDARY_COLOR = "#111111"
BOUNDARY_LINEWIDTH = 0.65
BOUNDARY_ALPHA = 1.0

SOURCE_DOI = "https://doi.org/10.48670/moi-00054"

MOON_SYNODIC_MONTH_DAYS = 29.53058867
MOON_REFERENCE_NEW_MOON = datetime(2000, 1, 6, 18, 14)
SUN_DECLINATION_MAX_DEG = 23.44
SEASONAL_EVENT_WINDOW_DAYS = 3

# Latitude rows processed per scipy pass; tunes peak memory (~4 GB at 20 rows)
COMPUTE_LAT_CHUNK_SIZE = 20
ROLLING_WINDOW_HOURS = 24.0
OUTPUT_CADENCE_HOURS = 6

# Low tidal range = blue, high tidal range = red
MAP_CLASS_COLORS = [
    "#08306B",  # under-range / deepest blue
    "#2166AC",  # low
    "#4393C3",
    "#92C5DE",
    "#FDDBC7",
    "#F4A582",
    "#B2182B",  # high red
    "#8C0F24",
    "#67001F",  # over-range / deepest red
    "#4A0015",
]

def _log_progress(message, start_ts=None):
    now = datetime.now().strftime("%H:%M:%S")
    if start_ts is None:
        print(f"[{now}] {message}", flush=True)
        return
    elapsed = time.perf_counter() - start_ts
    print(f"[{now}] (+{elapsed:,.1f}s) {message}", flush=True)


def _compute_with_heartbeat(
    data_array,
    start_ts,
    scheduler="single-threaded",
    interval_seconds=30,
    optimize_graph=False,
):
    stop_event = threading.Event()

    def _heartbeat():
        while not stop_event.wait(interval_seconds):
            _log_progress("Still computing daily tidal range...", start_ts)

    heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True)
    heartbeat_thread.start()
    try:
        return data_array.compute(scheduler=scheduler, optimize_graph=optimize_graph)
    finally:
        stop_event.set()
        heartbeat_thread.join(timeout=1.0)


def _find_input_file() -> Path:
    required_path = Path(INPUT_FILE)
    if required_path.exists():
        return required_path

    raise FileNotFoundError(
        f"Required tidal-range dataset not found: {required_path}. "
        "Update INPUT_FILE to a valid absolute path."
    )


def _processed_output_file(input_file: Path) -> Path:
    return PROCESSED_DIR / f"uk_tidal_range_roll24h_6h_m__{input_file.stem}.nc"


def _legacy_processed_output_file(input_file: Path) -> Path:
    return PROCESSED_DIR / f"uk_tidal_range_roll24h_6h_cm__{input_file.stem}.nc"


def _load_processed_tidal_range(processed_file: Path):
    ds = xr.open_dataset(processed_file)
    if "tidal_range_m" in ds.data_vars:
        var_name = "tidal_range_m"
    elif "tidal_range_cm" in ds.data_vars:
        var_name = "tidal_range_cm"
    else:
        var_name = _pick_variable(ds)
    data_array = ds[var_name]

    units = str(data_array.attrs.get("units", "")).strip().lower()
    if units == "cm":
        data_array = data_array / np.float32(100.0)
        data_array.attrs["units"] = "m"
        data_array.name = "tidal_range_m"
        _log_progress("Converted legacy processed tidal range from cm to m")

    time_dim = _find_coord_name(data_array, "time")
    lat_dim = _find_coord_name(data_array, "lat")
    lon_dim = _find_coord_name(data_array, "lon")

    _log_progress(f"Reusing existing processed tidal range: {processed_file}")
    _log_progress(
        f"Loaded processed dimensions: {time_dim}={data_array.sizes[time_dim]}, {lat_dim}={data_array.sizes[lat_dim]}, {lon_dim}={data_array.sizes[lon_dim]}"
    )
    return data_array, time_dim, lat_dim, lon_dim


def _find_coord_name(data_var, key):
    for dim in data_var.dims:
        if key in dim.lower():
            return dim
    raise ValueError(f"Could not find {key} dimension in {data_var.dims}")


def _pick_variable(ds):
    if VARIABLE_NAME not in ds.data_vars:
        raise ValueError(f"Variable '{VARIABLE_NAME}' not found in dataset. Available: {list(ds.data_vars.keys())}")
    return VARIABLE_NAME


def _load_boundary_polygons(boundaries_dir):
    try:
        import shapefile
    except ImportError:
        print("pyshp is not installed; skipping country boundary overlays.")
        return []

    boundaries_dir = Path(boundaries_dir)
    if not boundaries_dir.exists():
        print(f"Boundary folder not found at {boundaries_dir}; skipping overlays.")
        return []

    polygons = []
    for shp_path in sorted(boundaries_dir.rglob("*.shp")):
        reader = shapefile.Reader(str(shp_path))
        for shape in reader.shapes():
            points = shape.points
            if not points:
                continue
            parts = list(shape.parts) + [len(points)]
            for index in range(len(parts) - 1):
                start = parts[index]
                end = parts[index + 1]
                polygon = np.asarray(points[start:end], dtype=np.float64)
                if polygon.shape[0] < 3:
                    continue
                if not np.allclose(polygon[0], polygon[-1]):
                    polygon = np.vstack([polygon, polygon[0]])
                polygons.append(polygon)
    print(f"Loaded {len(polygons)} boundary polygons from {boundaries_dir}")
    return polygons


def _load_logo():
    if not LOGO_PATH.exists():
        print(f"Logo not found at {LOGO_PATH}; skipping overlay.")
        return None
    try:
        return Image.open(LOGO_PATH).convert("RGBA")
    except Exception as exc:
        print(f"Failed to load logo: {exc}")
        return None


def _add_logo_to_axes(ax, logo_pil, logo_size_px):
    if logo_pil is None:
        return

    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    logo_resized = logo_pil.copy()
    logo_resized.thumbnail((logo_size_px, logo_size_px), Image.Resampling.LANCZOS)
    logo_array = np.array(logo_resized)

    imagebox = OffsetImage(logo_array, zoom=1, alpha=1.0)
    ab = AnnotationBbox(
        imagebox,
        (LOGO_MARGIN_X, LOGO_MARGIN_Y),
        xycoords="axes fraction",
        frameon=False,
        box_alignment=(0, 0),
        pad=0.0,
    )
    ax.add_artist(ab)


def _build_range_bins(range_values_m):
    _ = range_values_m
    return np.arange(0.0, 10.0 + 2.0, 2.0, dtype=np.float64)


def _build_quantitative_legend(edges, cmap_colors):
    interval_count = len(edges) - 1
    if interval_count <= 0:
        return ["0 to 1 m"], [cmap_colors[min(1, len(cmap_colors) - 1)]]

    step = 1

    labels = []
    colors = []

    for idx in range(0, interval_count, step):
        left = edges[idx]
        right = edges[min(idx + 1, interval_count)]
        labels.append(f"{left:.0f} to {right:.0f} m")
        color_index = min(idx + 1, len(cmap_colors) - 1)
        colors.append(cmap_colors[color_index])

    if labels[-1] != f"> {edges[-1]:.0f} m":
        labels.append(f"> {edges[-1]:.0f} m")
        colors.append(cmap_colors[-1])

    return labels, colors


def _julian_date(moment: datetime) -> float:
    fractional_day = (
        moment.day
        + (moment.hour + moment.minute / 60.0 + moment.second / 3600.0 + moment.microsecond / 3_600_000_000.0) / 24.0
    )
    year = moment.year
    month = moment.month
    if month <= 2:
        year -= 1
        month += 12
    century = year // 100
    gregorian_correction = 2 - century + (century // 4)
    return (
        np.floor(365.25 * (year + 4716))
        + np.floor(30.6001 * (month + 1))
        + fractional_day
        + gregorian_correction
        - 1524.5
    )


def _moon_phase_metrics(moment: datetime):
    # Meeus-style low-precision phase calculation. This is materially more accurate
    # than a fixed mean-synodic-month phase clock while still being dependency-free.
    jd = _julian_date(moment)
    d = jd - 2451545.0

    sun_mean_long = np.mod(280.460 + 0.9856474 * d, 360.0)
    sun_mean_anom = np.mod(357.528 + 0.9856003 * d, 360.0)
    sun_long = np.mod(
        sun_mean_long + 1.915 * np.sin(np.deg2rad(sun_mean_anom)) + 0.020 * np.sin(np.deg2rad(2.0 * sun_mean_anom)),
        360.0,
    )

    moon_mean_long = np.mod(218.316 + 13.176396 * d, 360.0)
    moon_mean_anom = np.mod(134.963 + 13.064993 * d, 360.0)
    moon_elong = np.mod(297.850 + 12.190749 * d, 360.0)
    moon_lat_anom = np.mod(93.272 + 13.229350 * d, 360.0)

    moon_long = np.mod(
        moon_mean_long
        + 6.289 * np.sin(np.deg2rad(moon_mean_anom))
        + 1.274 * np.sin(np.deg2rad(2.0 * moon_elong - moon_mean_anom))
        + 0.658 * np.sin(np.deg2rad(2.0 * moon_elong))
        + 0.214 * np.sin(np.deg2rad(2.0 * moon_mean_anom))
        + 0.110 * np.sin(np.deg2rad(moon_elong))
        - 0.186 * np.sin(np.deg2rad(sun_mean_anom)),
        360.0,
    )

    phase_angle = np.mod(moon_long - sun_long, 360.0)
    phase_fraction = phase_angle / 360.0
    illumination = (1.0 - np.cos(np.deg2rad(phase_angle))) / 2.0

    waxing = phase_angle < 180.0
    half_cycle_fraction = phase_angle / 180.0 if waxing else (360.0 - phase_angle) / 180.0

    if phase_angle < 22.5 or phase_angle >= 337.5:
        phase_name = "New Moon"
    elif phase_angle < 67.5:
        phase_name = "Waxing Crescent"
    elif phase_angle < 112.5:
        phase_name = "First Quarter"
    elif phase_angle < 157.5:
        phase_name = "Waxing Gibbous"
    elif phase_angle < 202.5:
        phase_name = "Full Moon"
    elif phase_angle < 247.5:
        phase_name = "Waning Gibbous"
    elif phase_angle < 292.5:
        phase_name = "Last Quarter"
    else:
        phase_name = "Waning Crescent"

    return {
        "phase_name": phase_name,
        "illumination": int(round(illumination * 100.0)),
        "waxing": waxing,
        "half_cycle_fraction": half_cycle_fraction,
        "phase_fraction": phase_fraction,
        "phase_angle": phase_angle,
    }


def _days_to_nearest_seasonal_event(moment: datetime) -> tuple:
    events = [
        (date(moment.year, 3, 20), "Vernal Equinox"),
        (date(moment.year, 6, 21), "Summer Solstice"),
        (date(moment.year, 9, 22), "Autumnal Equinox"),
        (date(moment.year, 12, 21), "Winter Solstice"),
    ]
    frame_date = moment.date()
    closest_delta = None
    closest_event_name = None
    for event_date, event_type in events:
        delta = (frame_date - event_date).days
        abs_delta = abs(delta)
        if closest_delta is None or abs_delta < closest_delta:
            closest_delta = abs_delta
            closest_event_name = event_type
    return closest_delta, closest_event_name


def _select_full_moon_cycle_indices(time_values) -> tuple:
    moments = [datetime.fromisoformat(np.datetime_as_string(value, unit="s")) for value in time_values]
    total = len(moments)
    if total < 3:
        return 0, max(0, total - 1)

    start_year = moments[0].year - 1
    end_year = moments[-1].year + 1
    equinox_targets = []
    for year in range(start_year, end_year + 1):
        equinox_targets.append(datetime(year, 3, 20, 12, 0, 0))
        equinox_targets.append(datetime(year, 9, 22, 12, 0, 0))

    nearest_equinox_idx = min(
        range(total),
        key=lambda i: min(abs((moments[i] - eq).total_seconds()) for eq in equinox_targets),
    )

    phase_distance = np.empty(total, dtype=np.float64)
    for idx, moment in enumerate(moments):
        phase_angle = _moon_phase_metrics(moment)["phase_angle"]
        phase_distance[idx] = abs(((phase_angle - 180.0 + 180.0) % 360.0) - 180.0)

    full_moon_candidates = []
    for idx in range(1, total - 1):
        if phase_distance[idx] <= phase_distance[idx - 1] and phase_distance[idx] <= phase_distance[idx + 1]:
            full_moon_candidates.append(idx)

    if not full_moon_candidates:
        anchor = int(np.argmin(phase_distance))
        return max(0, anchor - 2), min(total - 1, anchor + 2)

    start_idx = min(full_moon_candidates, key=lambda i: abs(i - nearest_equinox_idx))
    next_candidates = [idx for idx in full_moon_candidates if idx > start_idx]
    if next_candidates:
        end_idx = next_candidates[0]
    else:
        end_idx = total - 1

    return start_idx, end_idx


def _add_moon_phase_box(ax, box_right, box_top, box_width, box_height, moment: datetime):
    moon = _moon_phase_metrics(moment)

    if moon["phase_name"] in {"New Moon", "Full Moon"}:
        phase_text = f"{moon['phase_name']} (springs)"
    elif moon["phase_name"] in {"First Quarter", "Last Quarter"}:
        phase_text = f"{moon['phase_name']} (neaps)"
    else:
        phase_text = moon["phase_name"]

    box = FancyBboxPatch(
        (box_right - box_width, box_top - box_height),
        box_width,
        box_height,
        boxstyle="round,pad=0.003",
        linewidth=0.9,
        edgecolor="black",
        facecolor="white",
        alpha=1.0,
        transform=ax.transAxes,
        zorder=8,
    )
    ax.add_patch(box)

    center_x = box_right - box_width * 0.78
    center_y = box_top - box_height / 2.0
    radius = box_height * 0.35
    x_scale = ax.bbox.height / ax.bbox.width
    moon_width = 2.0 * radius * x_scale
    moon_height = 2.0 * radius

    moon_base = Ellipse(
        (center_x, center_y),
        moon_width,
        moon_height,
        transform=ax.transAxes,
        facecolor="#232936",
        edgecolor="black",
        linewidth=0.7,
        zorder=9,
    )
    ax.add_patch(moon_base)

    # Subtle limb shading to give a spherical appearance.
    limb_shadow = Ellipse(
        (center_x + moon_width * 0.08, center_y),
        moon_width,
        moon_height,
        transform=ax.transAxes,
        facecolor="#0F131B",
        edgecolor="none",
        alpha=0.78,
        zorder=9.2,
    )
    limb_shadow.set_clip_path(moon_base)
    ax.add_patch(limb_shadow)

    # Build illumination using a phase-terminator mask so quarter phases render as true half-moons.
    phase_rad = np.deg2rad(moon["phase_angle"])
    terminator_scale = np.cos(phase_rad)
    grid = 128
    x = np.linspace(-1.0, 1.0, grid)
    y = np.linspace(-1.0, 1.0, grid)
    xx, yy = np.meshgrid(x, y)
    circle = (xx * xx + yy * yy) <= 1.0
    limb = np.sqrt(np.clip(1.0 - yy * yy, 0.0, None))
    if moon["waxing"]:
        signed = xx - (terminator_scale * limb)
    else:
        signed = -xx - (terminator_scale * limb)

    # Feather the terminator slightly to avoid a hard digital edge.
    feather = 0.05
    illuminated_alpha = np.clip((signed / feather + 1.0) * 0.5, 0.0, 1.0)

    moon_img = np.zeros((grid, grid, 4), dtype=np.float32)
    moon_img[..., 0] = 0.96
    moon_img[..., 1] = 0.91
    moon_img[..., 2] = 0.80
    moon_img[..., 3] = illuminated_alpha * circle.astype(np.float32)

    ax.imshow(
        moon_img,
        extent=(
            center_x - moon_width / 2.0,
            center_x + moon_width / 2.0,
            center_y - moon_height / 2.0,
            center_y + moon_height / 2.0,
        ),
        transform=ax.transAxes,
        interpolation="bilinear",
        origin="lower",
        zorder=10,
        clip_path=moon_base,
        clip_on=True,
    )

    # Add simple crater texture on the lit side for a less flat icon.
    crater_specs = [
        (-0.20, 0.16, 0.10, 0.55),
        (0.14, 0.05, 0.08, 0.45),
        (-0.04, -0.17, 0.07, 0.40),
    ]
    for dx, dy, scale, alpha in crater_specs:
        cx = center_x + dx * moon_width
        cy = center_y + dy * moon_height
        nx = (cx - center_x) / (moon_width / 2.0)
        ny = (cy - center_y) / (moon_height / 2.0)
        if nx * nx + ny * ny > 1.0:
            continue
        local_limb = np.sqrt(max(0.0, 1.0 - ny * ny))
        lit_here = nx >= (terminator_scale * local_limb) if moon["waxing"] else nx <= (-terminator_scale * local_limb)
        if not lit_here:
            continue

        crater = Ellipse(
            (cx, cy),
            moon_width * scale,
            moon_height * scale,
            transform=ax.transAxes,
            facecolor="#C8BA9A",
            edgecolor="none",
            alpha=alpha,
            zorder=10.4,
        )
        crater.set_clip_path(moon_base)
        ax.add_patch(crater)

    ax.add_patch(
        Ellipse(
            (center_x, center_y),
            moon_width,
            moon_height,
            transform=ax.transAxes,
            facecolor="none",
            edgecolor="#111111",
            linewidth=0.7,
            zorder=11,
        )
    )

    ax.text(
        center_x + radius + box_width * 0.05,
        center_y,
        phase_text,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=(FONT_SIZE - 2) * 1.5,
        color="#111111",
        zorder=10,
    )


def _compute_tidal_cycle_range(ordered, time_dim, lat_dim, lon_dim, window_steps, prep_start):
    """
    Compute centered rolling 24h tidal-range envelope:
    rolling_max(time) - rolling_min(time)
    Processes COMPUTE_LAT_CHUNK_SIZE latitude rows at a time so peak RAM stays
    bounded (~4 GB per iteration for the default chunk size).
    Returns a DataArray at 6h cadence.
    """
    try:
        from scipy.ndimage import maximum_filter1d, minimum_filter1d
    except ImportError as exc:
        raise ImportError(
            "scipy is required for rolling-envelope computation. "
            "Install with: pip install scipy"
        ) from exc

    times = ordered[time_dim].values
    lats  = ordered[lat_dim].values
    lons  = ordered[lon_dim].values
    n_lat = len(lats)

    # Keep memory bounded by writing to a reduced output grid.
    dummy = xr.DataArray(np.zeros(len(times), dtype=np.float32), coords={time_dim: times}, dims=[time_dim])
    out_times = dummy.resample({time_dim: f"{OUTPUT_CADENCE_HOURS}h"}).mean()[time_dim].values
    n_out = len(out_times)

    result = np.full((n_out, n_lat, len(lons)), np.nan, dtype=np.float32)
    n_chunks = max(1, (n_lat + COMPUTE_LAT_CHUNK_SIZE - 1) // COMPUTE_LAT_CHUNK_SIZE)

    for chunk_idx, i0 in enumerate(range(0, n_lat, COMPUTE_LAT_CHUNK_SIZE)):
        i1 = min(i0 + COMPUTE_LAT_CHUNK_SIZE, n_lat)
        pct = int(round(100.0 * chunk_idx / n_chunks))
        _log_progress(
            f"  [{pct:3d}%] Lat chunk {chunk_idx + 1}/{n_chunks} (rows {i0 + 1}-{i1})",
            prep_start,
        )

        # Load slice from file — NetCDF4 hyperslab read, shape (time, lat_chunk, lon).
        chunk = ordered.isel({lat_dim: slice(i0, i1)}).values.astype(np.float32)

        # Centered rolling envelope on native timestep.
        roll_max = maximum_filter1d(chunk, size=window_steps, axis=0, mode="nearest")
        roll_min = minimum_filter1d(chunk, size=window_steps, axis=0, mode="nearest")
        range_chunk = (roll_max - roll_min).astype(np.float32)
        del roll_max, roll_min

        del chunk

        # Reduce to output cadence for stable map animation.
        chunk_da = xr.DataArray(
            range_chunk,
            dims=(time_dim, lat_dim, lon_dim),
            coords={time_dim: times, lat_dim: lats[i0:i1], lon_dim: lons},
        )
        del range_chunk
        reduced = chunk_da.resample({time_dim: f"{OUTPUT_CADENCE_HOURS}h"}).mean(skipna=True)
        result[:, i0:i1, :] = reduced.values.astype(np.float32)
        del chunk_da, reduced

    _log_progress(
        f"  [100%] Rolling-envelope range complete. Output: {n_out} steps at {OUTPUT_CADENCE_HOURS}h cadence.",
        prep_start,
    )
    return xr.DataArray(
        result,
        dims=(time_dim, lat_dim, lon_dim),
        coords={time_dim: out_times, lat_dim: lats, lon_dim: lons},
        name="tidal_range_m",
    )


def prepare_tidal_range(input_file):
    prep_start = time.perf_counter()
    output_processed = _processed_output_file(input_file)
    if output_processed.exists():
        return _load_processed_tidal_range(output_processed) + (output_processed,)

    legacy_processed = _legacy_processed_output_file(input_file)
    if legacy_processed.exists():
        return _load_processed_tidal_range(legacy_processed) + (legacy_processed,)

    _log_progress("Opening dataset...", prep_start)
    # Open without dask — per-lat hyperslab reads are more efficient than building
    # a large dask rolling task graph for a 3-D array this size.
    ds = xr.open_dataset(input_file, decode_times=True)
    var_name = _pick_variable(ds)
    data_var = ds[var_name]

    time_dim = _find_coord_name(data_var, "time")
    lat_dim  = _find_coord_name(data_var, "lat")
    lon_dim  = _find_coord_name(data_var, "lon")
    _log_progress(
        f"Dimensions: {time_dim}={data_var.sizes[time_dim]}, "
        f"{lat_dim}={data_var.sizes[lat_dim]}, {lon_dim}={data_var.sizes[lon_dim]}",
        prep_start,
    )

    ordered = data_var.transpose(time_dim, lat_dim, lon_dim)

    times = ordered[time_dim].values
    if times.size < 3:
        raise ValueError("Dataset must contain at least 3 timesteps for tidal-range calculation.")

    dt_hours = float(np.nanmedian(np.diff(times).astype("timedelta64[s]").astype(np.float64) / 3600.0))
    window_steps = max(5, int(round(ROLLING_WINDOW_HOURS / max(dt_hours, 1e-6))))
    _log_progress(
        f"Time step: {dt_hours:.2f}h | rolling window: {window_steps} steps "
        f"({window_steps * dt_hours:.1f}h) | output cadence: {OUTPUT_CADENCE_HOURS}h "
        f"| lat chunk: {COMPUTE_LAT_CHUNK_SIZE} rows",
        prep_start,
    )

    tidal_range_6h = _compute_tidal_cycle_range(
        ordered, time_dim, lat_dim, lon_dim, window_steps, prep_start
    )

    tidal_range_6h.attrs["units"]          = "m"
    tidal_range_6h.attrs["source_dataset"] = input_file.name
    tidal_range_6h.attrs["source_variable"] = var_name
    tidal_range_6h.attrs["description"]    = (
        "Tidal range from centered rolling 24h max-min envelope, "
        f"reduced to {OUTPUT_CADENCE_HOURS}h cadence"
    )

    output_processed.parent.mkdir(parents=True, exist_ok=True)
    _log_progress(f"Writing netCDF to {output_processed}...", prep_start)
    tidal_range_6h.to_netcdf(output_processed)
    _log_progress(f"Processed tidal cycle range written to {output_processed}", prep_start)

    return tidal_range_6h, time_dim, lat_dim, lon_dim, output_processed


def _build_output_paths(input_file):
    dataset_stem = input_file.stem
    frames_dir = RESULTS_DIR / f"frames__instagram__tidal_range__{dataset_stem}"
    return {
        "gif": RESULTS_DIR / f"uk_tidal_range_instagram__{dataset_stem}.gif",
        "frames_dir": frames_dir,
    }


def _write_mp4(frame_paths, mp4_path, target_width, target_height, loop_repeats=1):
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("imageio not installed; skipping MP4 output. Run: pip install imageio imageio-ffmpeg", flush=True)
        return

    mp4_path.parent.mkdir(parents=True, exist_ok=True)

    new_w = target_width if target_width % 2 == 0 else target_width + 1
    new_h = target_height if target_height % 2 == 0 else target_height + 1

    total_repeats = max(1, int(loop_repeats))

    with imageio.get_writer(
        str(mp4_path),
        fps=MP4_FPS,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=MP4_MACRO_BLOCK_SIZE,
        ffmpeg_params=MP4_FFMPEG_PARAMS,
    ) as writer:
        for _ in range(total_repeats):
            for frame_path in frame_paths:
                frame_pil = Image.open(frame_path).convert("RGB")
                if frame_pil.size != (new_w, new_h):
                    padded = Image.new("RGB", (new_w, new_h), color="white")
                    offset_x = (new_w - frame_pil.width) // 2
                    offset_y = (new_h - frame_pil.height) // 2
                    padded.paste(frame_pil, (offset_x, offset_y))
                    frame_arr = np.asarray(padded)
                else:
                    frame_arr = np.asarray(frame_pil)
                writer.append_data(frame_arr)
    print(f"MP4 written to {mp4_path}", flush=True)


def render_tidal_range_animation(tidal_range_daily, time_dim, lat_dim, lon_dim, input_file):
    render_start = time.perf_counter()
    output_paths = _build_output_paths(input_file)
    gif_path = output_paths["gif"]
    frames_dir = output_paths["frames_dir"]

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    boundary_polygons = _load_boundary_polygons(BOUNDARIES_DIR)
    logo = _load_logo()
    lats = tidal_range_daily[lat_dim].values
    lons = tidal_range_daily[lon_dim].values

    xmin, xmax = float(np.min(lons)), float(np.max(lons))
    ymin, ymax = float(np.min(lats)), float(np.max(lats))
    mesh_lons, mesh_lats = np.meshgrid(lons, lats)

    map_bin_edges = _build_range_bins(tidal_range_daily.values)
    map_class_count = len(map_bin_edges) + 1
    cmap_colors = MAP_CLASS_COLORS[:map_class_count]
    if len(cmap_colors) < map_class_count:
        cmap_colors = MAP_CLASS_COLORS + [MAP_CLASS_COLORS[-1]] * (map_class_count - len(MAP_CLASS_COLORS))

    cmap = ListedColormap(cmap_colors, name="tidal_range_classes")
    norm = BoundaryNorm(map_bin_edges, cmap.N, extend="both")

    legend_labels, legend_colors = _build_quantitative_legend(map_bin_edges, cmap_colors)
    legend_count = len(legend_labels)

    mean_lat = float(np.nanmean(lats))
    geo_aspect = 1.0 / np.cos(np.deg2rad(mean_lat))

    map_aspect = (xmax - xmin) / ((ymax - ymin) * geo_aspect)
    target_aspect = TARGET_WIDTH / TARGET_HEIGHT

    if map_aspect > target_aspect:
        map_width_inches = TARGET_WIDTH / 150
        map_height_inches = map_width_inches / map_aspect
    else:
        map_height_inches = TARGET_HEIGHT / 150
        map_width_inches = map_height_inches * map_aspect

    padding_top = 1.0
    padding_bottom = 0.8
    padding_left = 0.8
    padding_right = 0.3

    fig_width = max((map_width_inches + padding_left + padding_right), TARGET_WIDTH / 150)
    fig_height = max((map_height_inches + padding_top + padding_bottom), TARGET_HEIGHT / 150)

    total_frames = tidal_range_daily.sizes[time_dim]
    cycle_start_idx, cycle_end_idx = _select_full_moon_cycle_indices(tidal_range_daily[time_dim].values)
    source_indices = np.arange(cycle_start_idx, cycle_end_idx + 1, dtype=np.int32)

    frame_paths = []
    base_stride = 2 if SKIP_EVERY_OTHER_FRAME else 1
    frame_stride = max(base_stride, int(np.ceil(len(source_indices) / MAX_RENDER_FRAMES)))
    frame_indices = source_indices[::frame_stride]
    render_count = len(frame_indices)
    _log_progress(
        (
            f"Rendering {render_count} frames from one lunar cycle "
            f"(source idx {cycle_start_idx + 1}-{cycle_end_idx + 1} of {total_frames}, stride={frame_stride})..."
        ),
        render_start,
    )
    _report_every = max(1, render_count // 20)  # report at every ~5 %

    for render_idx, frame_idx in enumerate(frame_indices):
        if render_idx == 0 or (render_idx + 1) % _report_every == 0 or render_idx == render_count - 1:
            pct = int(round(100.0 * (render_idx + 1) / render_count))
            elapsed = time.perf_counter() - render_start
            if render_idx > 0:
                eta_s = elapsed / (render_idx + 1) * (render_count - render_idx - 1)
                eta_str = f"  ETA {eta_s / 60:.1f} min"
            else:
                eta_str = ""
            _log_progress(
                f"  [{pct:3d}%] Frame {render_idx + 1}/{render_count} (source idx {frame_idx + 1}/{total_frames}){eta_str}",
                render_start,
            )

        frame_path = frames_dir / f"{render_idx + 1:04d}.png"
        frame_paths.append(frame_path)

        period_values = tidal_range_daily.isel({time_dim: frame_idx}).values

        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=150)
        fig.patch.set_facecolor("white")

        ax.contourf(
            mesh_lons,
            mesh_lats,
            period_values,
            levels=map_bin_edges,
            cmap=cmap,
            norm=norm,
            extend="both",
            antialiased=False,
        )
        ax.contour(
            mesh_lons,
            mesh_lats,
            period_values,
            levels=map_bin_edges,
            colors="black",
            linewidths=0.35,
            alpha=1.0,
        )

        frame_datetime = datetime.fromisoformat(np.datetime_as_string(tidal_range_daily[time_dim].values[frame_idx], unit="s"))

        for polygon in boundary_polygons:
            ax.add_patch(
                Polygon(
                    polygon,
                    closed=True,
                    facecolor="white",
                    edgecolor=BOUNDARY_COLOR,
                    linewidth=BOUNDARY_LINEWIDTH,
                    alpha=BOUNDARY_ALPHA,
                    zorder=6,
                )
            )

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect(geo_aspect)
        ax.set_facecolor("#f4f1ea")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)

        if TITLE:
            fig.suptitle(TITLE, fontsize=TITLE_FONT_SIZE, fontweight="bold", y=0.95)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        dummy_text = [
            ax.text(0, 0, entry, fontsize=FONT_SIZE, transform=ax.transAxes, alpha=0.0)
            for entry in legend_labels
        ]
        max_text_px = max(text.get_window_extent(renderer=renderer).width for text in dummy_text)
        for text in dummy_text:
            text.remove()

        axes_px = ax.get_window_extent(renderer=renderer).width
        legend_margin_px = 44.0
        swatch_and_gap_px = 36.0
        legend_w = min(0.92, max(0.30, (legend_margin_px + swatch_and_gap_px + max_text_px) / axes_px))

        legend_x = 0.02
        legend_y_top = 0.98
        line_h = 0.025
        legend_h = legend_count * line_h + 0.010

        legend_box = FancyBboxPatch(
            (legend_x, legend_y_top - legend_h),
            legend_w,
            legend_h,
            boxstyle="round,pad=0.003",
            linewidth=0.9,
            edgecolor="black",
            facecolor="white",
            alpha=1.0,
            transform=ax.transAxes,
            zorder=8,
        )
        ax.add_patch(legend_box)

        for class_idx in range(legend_count):
            y = legend_y_top - (class_idx + 0.6) * line_h
            swatch = Rectangle(
                (legend_x + 0.012, y - 0.0105),
                0.022,
                0.021,
                transform=ax.transAxes,
                facecolor=legend_colors[class_idx],
                edgecolor="black",
                linewidth=0.5,
                zorder=9,
            )
            ax.add_patch(swatch)
            ax.text(
                legend_x + 0.040,
                y,
                legend_labels[class_idx],
                transform=ax.transAxes,
                ha="left",
                va="center",
                fontsize=FONT_SIZE,
                color="#111111",
                zorder=9,
            )

        info_box_x = 0.98
        info_box_w = 0.60
        _add_moon_phase_box(ax, info_box_x, 0.970, info_box_w, 0.083, frame_datetime)

        _add_logo_to_axes(ax, logo, LOGO_SIZE_PX)

        fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.15)

        pos = ax.get_position()
        fig.text(
            pos.x0,
            pos.y0 - 0.012,
            f"Source: Copernicus Marine Service | DOI: {SOURCE_DOI}",
            ha="left",
            va="top",
            fontsize=FONT_SIZE - 1,
            color="#000000",
        )

        fig.savefig(frame_path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)

        frame_pil = Image.open(frame_path).convert("RGB")
        final_frame = Image.new("RGB", (TARGET_WIDTH, TARGET_HEIGHT), color="white")
        offset_x = (TARGET_WIDTH - frame_pil.width) // 2
        offset_y = (TARGET_HEIGHT - frame_pil.height) // 2
        final_frame.paste(frame_pil, (offset_x, offset_y))
        final_frame.save(frame_path)

    if not FRAMES_ONLY:
        _log_progress("Loading frames for GIF...", render_start)
        frames = [Image.open(frame).convert("P", palette=Image.ADAPTIVE) for frame in frame_paths]
        gif_save_kwargs = {
            "save_all": True,
            "append_images": frames[1:],
            "duration": FRAME_DURATION_MS,
            "optimize": False,
        }
        _log_progress("Writing GIF...", render_start)
        frames[0].save(gif_path, **gif_save_kwargs)
        _log_progress(f"GIF written to {gif_path}", render_start)

        if SAVE_MP4:
            _log_progress("Encoding MP4...", render_start)
            _write_mp4(
                frame_paths,
                gif_path.with_suffix(".mp4"),
                TARGET_WIDTH,
                TARGET_HEIGHT,
                loop_repeats=MP4_LOOP_REPEATS,
            )
            _log_progress("Done.", render_start)
    else:
        _log_progress(f"Frames generated in {frames_dir} (GIF/MP4 generation skipped)", render_start)


def main():
    main_start = time.perf_counter()
    _log_progress("=" * 60, main_start)
    _log_progress("Rendering UK annual tidal-range animation", main_start)
    _log_progress("=" * 60 + "\n", main_start)

    input_file = _find_input_file()
    _log_progress(f"Input file: {input_file}\n", main_start)
    tidal_range_daily, time_dim, lat_dim, lon_dim, _ = prepare_tidal_range(input_file)
    _log_progress("", main_start)
    render_tidal_range_animation(tidal_range_daily, time_dim, lat_dim, lon_dim, input_file)
    _log_progress("\n" + "=" * 60, main_start)
    _log_progress("Rendering complete!", main_start)
    _log_progress("=" * 60 + "\n", main_start)


if __name__ == "__main__":
    main()
