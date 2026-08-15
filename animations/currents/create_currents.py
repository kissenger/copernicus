from pathlib import Path

import numpy as np
import xarray as xr
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from scipy.signal import find_peaks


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
RAW_DIR = SCRIPT_DIR / "_raw"

BOUNDARIES_DIR = BASE_DIR / "_mapdata" / "boundaries"
ASSETS_DIR = BASE_DIR / "_assets"
LOGO_PATH = ASSETS_DIR / "snround.png"

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
FRAMES_ONLY = False

LOGO_SIZE_PX = 120
LOGO_MARGIN_X = 0.02
LOGO_MARGIN_Y = 0.02

FRAME_DURATION_MS = 350
SAVE_MP4 = True
MP4_FPS = 3
MP4_LOOP_REPEATS = 1
MP4_MACRO_BLOCK_SIZE = 1
MP4_FFMPEG_PARAMS = [
    "-vf", "setsar=1",
    "-metadata:s:v:0", "rotate=0",
    "-movflags", "+faststart",
]

CURRENTS_INPUT_FILE = RAW_DIR / "currents_uk_15min__2025-03-20__2025-03-22__cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT15M-i.nc"
TIDE_REFERENCE_FILE = BASE_DIR / "animations" / "tides" / "_raw" / "tide_uk_15min__2025-03-20__2025-03-22__cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT15M-i.nc"
U_VAR = "uo"
V_VAR = "vo"

TITLE = "Surface Current Speed and Flow\nAround the British Isles (Relative to HW Dover)"
FONT_SIZE = 12
TITLE_FONT_SIZE = FONT_SIZE + 6
BOUNDARY_COLOR = "#111111"
BOUNDARY_LINEWIDTH = 0.65
BOUNDARY_ALPHA = 1.0

SOURCE_DOI = "https://doi.org/10.48670/moi-00054"
DOVER_LAT = 51.129
DOVER_LON = 1.313

SPEED_BIN_EDGES_MPS = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
SPEED_CLASS_COLORS = [
    "#08306B",
    "#2171B5",
    "#6BAED6",
    "#C6DBEF",
    "#FEE8C8",
    "#FDBB84",
    "#FC8D59",
    "#E34A33",
    "#B30000",
    "#7F0000",
]

MPS_TO_KNOTS = 1.943844

LEGEND_COLORS = [
    SPEED_CLASS_COLORS[0],
    SPEED_CLASS_COLORS[2],
    SPEED_CLASS_COLORS[4],
    SPEED_CLASS_COLORS[6],
    SPEED_CLASS_COLORS[8],
]
LEGEND_LABELS = [
    f"0.0-{SPEED_BIN_EDGES_MPS[1] * MPS_TO_KNOTS:.1f} kn",
    f"{SPEED_BIN_EDGES_MPS[1] * MPS_TO_KNOTS:.1f}-{SPEED_BIN_EDGES_MPS[3] * MPS_TO_KNOTS:.1f} kn",
    f"{SPEED_BIN_EDGES_MPS[3] * MPS_TO_KNOTS:.1f}-{SPEED_BIN_EDGES_MPS[5] * MPS_TO_KNOTS:.1f} kn",
    f"{SPEED_BIN_EDGES_MPS[5] * MPS_TO_KNOTS:.1f}-{SPEED_BIN_EDGES_MPS[7] * MPS_TO_KNOTS:.1f} kn",
    f">= {SPEED_BIN_EDGES_MPS[7] * MPS_TO_KNOTS:.1f} kn",
]

CURRENT_STREAMLINE_COLOR = "#1A1A1A"
CURRENT_MIN_SPEED_MPS = 0.02
CURRENT_ARROW_SCALE = 20
CURRENT_ARROW_WIDTH = 0.0018

# Optional manual bounds override as SW/NE corners: (sw_lon, sw_lat, ne_lon, ne_lat)
# MANUAL_PLOT_BOUNDS = (-5.790200, 56.171400, -5.576033, 56.407333)
MANUAL_PLOT_BOUNDS = None
# Optional manual time window override (inclusive), e.g. "2025-03-20T00:00:00"
MANUAL_TIME_START = "2025-03-20T08:45:00"
MANUAL_TIME_STOP = "2025-03-20T20:15:00"


def _find_input_files() -> Path:
    currents_path = Path(CURRENTS_INPUT_FILE)

    if currents_path.exists():
        return currents_path

    available = sorted([path.name for path in RAW_DIR.glob("*.nc")])
    raise FileNotFoundError(
        "Required raw inputs were not found. "
        f"Expected '{currents_path.name}'. "
        f"Available files in _raw: {available}"
    )


def _find_coord_name(data_var, key):
    for dim in data_var.dims:
        if key in dim.lower():
            return dim
    raise ValueError(f"Could not find {key} dimension in {data_var.dims}")


def _pick_current_var_pair(ds):
    candidates = [
        ("uo", "vo"),
        ("utotal", "vtotal"),
        ("vozocrtx", "vomecrty"),
        ("eastward_sea_water_velocity", "northward_sea_water_velocity"),
        ("u", "v"),
    ]
    for u_name, v_name in candidates:
        if u_name in ds.data_vars and v_name in ds.data_vars:
            return u_name, v_name
    raise ValueError(
        "Could not find a supported current variable pair in dataset. "
        f"Available variables: {list(ds.data_vars.keys())}"
    )


def _ensure_surface_component(data_var):
    depth_like_dims = [dim for dim in data_var.dims if "depth" in dim.lower()]
    if not depth_like_dims:
        return data_var

    return data_var.isel({depth_like_dims[0]: 0})


def _coerce_to_tll(data_var, time_dim, lat_dim, lon_dim):
    dv_time = _find_coord_name(data_var, "time")
    dv_lat = _find_coord_name(data_var, "lat")
    dv_lon = _find_coord_name(data_var, "lon")

    rename_map = {}
    if dv_time != time_dim:
        rename_map[dv_time] = time_dim
    if dv_lat != lat_dim:
        rename_map[dv_lat] = lat_dim
    if dv_lon != lon_dim:
        rename_map[dv_lon] = lon_dim
    if rename_map:
        data_var = data_var.rename(rename_map)

    return data_var.transpose(time_dim, lat_dim, lon_dim)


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


def _speed_from_uv(u_component, v_component):
    speed = np.hypot(u_component, v_component)
    speed = speed.rename("current_speed_mps")
    speed.attrs["units"] = "m/s"
    speed.attrs["description"] = "Surface current speed magnitude"
    return speed


def _apply_manual_time_window(frame_times):
    start = np.datetime64(MANUAL_TIME_START) if MANUAL_TIME_START is not None else None
    stop = np.datetime64(MANUAL_TIME_STOP) if MANUAL_TIME_STOP is not None else None

    if start is not None and stop is not None and start > stop:
        raise ValueError("MANUAL_TIME_START must be <= MANUAL_TIME_STOP")

    filtered = frame_times
    if start is not None:
        filtered = filtered[filtered >= start]
    if stop is not None:
        filtered = filtered[filtered <= stop]
    return filtered


def _resolve_plot_bounds(lons, lats):
    raw_xmin, raw_xmax = float(np.min(lons)), float(np.max(lons))
    raw_ymin, raw_ymax = float(np.min(lats)), float(np.max(lats))

    if MANUAL_PLOT_BOUNDS is None:
        return raw_xmin, raw_xmax, raw_ymin, raw_ymax

    if len(MANUAL_PLOT_BOUNDS) != 4:
        raise ValueError("MANUAL_PLOT_BOUNDS must be a 4-item tuple: (sw_lon, sw_lat, ne_lon, ne_lat)")

    sw_lon, sw_lat, ne_lon, ne_lat = [float(v) for v in MANUAL_PLOT_BOUNDS]
    xmin, xmax = sw_lon, ne_lon
    ymin, ymax = sw_lat, ne_lat
    if xmin >= xmax or ymin >= ymax:
        raise ValueError("Invalid MANUAL_PLOT_BOUNDS: expected sw_lon < ne_lon and sw_lat < ne_lat")

    print(f"Applying manual plot bounds: lon=[{xmin}, {xmax}], lat=[{ymin}, {ymax}]")
    return xmin, xmax, ymin, ymax


def prepare_currents_cycle(currents_input_file):
    output_processed = PROCESSED_DIR / f"uk_currents_cycle__{currents_input_file.stem}.nc"
    manual_window_active = MANUAL_TIME_START is not None or MANUAL_TIME_STOP is not None
    if output_processed.exists() and not manual_window_active:
        dataset_out = xr.open_dataset(output_processed, decode_times=True)
        required_vars = {"current_speed_mps", U_VAR, V_VAR}
        if required_vars.issubset(set(dataset_out.data_vars.keys())):
            speed_da = dataset_out["current_speed_mps"]
            time_dim = _find_coord_name(speed_da, "time")
            lat_dim = _find_coord_name(speed_da, "lat")
            lon_dim = _find_coord_name(speed_da, "lon")
            print(f"Reusing processed cycle from {output_processed}")
            return dataset_out, time_dim, lat_dim, lon_dim, output_processed

        print(
            "Existing processed file is missing required variables; recomputing cycle. "
            f"Found: {list(dataset_out.data_vars.keys())}"
        )
    elif output_processed.exists() and manual_window_active:
        print("Manual time window is set; recomputing processed output with filtered timestamps.")

    currents_ds = xr.open_dataset(currents_input_file, decode_times=True)

    u_var, v_var = _pick_current_var_pair(currents_ds)

    u_surface = _ensure_surface_component(currents_ds[u_var])
    time_dim = _find_coord_name(u_surface, "time")
    lat_dim = _find_coord_name(u_surface, "lat")
    lon_dim = _find_coord_name(u_surface, "lon")

    cycle_u = _coerce_to_tll(u_surface, time_dim, lat_dim, lon_dim)
    cycle_v = _coerce_to_tll(_ensure_surface_component(currents_ds[v_var]), time_dim, lat_dim, lon_dim)

    frame_times = cycle_u[time_dim].values
    frame_times = _apply_manual_time_window(frame_times)
    if frame_times.size == 0:
        raise ValueError("No timesteps remain after applying manual time window.")

    cycle_u = cycle_u.sel({time_dim: frame_times}, method=None)
    cycle_v = cycle_v.sel({time_dim: frame_times}, method=None)
    speed_da = _speed_from_uv(cycle_u, cycle_v)

    dataset_out = xr.Dataset(
        {
            "current_speed_mps": speed_da,
            "uo": cycle_u,
            "vo": cycle_v,
        }
    )
    dataset_out.attrs["source_currents_dataset"] = currents_input_file.name
    dataset_out.attrs["source_variables"] = f"{u_var},{v_var}"
    dataset_out.attrs["description"] = "Surface current speed and horizontal current components"

    output_processed.parent.mkdir(parents=True, exist_ok=True)
    dataset_out.to_netcdf(output_processed)
    print(f"Processed cycle written to {output_processed}")

    return dataset_out, time_dim, lat_dim, lon_dim, output_processed


def _build_output_paths(input_file):
    dataset_stem = input_file.stem
    frames_dir = RESULTS_DIR / f"frames__instagram__currents_cycle__{dataset_stem}"
    return {
        "gif": RESULTS_DIR / f"uk_currents_cycle_instagram__{dataset_stem}.gif",
        "frames_dir": frames_dir,
    }


def _format_cycle_offset_label(delta_minutes):
    sign = "+" if delta_minutes >= 0 else "-"
    total = abs(int(delta_minutes))
    hours, minutes = divmod(total, 60)
    return f"{sign}{hours:02d}:{minutes:02d}"


def _get_cycle_time_labels(data_var, time_dim):
    times = data_var[time_dim].values
    if times.size == 0:
        return []

    start_time = times[0]
    labels = []
    for t in times:
        delta_min = int(np.rint((t - start_time).astype("timedelta64[s]").astype(np.float64) / 60.0))
        labels.append(_format_cycle_offset_label(delta_min))
    return labels


def _get_dover_hw_labels_from_tide(time_values):
    tide_path = Path(TIDE_REFERENCE_FILE)
    if not tide_path.exists():
        raise FileNotFoundError(f"Tide reference file not found: {tide_path}")

    tide_ds = xr.open_dataset(tide_path, decode_times=True)
    if "zos" not in tide_ds.data_vars:
        raise ValueError(f"Variable 'zos' not found in tide reference. Available: {list(tide_ds.data_vars.keys())}")

    tide_da = tide_ds["zos"]
    time_dim = _find_coord_name(tide_da, "time")
    lat_dim = _find_coord_name(tide_da, "lat")
    lon_dim = _find_coord_name(tide_da, "lon")

    lats = tide_da[lat_dim].values
    lons = tide_da[lon_dim].values
    values = tide_da.values
    valid_mask = np.any(np.isfinite(values), axis=0)
    if not np.any(valid_mask):
        raise ValueError("No valid ocean points found in tide reference dataset.")

    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    distance = np.hypot(lat_grid - DOVER_LAT, lon_grid - DOVER_LON)
    distance[~valid_mask] = np.inf
    lat_index, lon_index = np.unravel_index(np.argmin(distance), distance.shape)

    dover_series = tide_da.isel({lat_dim: int(lat_index), lon_dim: int(lon_index)}).values
    tide_times = tide_da[time_dim].values

    finite_idx = np.where(np.isfinite(dover_series))[0]
    if finite_idx.size == 0:
        raise ValueError("Dover reference series contains no finite values.")

    window_start = np.min(time_values)
    window_end = np.max(time_values)
    window_mid = window_start + ((window_end - window_start) / 2)

    peaks, _ = find_peaks(dover_series)
    finite_peak_idx = peaks[np.isfinite(dover_series[peaks])] if peaks.size > 0 else np.array([], dtype=int)
    if finite_peak_idx.size > 0:
        in_window_peaks = finite_peak_idx[(tide_times[finite_peak_idx] >= window_start) & (tide_times[finite_peak_idx] <= window_end)]
        if in_window_peaks.size > 0:
            best_peak = int(in_window_peaks[np.argmin(np.abs(tide_times[in_window_peaks] - window_mid))])
            hw_time = tide_times[best_peak]
        else:
            best_peak = int(finite_peak_idx[np.argmax(dover_series[finite_peak_idx])])
            hw_time = tide_times[best_peak]
    else:
        best_idx = int(finite_idx[np.argmax(dover_series[finite_idx])])
        hw_time = tide_times[best_idx]

    if np.min(time_values) >= hw_time:
        raise ValueError(
            "Selected window does not start before HW Dover. "
            "Set MANUAL_TIME_START earlier so timestamps include pre-HW values."
        )

    labels = []
    for t in time_values:
        delta_min = int(np.rint((t - hw_time).astype("timedelta64[s]").astype(np.float64) / 60.0))
        labels.append(_format_cycle_offset_label(delta_min))

    print(
        "Dover HW calibration: "
        f"grid lat={float(lats[lat_index]):.3f}, lon={float(lons[lon_index]):.3f}, "
        f"HW={np.datetime_as_string(hw_time, unit='m')}"
    )
    return labels


def _get_time_labels(data_var, time_dim):
    times = data_var[time_dim].values
    return _get_dover_hw_labels_from_tide(times)


def _write_mp4(frame_paths, mp4_path, target_width, target_height, loop_repeats=1):
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("imageio not installed; skipping MP4 output. Run: pip install imageio imageio-ffmpeg")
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
    print(f"MP4 written to {mp4_path}")


def _build_current_mask(u_sub, v_sub, speed_min):
    speed = np.hypot(u_sub, v_sub)
    mask = np.isfinite(u_sub) & np.isfinite(v_sub) & (speed >= speed_min)
    return mask


def render_currents_cycle_animation(dataset_out, time_dim, lat_dim, lon_dim, input_file):
    output_paths = _build_output_paths(input_file)
    gif_path = output_paths["gif"]
    frames_dir = output_paths["frames_dir"]

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    boundary_polygons = _load_boundary_polygons(BOUNDARIES_DIR)
    logo = _load_logo()

    speed_da = dataset_out["current_speed_mps"]
    cycle_u = dataset_out[U_VAR]
    cycle_v = dataset_out[V_VAR]

    lats = speed_da[lat_dim].values
    lons = speed_da[lon_dim].values
    hw_labels = _get_time_labels(speed_da, time_dim)

    xmin, xmax, ymin, ymax = _resolve_plot_bounds(lons, lats)
    mesh_lons, mesh_lats = np.meshgrid(lons, lats)

    map_bin_edges = np.asarray(SPEED_BIN_EDGES_MPS, dtype=np.float64)
    map_class_count = len(map_bin_edges) + 1
    if len(SPEED_CLASS_COLORS) != map_class_count:
        raise ValueError(f"SPEED_CLASS_COLORS must contain {map_class_count} entries.")

    legend_count = len(LEGEND_LABELS)
    if len(LEGEND_COLORS) != legend_count:
        raise ValueError("LEGEND_COLORS and LEGEND_LABELS must have the same length.")

    cmap = ListedColormap(SPEED_CLASS_COLORS, name="current_speed_classes")
    norm = BoundaryNorm(map_bin_edges, cmap.N, extend="both")

    mean_lat = float((ymin + ymax) / 2.0)
    geo_aspect = 1.0 / np.cos(np.deg2rad(mean_lat))

    map_width_units = (xmax - xmin)
    map_height_units = (ymax - ymin) * geo_aspect
    if map_width_units <= 0 or map_height_units <= 0:
        raise ValueError("Invalid map bounds: expected xmax > xmin and ymax > ymin")

    # Size the figure from geographic bounds so the map keeps its natural ratio.
    map_longer_inches = 10.0
    scale = map_longer_inches / max(map_width_units, map_height_units)
    map_width_inches = map_width_units * scale
    map_height_inches = map_height_units * scale

    padding_top = 1.0
    padding_bottom = 0.8
    padding_left = 0.8
    padding_right = 0.3

    fig_width = map_width_inches + padding_left + padding_right
    fig_height = map_height_inches + padding_top + padding_bottom

    frame_paths = []

    for frame_idx in range(speed_da.sizes[time_dim]):
        frame_path = frames_dir / f"{frame_idx + 1:02d}.png"
        frame_paths.append(frame_path)

        period_values = speed_da.isel({time_dim: frame_idx}).values
        timestamp = hw_labels[frame_idx]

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

        u_now = cycle_u.isel({time_dim: frame_idx}).values
        v_now = cycle_v.isel({time_dim: frame_idx}).values
        mask = _build_current_mask(u_now, v_now, CURRENT_MIN_SPEED_MPS)
        if np.count_nonzero(mask) > 12:
            ax.quiver(
                mesh_lons[mask],
                mesh_lats[mask],
                u_now[mask],
                v_now[mask],
                color=CURRENT_STREAMLINE_COLOR,
                angles="xy",
                scale_units="xy",
                scale=CURRENT_ARROW_SCALE,
                width=CURRENT_ARROW_WIDTH,
                headwidth=4.0,
                headlength=4.8,
                headaxislength=4.2,
                alpha=0.88,
                zorder=5,
            )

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

        legend_entries = [LEGEND_LABELS[class_idx] for class_idx in range(legend_count)]
        dummy_text = [
            ax.text(0, 0, entry, fontsize=FONT_SIZE, transform=ax.transAxes, alpha=0.0)
            for entry in legend_entries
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
                facecolor=LEGEND_COLORS[class_idx],
                edgecolor="black",
                linewidth=0.5,
                zorder=9,
            )
            ax.add_patch(swatch)
            ax.text(
                legend_x + 0.040,
                y,
                legend_entries[class_idx],
                transform=ax.transAxes,
                ha="left",
                va="center",
                fontsize=FONT_SIZE,
                color="#111111",
                zorder=9,
            )

        time_box_x = 0.98
        time_box_y_top = 0.98
        time_box_w = 0.40
        time_box_h = 0.045

        time_box = FancyBboxPatch(
            (time_box_x - time_box_w, time_box_y_top - time_box_h),
            time_box_w,
            time_box_h,
            boxstyle="round,pad=0.003",
            linewidth=0.9,
            edgecolor="black",
            facecolor="white",
            alpha=1.0,
            transform=ax.transAxes,
            zorder=8,
        )
        ax.add_patch(time_box)

        ax.text(
            time_box_x - time_box_w / 2,
            time_box_y_top - 0.0225,
            timestamp,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=FONT_SIZE + 1,
            fontweight="bold",
            color="#111111",
            zorder=9,
        )

        ax.text(
            0.16,
            0.08,
            "Current speed and flow arrows",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=FONT_SIZE - 1,
            fontweight="bold",
            color=CURRENT_STREAMLINE_COLOR,
            zorder=9,
        )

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
        frames = [Image.open(frame).convert("P", palette=Image.ADAPTIVE) for frame in frame_paths]
        gif_save_kwargs = {
            "save_all": True,
            "append_images": frames[1:],
            "duration": FRAME_DURATION_MS,
            "optimize": False,
        }
        frames[0].save(gif_path, **gif_save_kwargs)
        print(f"GIF written to {gif_path}")

        if SAVE_MP4:
            _write_mp4(
                frame_paths,
                gif_path.with_suffix(".mp4"),
                TARGET_WIDTH,
                TARGET_HEIGHT,
                loop_repeats=MP4_LOOP_REPEATS,
            )
    else:
        print(f"Frames generated in {frames_dir} (GIF/MP4 generation skipped)")


def main():
    print("\n" + "=" * 60)
    print("Rendering UK currents cycle animation")
    print("=" * 60 + "\n")

    currents_input_file = _find_input_files()
    dataset_out, time_dim, lat_dim, lon_dim, _ = prepare_currents_cycle(currents_input_file)
    render_currents_cycle_animation(dataset_out, time_dim, lat_dim, lon_dim, currents_input_file)


if __name__ == "__main__":
    main()
