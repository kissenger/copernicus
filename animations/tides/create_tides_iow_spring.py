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

# Default file written by _raw/get_tide_raw.py
# Dataset: Spring tide window (28-30 Mar 2025) from CMEMS NWSHELF product
# Variable: zos (sea surface height)
INPUT_FILE = RAW_DIR / "tide_uk_15min__2025-03-28__2025-03-30__cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT15M-i.nc"

# Hardcoded dataset and variable
DATASET_NAME = "Spring tide cycle (28-30 Mar 2025)"
VARIABLE_NAME = "zos"

TITLE = "Satellite Measured Tide Height\nAround the British Isles"
FONT_SIZE = 12
TITLE_FONT_SIZE = FONT_SIZE + 6
BOUNDARY_COLOR = "#111111"
BOUNDARY_LINEWIDTH = 0.65
BOUNDARY_ALPHA = 1.0

IOW_CENTER_LAT = 50.67
IOW_CENTER_LON = -1.30
WEYMOUTH_LON = -2.45

SOUTHAMPTON_MARKER_LAT = 50.891891
SOUTHAMPTON_MARKER_LON = -1.393939
SOUTHAMPTON_MARKER_LABEL = "Southampton"

DOVER_LAT = 51.129
DOVER_LON = 1.313
SOURCE_DOI = "https://doi.org/10.48670/moi-00054"

# Relative sea-level classes in cm for full gradient map rendering.
# Keep all bands equally spaced (20 cm per band).
MAP_BIN_EDGES_CM = [-120.0, -90.0, -60.0, -30.0, 0.0, 45.0, 90.0, 135.0, 180.0]
MAP_CLASS_COLORS = [
    "#1F63B5",
    "#2E78C6",
    "#4B8FD9",
    "#9BC6F2",
    "#DCEBFA",
    "#F7E6D5",
    "#F5B282",
    "#E56C4A",
    "#C8342A",
    "#8F1218",
]

# Simplified legend entries only (user-facing labels).
LEGEND_COLORS = ["#1F63B5", "#C8342A"]
LEGEND_LABELS = ["Lower Tide",  "Higher Tide"]
LEGEND_TEXT = ["", ""]


def _find_input_file() -> Path:
    required_path = Path(INPUT_FILE)
    if required_path.exists():
        return required_path

    raise FileNotFoundError(
        f"Required tide dataset not found: {required_path}. "
        "Update INPUT_FILE to a valid absolute path."
    )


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


def _add_site_marker(ax, lon, lat, label):
    ax.scatter(
        [lon],
        [lat],
        s=460,
        marker="o",
        facecolor="white",
        edgecolor="#111111",
        linewidth=1.6,
        zorder=20,
    )
    ax.scatter(
        [lon],
        [lat],
        s=240,
        marker="o",
        facecolor="#FFD54A",
        edgecolor="#111111",
        linewidth=1.2,
        zorder=21,
    )
    ax.scatter(
        [lon],
        [lat],
        s=42,
        marker="*",
        facecolor="#111111",
        edgecolor="#111111",
        linewidth=0.6,
        zorder=22,
    )
    ax.annotate(
        label,
        xy=(lon, lat),
        xytext=(36, 28),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=FONT_SIZE + 1,
        fontweight="bold",
        color="#111111",
        zorder=23,
        bbox={"facecolor": "white", "edgecolor": "#111111", "alpha": 0.92, "boxstyle": "round,pad=0.25"},
        arrowprops={
            "arrowstyle": "->",
            "color": "#111111",
            "lw": 1.4,
            "shrinkA": 0,
            "shrinkB": 0,
            "connectionstyle": "arc3,rad=0.05",
        },
    )


def _nearest_valid_point_and_series(da, time_dim, lat_dim, lon_dim, target_lat, target_lon):
    lats = da[lat_dim].values
    lons = da[lon_dim].values
    values = da.transpose(time_dim, lat_dim, lon_dim).values
    valid_mask = np.any(np.isfinite(values), axis=0)
    if not np.any(valid_mask):
        raise ValueError("Could not find any valid ocean points for Southampton marker.")

    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    lat_km = 111.32
    lon_km = 111.32 * np.cos(np.deg2rad(target_lat))
    distance = np.hypot((lat_grid - target_lat) * lat_km, (lon_grid - target_lon) * lon_km)
    distance[~valid_mask] = np.inf
    lat_index, lon_index = np.unravel_index(np.argmin(distance), distance.shape)

    series = da.isel({lat_dim: int(lat_index), lon_dim: int(lon_index)}).values
    return int(lat_index), int(lon_index), float(lats[lat_index]), float(lons[lon_index]), series


def _add_live_tide_label(ax, lon, lat, label, tide_height_cm):
    value_text = f"{label}: {tide_height_cm:+.0f} cm"
    ax.annotate(
        value_text,
        xy=(lon, lat),
        xytext=(36, -36),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=FONT_SIZE + 1,
        fontweight="bold",
        color="#111111",
        zorder=24,
        bbox={"facecolor": "white", "edgecolor": "#111111", "alpha": 0.95, "boxstyle": "round,pad=0.25"},
        arrowprops={
            "arrowstyle": "-",
            "color": "#111111",
            "lw": 1.2,
            "shrinkA": 0,
            "shrinkB": 0,
            "connectionstyle": "arc3,rad=0.05",
        },
    )


def _full_tidal_cycle_slice(da, time_dim, lat_dim, lon_dim):
    spatial_mean = da.mean(dim=[lat_dim, lon_dim], skipna=True).values
    times = da[time_dim].values

    if times.size < 3:
        return da

    hours = np.diff(times).astype("timedelta64[s]").astype(np.float64) / 3600.0
    dt_hours = float(np.nanmedian(hours)) if hours.size else 1.0
    min_peak_gap = max(1, int(round(10.0 / max(dt_hours, 1e-6))))

    peaks, _ = find_peaks(spatial_mean, distance=min_peak_gap)

    if peaks.size >= 2:
        for left, right in zip(peaks[:-1], peaks[1:]):
            cycle_hours = (times[right] - times[left]).astype("timedelta64[s]").astype(np.float64) / 3600.0
            if 10.0 <= cycle_hours <= 16.0:
                print(f"Using high-to-high cycle: index {left} to {right} ({cycle_hours:.2f} h)")
                return da.isel({time_dim: slice(left, right + 1)})

    est_steps = max(3, int(round(12.42 / max(dt_hours, 1e-6))) + 1)
    end_index = min(da.sizes[time_dim], est_steps)
    print("Could not robustly detect two high tides; using first estimated full cycle window.")
    return da.isel({time_dim: slice(0, end_index)})


def prepare_tidal_cycle(input_file):
    ds = xr.open_dataset(input_file, decode_times=True)
    var_name = _pick_variable(ds)
    data_var = ds[var_name]

    time_dim = _find_coord_name(data_var, "time")
    lat_dim = _find_coord_name(data_var, "lat")
    lon_dim = _find_coord_name(data_var, "lon")

    ordered = data_var.transpose(time_dim, lat_dim, lon_dim)
    cycle = _full_tidal_cycle_slice(ordered, time_dim, lat_dim, lon_dim)

    # Convert to cm relative to cycle mean to highlight low vs high tide movement.
    cycle_rel_cm = (cycle - cycle.mean(dim=time_dim, skipna=True)) * 100.0
    cycle_rel_cm = cycle_rel_cm.rename("relative_tide_height_cm")
    cycle_rel_cm.attrs["units"] = "cm"
    cycle_rel_cm.attrs["source_dataset"] = input_file.name
    cycle_rel_cm.attrs["source_variable"] = var_name
    cycle_rel_cm.attrs["description"] = "Relative sea-level anomaly for one complete tidal cycle"

    output_processed = PROCESSED_DIR / f"uk_tidal_cycle_relative_cm__{input_file.stem}.nc"
    output_processed.parent.mkdir(parents=True, exist_ok=True)
    cycle_rel_cm.to_netcdf(output_processed)
    print(f"Processed cycle written to {output_processed}")

    return cycle_rel_cm, time_dim, lat_dim, lon_dim, output_processed


def _build_output_paths(input_file):
    dataset_stem = input_file.stem
    frames_dir = RESULTS_DIR / f"frames__instagram__tide_cycle__iow_weymouth__{dataset_stem}"
    return {
        "gif": RESULTS_DIR / f"uk_tide_cycle_instagram__iow_weymouth__{dataset_stem}.gif",
        "frames_dir": frames_dir,
    }


def _iow_extent_with_reference_aspect(lons, lats, geo_aspect):
    full_xmin, full_xmax = float(np.min(lons)), float(np.max(lons))
    full_ymin, full_ymax = float(np.min(lats)), float(np.max(lats))
    reference_aspect = (full_xmax - full_xmin) / ((full_ymax - full_ymin) * geo_aspect)

    lon_half = abs(IOW_CENTER_LON - WEYMOUTH_LON)
    lat_half = lon_half / max(reference_aspect * geo_aspect, 1e-6)

    xmin = max(full_xmin, IOW_CENTER_LON - lon_half)
    xmax = min(full_xmax, IOW_CENTER_LON + lon_half)
    ymin = max(full_ymin, IOW_CENTER_LAT - lat_half)
    ymax = min(full_ymax, IOW_CENTER_LAT + lat_half)

    return xmin, xmax, ymin, ymax


def _format_hw_offset_label(delta_minutes):
    sign = "+" if delta_minutes >= 0 else "-"
    total = abs(int(delta_minutes))
    hours, minutes = divmod(total, 60)
    return f"{sign}{hours:02d}:{minutes:02d}"


def _get_dover_hw_labels(cycle_rel_cm, time_dim, lat_dim, lon_dim):
    lats = cycle_rel_cm[lat_dim].values
    lons = cycle_rel_cm[lon_dim].values

    values = cycle_rel_cm.values
    valid_mask = np.any(np.isfinite(values), axis=0)
    if not np.any(valid_mask):
        raise ValueError("Could not find any valid ocean points for Dover HW calibration.")

    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    distance = np.hypot(lat_grid - DOVER_LAT, lon_grid - DOVER_LON)
    distance[~valid_mask] = np.inf
    lat_index, lon_index = np.unravel_index(np.argmin(distance), distance.shape)

    dover_series = cycle_rel_cm.isel({lat_dim: int(lat_index), lon_dim: int(lon_index)}).values
    peaks, _ = find_peaks(dover_series)
    if peaks.size > 0:
        hw_idx = int(peaks[0])
    else:
        hw_idx = int(np.nanargmax(dover_series))

    times = cycle_rel_cm[time_dim].values
    hw_time = times[hw_idx]
    labels = []
    for t in times:
        delta_min = int(np.rint((t - hw_time).astype("timedelta64[s]").astype(np.float64) / 60.0))
        labels.append(_format_hw_offset_label(delta_min))

    print(
        "Dover calibration: "
        f"grid lat={float(lats[lat_index]):.3f}, lon={float(lons[lon_index]):.3f}, "
        f"HW={np.datetime_as_string(hw_time, unit='m')}"
    )
    return labels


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


def render_tide_cycle_animation(cycle_rel_cm, time_dim, lat_dim, lon_dim, input_file):
    output_paths = _build_output_paths(input_file)
    gif_path = output_paths["gif"]
    frames_dir = output_paths["frames_dir"]

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    boundary_polygons = _load_boundary_polygons(BOUNDARIES_DIR)
    logo = _load_logo()

    lats = cycle_rel_cm[lat_dim].values
    lons = cycle_rel_cm[lon_dim].values
    hw_labels = _get_dover_hw_labels(cycle_rel_cm, time_dim, lat_dim, lon_dim)
    southampton_lat_index, southampton_lon_index, southampton_grid_lat, southampton_grid_lon, southampton_series = _nearest_valid_point_and_series(
        cycle_rel_cm,
        time_dim,
        lat_dim,
        lon_dim,
        SOUTHAMPTON_MARKER_LAT,
        SOUTHAMPTON_MARKER_LON,
    )

    full_xmin, full_xmax = float(np.min(lons)), float(np.max(lons))
    full_ymin, full_ymax = float(np.min(lats)), float(np.max(lats))
    mesh_lons, mesh_lats = np.meshgrid(lons, lats)

    map_bin_edges = np.asarray(MAP_BIN_EDGES_CM, dtype=np.float64)
    map_class_count = len(map_bin_edges) + 1
    if len(MAP_CLASS_COLORS) != map_class_count:
        raise ValueError(f"MAP_CLASS_COLORS must contain {map_class_count} entries.")

    legend_count = len(LEGEND_LABELS)
    if len(LEGEND_COLORS) != legend_count or len(LEGEND_TEXT) != legend_count:
        raise ValueError("LEGEND_COLORS, LEGEND_LABELS, and LEGEND_TEXT must have the same length.")

    cmap = ListedColormap(MAP_CLASS_COLORS, name="tide_classes")
    norm = BoundaryNorm(map_bin_edges, cmap.N, extend="both")

    mean_lat = float(np.nanmean(lats))
    geo_aspect = 1.0 / np.cos(np.deg2rad(mean_lat))

    xmin, xmax, ymin, ymax = _iow_extent_with_reference_aspect(lons, lats, geo_aspect)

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

    frame_paths = []

    for frame_idx in range(cycle_rel_cm.sizes[time_dim]):
        frame_path = frames_dir / f"{frame_idx + 1:02d}.png"
        frame_paths.append(frame_path)

        period_values = cycle_rel_cm.isel({time_dim: frame_idx}).values
        timestamp = hw_labels[frame_idx]
        southampton_height_cm = float(southampton_series[frame_idx])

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

        _add_site_marker(ax, southampton_grid_lon, southampton_grid_lat, SOUTHAMPTON_MARKER_LABEL)
        _add_live_tide_label(ax, southampton_grid_lon, southampton_grid_lat, SOUTHAMPTON_MARKER_LABEL, southampton_height_cm)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect(geo_aspect)
        ax.set_facecolor("#f4f1ea")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)

        if TITLE:
            fig.suptitle(TITLE, fontsize=TITLE_FONT_SIZE, fontweight="bold", y=0.95)

        # Draw once so we can size legend width to actual text width.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        legend_entries = [
            LEGEND_LABELS[class_idx]
            for class_idx in range(legend_count)
        ]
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
        # Omit loop flag so players default to a single pass.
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
    print("Rendering Isle of Wight tide cycle animation (extent to Weymouth)")
    print("=" * 60 + "\n")

    input_file = _find_input_file()
    cycle_rel_cm, time_dim, lat_dim, lon_dim, _ = prepare_tidal_cycle(input_file)
    render_tide_cycle_animation(cycle_rel_cm, time_dim, lat_dim, lon_dim, input_file)


if __name__ == "__main__":
    main()
