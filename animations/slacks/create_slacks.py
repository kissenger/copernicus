from pathlib import Path
from datetime import datetime

import numpy as np
import xarray as xr
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle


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

RAW_DIR = SCRIPT_DIR / "_raw"
PROCESSED_DIR = SCRIPT_DIR / "_processed"
RESULTS_DIR = SCRIPT_DIR / "_results"
BOUNDARIES_DIR = BASE_DIR / "_mapdata" / "boundaries"
ASSETS_DIR = BASE_DIR / "_assets"
LOGO_PATH = ASSETS_DIR / "snround.png"

INPUT_FILE = RAW_DIR / "currents_uk_15min__2025-03-14__2025-04-13__cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT15M-i.nc"

# Contour levels in m/s for a standard speed map.
SPEED_LEVELS_MPS = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]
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
]

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
FRAME_DURATION_MS = 150
SAVE_MP4 = True
MP4_FPS = 8
MP4_MACRO_BLOCK_SIZE = 1
MP4_FFMPEG_PARAMS = [
    "-vf", "setsar=1",
    "-metadata:s:v:0", "rotate=0",
    "-movflags", "+faststart",
]

TITLE = "Surface Current Speed (m/s)\nAround the British Isles"
TITLE_FONT_SIZE = 18
FONT_SIZE = 12
BOUNDARY_COLOR = "#111111"
BOUNDARY_LINEWIDTH = 0.65
BOUNDARY_ALPHA = 1.0
SOURCE_DOI = "https://doi.org/10.48670/moi-00054"

LOGO_SIZE_PX = 120
LOGO_MARGIN_X = 0.02
LOGO_MARGIN_Y = 0.02

# Optional manual bounds override as SW/NE corners: (sw_lon, sw_lat, ne_lon, ne_lat)
MANUAL_PLOT_BOUNDS = None
# Optional manual time window override (inclusive), e.g. "2025-03-20T00:00:00"
MANUAL_TIME_START = "2025-03-20T08:45:00"
MANUAL_TIME_STOP = "2025-03-20T21:00:00"

def _find_coord_name(data_var, key):
    for dim in data_var.dims:
        if key in dim.lower():
            return dim
    raise ValueError(f"Could not find {key} dimension in {data_var.dims}")


def _pick_current_var_pair(ds):
    if "uo" in ds.data_vars and "vo" in ds.data_vars:
        return "uo", "vo"
    raise ValueError(
        "Could not find a supported current variable pair in dataset. "
        f"Available variables: {list(ds.data_vars.keys())}"
    )


def _ensure_surface_component(data_var):
    depth_like_dims = [dim for dim in data_var.dims if "depth" in dim.lower()]
    if not depth_like_dims:
        return data_var
    return data_var.isel({depth_like_dims[0]: 0})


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


def _prepare_slackwater(input_file: Path):
    output_processed = _processed_output_file(input_file)
    manual_window_active = MANUAL_TIME_START is not None or MANUAL_TIME_STOP is not None
    if output_processed.exists() and not manual_window_active:
        ds_processed = xr.open_dataset(output_processed, decode_times=True)
        if "speed_mps" in ds_processed.data_vars:
            speed_da = ds_processed["speed_mps"]
            time_dim = _find_coord_name(speed_da, "time")
            lat_dim = _find_coord_name(speed_da, "lat")
            lon_dim = _find_coord_name(speed_da, "lon")
            print(f"Reusing processed slackwater from {output_processed}")
            return speed_da, time_dim, lat_dim, lon_dim, output_processed
    elif output_processed.exists() and manual_window_active:
        print("Manual time window is set; recomputing processed output with filtered timestamps.")

    if not input_file.exists():
        raise FileNotFoundError(f"Input currents file not found: {input_file}")

    ds = xr.open_dataset(input_file, decode_times=True)
    u_name, v_name = _pick_current_var_pair(ds)

    u_da = _ensure_surface_component(ds[u_name])
    v_da = _ensure_surface_component(ds[v_name])

    time_dim = _find_coord_name(u_da, "time")
    lat_dim = _find_coord_name(u_da, "lat")
    lon_dim = _find_coord_name(u_da, "lon")

    u_da = u_da.transpose(time_dim, lat_dim, lon_dim)
    v_da = v_da.transpose(time_dim, lat_dim, lon_dim)

    frame_times = u_da[time_dim].values
    frame_times = _apply_manual_time_window(frame_times)
    if frame_times.size == 0:
        raise ValueError("No timesteps remain after applying manual time window.")

    print(f"Using {frame_times.size} timestamps from currents dataset")

    lats = u_da[lat_dim].values
    lons = u_da[lon_dim].values
    speed_values = np.full((frame_times.size, len(lats), len(lons)), np.nan, dtype=np.float32)

    for idx, frame_time in enumerate(frame_times):
        u_now = u_da.sel({time_dim: frame_time}, method="nearest").values
        v_now = v_da.sel({time_dim: frame_time}, method="nearest").values
        speed_now = np.hypot(u_now, v_now)
        speed_values[idx, :, :] = np.where(np.isfinite(speed_now), speed_now, np.nan).astype(np.float32)

    speed_da = xr.DataArray(
        speed_values,
        dims=(time_dim, lat_dim, lon_dim),
        coords={time_dim: frame_times, lat_dim: lats, lon_dim: lons},
        name="speed_mps",
    )
    speed_da.attrs["description"] = "Surface current speed"
    speed_da.attrs["units"] = "m/s"
    speed_da.attrs["source_dataset"] = input_file.name
    speed_da.attrs["contour_levels_mps"] = ",".join(str(v) for v in SPEED_LEVELS_MPS)

    output_processed.parent.mkdir(parents=True, exist_ok=True)
    speed_da.to_dataset(name="speed_mps").to_netcdf(output_processed)
    print(f"Processed slackwater written to {output_processed}")

    return speed_da, time_dim, lat_dim, lon_dim, output_processed


def _processed_output_file(input_file: Path) -> Path:
    return PROCESSED_DIR / f"uk_surface_speed_cycle__{input_file.stem}.nc"


def _build_output_paths(input_file):
    dataset_stem = input_file.stem
    frames_dir = RESULTS_DIR / f"frames__instagram__surface_speed__{dataset_stem}"
    return {
        "gif": RESULTS_DIR / f"uk_surface_speed_instagram__{dataset_stem}.gif",
        "frames_dir": frames_dir,
    }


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


def _write_mp4(frame_paths, mp4_path):
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("imageio not installed; skipping MP4 output. Run: pip install imageio imageio-ffmpeg")
        return

    mp4_path.parent.mkdir(parents=True, exist_ok=True)

    with imageio.get_writer(
        str(mp4_path),
        fps=MP4_FPS,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=MP4_MACRO_BLOCK_SIZE,
        ffmpeg_params=MP4_FFMPEG_PARAMS,
    ) as writer:
        for frame_path in frame_paths:
            frame = np.asarray(Image.open(frame_path).convert("RGB"))
            writer.append_data(frame)


def render_slackwater(speed_da, time_dim, lat_dim, lon_dim, input_file):
    output_paths = _build_output_paths(input_file)
    gif_path = output_paths["gif"]
    frames_dir = output_paths["frames_dir"]

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    boundary_polygons = _load_boundary_polygons(BOUNDARIES_DIR)
    logo = _load_logo()

    lats = speed_da[lat_dim].values
    lons = speed_da[lon_dim].values
    frame_times = speed_da[time_dim].values

    xmin, xmax, ymin, ymax = _resolve_plot_bounds(lons, lats)
    mesh_lons, mesh_lats = np.meshgrid(lons, lats)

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

    fig_width = max((map_width_inches + 1.1), TARGET_WIDTH / 150)
    fig_height = max((map_height_inches + 1.8), TARGET_HEIGHT / 150)

    contour_levels = np.asarray(SPEED_LEVELS_MPS, dtype=np.float64)
    contour_colors = SPEED_CLASS_COLORS[: max(1, len(contour_levels) - 1)]
    speed_cmap = ListedColormap(contour_colors)

    frame_paths = []
    for frame_idx in range(frame_times.size):
        frame_path = frames_dir / f"{frame_idx + 1:04d}.png"
        frame_paths.append(frame_path)

        frame_time = frame_times[frame_idx]
        speed_now = speed_da.isel({time_dim: frame_idx}).values

        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=150)
        fig.patch.set_facecolor("white")

        cf = ax.contourf(
            mesh_lons,
            mesh_lats,
            speed_now,
            levels=contour_levels,
            cmap=speed_cmap,
            extend="max",
            antialiased=False,
        )
        ax.contour(
            mesh_lons,
            mesh_lats,
            speed_now,
            levels=contour_levels,
            colors="black",
            linewidths=0.28,
            alpha=0.8,
        )

        cbar = fig.colorbar(cf, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label("Current speed (m/s)", fontsize=FONT_SIZE)
        cbar.ax.tick_params(labelsize=FONT_SIZE - 1)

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

        fig.suptitle(TITLE, fontsize=TITLE_FONT_SIZE, fontweight="bold", y=0.95)

        legend_box = FancyBboxPatch(
            (0.02, 0.92),
            0.28,
            0.06,
            boxstyle="round,pad=0.003",
            linewidth=0.9,
            edgecolor="black",
            facecolor="white",
            alpha=1.0,
            transform=ax.transAxes,
            zorder=8,
        )
        ax.add_patch(legend_box)

        ax.add_patch(
            Rectangle(
                (0.03, 0.936),
                0.020,
                0.028,
                transform=ax.transAxes,
                facecolor=contour_colors[min(2, len(contour_colors) - 1)],
                edgecolor="black",
                linewidth=0.5,
                zorder=9,
            )
        )

        ax.text(
            0.055,
            0.95,
            "Filled contours: speed",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=FONT_SIZE,
            color="#111111",
            zorder=9,
        )

        timestamp_box = FancyBboxPatch(
            (0.72, 0.92),
            0.26,
            0.06,
            boxstyle="round,pad=0.003",
            linewidth=0.9,
            edgecolor="black",
            facecolor="white",
            alpha=1.0,
            transform=ax.transAxes,
            zorder=8,
        )
        ax.add_patch(timestamp_box)

        stamp = datetime.fromisoformat(np.datetime_as_string(frame_time, unit="s")).strftime("%Y-%m-%d %H:%M")
        ax.text(
            0.85,
            0.95,
            stamp,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=FONT_SIZE,
            fontweight="bold",
            color="#111111",
            zorder=9,
        )

        _add_logo_to_axes(ax, logo, LOGO_SIZE_PX)

        fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.12)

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

    frames = [Image.open(frame).convert("P", palette=Image.ADAPTIVE) for frame in frame_paths]
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_DURATION_MS,
        optimize=False,
    )
    print(f"GIF written to {gif_path}")

    if SAVE_MP4:
        mp4_path = gif_path.with_suffix(".mp4")
        _write_mp4(frame_paths, mp4_path)
        print(f"MP4 written to {mp4_path}")


def main():
    print("\n" + "=" * 60)
    print("Rendering UK surface current speed animation")
    print("=" * 60 + "\n")

    speed_da, time_dim, lat_dim, lon_dim, _ = _prepare_slackwater(INPUT_FILE)
    render_slackwater(speed_da, time_dim, lat_dim, lon_dim, INPUT_FILE)


if __name__ == "__main__":
    main()
