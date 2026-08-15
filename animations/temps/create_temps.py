from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import xarray as xr
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.colors import BoundaryNorm
from scipy.ndimage import gaussian_filter


PROCESSED_DIR = Path("./_processed")
RESULTS_DIR = Path("./_results")
BOUNDARIES_DIR = Path("../../_mapdata/boundaries")
ASSETS_DIR = Path("../../_assets")
LOGO_PATH = ASSETS_DIR / "snround.png"

# ============================================================
# INSTAGRAM CONFIG (edit these first)
# ============================================================
TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
FRAMES_ONLY = False  # Set to False to also generate GIF/MP4
LOGO_SIZE_PX = 120
LOGO_MARGIN_X = 0.02
LOGO_MARGIN_Y = 0.02
MP4_MACRO_BLOCK_SIZE = 1
MP4_FFMPEG_PARAMS = [
    "-vf", "setsar=1",
    "-metadata:s:v:0", "rotate=0",
    "-movflags", "+faststart",
]

# Match the dataset downloaded in get_raw.py.
# MY (reprocessed, 1982-2026) - recommended for climatology animation:
INPUT_FILE = Path("./_raw/cmems_obs-sst_atl_phy_my_l3s_P1D-m.nc")
VARIABLE_NAME = "sea_surface_temperature"
CHUNK_SIZE = 50
SMOOTH_SIGMA = 0.7
FRAME_DURATION_MS = 500
SAVE_MP4 = True   # also write an MP4 alongside the GIF
MP4_FPS = 2       # frames per second for the MP4
AVERAGING_MODE = "weekly"  # "monthly", "weekly", or "biweekly"
# Set to None to use the full date range in the dataset:
START_YEAR = None
END_YEAR = None
FONT_SIZE = 12
TITLE = "The Snorkelology\nBritish Snorkelling Wetsuit Finder"  # Use "\n" for multi-line, e.g. "Line 1\nLine 2"
BOUNDARY_COLOR = "#111111"
BOUNDARY_LINEWIDTH = 0.65
BOUNDARY_ALPHA = 1.0
TITLE_FONT_SIZE = FONT_SIZE + 6

# Temperature class boundaries in degC. This yields 5 classes:
TEMP_BIN_EDGES_C = [7.0, 11.0, 17.0, 22.0]

# Class colors sampled from _images/07-jul.jpeg legend swatches.
# One color per class in ascending order:
# <8, 8-12, 12-17, 17-22, >22
CLASS_COLORS = [
    "#1A57C0",  # deep blue
    "#4D8DB6",  # blue
    "#99BF66",  # green
    "#D69830",  # orange
    "#CE0443",  # magenta-red
]

CLASS_LABELS = [
    "<7°C",
    "7-12°C",
    "10-18°C",
    "16-24°C",
    ">22°C",
]

# Optional descriptive text for each interval (same order as CLASS_LABELS).
INTERVAL_TEXT = [
    "Drysuit",
    "7mm Semidry",
    "5mm Wetsuit/Semidry",
    "3-5mmm Wetsuit",
    "3mm Wetsuit/Shortie",
]

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# Social media formats: (width, height, name)
SOCIAL_FORMATS = [
    (TARGET_WIDTH, TARGET_HEIGHT, "Instagram"),
]


def _nan_gaussian_smooth(arr, sigma):
    if sigma == 0:
        return arr
    valid = np.isfinite(arr)
    filled = np.where(valid, arr, 0.0)
    smooth_vals = gaussian_filter(filled.astype(np.float64), sigma=sigma)
    smooth_mask = gaussian_filter(valid.astype(np.float64), sigma=sigma)
    with np.errstate(invalid="ignore"):
        return np.where(smooth_mask > 0, smooth_vals / smooth_mask, np.nan)


def _year_tag():
    start = str(START_YEAR) if START_YEAR is not None else "start"
    end = str(END_YEAR) if END_YEAR is not None else "end"
    return f"{start}-{end}"


def _build_output_paths(input_file, format_name):
    dataset_stem = input_file.stem
    mode_tag = AVERAGING_MODE.lower()
    year_tag = _year_tag()
    frames_dir = RESULTS_DIR / f"frames__{format_name}__{mode_tag}__{year_tag}__{dataset_stem}"
    return {
        "gif": RESULTS_DIR / f"sst_{format_name}_{mode_tag}_contours__{year_tag}__{dataset_stem}.gif",
        "frames_dir": frames_dir,
    }


def _month_name_from_day_of_year(day_of_year):
    base_date = datetime(2001, 1, 1) + timedelta(days=int(day_of_year) - 1)
    return MONTH_NAMES[base_date.month - 1]


def _find_spatial_dims(data_var):
    lat_dim = next(dim for dim in data_var.dims if "lat" in dim.lower())
    lon_dim = next(dim for dim in data_var.dims if "lon" in dim.lower())
    return lat_dim, lon_dim


def _build_period_index(times):
    mode = AVERAGING_MODE.lower()
    if mode == "monthly":
        labels = MONTH_NAMES
        month_labels = MONTH_NAMES
        return (times.dt.month.values - 1).astype(np.int64), labels, month_labels, "month"

    if mode == "weekly":
        day_of_year = times.dt.dayofyear.values.astype(np.int64)
        period_index = ((day_of_year - 1) // 7).astype(np.int64)
        labels = [f"Week {i:02d}" for i in range(1, 54)]
        month_labels = [_month_name_from_day_of_year(min(365, (i * 7) + 4)) for i in range(53)]
        return period_index, labels, month_labels, "week"

    if mode == "biweekly":
        day_of_year = times.dt.dayofyear.values.astype(np.int64)
        period_index = ((day_of_year - 1) // 14).astype(np.int64)
        labels = [f"2-Week {i:02d}" for i in range(1, 28)]
        month_labels = [_month_name_from_day_of_year(min(365, (i * 14) + 8)) for i in range(27)]
        return period_index, labels, month_labels, "biweek"

    raise ValueError("AVERAGING_MODE must be one of: monthly, weekly, biweekly")


def compute_period_climatology(input_file, var_name, chunk_size, smooth_sigma=0):
    ds = xr.open_dataset(input_file, decode_times=True)
    data_var = ds[var_name]
    if START_YEAR is not None or END_YEAR is not None:
        time_start = f"{START_YEAR}-01-01" if START_YEAR is not None else None
        time_end = f"{END_YEAR}-12-31" if END_YEAR is not None else None
        data_var = data_var.sel(time=slice(time_start, time_end))
    lat_dim, lon_dim = _find_spatial_dims(data_var)
    lats = ds.coords[lat_dim].values
    lons = ds.coords[lon_dim].values

    period_index, period_labels, period_month_labels, period_kind = _build_period_index(data_var["time"])
    period_count = len(period_labels)
    spatial_shape = data_var.shape[1:]
    time_dim_size = data_var.sizes["time"]

    period_sum = np.zeros((period_count, *spatial_shape), dtype=np.float64)
    period_count_valid = np.zeros((period_count, *spatial_shape), dtype=np.int64)

    print(f"Computing {AVERAGING_MODE} climatology from {input_file.name}...")
    for index in range(0, time_dim_size, chunk_size):
        chunk = data_var.isel(time=slice(index, index + chunk_size)).load().values
        chunk_periods = period_index[index:index + chunk_size]
        valid = np.isfinite(chunk)
        chunk_filled = np.where(valid, chunk, 0.0)

        for period_id in range(period_count):
            mask = chunk_periods == period_id
            if mask.any():
                period_sum[period_id] += chunk_filled[mask].sum(axis=0)
                period_count_valid[period_id] += valid[mask].sum(axis=0)

        print(f"  Processed time steps {index} to {min(index + chunk_size, time_dim_size)}")

    period_mean = np.divide(
        period_sum,
        period_count_valid,
        out=np.full_like(period_sum, np.nan),
        where=period_count_valid != 0,
    ) - 273.15

    if smooth_sigma:
        print(f"Applying Gaussian smoothing (sigma={smooth_sigma})...")
        for period_id in range(period_count):
            period_mean[period_id] = _nan_gaussian_smooth(period_mean[period_id], smooth_sigma)

    climatology = xr.DataArray(
        period_mean,
        dims=("period", lat_dim, lon_dim),
        coords={
            "period": np.arange(1, period_count + 1),
            "period_label": ("period", period_labels),
            "period_month_label": ("period", period_month_labels),
            lat_dim: lats,
            lon_dim: lons,
        },
        name=f"{var_name}_{AVERAGING_MODE}_climatology_celsius",
        attrs={
            "units": "degC",
            "source_dataset": input_file.name,
            "source_variable": var_name,
            "averaging_mode": AVERAGING_MODE,
            "period_kind": period_kind,
            "description": f"{AVERAGING_MODE.capitalize()} SST climatology in Celsius",
        },
    )
    return climatology, lat_dim, lon_dim, period_labels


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
                # Ensure closed rings for robust filled polygon rendering.
                if not np.allclose(polygon[0], polygon[-1]):
                    polygon = np.vstack([polygon, polygon[0]])
                polygons.append(polygon)
    print(f"Loaded {len(polygons)} boundary polygons from {boundaries_dir}")
    return polygons


def _load_logo():
    """Load and return the snorkelology logo, or None if not found."""
    if not LOGO_PATH.exists():
        print(f"Logo not found at {LOGO_PATH}; skipping overlay.")
        return None
    try:
        logo = Image.open(LOGO_PATH)
        return logo.convert("RGBA")
    except Exception as e:
        print(f"Failed to load logo: {e}")
        return None


def _add_logo_to_axes(ax, logo_pil, logo_size_px):
    """Add logo overlay to plot axes at bottom-left corner."""
    if logo_pil is None:
        return
    
    # Logo will be added as an inset using OffsetBox
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    
    # Resize logo
    logo_resized = logo_pil.copy()
    logo_resized.thumbnail((logo_size_px, logo_size_px), Image.Resampling.LANCZOS)
    logo_array = np.array(logo_resized)
    
    # Create offset image
    imagebox = OffsetImage(logo_array, zoom=1, alpha=1.0)
    
    # Position at lower-left of the plot area with explicit margins.
    ab = AnnotationBbox(
        imagebox,
        (LOGO_MARGIN_X, LOGO_MARGIN_Y),
        xycoords="axes fraction",
        frameon=False,
        box_alignment=(0, 0),
        pad=0.0,
    )
    ax.add_artist(ab)


def render_social_animation(climatology, lat_dim, lon_dim, period_labels, period_month_labels, 
                            gif_path, frames_dir, target_width, target_height, format_name):
    """Render animation optimized for social media with logo overlay and repositioned citation."""
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    boundary_polygons = _load_boundary_polygons(BOUNDARIES_DIR)
    logo = _load_logo()

    lats = climatology[lat_dim].values
    lons = climatology[lon_dim].values
    xmin, xmax = float(np.min(lons)), float(np.max(lons))
    ymin, ymax = float(np.min(lats)), float(np.max(lats))
    mesh_lons, mesh_lats = np.meshgrid(lons, lats)
    bin_edges = np.asarray(TEMP_BIN_EDGES_C, dtype=np.float64)
    class_count = len(bin_edges) + 1
    if len(CLASS_COLORS) != class_count:
        raise ValueError(f"CLASS_COLORS must contain {class_count} colors for the current TEMP_BIN_EDGES_C.")
    if len(CLASS_LABELS) != class_count:
        raise ValueError(f"CLASS_LABELS must contain {class_count} labels for the current TEMP_BIN_EDGES_C.")
    if len(INTERVAL_TEXT) != class_count:
        raise ValueError(f"INTERVAL_TEXT must contain {class_count} entries for the current TEMP_BIN_EDGES_C.")
    cmap = ListedColormap(CLASS_COLORS, name="sst_classes")
    norm = BoundaryNorm(bin_edges, cmap.N, extend="both")
    mean_lat = float(np.nanmean(lats))
    geo_aspect = 1.0 / np.cos(np.deg2rad(mean_lat))
    
    # Calculate map dimensions to fit in target while maintaining aspect ratio
    map_aspect = (xmax - xmin) / ((ymax - ymin) * geo_aspect)
    target_aspect = target_width / target_height
    
    if map_aspect > target_aspect:
        # Map is wider relative to height - limit by width
        map_width_inches = target_width / 150  # DPI 150
        map_height_inches = map_width_inches / map_aspect
    else:
        # Map is taller relative to width - limit by height
        map_height_inches = target_height / 150  # DPI 150
        map_width_inches = map_height_inches * map_aspect
    
    # Add padding for legend, title, and citation
    padding_top = 1.0  # For title
    padding_bottom = 0.8  # For citation below map
    padding_left = 0.8  # For legend
    padding_right = 0.3
    
    fig_width = max((map_width_inches + padding_left + padding_right), target_width / 150)
    fig_height = max((map_height_inches + padding_top + padding_bottom), target_height / 150)
    
    frame_paths = []

    for period_index, period_label in enumerate(period_labels, start=1):
        frame_name = str(period_label).lower().replace(" ", "_").replace("-", "")
        frame_path = frames_dir / f"{period_index:02d}_{frame_name}.png"
        frame_paths.append(frame_path)
        period_values = climatology.sel(period=period_index).values

        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=150)
        fig.patch.set_facecolor("white")
        
        if TITLE:
            fig.suptitle(TITLE, fontsize=TITLE_FONT_SIZE, fontweight="bold", y=0.95)
        
        # Plot map
        filled = ax.contourf(
            mesh_lons,
            mesh_lats,
            period_values,
            levels=bin_edges,
            cmap=cmap,
            norm=norm,
            extend="both",
        )
        ax.contour(
            mesh_lons,
            mesh_lats,
            period_values,
            levels=bin_edges,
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
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect(geo_aspect)
        ax.set_facecolor("#f4f1ea")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)

        # Legend box at top-left
        legend_x = 0.02
        legend_y_top = 0.98
        line_h = 0.028
        header_h = 0.0
        legend_h = class_count * line_h + 0.010
        legend_w = 0.5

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

        for class_idx in range(class_count):
            y = legend_y_top - header_h - (class_idx + 0.6) * line_h
            swatch = Rectangle(
                (legend_x + 0.012, y - 0.012),
                0.022,
                0.022,
                transform=ax.transAxes,
                facecolor=CLASS_COLORS[class_idx],
                edgecolor="black",
                linewidth=0.5,
                zorder=9,
            )
            ax.add_patch(swatch)
            ax.text(
                legend_x + 0.040,
                y,
                f"{CLASS_LABELS[class_idx]}: {INTERVAL_TEXT[class_idx]}",
                transform=ax.transAxes,
                ha="left",
                va="center",
                fontsize=FONT_SIZE,
                color="#111111",
                zorder=9,
            )

        # Month box at top-right
        month_label = str(period_month_labels[period_index - 1])
        month_box_x = 0.98
        month_box_y_top = 0.98
        month_box_w = 0.22
        month_box_h = 0.045

        month_box = FancyBboxPatch(
            (month_box_x - month_box_w, month_box_y_top - month_box_h),
            month_box_w,
            month_box_h,
            boxstyle="round,pad=0.003",
            linewidth=0.9,
            edgecolor="black",
            facecolor="white",
            alpha=1.0,
            transform=ax.transAxes,
            zorder=8,
        )
        ax.add_patch(month_box)

        ax.text(
            month_box_x - month_box_w / 2,
            month_box_y_top - 0.0225,
            month_label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=FONT_SIZE + 1,
            fontweight="bold",
            color="#111111",
            zorder=9,
        )

        # Add logo to the plot's bottom-left corner
        _add_logo_to_axes(ax, logo, LOGO_SIZE_PX)
        
        # Use subplots_adjust instead of tight_layout to avoid clipping
        fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.15)

        # Citation text immediately below plot bottom border, left-aligned with plot
        pos = ax.get_position()
        citation_text = "https://doi.org/10.48670/moi-00311"
        fig.text(
            pos.x0,
            pos.y0 - 0.012,
            citation_text,
            ha="left",
            va="top",
            fontsize=FONT_SIZE - 1,
            color="#000000",
        )

        fig.savefig(frame_path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)
        
        # Resize/pad to exact target dimensions
        frame_pil = Image.open(frame_path).convert("RGB")
        final_frame = Image.new("RGB", (target_width, target_height), color="white")
        
        # Center the frame
        offset_x = (target_width - frame_pil.width) // 2
        offset_y = (target_height - frame_pil.height) // 2
        final_frame.paste(frame_pil, (offset_x, offset_y))
        
        final_frame.save(frame_path)

    if not FRAMES_ONLY:
        # Create GIF
        frames = [Image.open(frame).convert("P", palette=Image.ADAPTIVE) for frame in frame_paths]
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=FRAME_DURATION_MS,
            loop=0,
            optimize=False,
        )
        print(f"{format_name.upper()} GIF written to {gif_path}")

        if SAVE_MP4:
            _write_mp4(frame_paths, gif_path.with_suffix(".mp4"), target_width, target_height)
    else:
        print(f"{format_name.upper()} frames generated in {frames_dir} (GIF/MP4 generation skipped)")


def _write_mp4(frame_paths, mp4_path, target_width, target_height):
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("imageio not installed; skipping MP4 output. Run: pip install imageio imageio-ffmpeg")
        return
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    
    # H.264 requires even dimensions
    new_w = target_width if target_width % 2 == 0 else target_width + 1
    new_h = target_height if target_height % 2 == 0 else target_height + 1
    
    with imageio.get_writer(
        str(mp4_path), 
        fps=MP4_FPS, 
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=MP4_MACRO_BLOCK_SIZE,
        ffmpeg_params=MP4_FFMPEG_PARAMS,
    ) as writer:
        for frame_path in frame_paths:
            frame_pil = Image.open(frame_path).convert("RGB")
            # Pad to even dimensions if necessary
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


def main():
    print(f"\n{'='*60}")
    print(f"FRAMES_ONLY mode: {FRAMES_ONLY}")
    print(f"{'='*60}\n")
    
    climatology, lat_dim, lon_dim, period_labels = compute_period_climatology(
        INPUT_FILE,
        VARIABLE_NAME,
        CHUNK_SIZE,
        SMOOTH_SIGMA,
    )
    period_month_labels = climatology.coords["period_month_label"].values
    
    # Generate animations for each social media format
    for width, height, format_name in SOCIAL_FORMATS:
        print(f"\n{'='*60}")
        print(f"Generating {format_name.upper()} format ({width}x{height})")
        print(f"{'='*60}")
        
        output_paths = _build_output_paths(INPUT_FILE, format_name)
        render_social_animation(
            climatology,
            lat_dim,
            lon_dim,
            period_labels,
            period_month_labels,
            output_paths["gif"],
            output_paths["frames_dir"],
            width,
            height,
            format_name,
        )


if __name__ == "__main__":
    main()
