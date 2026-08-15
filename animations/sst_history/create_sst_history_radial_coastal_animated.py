from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

import create_sst_history_radial_coastal as coastal

FPS = 12
ANIMATION_DURATION_SECONDS = 20
FINAL_RANK_SETTLE_SECONDS = 1.5
RED_TO_BLUE_TRANSITION_SEGMENTS = 5
FIGURE_WIDTH_IN = 7.2
FIGURE_HEIGHT_IN = 12.8
PLOT_AXES_RECT = [0.08, 0.36, 0.84, 0.50]
RANKING_AXES_RECT = [0.5, 0.06, 0.42, 0.24]
TITLE_Y = 0.92
SUBTITLE_Y = 0.875
FOOTER_Y = 0.15
LOGO_ANCHOR = (0.07, 0.06)
LOGO_SIZE = 0.24
SOURCE_FOOTER_Y = 0.035
SOURCE_REFERENCE = (
    "Source datasets: CMEMS SST L3S MY (doi: 10.48670/moi-00311) | "
    "NRT (doi: 10.48670/moi-00310)"
)
MP4_MACRO_BLOCK_SIZE = 1
MP4_FFMPEG_PARAMS = [
    "-vf", "setsar=1",
    "-metadata:s:v:0", "rotate=0",
    "-movflags", "+faststart",
]
OUTER_RING_LINEWIDTH = 1.0
RANK_SLOT_Y = [0.69, 0.55, 0.41, 0.27, 0.16]
RANK_PANEL_X = 0.0
RANK_PANEL_Y = 0.06
RANK_PANEL_W = 1.0
RANK_PANEL_H = 0.88
RANK_CARD_EXIT_Y = 0.04
OUTPUT_MP4 = coastal.RESULTS_DIR / "uk_sst_radial_continuous_timeline_coastal_animated.mp4"


def _build_frame_indices(segment_count: int) -> list[int]:
    total_frames = max(2, int(FPS * ANIMATION_DURATION_SECONDS))
    settle_frames = max(0, int(FPS * FINAL_RANK_SETTLE_SECONDS))
    indices = np.rint(np.linspace(-1, segment_count - 1, total_frames)).astype(np.int32).tolist()
    if settle_frames > 0:
        indices.extend([segment_count - 1] * settle_frames)
    return indices


def _add_logo_bottom_left(fig: plt.Figure) -> None:
    logo_path = coastal.BASE_DIR / "_assets" / "snround.png"
    if not logo_path.exists():
        return
    try:
        logo_img = plt.imread(str(logo_path))
    except Exception:
        return

    logo_ax = fig.add_axes([LOGO_ANCHOR[0], LOGO_ANCHOR[1], LOGO_SIZE, LOGO_SIZE], zorder=20)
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
        coastal.BOUNDARIES_DIR / "Great Britain" / "gb.shp",
        coastal.BOUNDARIES_DIR / "Ireland" / "ie.shp",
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

    # Keep a very subtle grain so the gradient is not completely flat.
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

    # Draw faint real-world outlines for Britain and Ireland from shapefiles
    # using geographic coordinates so aspect is natural (cropping is acceptable).
    lon_min, lon_max = -12.0, 4.0
    lat_min, lat_max = 49.0, 61.5
    map_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=1)
    map_ax.set_facecolor((0.0, 0.0, 0.0, 0.0))

    # Preserve realistic lon/lat proportions while filling frame height.
    lat_span = lat_max - lat_min
    mean_lat = 0.5 * (lat_min + lat_max)
    lon_lat_aspect = 1.0 / np.cos(np.deg2rad(mean_lat))
    frame_ratio = FIGURE_WIDTH_IN / FIGURE_HEIGHT_IN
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


def _segment_color(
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
    if transition_age < RED_TO_BLUE_TRANSITION_SEGMENTS:
        transition_t = (transition_age + 1) / (RED_TO_BLUE_TRANSITION_SEGMENTS + 1)
        blend_color = red_start + (blue_deep - red_start) * transition_t
        linewidth = 2.0 - 0.7 * transition_t
        return blend_color, linewidth

    historical_age = segment_age - highlight_recent_months - RED_TO_BLUE_TRANSITION_SEGMENTS
    max_historical_age = max(1, current_end_idx - highlight_recent_months - RED_TO_BLUE_TRANSITION_SEGMENTS)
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
                "target_y": RANK_SLOT_Y[rank_idx - 1],
                "alpha": 0.0,
                "target_alpha": 1.0,
                "rank": rank_idx,
                "temp_c": temp_c,
            }
        else:
            rank_state[year]["target_y"] = RANK_SLOT_Y[rank_idx - 1]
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
        if state["rank"] is None and float(state["y"]) < RANK_CARD_EXIT_Y:
            del rank_state[year]


def _draw_rank_panel(
    rank_ax: plt.Axes,
    rank_state: dict[int, dict[str, float | int | None]],
) -> None:
    rank_ax.cla()
    rank_ax.set_ylim(0.0, 1.0)
    rank_ax.axis("off")

    panel_x = RANK_PANEL_X
    panel_w = RANK_PANEL_W
    panel_h = RANK_PANEL_H

    panel_y = RANK_PANEL_Y

    panel = FancyBboxPatch(
        (panel_x, panel_y),
        panel_w,
        panel_h,
        boxstyle="round,pad=0.010,rounding_size=0.040",
        facecolor=(1.0, 0.99, 0.96, 0.30),
        edgecolor="#000000",
        linewidth=OUTER_RING_LINEWIDTH,
        zorder=12,
        joinstyle="round",
        capstyle="round",
        antialiased=True,
        clip_on=False,
    )
    rank_ax.add_patch(panel)

    rank_ax.text(
        0.5,
        panel_y + panel_h - 0.06,
        "Warmest July Years",
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        color="#3a2f25",
        zorder=20,
    )

    for idx, y in enumerate(RANK_SLOT_Y, start=1):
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
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=MP4_MACRO_BLOCK_SIZE,
        ffmpeg_params=MP4_FFMPEG_PARAMS,
    ) as writer:
        for frame in frames:
            if frame.shape[1] != even_width or frame.shape[0] != even_height:
                padded = np.full((even_height, even_width, 3), 255, dtype=np.uint8)
                padded[: frame.shape[0], : frame.shape[1], :] = frame
                writer.append_data(padded)
            else:
                writer.append_data(frame)


def _build_processed_series(output_paths: dict[str, Path], progress: coastal.ProgressMonitor):
    my_file = coastal._find_latest_raw(coastal.MY_DATASET_ID)
    nrt_file = coastal._find_latest_raw(coastal.NRT_DATASET_ID)
    progress.step("Located latest MY and NRT raw NetCDF files")

    print(f"Using MY history file: {my_file}")
    print(f"Using NRT overlap file: {nrt_file}")

    ds_my = coastal.xr.open_dataset(my_file, decode_times=True)
    ds_nrt = coastal.xr.open_dataset(nrt_file, decode_times=True)
    progress.step("Opened MY and NRT datasets")

    my_var = coastal._to_celsius(ds_my[coastal.VARIABLE_NAME])
    nrt_var = coastal._to_celsius(ds_nrt[coastal.VARIABLE_NAME])
    progress.step("Prepared SST variables")

    polygons = coastal._load_boundary_polygons(coastal.BOUNDARIES_DIR)
    progress.step("Loaded coastline polygons")

    my_coastal_mask = coastal._build_coastal_selection_mask(my_var, polygons)
    nrt_coastal_mask = coastal._build_coastal_selection_mask(nrt_var, polygons)
    progress.step("Built coastal selection masks")

    coastal._plot_selected_cells(my_coastal_mask, nrt_coastal_mask, output_paths["selected_cells_plot"])
    progress.step("Rendered coastal selected-cells map")

    my_series, my_mask_meta = coastal._uk_area_mean_series(my_var, my_coastal_mask)
    nrt_series, nrt_mask_meta = coastal._uk_area_mean_series(nrt_var, nrt_coastal_mask)
    progress.step("Computed coastal area-mean time series")

    my_monthly = coastal._to_monthly_mean(my_series)
    nrt_monthly = coastal._to_monthly_mean(nrt_series)
    monthly_continuous, bias_c, overlap_count, source_diagnostics = coastal._stitch_continuous_monthly_series(
        my_monthly,
        nrt_monthly,
    )
    progress.step("Built stitched monthly MY+NRT series")

    climatology = coastal._monthly_climatology(monthly_continuous)
    years, annual_means = coastal._annual_means(monthly_continuous)
    progress.step("Calculated climatology and annual means")

    monthly_continuous.to_netcdf(output_paths["monthly"])
    climatology.to_netcdf(output_paths["climatology"])

    pd.DataFrame({
        "year": years,
        "annual_mean_degC": annual_means,
    }).to_csv(output_paths["annual"], index=False)

    source_diagnostics["coastal_distance_cells"] = int(coastal.COASTAL_DISTANCE_CELLS)
    source_diagnostics["my_selected_cell_count"] = int(my_mask_meta["selected_cell_count"])
    source_diagnostics["nrt_selected_cell_count"] = int(nrt_mask_meta["selected_cell_count"])
    source_diagnostics["my_selected_weight_sum"] = float(my_mask_meta["selected_weight_sum"])
    source_diagnostics["nrt_selected_weight_sum"] = float(nrt_mask_meta["selected_weight_sum"])
    pd.DataFrame([source_diagnostics]).to_csv(output_paths["diagnostics_csv"], index=False)
    output_paths["diagnostics_txt"].write_text(coastal.json.dumps(source_diagnostics, indent=2), encoding="utf-8")
    progress.step("Wrote processed outputs and diagnostics")

    return monthly_continuous, bias_c, overlap_count, source_diagnostics


def _load_or_build_processed_series(progress: coastal.ProgressMonitor):
    coastal.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    coastal.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_paths = coastal._processed_output_paths()
    cache_available = coastal._processed_cache_available(output_paths)
    progress.step("Checked output folders and processed-data cache")

    if cache_available:
        monthly_continuous, bias_c, overlap_count, source_diagnostics = coastal._load_cached_processed_outputs(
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


def _render_animation_frames(monthly_series, progress: coastal.ProgressMonitor) -> list[np.ndarray]:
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

    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), dpi=160)
    _add_cinematic_ocean_background(fig)
    ax = fig.add_axes(PLOT_AXES_RECT, projection="polar")
    rank_ax = fig.add_axes(RANKING_AXES_RECT, zorder=8)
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
    ax.spines["polar"].set_linewidth(OUTER_RING_LINEWIDTH)
    fig.text(
        0.5,
        TITLE_Y,
        "Coastal Sea Surface Temperature\nTrend around Britain and Ireland",
        ha="center",
        va="center",
        fontsize=24,
        fontweight="bold",
        color="#3c3128",
    )
    fig.text(
        0.5,
        SOURCE_FOOTER_Y,
        SOURCE_REFERENCE,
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

    _add_logo_bottom_left(fig)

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
            segment_color, linewidth = _segment_color(
                segment_idx,
                current_end_idx,
                coastal.HIGHLIGHT_RECENT_MONTHS,
            )
            if segment_age < coastal.HIGHLIGHT_RECENT_MONTHS:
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
        latest_color, _ = _segment_color(
            max(0, current_end_idx),
            current_end_idx,
            coastal.HIGHLIGHT_RECENT_MONTHS,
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


def main() -> None:
    progress = coastal.ProgressMonitor(total_steps=17, label="SST Coastal Radial Animation")
    monthly_continuous, bias_c, overlap_count, source_diagnostics, output_paths, cache_hit = _load_or_build_processed_series(progress)

    progress.step("Computed annual summaries for animated plot")

    frames = _render_animation_frames(monthly_continuous, progress)
    progress.step("Finished rendering animation frames")

    _write_mp4(frames, OUTPUT_MP4)
    progress.step("Wrote animated coastal radial MP4")

    print("\nOutputs:")
    print(f"  Animated MP4: {OUTPUT_MP4}")
    print(f"  Monthly series: {output_paths['monthly']}")
    print(f"  Source diagnostics TXT: {output_paths['diagnostics_txt']}")
    if not cache_hit:
        print(f"  Coastal selection plot: {output_paths['selected_cells_plot']}")

    first_nrt = source_diagnostics.get("first_nrt_month_used")
    if first_nrt is None:
        print("  Dataset switch point: NRT not used in stitched series (MY covers full range)")
    else:
        print(f"  Dataset switch point: first NRT month used = {first_nrt}")


if __name__ == "__main__":
    main()