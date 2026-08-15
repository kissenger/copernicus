from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

import create_sst_history_linear_coastal as linear_static
import create_sst_history_radial_coastal as coastal
import create_sst_history_radial_coastal_animated as radial_anim

OUTPUT_MP4 = coastal.RESULTS_DIR / "uk_sst_linear_yearly_comparison_coastal_animated.mp4"
FIGSIZE = (6.75, 12.0)  # 9:16 at 160 dpi -> 1080x1920
DPI = 160
PLOT_AXES_RECT = [0.10, 0.25, 0.84, 0.52]
TITLE_Y = 0.92
SUBTITLE_Y = 0.875
FOOTER_Y = 0.15
TITLE = "UK Coastal Surface Sea Temperature"
SUBTITLE = "Linear monthly comparison by year"
SOURCE_FOOTER_Y = 0.055
SOURCE_REFERENCE = (
    "Source datasets: CMEMS SST L3S MY (doi: 10.48670/moi-00311) | "
    "NRT (doi: 10.48670/moi-00310)"
)


def _capture_frame_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    frame_rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(height, width, 4)
    return frame_rgba[:, :, :3].copy()


def _yearly_monthly_table(monthly_series) -> pd.DataFrame:
    return linear_static._yearly_monthly_table(monthly_series)


def _render_animation_frames(monthly_series, progress: coastal.ProgressMonitor) -> list[np.ndarray]:
    table = _yearly_monthly_table(monthly_series)
    years = table.columns.to_list()
    current_year = int(years[-1])

    time_values = pd.to_datetime(monthly_series["time"].values)
    values = np.asarray(monthly_series.values, dtype=np.float64)
    month_numbers = time_values.month.to_numpy(dtype=np.int32)
    year_numbers = time_values.year.to_numpy(dtype=np.int32)

    month_positions = np.arange(1, 13, dtype=np.int32)
    month_labels = [pd.Timestamp(2001, month, 1).strftime("%b") for month in month_positions]
    y_min = float(np.floor(np.nanmin(values) - 0.5))
    y_max = float(np.ceil(np.nanmax(values) + 0.5))
    segment_count = len(values) - 1

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    ax = fig.add_axes(PLOT_AXES_RECT)
    fig.patch.set_facecolor("#f6f3eb")
    ax.set_facecolor("#fcfaf4")
    ax.set_xlim(1, 12)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(month_positions)
    ax.set_xticklabels(month_labels, fontsize=13, color="#425466")
    ax.tick_params(axis="y", labelsize=11, colors="#5f6f7f")
    ax.tick_params(axis="x", pad=9)
    ax.grid(axis="y", color="#c5ced6", alpha=0.45, linewidth=0.9)
    ax.grid(axis="x", color="#d8dfe5", alpha=0.22, linewidth=0.6)
    for spine_name in ["top", "right"]:
        ax.spines[spine_name].set_visible(False)
    ax.spines["left"].set_color("#cad3db")
    ax.spines["bottom"].set_color("#cad3db")
    ax.set_ylabel("SST (degC)", fontsize=12, color="#425466")
    fig.text(
        0.5,
        TITLE_Y,
        TITLE,
        ha="center",
        va="center",
        fontsize=24,
        fontweight="bold",
        color="#243648",
    )
    fig.text(
        0.5,
        SUBTITLE_Y,
        SUBTITLE,
        ha="center",
        va="center",
        fontsize=12,
        color="#5f6f7f",
    )
    fig.text(
        0.5,
        FOOTER_Y,
        "Latest 12 months in red. Earlier history fades from deep blue to lighter blue as it ages.",
        ha="center",
        va="center",
        fontsize=11,
        color="#5f6f7f",
    )
    fig.text(
        0.5,
        SOURCE_FOOTER_Y,
        SOURCE_REFERENCE,
        ha="center",
        va="center",
        fontsize=8.8,
        color="#7a8794",
    )
    year_text = ax.text(
        0.97,
        0.95,
        str(year_numbers[0]),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=26,
        fontweight="bold",
        color="#32485f",
        alpha=0.6,
    )

    frame_indices = list(range(segment_count)) + ([segment_count - 1] * radial_anim.FINAL_HOLD_FRAMES)
    total_frames = len(frame_indices)
    frames: list[np.ndarray] = []

    for frame_number, current_end_idx in enumerate(frame_indices, start=1):
        for line in list(ax.lines):
            line.remove()
        for collection in list(ax.collections):
            collection.remove()

        for segment_idx in range(current_end_idx + 1):
            segment_year = year_numbers[segment_idx]
            next_year = year_numbers[segment_idx + 1]
            if segment_year != next_year:
                continue

            segment_color, linewidth = radial_anim._segment_color(
                segment_idx,
                current_end_idx,
                coastal.HIGHLIGHT_RECENT_MONTHS,
            )
            segment_age = current_end_idx - segment_idx

            if segment_age < coastal.HIGHLIGHT_RECENT_MONTHS:
                glow_color = segment_color.copy()
                glow_color[3] = min(0.28, max(0.16, float(segment_color[3]) * 0.32))
                ax.plot(
                    month_numbers[segment_idx:segment_idx + 2],
                    values[segment_idx:segment_idx + 2],
                    color=glow_color,
                    linewidth=linewidth + 3.2,
                    solid_capstyle="round",
                    zorder=4,
                )

            ax.plot(
                month_numbers[segment_idx:segment_idx + 2],
                values[segment_idx:segment_idx + 2],
                color=segment_color,
                linewidth=linewidth,
                solid_capstyle="round",
                zorder=3 if linewidth < 2.0 else 6,
            )

        latest_point_idx = current_end_idx + 1
        latest_color, _ = radial_anim._segment_color(
            max(0, current_end_idx),
            current_end_idx,
            coastal.HIGHLIGHT_RECENT_MONTHS,
        )
        ax.scatter(
            [month_numbers[latest_point_idx]],
            [values[latest_point_idx]],
            color=latest_color,
            edgecolors="white",
            linewidths=0.8,
            s=60,
            zorder=7,
        )
        year_text.set_text(str(year_numbers[latest_point_idx]))

        frames.append(_capture_frame_rgb(fig))
        if frame_number == 1 or frame_number == total_frames or frame_number % 60 == 0:
            progress.step(f"Rendered animation frame {frame_number}/{total_frames}")

    plt.close(fig)
    return frames


def main() -> None:
    progress = coastal.ProgressMonitor(total_steps=13, label="SST Coastal Linear Animation")
    monthly_continuous, source_diagnostics, output_paths, cache_hit = linear_static._load_or_build_processed_series(progress)
    progress.step("Prepared monthly coastal SST series for linear animation")

    frames = _render_animation_frames(monthly_continuous, progress)
    progress.step("Finished rendering animation frames")

    radial_anim._write_mp4(frames, OUTPUT_MP4)
    progress.step("Wrote animated linear coastal MP4")

    print("\nOutputs:")
    print(f"  Animated MP4: {OUTPUT_MP4}")
    print(f"  Monthly series: {output_paths['monthly']}")
    if not cache_hit:
        print(f"  Coastal selection plot: {output_paths['selected_cells_plot']}")

    first_nrt = source_diagnostics.get("first_nrt_month_used")
    if first_nrt is None:
        print("  Dataset switch point: NRT not used in stitched series (MY covers full range)")
    else:
        print(f"  Dataset switch point: first NRT month used = {first_nrt}")


if __name__ == "__main__":
    main()