from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt


SERVER_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SERVER_DIR.parents[2]
PROCESSED_FILE = SERVER_DIR / "uk_sst_monthly_continuous_series__degc.nc"
OUTPUT_PNG = SERVER_DIR / "uk_sst_radial_static_server.png"
LOGO_CANDIDATES = [
    SERVER_DIR / "_assets" / "snround.png",
    WORKSPACE_ROOT / "_assets" / "snround.png",
]

FIGURE_SIZE = (13.6, 7.65)
PLOT_AXES_RECT = [0.10, 0.12, 0.66, 0.68]
TITLE_Y = 0.93
SOURCE_Y = 0.008
SOURCE_REFERENCE = (
    "Source datasets: IFREMER ATL SST L4 REP (doi: 10.48670/moi-00153) | "
    "NRT (doi: 10.48670/moi-00152)"
)


def _add_logo(fig: plt.Figure) -> None:
    logo_path = next((path for path in LOGO_CANDIDATES if path.exists()), None)
    if logo_path is None:
        searched = ", ".join(str(path) for path in LOGO_CANDIDATES)
        print(f"Logo not rendered: no logo file found. Searched: {searched}")
        return

    try:
        logo_img = plt.imread(str(logo_path))
    except Exception as exc:
        print(f"Logo not rendered: failed to read {logo_path} ({exc})")
        return

    logo_w = 0.1625
    logo_h = 0.1625
    # Shift left while staying inside the existing tight-content envelope.
    logo_left_x = 0.16
    logo_ax = fig.add_axes([logo_left_x, 0.03, logo_w, logo_h], zorder=10)
    logo_ax.imshow(logo_img)
    logo_ax.axis("off")


def _segment_color(segment_idx: int, current_end_idx: int, highlight_recent_months: int) -> tuple[np.ndarray, float]:
    blue_deep = np.array([0.08, 0.35, 0.78, 0.95], dtype=np.float64)
    blue_faded = np.array([0.72, 0.86, 0.97, 0.18], dtype=np.float64)
    red_start = np.array([0.92, 0.42, 0.48, 0.72], dtype=np.float64)
    red_end = np.array([0.84, 0.10, 0.14, 1.00], dtype=np.float64)
    segment_age = current_end_idx - segment_idx
    recent_span = max(1, highlight_recent_months - 1)

    if segment_age < highlight_recent_months:
        red_t = 1.0 - (segment_age / recent_span)
        return red_start + (red_end - red_start) * red_t, 2.0

    transition_age = segment_age - highlight_recent_months
    if transition_age < 5:
        transition_t = (transition_age + 1) / 6.0
        blend = red_start + (blue_deep - red_start) * transition_t
        return blend, 2.0 - 0.7 * transition_t

    historical_age = segment_age - highlight_recent_months - 5
    max_historical_age = max(1, current_end_idx - highlight_recent_months - 5)
    blue_t = historical_age / max_historical_age
    return blue_deep + (blue_faded - blue_deep) * blue_t, 1.3


def main() -> None:
    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(f"Processed file not found: {PROCESSED_FILE}")

    monthly = xr.open_dataarray(PROCESSED_FILE).load()
    monthly_values = np.asarray(monthly.values, dtype=np.float64)
    times = pd.to_datetime(monthly["time"].values)

    months = np.arange(1, 13, dtype=np.int32)
    month_numbers = times.month.to_numpy(dtype=np.int32)
    year_numbers = times.year.to_numpy(dtype=np.int32)
    base_year = int(year_numbers[0])

    theta = np.linspace(0.0, 2.0 * np.pi, len(months), endpoint=False)
    theta_unwrapped = ((month_numbers - 1) * (2.0 * np.pi / 12.0)) + (year_numbers - base_year) * (2.0 * np.pi)

    fig = plt.figure(figsize=FIGURE_SIZE, dpi=180)
    fig.patch.set_facecolor("#f8f9fb")

    ax = fig.add_axes(PLOT_AXES_RECT, projection="polar", zorder=5)
    ax.set_facecolor("#fcfcfa")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(theta)
    ax.set_xticklabels([datetime(2001, m, 1).strftime("%b") for m in months], fontsize=14, color="#4a4038", fontweight="bold")
    ax.set_ylim(6.0, 18.0)
    ticks = np.array([6.0, 10.0, 14.0, 18.0], dtype=np.float64)
    ax.set_rticks(ticks)
    ax.set_yticklabels([f"{int(t)}C" for t in ticks], fontsize=12, color="#5c4f44", fontweight="bold")
    ax.set_rlabel_position(82)
    ax.tick_params(axis="x", pad=12)
    ax.grid(color="#9c7f63", alpha=0.22, linewidth=0.9)
    ax.spines["polar"].set_color("#9c7f63")
    ax.spines["polar"].set_linewidth(1.0)

    end_idx = len(monthly_values) - 2
    for segment_idx in range(end_idx + 1):
        color, linewidth = _segment_color(segment_idx, end_idx, highlight_recent_months=12)
        if end_idx - segment_idx < 12:
            glow = color.copy()
            glow[3] = min(0.28, max(0.16, float(color[3]) * 0.32))
            ax.plot(
                theta_unwrapped[segment_idx:segment_idx + 2],
                monthly_values[segment_idx:segment_idx + 2],
                color=glow,
                linewidth=linewidth + 3.2,
                solid_capstyle="round",
                zorder=4,
            )
        ax.plot(
            theta_unwrapped[segment_idx:segment_idx + 2],
            monthly_values[segment_idx:segment_idx + 2],
            color=color,
            linewidth=linewidth,
            solid_capstyle="round",
            zorder=3 if linewidth < 2.0 else 6,
        )

    ax.scatter(
        [theta_unwrapped[end_idx + 1]],
        [monthly_values[end_idx + 1]],
        color=np.array([0.84, 0.10, 0.14, 1.00], dtype=np.float64),
        edgecolors="white",
        linewidths=0.7,
        s=55,
        zorder=7,
    )

    fig.text(
        0.43,
        TITLE_Y,
        "Coastal Sea Surface Temperature\nTrend around Britain and Ireland",
        ha="center",
        va="center",
        fontsize=23,
        fontweight="bold",
        color="#3c3128",
    )
    fig.text(
        0.43,
        SOURCE_Y,
        SOURCE_REFERENCE,
        ha="center",
        va="center",
        fontsize=9.8,
        color="#5f6f7f",
    )

    _add_logo(fig)

    fig.savefig(
        OUTPUT_PNG,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.05,
    )
    plt.close(fig)
    print(f"Wrote: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
