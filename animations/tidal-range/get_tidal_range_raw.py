import os
import time
from pathlib import Path

import copernicusmarine
from copernicusmarine.catalogue_parser.models import DatasetNotFound
from dotenv import load_dotenv


# Product selected for UK shelf dynamics with 15-minute sea-level field.
# If Copernicus updates IDs, set TIDAL_RANGE_DATASET_ID in your .env.
DEFAULT_DATASET_ID = "cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT15M-i"
DEFAULT_VARIABLE = "zos"

# UK + nearby shelf extent to show annual tidal range variability.
DEFAULT_BOUNDS = {
    "minimum_longitude": -12.0,
    "maximum_longitude": 4.0,
    "minimum_latitude": 48.0,
    "maximum_latitude": 62.5,
}

# Full year window for annual tidal-range variation.
DEFAULT_START = "2025-01-01T00:00:00"
DEFAULT_END = "2026-01-01T00:00:00"


def _env_float(name: str, fallback: float) -> float:
    value = os.getenv(name)
    return float(value) if value is not None else fallback


def _build_config():
    dataset_id = os.getenv("TIDAL_RANGE_DATASET_ID", DEFAULT_DATASET_ID)
    variable = os.getenv("TIDAL_RANGE_VARIABLE", DEFAULT_VARIABLE)

    bounds = {
        "minimum_longitude": _env_float("TIDAL_RANGE_MIN_LON", DEFAULT_BOUNDS["minimum_longitude"]),
        "maximum_longitude": _env_float("TIDAL_RANGE_MAX_LON", DEFAULT_BOUNDS["maximum_longitude"]),
        "minimum_latitude": _env_float("TIDAL_RANGE_MIN_LAT", DEFAULT_BOUNDS["minimum_latitude"]),
        "maximum_latitude": _env_float("TIDAL_RANGE_MAX_LAT", DEFAULT_BOUNDS["maximum_latitude"]),
    }

    start_datetime = os.getenv("TIDAL_RANGE_START", DEFAULT_START)
    end_datetime = os.getenv("TIDAL_RANGE_END", DEFAULT_END)

    output_filename = os.getenv(
        "TIDAL_RANGE_OUTPUT_FILE",
        f"tidal_range_uk_15min__{start_datetime[:10]}__{end_datetime[:10]}__{dataset_id}.nc",
    )

    return dataset_id, variable, bounds, start_datetime, end_datetime, output_filename


def _progress(step: int, total: int, message: str, start_ts: float) -> None:
    elapsed = time.perf_counter() - start_ts
    print(f"[{step}/{total}] {message} (elapsed: {elapsed:.1f}s)")


def main():
    start_ts = time.perf_counter()
    total_steps = 6

    _progress(1, total_steps, "Loading environment variables", start_ts)
    load_dotenv()

    _progress(2, total_steps, "Building download configuration", start_ts)
    dataset_id, variable, bounds, start_datetime, end_datetime, output_filename = _build_config()
    output_directory = Path(__file__).resolve().parent / "_raw"
    output_directory.mkdir(parents=True, exist_ok=True)

    _progress(3, total_steps, "Configuration ready", start_ts)
    print(f"Preferred dataset: {dataset_id}")
    print(f"Variable: {variable}")
    print(f"Window: {start_datetime} -> {end_datetime}")
    print(f"Bounds: {bounds}")
    print(f"Output: {output_directory / output_filename}")

    _progress(4, total_steps, "Checking Copernicus authentication", start_ts)
    if not copernicusmarine.login(check_credentials_valid=True):
        print("Stored credentials are not valid or missing; trying .env credentials...")
        copernicusmarine.login(
            username=os.getenv("USRNAME"),
            password=os.getenv("PASSWD"),
        )
    print("Authentication successful.")

    requested_dataset_ids = [dataset_id]

    seen = set()
    ordered_ids = []
    for did in requested_dataset_ids:
        if did not in seen:
            ordered_ids.append(did)
            seen.add(did)

    last_error = None
    for candidate_dataset_id in ordered_ids:
        candidate_output_filename = output_filename.replace(dataset_id, candidate_dataset_id)
        _progress(5, total_steps, f"Starting subset download for dataset: {candidate_dataset_id}", start_ts)
        print("Request submitted. Download and server-side subsetting can take several minutes...")
        try:
            copernicusmarine.subset(
                dataset_id=candidate_dataset_id,
                variables=[variable],
                minimum_longitude=bounds["minimum_longitude"],
                maximum_longitude=bounds["maximum_longitude"],
                minimum_latitude=bounds["minimum_latitude"],
                maximum_latitude=bounds["maximum_latitude"],
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                output_filename=candidate_output_filename,
                output_directory=str(output_directory),
            )
            _progress(6, total_steps, f"Download complete with dataset: {candidate_dataset_id}", start_ts)
            print(f"Saved file: {output_directory / candidate_output_filename}")
            print(f"Done in {time.perf_counter() - start_ts:.1f}s")
            return
        except DatasetNotFound as exc:
            last_error = exc
            print(f"Dataset not found in catalogue: {candidate_dataset_id}")

    if last_error is not None:
        raise last_error


if __name__ == "__main__":
    main()
