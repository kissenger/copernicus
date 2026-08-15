import os
from pathlib import Path

import copernicusmarine
from copernicusmarine.catalogue_parser.models import DatasetNotFound
from dotenv import load_dotenv


# Product selected for UK shelf dynamics with hourly sea-level field.
# If Copernicus updates IDs, set TIDE_DATASET_ID in your .env.
DEFAULT_DATASET_ID = "cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT15M-i"
DEFAULT_VARIABLE = "zos"

# UK + nearby shelf extent to show tidal propagation around the British Isles.
DEFAULT_BOUNDS = {
    "minimum_longitude": -12.0,
    "maximum_longitude": 4.0,
    "minimum_latitude": 48.0,
    "maximum_latitude": 62.5,
}

# 48h spring-tide window near the spring equinox, then the processing script extracts one full cycle.
DEFAULT_START = "2025-03-28T00:00:00"
DEFAULT_END = "2025-03-30T00:00:00"


def _env_float(name: str, fallback: float) -> float:
    value = os.getenv(name)
    return float(value) if value is not None else fallback


def _build_config():
    dataset_id = os.getenv("TIDE_DATASET_ID", DEFAULT_DATASET_ID)
    variable = os.getenv("TIDE_VARIABLE", DEFAULT_VARIABLE)

    bounds = {
        "minimum_longitude": _env_float("TIDE_MIN_LON", DEFAULT_BOUNDS["minimum_longitude"]),
        "maximum_longitude": _env_float("TIDE_MAX_LON", DEFAULT_BOUNDS["maximum_longitude"]),
        "minimum_latitude": _env_float("TIDE_MIN_LAT", DEFAULT_BOUNDS["minimum_latitude"]),
        "maximum_latitude": _env_float("TIDE_MAX_LAT", DEFAULT_BOUNDS["maximum_latitude"]),
    }

    start_datetime = os.getenv("TIDE_START", DEFAULT_START)
    end_datetime = os.getenv("TIDE_END", DEFAULT_END)

    output_filename = os.getenv(
        "TIDE_OUTPUT_FILE",
        f"tide_uk_15min__{start_datetime[:10]}__{end_datetime[:10]}__{dataset_id}.nc",
    )

    return dataset_id, variable, bounds, start_datetime, end_datetime, output_filename


def main():
    load_dotenv()

    dataset_id, variable, bounds, start_datetime, end_datetime, output_filename = _build_config()
    output_directory = Path(__file__).resolve().parent / "_raw"
    output_directory.mkdir(parents=True, exist_ok=True)

    print(f"Preferred dataset: {dataset_id}")
    print(f"Variable: {variable}")
    print(f"Window: {start_datetime} -> {end_datetime}")
    print(f"Bounds: {bounds}")
    print(f"Output: {output_directory / output_filename}")

    if not copernicusmarine.login(check_credentials_valid=True):
        copernicusmarine.login(
            username=os.getenv("USRNAME"),
            password=os.getenv("PASSWD"),
        )

    requested_dataset_ids = [dataset_id]
    # Deduplicate while preserving order.
    seen = set()
    ordered_ids = []
    for did in requested_dataset_ids:
        if did not in seen:
            ordered_ids.append(did)
            seen.add(did)

    last_error = None
    for candidate_dataset_id in ordered_ids:
        candidate_output_filename = output_filename.replace(dataset_id, candidate_dataset_id)
        print(f"Trying dataset: {candidate_dataset_id}")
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
            print(f"Download complete with dataset: {candidate_dataset_id}")
            print(f"Saved file: {output_directory / candidate_output_filename}")
            return
        except DatasetNotFound as exc:
            last_error = exc
            print(f"Dataset not found in catalogue: {candidate_dataset_id}")

    if last_error is not None:
        raise last_error


if __name__ == "__main__":
    main()
