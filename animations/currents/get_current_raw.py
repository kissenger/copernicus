import os
from pathlib import Path

import copernicusmarine
from copernicusmarine.catalogue_parser.models import DatasetNotFound
from copernicusmarine.core_functions.exceptions import VariableDoesNotExistInTheDataset
from dotenv import load_dotenv


# Keep this aligned with 15-minute NWS products.
DEFAULT_TIDE_DATASET_ID = "cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT15M-i"
DEFAULT_CURRENTS_DATASET_ID = "cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT15M-i"

DEFAULT_TIDE_VARIABLE = "zos"
DEFAULT_CURRENT_VAR_PAIRS = [
    ("uo", "vo"),
    ("utotal", "vtotal"),
    ("vozocrtx", "vomecrty"),
    ("eastward_sea_water_velocity", "northward_sea_water_velocity"),
]

DEFAULT_BOUNDS = {
    "minimum_longitude": -12.0,
    "maximum_longitude": 4.0,
    "minimum_latitude": 48.0,
    "maximum_latitude": 62.5,
}

DEFAULT_START = "2025-03-14T00:00:00"
DEFAULT_END = "2025-04-13T00:00:00"


def _env_float(name: str, fallback: float) -> float:
    value = os.getenv(name)
    return float(value) if value is not None else fallback


def _build_config():
    tide_dataset_id = os.getenv("TIDE_DATASET_ID", DEFAULT_TIDE_DATASET_ID)
    currents_dataset_id = os.getenv("CURRENTS_DATASET_ID", DEFAULT_CURRENTS_DATASET_ID)

    tide_variable = os.getenv("TIDE_VARIABLE", DEFAULT_TIDE_VARIABLE)

    raw_current_vars = os.getenv("CURRENTS_VARIABLES")
    current_var_pairs = []
    if raw_current_vars:
        parsed = [item.strip() for item in raw_current_vars.split(",") if item.strip()]
        if len(parsed) >= 2:
            current_var_pairs.append((parsed[0], parsed[1]))
    current_var_pairs.extend(DEFAULT_CURRENT_VAR_PAIRS)

    bounds = {
        "minimum_longitude": _env_float("CURRENTS_MIN_LON", DEFAULT_BOUNDS["minimum_longitude"]),
        "maximum_longitude": _env_float("CURRENTS_MAX_LON", DEFAULT_BOUNDS["maximum_longitude"]),
        "minimum_latitude": _env_float("CURRENTS_MIN_LAT", DEFAULT_BOUNDS["minimum_latitude"]),
        "maximum_latitude": _env_float("CURRENTS_MAX_LAT", DEFAULT_BOUNDS["maximum_latitude"]),
    }

    start_datetime = os.getenv("CURRENTS_START", DEFAULT_START)
    end_datetime = os.getenv("CURRENTS_END", DEFAULT_END)

    tide_output_filename = os.getenv(
        "TIDE_OUTPUT_FILE",
        f"tide_uk_15min__{start_datetime[:10]}__{end_datetime[:10]}__{tide_dataset_id}.nc",
    )
    currents_output_filename = os.getenv(
        "CURRENTS_OUTPUT_FILE",
        f"currents_uk_15min__{start_datetime[:10]}__{end_datetime[:10]}__{currents_dataset_id}.nc",
    )

    return {
        "tide_dataset_id": tide_dataset_id,
        "currents_dataset_id": currents_dataset_id,
        "tide_variable": tide_variable,
        "current_var_pairs": current_var_pairs,
        "bounds": bounds,
        "start_datetime": start_datetime,
        "end_datetime": end_datetime,
        "tide_output_filename": tide_output_filename,
        "currents_output_filename": currents_output_filename,
    }


def _subset_download(
    dataset_id,
    variables,
    bounds,
    start_datetime,
    end_datetime,
    output_filename,
    output_directory,
):
    copernicusmarine.subset(
        dataset_id=dataset_id,
        variables=variables,
        minimum_longitude=bounds["minimum_longitude"],
        maximum_longitude=bounds["maximum_longitude"],
        minimum_latitude=bounds["minimum_latitude"],
        maximum_latitude=bounds["maximum_latitude"],
        start_datetime=start_datetime,
        end_datetime=end_datetime,
        output_filename=output_filename,
        output_directory=str(output_directory),
    )


def main():
    load_dotenv()

    config = _build_config()
    output_directory = Path(__file__).resolve().parent / "_raw"
    output_directory.mkdir(parents=True, exist_ok=True)

    print(f"Tide dataset: {config['tide_dataset_id']} | variable: {config['tide_variable']}")
    print(f"Currents dataset: {config['currents_dataset_id']} | variable pairs: {config['current_var_pairs']}")
    print(f"Window: {config['start_datetime']} -> {config['end_datetime']}")
    print(f"Bounds: {config['bounds']}")
    print(f"Tide output: {output_directory / config['tide_output_filename']}")
    print(f"Currents output: {output_directory / config['currents_output_filename']}")

    if not copernicusmarine.login(check_credentials_valid=True):
        copernicusmarine.login(
            username=os.getenv("USRNAME"),
            password=os.getenv("PASSWD"),
        )

    print(f"Trying tide dataset: {config['tide_dataset_id']}")
    try:
        _subset_download(
            dataset_id=config["tide_dataset_id"],
            variables=[config["tide_variable"]],
            bounds=config["bounds"],
            start_datetime=config["start_datetime"],
            end_datetime=config["end_datetime"],
            output_filename=config["tide_output_filename"],
            output_directory=output_directory,
        )
    except DatasetNotFound as exc:
        raise DatasetNotFound(f"Tide dataset not found: {config['tide_dataset_id']}") from exc

    print(f"Tide download complete: {output_directory / config['tide_output_filename']}")

    last_var_error = None
    for u_var, v_var in config["current_var_pairs"]:
        print(f"Trying currents dataset: {config['currents_dataset_id']} with variables [{u_var}, {v_var}]")
        try:
            _subset_download(
                dataset_id=config["currents_dataset_id"],
                variables=[u_var, v_var],
                bounds=config["bounds"],
                start_datetime=config["start_datetime"],
                end_datetime=config["end_datetime"],
                output_filename=config["currents_output_filename"],
                output_directory=output_directory,
            )
            print(f"Currents download complete: {output_directory / config['currents_output_filename']}")
            print(f"Resolved currents variable pair: [{u_var}, {v_var}]")
            return
        except VariableDoesNotExistInTheDataset as exc:
            last_var_error = exc
            print(f"Variable pair not available in dataset: [{u_var}, {v_var}]")
        except DatasetNotFound as exc:
            raise DatasetNotFound(f"Currents dataset not found: {config['currents_dataset_id']}") from exc

    if last_var_error is not None:
        raise last_var_error


if __name__ == "__main__":
    main()
