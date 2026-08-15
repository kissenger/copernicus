from __future__ import annotations

import os
from pathlib import Path

import copernicusmarine
from copernicusmarine.catalogue_parser.models import DatasetNotFound
from dotenv import load_dotenv


DEFAULT_MY_DATASET_ID = "cmems-IFREMER-ATL-SST-L4-REP-OBS_FULL_TIME_SERIE"
DEFAULT_NRT_DATASET_ID = "IFREMER-ATL-SST-L4-NRT-OBS_FULL_TIME_SERIE"
DEFAULT_VARIABLE = "sea_surface_temperature"

DEFAULT_BOUNDS = {
	"minimum_longitude": -12.0,
	"maximum_longitude": 4.0,
	"minimum_latitude": 48.0,
	"maximum_latitude": 62.5,
}

DEFAULT_MY_START = "1993-01-01T00:00:00"
DEFAULT_NRT_START = "2017-01-01T00:00:00"
DEFAULT_END = "2026-07-31T23:59:59"


def _env_float(name: str, fallback: float) -> float:
	value = os.getenv(name)
	return float(value) if value is not None else fallback


def _build_config() -> tuple[list[tuple[str, str, str, str]], dict[str, float], str, str]:
	my_dataset_id = os.getenv("SST_MY_DATASET_ID", DEFAULT_MY_DATASET_ID)
	nrt_dataset_id = os.getenv("SST_NRT_DATASET_ID", DEFAULT_NRT_DATASET_ID)
	variable = os.getenv("SST_VARIABLE", DEFAULT_VARIABLE)

	bounds = {
		"minimum_longitude": _env_float("SST_MIN_LON", DEFAULT_BOUNDS["minimum_longitude"]),
		"maximum_longitude": _env_float("SST_MAX_LON", DEFAULT_BOUNDS["maximum_longitude"]),
		"minimum_latitude": _env_float("SST_MIN_LAT", DEFAULT_BOUNDS["minimum_latitude"]),
		"maximum_latitude": _env_float("SST_MAX_LAT", DEFAULT_BOUNDS["maximum_latitude"]),
	}

	my_start = os.getenv("SST_MY_START", DEFAULT_MY_START)
	nrt_start = os.getenv("SST_NRT_START", DEFAULT_NRT_START)
	end_datetime = os.getenv("SST_END", DEFAULT_END)

	requests = [
		("MY", my_dataset_id, my_start, end_datetime),
		("NRT", nrt_dataset_id, nrt_start, end_datetime),
	]
	return requests, bounds, variable, end_datetime


def _login() -> None:
	if not copernicusmarine.login(check_credentials_valid=True):
		copernicusmarine.login(
			username=os.getenv("USRNAME"),
			password=os.getenv("PASSWD"),
		)


def _download_subset(
	label: str,
	dataset_id: str,
	variable: str,
	bounds: dict[str, float],
	start_datetime: str,
	end_datetime: str,
	output_directory: Path,
) -> None:
	output_filename = f"sst_uk_history_{label.lower()}__{start_datetime[:10]}__{end_datetime[:10]}__{dataset_id}.nc"

	print(f"Downloading {label} dataset")
	print(f"  Dataset: {dataset_id}")
	print(f"  Variable: {variable}")
	print(f"  Window: {start_datetime} -> {end_datetime}")
	print(f"  Bounds: {bounds}")
	print(f"  Output: {output_directory / output_filename}")

	copernicusmarine.subset(
		dataset_id=dataset_id,
		variables=[variable],
		minimum_longitude=bounds["minimum_longitude"],
		maximum_longitude=bounds["maximum_longitude"],
		minimum_latitude=bounds["minimum_latitude"],
		maximum_latitude=bounds["maximum_latitude"],
		start_datetime=start_datetime,
		end_datetime=end_datetime,
		output_filename=output_filename,
		output_directory=str(output_directory),
	)

	print(f"  Download complete: {output_directory / output_filename}")


def main() -> None:
	load_dotenv()

	requests, bounds, variable, _end_datetime = _build_config()
	output_directory = Path(__file__).resolve().parent / "_raw"
	output_directory.mkdir(parents=True, exist_ok=True)

	_login()

	last_error: Exception | None = None
	for label, dataset_id, start_datetime, end_datetime in requests:
		try:
			_download_subset(label, dataset_id, variable, bounds, start_datetime, end_datetime, output_directory)
		except DatasetNotFound as exc:
			last_error = exc
			print(f"Dataset not found in catalogue: {dataset_id}")

	if last_error is not None and not any(output_directory.glob("*.nc")):
		raise last_error


if __name__ == "__main__":
	main()
