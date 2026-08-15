import os
from pathlib import Path

import copernicusmarine 
from dotenv import load_dotenv

DATASET_ID = "cmems_obs-sst_atl_phy_my_l3s_P1D-m"
VARIABLE_NAME = "sea_surface_temperature"
RAW_DIR = Path(__file__).resolve().parent / "_raw"


def main():
  load_dotenv()

  if not copernicusmarine.login(check_credentials_valid=True):
    copernicusmarine.login(
      username = os.getenv("USRNAME"),
      password = os.getenv("PASSWD")
    )

  print(f"Dataset: {DATASET_ID}")
  print(f"Variable: {VARIABLE_NAME}")

  copernicusmarine.subset(
    dataset_id=DATASET_ID,
    variables=[VARIABLE_NAME],
    minimum_longitude=float(os.getenv("MINIMUM_LONGITUDE")),
    maximum_longitude=float(os.getenv("MAXIMUM_LONGITUDE")),
    minimum_latitude=float(os.getenv("MINIMUM_LATITUDE")),
    maximum_latitude=float(os.getenv("MAXIMUM_LATITUDE")),
    start_datetime="1993-01-01T00:00:00",
    end_datetime="2025-12-31T23:59:59",
    output_filename = DATASET_ID + ".nc",
    output_directory = str(RAW_DIR)
  )


if __name__ == "__main__":
  main()
