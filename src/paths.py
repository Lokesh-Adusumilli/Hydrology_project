from pathlib import Path

PROJECT_ROOT = Path.home() / "Hydrology" / "camels_project"

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

CAMELS_ROOT = DATA_RAW / "basin_timeseries_v1p2_metForcing_obsFlow" / "basin_dataset_public_v1p2"

FORCING_DIR = CAMELS_ROOT / "basin_mean_forcing" / "nldas"
STREAMFLOW_DIR = CAMELS_ROOT / "usgs_streamflow"

ATTRS_DIR = DATA_RAW

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
LOGS_DIR = OUTPUTS_DIR / "logs"