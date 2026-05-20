from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path.home() / "Hydrology" / "camels_project"

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "single_basin" / "01013500"
RESULTS_DIR = OUTPUT_ROOT / "results"
FIGURES_DIR = OUTPUT_ROOT / "figures"


# ---------------------------------------------------------------------
# Basin and time splits
# ---------------------------------------------------------------------

BASIN_ID = "01013500"

# Original benchmark split
TRAIN_START = "1980-10-01"
TRAIN_END = "1995-09-30"
TEST_START = "1995-10-01"
TEST_END = "2010-09-30"

# Internal validation split inside the training period
HPO_TRAIN_START = "1980-10-01"
HPO_TRAIN_END = "1992-09-30"
VAL_START = "1992-10-01"
VAL_END = "1995-09-30"


# ---------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------

BASE_DYNAMIC = [
    "PRCP(mm/day)",
    "SRAD(W/m2)",
    "Tmax(C)",
    "Tmin(C)",
    "Vp(Pa)",
]

STATIC_FEATURES = [
    "aridity",
    "frac_snow",
    "area_gages2",
    "slope_mean",
    "soil_conductivity",
    "max_water_content",
    "sand_frac",
    "silt_frac",
    "clay_frac",
    "geol_permeability",
    "baseflow_index",
]


# ---------------------------------------------------------------------
# LSTM fixed settings
# ---------------------------------------------------------------------

SEED = 42

# Keep this fixed at 365 for benchmark consistency.
SEQ_LEN_CANDIDATES = [365]

# HPO candidates
HIDDEN_SIZE_CANDIDATES = [64, 128, 256]
NUM_LAYERS_CANDIDATES = [1, 2]
DROPOUT_CANDIDATES = [0.0, 0.2, 0.4]
LR_CANDIDATES = [1e-3, 5e-4]
WEIGHT_DECAY_CANDIDATES = [0.0, 1e-5]
BATCH_SIZE_CANDIDATES = [64, 128]

# To keep it practical. Increase later if desired.
MAX_HPARAM_TRIALS: Optional[int] = 24

# HPO training behavior
HPO_EPOCHS = 12
HPO_PATIENCE = 4

# Final training behavior
MIN_FINAL_EPOCHS = 5
MAX_FINAL_EPOCHS = 40

GRAD_CLIP_NORM = 1.0


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

PLOT_START = "2000-01-01"
PLOT_END = "2001-12-31"


def ensure_output_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)