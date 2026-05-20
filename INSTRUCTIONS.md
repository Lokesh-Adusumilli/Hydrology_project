# CAMELS Hydrology Benchmark — Instructions

Full project documentation: dataset layout, modeling setup, A/B experiment logic, available models, run commands, outputs, and interpretation notes.

---

## Table of Contents

1. [Scientific problem](#1-scientific-problem)
2. [Benchmark paper](#2-benchmark-paper)
3. [Dataset layout](#3-dataset-layout)
4. [Main variables](#4-main-variables)
5. [Train / validation / test split](#5-train--validation--test-split)
6. [A/B modeling distinction](#6-ab-modeling-distinction)
7. [Project structure](#7-project-structure)
8. [Environment setup](#8-environment-setup)
9. [Single-basin workflow](#9-single-basin-workflow)
10. [Single-basin model details](#10-single-basin-model-details)
11. [Single-basin outputs](#11-single-basin-outputs)
12. [Batch / global workflows](#12-batch--global-workflows)
13. [Metrics](#13-metrics)
14. [Interpretation notes](#14-interpretation-notes)
15. [TimesFM environment](#15-timesfm-environment)
16. [Git hygiene](#16-git-hygiene)

---

## 1. Scientific Problem

The core prediction task is:

```
meteorological forcings + static basin attributes → daily streamflow (qobs_mm)
```

Given daily weather inputs for a river catchment over the past year, plus fixed physical characteristics of that catchment, predict the daily streamflow at the catchment outlet in mm/day.

**This is rainfall-runoff modelling, not autoregressive forecasting.**
Past observed streamflow is never used as a model input in the scientifically fair (B-type) setup. The model must infer internal catchment states — soil moisture, snowpack, groundwater — from forcing history alone.

The harder and more important variant is **Prediction in Ungauged Basins (PUB)**: predicting streamflow in catchments the model has never seen during training, using only meteorological inputs and static attributes that are available everywhere.

---

## 2. Benchmark Paper

**"Toward Improved Predictions in Ungauged Basins: Exploiting the Power of Machine Learning"**
Kratzert, Klotz, Herrnegger, Sampson, Hochreiter, Nearing
*Water Resources Research*, 2019
DOI: [10.1029/2019WR026065](https://doi.org/10.1029/2019WR026065)
Code: https://github.com/kratzert/lstm_for_pub

### What they did

Trained a single LSTM across 531 CAMELS basins simultaneously using:
- 5 meteorological forcing variables per day
- 27 static catchment attributes concatenated at every timestep

Tested using 12-fold cross-validation where ~44 basins are completely held out per fold — the model predicts on basins it has never seen during training.

### Key results (median NSE across 531 basins)

| Model | Condition | Median NSE |
|---|---|---|
| NWM | Operational physics model | 0.58 |
| SAC-SMA | Individually calibrated per basin | 0.64 |
| LSTM no statics | Trained on all basins | 0.63 |
| LSTM with statics | Trained on all basins (gauged) | 0.74 |
| **PUB LSTM** | **Trained on all, tested on unseen** | **0.69** |

An LSTM that had never seen a basin outperformed a physics model with 15 years of local calibration data. This is the result that changed the field.

NSE scale:
- `1.0` = perfect
- `0.0` = model equals predicting the long-term mean every day
- `< 0` = worse than predicting the mean

> **Forcing note:** Kratzert tested Daymet, NLDAS, and Maurer forcings. NLDAS achieved median NSE 0.69 — identical to Daymet. This project uses NLDAS because the Daymet lumped forcing files are absent from the public zip due to an NCAR packaging issue. This is noted explicitly and does not affect the target benchmark number.

---

## 3. Dataset Layout

Download from: https://ral.ucar.edu/solutions/products/camels

Place all files under `data/raw/`.

### Forcing files (NLDAS)

```
data/raw/basin_timeseries_v1p2_metForcing_obsFlow/
  basin_dataset_public_v1p2/
    basin_mean_forcing/
      nldas/
        01/ ... 18/         ← 18 HUC region subfolders
          {gauge_id}_lump_nldas_forcing_leap.txt
```

File format — 4-line header, then daily rows:

```
  46.84                     ← Line 1: latitude
 353.00                     ← Line 2: elevation (m)
2260093113                  ← Line 3: basin area (m²) — used for unit conversion
Year Mnth Day Hr Dayl(s) PRCP(mm/day) SRAD(W/m2) SWE(mm) Tmax(C) Tmin(C) Vp(Pa)
1980 01 01 12  30172.48   0.00   218.66   0.00  -13.04  -13.04  203.28
```

### Streamflow files

```
data/raw/basin_timeseries_v1p2_metForcing_obsFlow/
  basin_dataset_public_v1p2/
    usgs_streamflow/
      01/ ... 18/
        {gauge_id}_streamflow_qc.txt
```

File format — no header, data starts at line 1:

```
01013500 1980 01 01   73.00 A
```

Columns: `gauge_id  year  month  day  discharge_cfs  flag`

Quality flags: `A` = Approved, `M` = Missing (→ NaN), `e` = Estimated, `P` = Provisional

Unit conversion from cfs to mm/day:

```python
area_m2 = float(line_3_of_forcing_header)
qobs_mm = discharge_cfs * 0.0283168 * 86400 / area_m2 * 1000
```

### Static attribute files

Flat files, directly in `data/raw/`:

```
data/raw/
├── camels_clim.txt
├── camels_geol.txt
├── camels_hydro.txt
├── camels_soil.txt
├── camels_topo.txt
└── camels_vege.txt
```

Format: semicolon-separated (`;`). First column is `gauge_id` — treat as string, zero-pad to 8 digits.

### Basin ID list

```
data/raw/531_basin_ids.txt
```

Download from:
```
https://raw.githubusercontent.com/neuralhydrology/neuralhydrology/master/neuralhydrology/datasetzoo/camels_531_basins.txt
```

---

## 4. Main Variables

### Dynamic meteorological forcing (inputs)

| Variable | Unit | Meaning |
|---|---|---|
| `PRCP(mm/day)` | mm/day | Precipitation — primary driver |
| `SRAD(W/m2)` | W/m² | Downward shortwave radiation |
| `Tmax(C)` | °C | Maximum daily temperature |
| `Tmin(C)` | °C | Minimum daily temperature |
| `Vp(Pa)` | Pa | Vapour pressure |

`Dayl(s)` and `SWE(mm)` are present in the forcing files but dropped as model inputs, consistent with Kratzert.

### Target variable

| Variable | Unit | Meaning |
|---|---|---|
| `qobs_mm` | mm/day | Observed discharge, area-normalised |

Conversion makes streamflow comparable to precipitation across basins of different sizes. A runoff ratio of `qobs_mm / PRCP` between 0.05 and 0.95 is physically plausible for most basins.

### Key static attributes

| Attribute | Source file | Physical meaning |
|---|---|---|
| `aridity` | camels_clim | PET/P ratio — < 1 humid, > 1 arid |
| `frac_snow` | camels_clim | Fraction of precip falling as snow |
| `p_mean` | camels_clim | Mean daily precipitation |
| `baseflow_index` | camels_hydro | Fraction of flow from groundwater |
| `runoff_ratio` | camels_hydro | Mean Q / mean P |
| `area_gages2` | camels_topo | Basin drainage area (km²) |
| `slope_mean` | camels_topo | Mean catchment slope (m/km) |
| `soil_conductivity` | camels_soil | Saturated hydraulic conductivity (cm/hr) |
| `clay_frac` | camels_soil | Clay content fraction |
| `geol_permeability` | camels_geol | Log10 subsurface permeability (m²) |

---

## 5. Train / Validation / Test Split

Main benchmark split (Kratzert 2019):

```
Train:     1980-10-01  →  1995-09-30   (water years — Oct 1 to Sep 30)
Test:      1995-10-01  →  2010-09-30
```

For single-basin hyperparameter optimisation, training is internally split:

```
HPO train: 1980-10-01  →  1992-09-30
Val:       1992-10-01  →  1995-09-30
Test:      1995-10-01  →  2010-09-30
```

All normalisation (mean, std) must be computed on the training period only. Never use test period statistics — data leakage.

---

## 6. A/B Modeling Distinction

Most models are implemented in two variants:

| Variant | Uses observed streamflow history? | Scientific use case |
|---|---|---|
| `A` | Yes — target lags allowed | Gauged-basin autoregressive nowcasting |
| `B` | No — forcing only | Ungauged-basin rainfall-runoff forecasting |

### B-type models (ungauged-basin fair)

B-type models can use:
- Meteorological forcing variables
- Forcing lags and rolling summaries
- Seasonality features (Fourier, day-of-year)
- Static basin attributes

B-type models cannot use:
- Any `qobs_mm` lags or history
- Any observed discharge signal

### A-type models (gauged nowcasting)

A-type models additionally use:
- `qobs_lag1`, `qobs_lag2`, ... `qobs_lag7`

A and B variants should not be compared against each other as if they solve the same problem. For the ungauged-basin PUB experiment, only B-type models are scientifically valid.

---

## 7. Project Structure

```
camels_project/
├── data/
│   ├── raw/                        ← CAMELS data goes here (not committed)
│   └── interim/
│
├── notebooks/
│
├── outputs/
│   └── single_basin/
│       └── 01013500/
│           ├── results/
│           └── figures/
│
├── logs/
│
├── src/
│   ├── paths.py
│   ├── data/
│   │   └── load_camels.py
│   └── models/
│       ├── global_linear_regression.py
│       ├── xgboost_ab.py
│       ├── lstm_ab.py
│       ├── sarimax_ab.py
│       └── single_basin/
│           ├── config.py
│           ├── data.py
│           ├── metrics.py
│           ├── run_01013500.py
│           ├── sarimax_model.py
│           ├── xgboost_model.py
│           ├── lstm_model.py
│           ├── patchtst_model.py
│           └── timesfm_model.py
│
├── README.md
├── INSTRUCTIONS.md
├── requirements.txt
├── requirements-timesfm.txt
└── .gitignore
```

---

## 8. Environment Setup

```bash
cd ~/Hydrology/camels_project

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Optional Jupyter kernel:

```bash
python -m ipykernel install --user --name camels_project --display-name "camels_project"
```

### requirements.txt

```
numpy
pandas
scipy
matplotlib
tqdm
scikit-learn
statsmodels
xgboost
torch
joblib
jupyter
ipykernel
```

---

## 9. Single-Basin Workflow

The primary development basin is `01013500` (Aroostook River, Maine — humid northeastern US).

List available models:

```bash
python -m src.models.single_basin.run_01013500 --list
```

Run a specific model:

```bash
python -m src.models.single_basin.run_01013500 --model xgboost
python -m src.models.single_basin.run_01013500 --model sarimax
python -m src.models.single_basin.run_01013500 --model lstm
python -m src.models.single_basin.run_01013500 --model patchtst
python -m src.models.single_basin.run_01013500 --model timesfm
```

Run all registered models:

```bash
python -m src.models.single_basin.run_01013500 --model all
```

---

## 10. Single-Basin Model Details

### SARIMAX

Statistical model with engineered exogenous features: forcing lags, rolling precipitation/temperature/vapour pressure summaries, Fourier annual seasonality terms.

**SARIMAX-B** — target-memory forbidden:
```
order = (0, 0, 0)
seasonal_order = (0, 0, 0, 0)
```
The `(p, d, q)` order in statsmodels SARIMAX controls target/residual autoregression — setting all to 0 forbids target memory while still allowing exogenous feature memory.

**SARIMAX-A** — target-memory allowed, searches:
```
p ∈ {0..10},  d ∈ {0..2},  q ∈ {0..10}
```
Seasonality is represented via Fourier features, not seasonal ARIMA orders.

---

### XGBoost

Tabular gradient-boosted tree model.

**XGBoost-B:** forcing variables, forcing lags, rolling summaries, seasonality features, static attributes. No streamflow lags.

**XGBoost-A:** all B features plus `QOBS_lag_1` through `QOBS_lag_7`.

---

### LSTM

Sequence model using a sliding window over forcing inputs.

**LSTM-B:** forcing sequence + static attributes concatenated at every timestep.

**LSTM-A:** forcing sequence + static attributes + `qobs_lag1`.

Architecture (Kratzert 2019 replication):
- 2 LSTM layers, 256 hidden units
- Dropout 0.4 on LSTM output
- Single linear output layer → 1 scalar
- Loss: mean NSE across basins
- Optimizer: Adam, lr = 1e-3
- Sequence length: 365 days

---

### PatchTST

Patch-based Transformer model implemented in PyTorch. Divides the input sequence into fixed-size patches and applies self-attention across patches.

**PatchTST-B:** forcing history only.

**PatchTST-A:** forcing history plus `qobs_lag1`.

---

### TimesFM

Google's pre-trained time-series foundation model. Fundamentally target-context based — it is not a supervised rainfall-runoff model.

**TimesFM-A:** observed-history rollout. After each forecast chunk, true observed `qobs_mm` is appended to context.

**TimesFM-B:** recursive self-fed rollout. After each chunk, model predictions are appended to context.

TimesFM-B is not directly comparable to XGBoost-B or LSTM-B because TimesFM requires target context by design. Treat it as a separate category.

---

## 11. Single-Basin Outputs

Results and figures are written to:

```
outputs/single_basin/01013500/results/
outputs/single_basin/01013500/figures/
```

### Result files

```
{model}_ab_summary_metrics.csv     ← NSE, sMAPE, RMSE, MAE for A and B variants
{model}_ab_predictions.csv         ← date, observed, pred_A, pred_B
{model}_A_hpo_trials.csv           ← hyperparameter search history
{model}_B_hpo_trials.csv
```

### Figure files

```
{model}_ab_full_01013500.png       ← full test period hydrograph
{model}_ab_zoom_01013500.png       ← zoomed view of a flood event window
```

---

## 12. Batch / Global Workflows

Batch scripts run across the 531-basin benchmark subset:

```bash
python -m src.models.global_linear_regression
python -m src.models.xgboost_ab
python -m src.models.lstm_ab
python -m src.models.sarimax_ab
```

Run one model family at a time for heavy experiments. Outputs go to `outputs/global/`.

---

## 13. Metrics

| Metric | Formula | Notes |
|---|---|---|
| `NSE` | `1 - Σ(obs-sim)² / Σ(obs-mean)²` | Primary metric. Scale: 1=perfect, 0=mean baseline |
| `sMAPE` | `mean(2·|obs-sim| / (|obs|+|sim|))` | Secondary. Scale-free, handles near-zero values |
| `RMSE` | `sqrt(mean((obs-sim)²))` | In mm/day |
| `MAE` | `mean(|obs-sim|)` | In mm/day |

Always compute NSE **per basin first**, then aggregate with median and mean across basins. Never pool all basins into one NSE calculation — that conflates basins of different sizes.

---

## 14. Interpretation Notes

**Do not compare A and B variants as if they solve the same problem.**

| Variant | Fair for ungauged PUB experiment? | Explanation |
|---|---|---|
| `B` | Yes | No observed streamflow used |
| `A` | No | Uses observed streamflow history |

The primary scientific comparison is between B-type models and the Kratzert 2019 PUB LSTM target of median NSE = 0.69.

A-type models are useful for understanding the information value of observed streamflow (the gap between A and B performance) and for gauged operational nowcasting, but should not be cited as competitors to the PUB result.

---

## 15. TimesFM Environment

TimesFM must not be installed into the main `.venv`. Use a separate Python 3.11 environment.

```bash
mkdir -p ~/Hydrology/timesfm_bench
cd ~/Hydrology/timesfm_bench

uv venv --python 3.11 --seed .venv
source .venv/bin/activate

pip install --upgrade pip setuptools wheel
pip install pandas numpy matplotlib tqdm

git clone https://github.com/google-research/timesfm.git
cd timesfm
pip install -e '.[torch]'
pip install -e '.[xreg]'
```

Run TimesFM from the CAMELS project root using the TimesFM environment:

```bash
source ~/Hydrology/timesfm_bench/.venv/bin/activate
cd ~/Hydrology/camels_project
PYTHONPATH=. python -m src.models.single_basin.run_01013500 --model timesfm
```

Do not install the old `v1` TimesFM path — it pulls Pax/Lingvo dependencies that fail on modern systems.

---

## 16. Git Hygiene

`.gitignore` entries — do not commit these:

```gitignore
# Python
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
.mypy_cache/
.ruff_cache/

# Virtual environments
.venv/
venv/
env/

# Jupyter
.ipynb_checkpoints/

# Data
data/raw/
data/interim/
data/processed/

# Outputs and logs
outputs/
logs/
figures/

# Model artifacts
*.pt
*.pth
*.ckpt
*.onnx
*.pkl
*.joblib

# OS / editor
.DS_Store
.vscode/
.idea/

# Large files
*.zip
*.tar
*.tar.gz
*.h5
*.nc
```

Stage only source code, documentation, and requirements:

```bash
git add README.md INSTRUCTIONS.md requirements.txt requirements-timesfm.txt .gitignore src/
git commit -m "Initial hydrology benchmark codebase"
```
