# CAMELS Hydrology Forecasting Benchmark

Rainfall-runoff / streamflow forecasting experiments on the CAMELS-US dataset.

For full project details, dataset layout, model descriptions, and run commands see **[INSTRUCTIONS.md](INSTRUCTIONS.md)**.

---

## Quickstart

```bash
git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
cd camels_project

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

---

## Add the data

Place CAMELS-US files under `data/raw/`. The dataset is not included in this repository.
Download from: https://ral.ucar.edu/solutions/products/camels

Expected files after setup:

```
data/raw/
├── basin_timeseries_v1p2_metForcing_obsFlow/
│   └── basin_dataset_public_v1p2/
│       ├── basin_mean_forcing/nldas/{01..18}/
│       └── usgs_streamflow/{01..18}/
├── camels_clim.txt
├── camels_geol.txt
├── camels_hydro.txt
├── camels_soil.txt
├── camels_topo.txt
├── camels_vege.txt
└── 531_basin_ids.txt
```

> **Note:** The Daymet lumped forcing folder in the zip is empty due to an NCAR packaging issue. Use NLDAS forcing — it is fully intact and Kratzert tested it explicitly with identical results (median NSE 0.69).

---

## Quick test run

```bash
python -m src.models.single_basin.run_01013500 --list
python -m src.models.single_basin.run_01013500 --model xgboost
```

Outputs are written to:

```
outputs/single_basin/01013500/results/
outputs/single_basin/01013500/figures/
```

---

## TimesFM (optional)

TimesFM requires a separate Python 3.11 environment. See [INSTRUCTIONS.md](INSTRUCTIONS.md) for setup.

---

## Requirements

```
numpy pandas scipy matplotlib tqdm scikit-learn statsmodels xgboost torch joblib jupyter ipykernel
```

Full `requirements.txt` is included in the repository.
