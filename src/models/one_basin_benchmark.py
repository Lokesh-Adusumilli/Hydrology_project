from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from src.paths import DATA_RAW
from src.data.load_camels import load_basin


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------

TRAIN_START = "1980-10-01"
TRAIN_END = "1995-09-30"
TEST_START = "1995-10-01"
TEST_END = "2010-09-30"

SEQ_LEN = 365

# LSTM
BATCH_SIZE = 128
HIDDEN_SIZE = 256
NUM_LAYERS = 2
DROPOUT = 0.4
LR = 1e-3
EPOCHS = 5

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

PRCP_LAGS = list(range(1, 15))
TMAX_LAGS = list(range(1, 8))
TMIN_LAGS = list(range(1, 8))
VP_LAGS = list(range(1, 4))
ROLL_WINDOWS_PRCP = [3, 7, 14, 30]
ROLL_WINDOWS_TEMP = [7, 30]
QOBS_LAGS = list(range(1, 8))

FOURIER_PERIOD = 365.25
FOURIER_ORDER = 2
AIC_ORDER_GRID = [
    (0, 0, 0),
    (1, 0, 0),
    (0, 0, 1),
    (1, 0, 1),
    (2, 0, 0),
    (0, 1, 0),
    (1, 1, 0),
    (0, 1, 1),
    (1, 1, 1),
]

PROJECT_ROOT = DATA_RAW.parents[1]
LOGS_ROOT = PROJECT_ROOT / "logs" / "one_basin_benchmark"


# ---------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------

class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def make_run_dir(gauge_id: str) -> Tuple[str, Path]:
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = LOGS_ROOT / f"{run_id}_{gauge_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)
    return run_id, run_dir


def save_run_metadata(run_id: str, run_dir: Path, gauge_id: str):
    meta = {
        "run_id": run_id,
        "gauge_id": gauge_id,
        "train_start": TRAIN_START,
        "train_end": TRAIN_END,
        "test_start": TEST_START,
        "test_end": TEST_END,
        "seq_len": SEQ_LEN,
        "device": str(DEVICE),
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(meta, f, indent=2)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def nse(obs, sim):
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)

    mask = ~(np.isnan(obs) | np.isnan(sim))
    obs, sim = obs[mask], sim[mask]

    if len(obs) < 30:
        return np.nan

    denom = np.sum((obs - obs.mean()) ** 2)
    if denom < 1e-10:
        return np.nan

    return float(1.0 - np.sum((obs - sim) ** 2) / denom)


def smape(obs, sim):
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)

    mask = ~(np.isnan(obs) | np.isnan(sim))
    obs, sim = obs[mask], sim[mask]

    if len(obs) == 0:
        return np.nan

    denom = np.abs(obs) + np.abs(sim) + 1e-8
    return float(100.0 * np.mean(2.0 * np.abs(sim - obs) / denom))


def build_fourier_terms(index: pd.DatetimeIndex,
                        period: float = FOURIER_PERIOD,
                        order: int = FOURIER_ORDER) -> pd.DataFrame:
    t = np.arange(len(index), dtype=float)
    out = {}
    for k in range(1, order + 1):
        out[f"sin_{k}"] = np.sin(2.0 * np.pi * k * t / period)
        out[f"cos_{k}"] = np.cos(2.0 * np.pi * k * t / period)
    return pd.DataFrame(out, index=index)


def add_exogenous_memory_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for lag in PRCP_LAGS:
        out[f"PRCP_lag_{lag}"] = out["PRCP(mm/day)"].shift(lag)
    for lag in TMAX_LAGS:
        out[f"Tmax_lag_{lag}"] = out["Tmax(C)"].shift(lag)
    for lag in TMIN_LAGS:
        out[f"Tmin_lag_{lag}"] = out["Tmin(C)"].shift(lag)
    for lag in VP_LAGS:
        out[f"Vp_lag_{lag}"] = out["Vp(Pa)"].shift(lag)

    for w in ROLL_WINDOWS_PRCP:
        out[f"PRCP_sum_{w}"] = out["PRCP(mm/day)"].rolling(window=w).sum()

    for w in ROLL_WINDOWS_TEMP:
        out[f"Tmax_mean_{w}"] = out["Tmax(C)"].rolling(window=w).mean()
        out[f"Tmin_mean_{w}"] = out["Tmin(C)"].rolling(window=w).mean()

    for w in [7, 30]:
        out[f"Vp_mean_{w}"] = out["Vp(Pa)"].rolling(window=w).mean()

    out["month"] = out.index.month
    out["dayofyear_sin"] = np.sin(2.0 * np.pi * out.index.dayofyear / 365.25)
    out["dayofyear_cos"] = np.cos(2.0 * np.pi * out.index.dayofyear / 365.25)

    fourier = build_fourier_terms(out.index)
    out = pd.concat([out, fourier], axis=1)

    return out


def add_qobs_lag1(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["qobs_lag1"] = out["qobs_mm"].shift(1)
    return out


def add_qobs_lags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for lag in QOBS_LAGS:
        out[f"QOBS_lag_{lag}"] = out["qobs_mm"].shift(lag)
    return out


# ---------------------------------------------------------------------
# Static attributes from raw CAMELS files
# ---------------------------------------------------------------------

def load_static_metadata_raw() -> pd.DataFrame:
    attr_files = [
        "camels_clim.txt",
        "camels_geol.txt",
        "camels_hydro.txt",
        "camels_soil.txt",
        "camels_topo.txt",
        "camels_vege.txt",
    ]

    parts = []
    for fname in attr_files:
        path = DATA_RAW / fname
        df = pd.read_csv(path, sep=";", dtype={"gauge_id": str})
        df["gauge_id"] = (
            df["gauge_id"]
            .astype(str)
            .str.strip()
            .str.replace(".0", "", regex=False)
            .str.zfill(8)
        )
        parts.append(df.set_index("gauge_id"))

    merged = pd.concat(parts, axis=1)

    keep_cols = [c for c in STATIC_FEATURES if c in merged.columns]
    out = merged[keep_cols].copy()

    for col in keep_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def prepare_one_basin(gauge_id: str) -> Tuple[pd.DataFrame, pd.Series]:
    static_df = load_static_metadata_raw()

    if gauge_id not in static_df.index:
        example_ids = static_df.index[:10].tolist()
        raise ValueError(f"Gauge {gauge_id} not found in raw static metadata. Example IDs: {example_ids}")

    df = load_basin(gauge_id).copy()
    static_row = static_df.loc[gauge_id].copy()

    needed = BASE_DYNAMIC + ["qobs_mm"]
    for col in needed:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=needed)
    return df, static_row


# ---------------------------------------------------------------------
# SARIMAX
# ---------------------------------------------------------------------

def run_sarimax_one_basin(gauge_id: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df, _ = prepare_one_basin(gauge_id)
    df = add_exogenous_memory_features(df)

    exog_cols = []
    exog_cols.extend(BASE_DYNAMIC)
    exog_cols.extend([c for c in df.columns if c.startswith("PRCP_lag_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Tmax_lag_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Tmin_lag_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Vp_lag_")])
    exog_cols.extend([c for c in df.columns if c.startswith("PRCP_sum_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Tmax_mean_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Tmin_mean_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Vp_mean_")])
    exog_cols.extend([c for c in df.columns if c.startswith("sin_") or c.startswith("cos_")])

    df = df.dropna(subset=exog_cols + ["qobs_mm"])

    train_df = df.loc[TRAIN_START:TRAIN_END].copy()
    test_df = df.loc[TEST_START:TEST_END].copy()

    model_b = SARIMAX(
        endog=train_df["qobs_mm"],
        exog=train_df[exog_cols],
        order=(0, 0, 0),
        seasonal_order=(0, 0, 0, 0),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res_b = model_b.fit(disp=False, maxiter=200)
    pred_b = res_b.get_forecast(steps=len(test_df), exog=test_df[exog_cols]).predicted_mean

    best_res = None
    best_order = None
    best_aic = np.inf

    for order in AIC_ORDER_GRID:
        try:
            model_a = SARIMAX(
                endog=train_df["qobs_mm"],
                exog=train_df[exog_cols],
                order=order,
                seasonal_order=(0, 0, 0, 0),
                trend="c",
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res_a = model_a.fit(disp=False, maxiter=200)
            if np.isfinite(res_a.aic) and res_a.aic < best_aic:
                best_aic = res_a.aic
                best_order = order
                best_res = res_a
        except Exception:
            continue

    if best_res is None:
        raise RuntimeError("SARIMAX-A failed to converge")

    pred_a = best_res.get_forecast(steps=len(test_df), exog=test_df[exog_cols]).predicted_mean

    out = pd.DataFrame({
        "date": test_df.index.astype(str),
        "gauge_id": gauge_id,
        "y_true": test_df["qobs_mm"].values,
        "sarimax_A": pred_a.values,
        "sarimax_B": pred_b.values,
    })

    metrics = pd.DataFrame([
        {
            "model": "sarimax_A",
            "nse": nse(out["y_true"], out["sarimax_A"]),
            "smape": smape(out["y_true"], out["sarimax_A"]),
            "extra": str(best_order),
        },
        {
            "model": "sarimax_B",
            "nse": nse(out["y_true"], out["sarimax_B"]),
            "smape": smape(out["y_true"], out["sarimax_B"]),
            "extra": "(0,0,0)",
        },
    ])

    return out, metrics


# ---------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------

def run_xgb_one_basin(gauge_id: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df, static_row = prepare_one_basin(gauge_id)
    df = add_exogenous_memory_features(df)
    df = add_qobs_lags(df)

    for col in STATIC_FEATURES:
        if col in static_row.index:
            df[col] = pd.to_numeric(static_row[col], errors="coerce")

    exog_memory = (
        [c for c in df.columns if c.startswith("PRCP_lag_")] +
        [c for c in df.columns if c.startswith("Tmax_lag_")] +
        [c for c in df.columns if c.startswith("Tmin_lag_")] +
        [c for c in df.columns if c.startswith("Vp_lag_")] +
        [c for c in df.columns if c.startswith("PRCP_sum_")] +
        [c for c in df.columns if c.startswith("Tmax_mean_")] +
        [c for c in df.columns if c.startswith("Tmin_mean_")] +
        [c for c in df.columns if c.startswith("Vp_mean_")] +
        ["month", "dayofyear_sin", "dayofyear_cos"]
    )

    static_present = [c for c in STATIC_FEATURES if c in df.columns]
    b_features = BASE_DYNAMIC + exog_memory + static_present
    a_features = b_features + [c for c in df.columns if c.startswith("QOBS_lag_")]

    train_df = df.loc[TRAIN_START:TRAIN_END].copy()
    test_df = df.loc[TEST_START:TEST_END].copy()

    train_b = train_df.dropna(subset=b_features + ["qobs_mm"]).copy()
    test_b = test_df.dropna(subset=b_features + ["qobs_mm"]).copy()

    model_b = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
    )
    model_b.fit(train_b[b_features], train_b["qobs_mm"])
    pred_b = model_b.predict(test_b[b_features])

    train_a = train_df.dropna(subset=a_features + ["qobs_mm"]).copy()
    test_a = test_df.dropna(subset=a_features + ["qobs_mm"]).copy()

    model_a = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
    )
    model_a.fit(train_a[a_features], train_a["qobs_mm"])
    pred_a = model_a.predict(test_a[a_features])

    out_a = pd.DataFrame({
        "date": test_a.index.astype(str),
        "y_true": test_a["qobs_mm"].values,
        "xgboost_A": pred_a,
    })
    out_b = pd.DataFrame({
        "date": test_b.index.astype(str),
        "y_true": test_b["qobs_mm"].values,
        "xgboost_B": pred_b,
    })

    out = out_a.merge(out_b[["date", "xgboost_B"]], on="date", how="inner")
    out["gauge_id"] = gauge_id

    metrics = pd.DataFrame([
        {
            "model": "xgboost_A",
            "nse": nse(out["y_true"], out["xgboost_A"]),
            "smape": smape(out["y_true"], out["xgboost_A"]),
            "extra": f"{len(a_features)} features",
        },
        {
            "model": "xgboost_B",
            "nse": nse(out["y_true"], out["xgboost_B"]),
            "smape": smape(out["y_true"], out["xgboost_B"]),
            "extra": f"{len(b_features)} features",
        },
    ])

    return out, metrics


# ---------------------------------------------------------------------
# LSTM
# ---------------------------------------------------------------------

class OneBasinSequenceDataset(Dataset):
    def __init__(self, x_dyn, x_static, y, dates, seq_len=SEQ_LEN):
        self.x_dyn = x_dyn
        self.x_static = x_static
        self.y = y
        self.dates = dates
        self.seq_len = seq_len
        self.indices = list(range(seq_len, len(y)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        x_seq = self.x_dyn[t - self.seq_len:t]
        y = self.y[t]
        dt = self.dates[t]
        return (
            torch.from_numpy(x_seq),
            torch.from_numpy(self.x_static),
            torch.tensor(y, dtype=torch.float32),
            dt,
        )


class OneBasinLSTM(nn.Module):
    def __init__(self, dynamic_input_size, static_input_size, static_proj_size=32):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=dynamic_input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.static_proj = nn.Sequential(
            nn.Linear(static_input_size, static_proj_size),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )
        self.head = nn.Linear(HIDDEN_SIZE + static_proj_size, 1)

    def forward(self, x_dyn, x_static):
        out, _ = self.lstm(x_dyn)
        last = self.dropout(out[:, -1, :])
        s = self.static_proj(x_static)
        fused = torch.cat([last, s], dim=1)
        return self.head(fused).squeeze(-1)


def run_lstm_one_basin(gauge_id: str, mode: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df, static_row = prepare_one_basin(gauge_id)

    if mode == "A":
        df = add_qobs_lag1(df)

    feature_cols = BASE_DYNAMIC.copy()
    if mode == "A":
        feature_cols += ["qobs_lag1"]

    needed = feature_cols + ["qobs_mm"]
    df = df.dropna(subset=needed)

    train_df = df.loc[TRAIN_START:TRAIN_END, needed].copy()
    test_df = df.loc[TEST_START:TEST_END, needed].copy()

    train_x = train_df[feature_cols].to_numpy(dtype=np.float32)
    test_x = test_df[feature_cols].to_numpy(dtype=np.float32)
    train_y = train_df["qobs_mm"].to_numpy(dtype=np.float32)
    test_y = test_df["qobs_mm"].to_numpy(dtype=np.float32)

    means = train_x.mean(axis=0)
    stds = train_x.std(axis=0)
    stds[stds == 0.0] = 1.0

    train_x = (train_x - means) / stds
    test_x = (test_x - means) / stds

    static_vec = static_row.to_numpy(dtype=np.float32)
    static_means = np.nanmean(static_vec)
    static_std = np.nanstd(static_vec)
    if not np.isfinite(static_std) or static_std == 0:
        static_std = 1.0
    static_vec = np.nan_to_num((static_vec - static_means) / static_std).astype(np.float32)

    train_ds = OneBasinSequenceDataset(
        x_dyn=train_x,
        x_static=static_vec,
        y=train_y,
        dates=train_df.index.astype(str).to_numpy(),
    )
    test_ds = OneBasinSequenceDataset(
        x_dyn=test_x,
        x_static=static_vec,
        y=test_y,
        dates=test_df.index.astype(str).to_numpy(),
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = OneBasinLSTM(
        dynamic_input_size=len(feature_cols),
        static_input_size=len(STATIC_FEATURES),
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(1, EPOCHS + 1):
        running = 0.0
        n_batches = 0
        pbar = tqdm(train_loader, desc=f"LSTM-{mode} Epoch {epoch}/{EPOCHS}")
        for x_dyn, x_static, yb, _ in pbar:
            x_dyn = x_dyn.to(DEVICE)
            x_static = x_static.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            pred = model(x_dyn, x_static)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

            running += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{running / n_batches:.5f}")

    model.eval()
    rows = []
    with torch.no_grad():
        for x_dyn, x_static, yb, dates in test_loader:
            x_dyn = x_dyn.to(DEVICE)
            x_static = x_static.to(DEVICE)
            pred = model(x_dyn, x_static).cpu().numpy()

            for dt, yt, yp in zip(dates, yb.numpy(), pred):
                rows.append({
                    "date": dt,
                    "y_true": float(yt),
                    f"lstm_{mode}": float(yp),
                })

    out = pd.DataFrame(rows)
    metrics = pd.DataFrame([
        {
            "model": f"lstm_{mode}",
            "nse": nse(out["y_true"], out[f"lstm_{mode}"]),
            "smape": smape(out["y_true"], out[f"lstm_{mode}"]),
            "extra": f"{EPOCHS} epochs",
        }
    ])

    return out, metrics


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_all_models(merged: pd.DataFrame, gauge_id: str, run_dir: Path):
    df = merged.copy()
    df["date"] = pd.to_datetime(df["date"])

    plt.figure(figsize=(16, 7))
    plt.plot(df["date"], df["y_true"], label="Actual", linewidth=2.0)

    model_cols = [c for c in df.columns if c not in ["date", "gauge_id", "y_true"]]
    for col in model_cols:
        plt.plot(df["date"], df[col], label=col, linewidth=1.0)

    plt.title(f"One-basin benchmark | Basin {gauge_id}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(run_dir / "plots" / f"all_models_{gauge_id}.png", dpi=200, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gauge_id", required=True, help="8-digit gauge id, e.g. 01013500")
    args = parser.parse_args()

    gauge_id = str(args.gauge_id).zfill(8)
    run_id, run_dir = make_run_dir(gauge_id)
    save_run_metadata(run_id, run_dir, gauge_id)

    console_log_path = run_dir / "console.log"
    with open(console_log_path, "w") as log_f:
        tee = Tee(sys.__stdout__, log_f)
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = tee, tee
        try:
            print(f"[INFO] Run ID: {run_id}")
            print(f"[INFO] Gauge: {gauge_id}")
            print(f"[INFO] Device: {DEVICE}")
            print(f"[INFO] Console log: {console_log_path}")

            sarimax_pred, sarimax_metrics = run_sarimax_one_basin(gauge_id)
            xgb_pred, xgb_metrics = run_xgb_one_basin(gauge_id)
            lstm_b_pred, lstm_b_metrics = run_lstm_one_basin(gauge_id, mode="B")
            lstm_a_pred, lstm_a_metrics = run_lstm_one_basin(gauge_id, mode="A")

            lstm_pred = lstm_a_pred.merge(
                lstm_b_pred[["date", "lstm_B"]],
                on="date",
                how="inner"
            )
            lstm_pred["gauge_id"] = gauge_id

            merged = sarimax_pred.merge(
                xgb_pred.drop(columns=["gauge_id", "y_true"]),
                on="date",
                how="inner"
            ).merge(
                lstm_pred.drop(columns=["gauge_id", "y_true"]),
                on="date",
                how="inner"
            )

            metrics = pd.concat(
                [sarimax_metrics, xgb_metrics, lstm_a_metrics, lstm_b_metrics],
                ignore_index=True
            ).sort_values("nse", ascending=False)

            print("\n" + "=" * 110)
            print(f"ONE-BASIN BENCHMARK | {gauge_id}")
            print("=" * 110)
            print(metrics.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
            print("=" * 110)

            print("\n" + "=" * 110)
            print("sMAPE SUMMARY")
            print("=" * 110)
            print(metrics[["model", "smape"]].sort_values("smape").to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
            print("=" * 110)

            sarimax_pred.to_csv(run_dir / "sarimax_predictions.csv", index=False)
            xgb_pred.to_csv(run_dir / "xgboost_predictions.csv", index=False)
            lstm_pred.to_csv(run_dir / "lstm_predictions.csv", index=False)
            merged.to_csv(run_dir / "all_model_predictions.csv", index=False)
            metrics.to_csv(run_dir / "summary_metrics.csv", index=False)

            plot_all_models(merged, gauge_id, run_dir)

            print("[INFO] Saved outputs:")
            print(f" - {run_dir / 'sarimax_predictions.csv'}")
            print(f" - {run_dir / 'xgboost_predictions.csv'}")
            print(f" - {run_dir / 'lstm_predictions.csv'}")
            print(f" - {run_dir / 'all_model_predictions.csv'}")
            print(f" - {run_dir / 'summary_metrics.csv'}")
            print(f" - {run_dir / 'plots' / f'all_models_{gauge_id}.png'}")

        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr


if __name__ == "__main__":
    main()