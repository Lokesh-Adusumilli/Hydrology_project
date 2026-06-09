"""
LSTM A/B experiment on the 531-basin CAMELS benchmark.

A = target-memory allowed
    - forcing history + static basin attributes + lagged qobs input

B = target-memory forbidden
    - forcing history + static basin attributes
    - NO past qobs input

This script builds one sample per (basin, day) using a 365-day history window.
Evaluation is per-basin NSE aggregated across basins.

This refactored version also:
- stores each run in a timestamped logs folder
- saves forecasts + actuals for every basin/date
- saves console output to console.log
- saves plots for a fixed set of benchmark basins
- saves model weights and training loss history
"""

from __future__ import annotations

import json
import random
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.paths import DATA_RAW, DATA_INTERIM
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
# Experiment settings
# ---------------------------------------------------------------------

TRAIN_START = "1980-10-01"
TRAIN_END   = "1995-09-30"
TEST_START  = "1995-10-01"
TEST_END    = "2010-09-30"

SEQ_LEN = 365

BATCH_SIZE = 128
HIDDEN_SIZE = 256
NUM_LAYERS = 2
DROPOUT = 0.4
LR = 1e-3
EPOCHS = 5

MAX_BASINS: Optional[int] = None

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

# fixed plots across all models/runs
FIXED_PLOT_BASINS = [
    "01013500",
    "09497800",
    "13331500",
    "06332515",
    "07291000",
]

PLOT_START = "2000-01-01"
PLOT_END   = "2001-12-31"


# ---------------------------------------------------------------------
# Paths for logging
# ---------------------------------------------------------------------

PROJECT_ROOT = DATA_RAW.parents[1]
LOGS_ROOT = PROJECT_ROOT / "logs" / "lstm_ab"


# ---------------------------------------------------------------------
# Console tee logger
# ---------------------------------------------------------------------

class Tee:
    """Write console output to both terminal and a file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def load_benchmark_ids() -> List[str]:
    path = DATA_RAW / "531_basin_ids.txt"
    with open(path) as f:
        basin_ids = [line.strip().zfill(8) for line in f if line.strip()]
    if MAX_BASINS is not None:
        basin_ids = basin_ids[:MAX_BASINS]
    return basin_ids


def load_static_metadata() -> pd.DataFrame:
    """
    Load the 531-basin static attribute table and force all modeling columns to numeric.
    """
    path = DATA_INTERIM / "benchmark_531_attributes.csv"
    df = pd.read_csv(path)
    df["gauge_id"] = df["gauge_id"].astype(str).str.zfill(8)

    keep_cols = ["gauge_id"] + [c for c in STATIC_FEATURES if c in df.columns]
    df = df[keep_cols].copy()

    for col in STATIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.set_index("gauge_id")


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

    return 1.0 - np.sum((obs - sim) ** 2) / denom


def report_scores(scores: Dict[str, float], label: str):
    vals = np.array([v for v in scores.values() if not np.isnan(v)])

    print("\n" + "=" * 110)
    print(label)
    print("=" * 110)
    print(f"Basins evaluated: {len(vals)}")
    if len(vals) == 0:
        print("No valid basin scores.")
        print("=" * 110)
        return

    print(f"Median NSE:       {np.median(vals):.4f}")
    print(f"Mean NSE:         {np.mean(vals):.4f}")
    print(f"Min NSE:          {np.min(vals):.4f}")
    print(f"Max NSE:          {np.max(vals):.4f}")
    print(f"NSE > 0.0:        {(vals > 0).mean() * 100:.1f}%")
    print(f"NSE > 0.5:        {(vals > 0.5).mean() * 100:.1f}%")
    print(f"NSE > 0.7:        {(vals > 0.7).mean() * 100:.1f}%")
    print("=" * 110)


def summarize_basin_nse(out_df: pd.DataFrame, label: str, failures: int) -> Dict[str, float]:
    vals = out_df["nse"].dropna().values
    return {
        "Model": label,
        "Basins evaluated": len(vals),
        "Median NSE": np.median(vals) if len(vals) else np.nan,
        "Mean NSE": np.mean(vals) if len(vals) else np.nan,
        "Min NSE": np.min(vals) if len(vals) else np.nan,
        "Max NSE": np.max(vals) if len(vals) else np.nan,
        "NSE > 0.0 (%)": (vals > 0).mean() * 100 if len(vals) else np.nan,
        "NSE > 0.5 (%)": (vals > 0.5).mean() * 100 if len(vals) else np.nan,
        "NSE > 0.7 (%)": (vals > 0.7).mean() * 100 if len(vals) else np.nan,
        "Failures": failures,
    }


def make_run_dir() -> Tuple[str, Path]:
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = LOGS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)
    return run_id, run_dir


def save_run_metadata(run_id: str, run_dir: Path):
    meta = {
        "run_id": run_id,
        "model_family": "lstm_ab",
        "device": str(DEVICE),
        "train_start": TRAIN_START,
        "train_end": TRAIN_END,
        "test_start": TEST_START,
        "test_end": TEST_END,
        "seq_len": SEQ_LEN,
        "batch_size": BATCH_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "lr": LR,
        "epochs": EPOCHS,
        "max_basins": MAX_BASINS,
        "base_dynamic": BASE_DYNAMIC,
        "static_features": STATIC_FEATURES,
        "fixed_plot_basins": FIXED_PLOT_BASINS,
        "plot_start": PLOT_START,
        "plot_end": PLOT_END,
        "note": "B is benchmark-faithful. A adds lagged qobs input.",
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(meta, f, indent=2)


def add_qobs_lag(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["qobs_lag1"] = out["qobs_mm"].shift(1)
    return out


def compute_train_stats(
    per_basin_train_frames: Dict[str, pd.DataFrame],
    feature_cols: List[str],
) -> Tuple[pd.Series, pd.Series]:
    """
    Compute feature normalization stats from training data only.
    """
    stacked = pd.concat([df[feature_cols] for df in per_basin_train_frames.values()], axis=0)

    for col in feature_cols:
        stacked[col] = pd.to_numeric(stacked[col], errors="coerce")

    means = stacked.mean(axis=0)
    stds = stacked.std(axis=0)
    stds = stds.fillna(1.0).replace(0.0, 1.0)
    means = means.fillna(0.0)

    return means, stds


# ---------------------------------------------------------------------
# Basin preparation
# ---------------------------------------------------------------------

def prepare_all_basins(ab_mode: str = "B"):
    """
    Prepare all basins for LSTM training.
    """
    basin_ids = load_benchmark_ids()
    static_df = load_static_metadata()

    print(f"[INFO] Preparing all basins for LSTM-{ab_mode}")
    print(f"[INFO] Benchmark basins requested: {len(basin_ids)}")
    print(f"[INFO] Device: {DEVICE}")
    print("[INFO] Static dtypes:")
    print(static_df.dtypes)

    basin_data = {}
    failures = []

    for i, gid in enumerate(tqdm(basin_ids, desc=f"Loading basins for LSTM-{ab_mode}"), start=1):
        try:
            df = load_basin(gid)

            if ab_mode == "A":
                df = add_qobs_lag(df)

            if gid not in static_df.index:
                failures.append((gid, "missing static metadata"))
                continue

            for col in static_df.columns:
                df[col] = static_df.loc[gid, col]

            feature_cols = BASE_DYNAMIC.copy()
            if ab_mode == "A":
                feature_cols += ["qobs_lag1"]

            for col in feature_cols + STATIC_FEATURES + ["qobs_mm"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            df = df[~df["qobs_mm"].isna()].copy()

            needed_cols = feature_cols + [c for c in STATIC_FEATURES if c in df.columns] + ["qobs_mm"]
            df = df.dropna(subset=needed_cols)

            train_df = df.loc[TRAIN_START:TRAIN_END].copy()
            test_df = df.loc[TEST_START:TEST_END].copy()

            if len(train_df) <= SEQ_LEN or len(test_df) <= SEQ_LEN:
                failures.append((gid, "too few rows after preprocessing"))
                continue

            basin_data[gid] = {
                "train": train_df,
                "test": test_df,
            }

            if i % 50 == 0:
                print(f"[STATUS] Loaded {i}/{len(basin_ids)} basins")

        except Exception as e:
            failures.append((gid, str(e)))
            print(f"[WARN] Failed basin {gid}: {e}")

    if len(basin_data) == 0:
        raise RuntimeError("No usable basins after preprocessing.")

    feature_cols = BASE_DYNAMIC.copy()
    if ab_mode == "A":
        feature_cols += ["qobs_lag1"]

    dyn_means, dyn_stds = compute_train_stats(
        {gid: obj["train"] for gid, obj in basin_data.items()},
        feature_cols
    )

    used_gids = list(basin_data.keys())
    static_used = static_df.loc[used_gids].copy()

    for col in static_used.columns:
        static_used[col] = pd.to_numeric(static_used[col], errors="coerce")

    static_means = static_used.mean(axis=0).fillna(0.0)
    static_stds = static_used.std(axis=0).fillna(1.0).replace(0.0, 1.0)

    for gid in basin_data:
        for split in ["train", "test"]:
            df = basin_data[gid][split].copy()
            df[feature_cols] = (df[feature_cols] - dyn_means) / dyn_stds
            present_static = [c for c in STATIC_FEATURES if c in df.columns]
            df[present_static] = (df[present_static] - static_means[present_static]) / static_stds[present_static]
            basin_data[gid][split] = df

    print(f"[INFO] Usable basins after prep: {len(basin_data)}")
    print(f"[INFO] Dynamic feature count: {len(feature_cols)}")
    print(f"[INFO] Static feature count: {len(STATIC_FEATURES)}")

    return basin_data, feature_cols, len(STATIC_FEATURES), failures


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------

class CamelsSequenceDataset(Dataset):
    """
    Builds sequence samples across many basins.

    Each sample:
        x_seq   : [SEQ_LEN, dynamic_dim + static_dim]
        y       : scalar qobs_mm at prediction day
        gauge_id: basin identifier
        date    : prediction date
    """

    def __init__(
        self,
        basin_data: Dict[str, Dict[str, pd.DataFrame]],
        split: str,
        feature_cols: List[str],
        static_cols: List[str],
        seq_len: int = SEQ_LEN,
    ):
        self.samples = []
        self.feature_cols = feature_cols
        self.static_cols = static_cols
        self.seq_len = seq_len

        for gid, obj in basin_data.items():
            df = obj[split].copy()
            present_static = [c for c in static_cols if c in df.columns]

            for idx in range(seq_len, len(df)):
                hist = df.iloc[idx - seq_len:idx]
                target_row = df.iloc[idx]

                x_dyn = hist[feature_cols].values.astype(np.float32)
                static_vec = target_row[present_static].values.astype(np.float32)

                static_rep = np.repeat(static_vec.reshape(1, -1), seq_len, axis=0)
                x = np.concatenate([x_dyn, static_rep], axis=1)

                y = np.float32(target_row["qobs_mm"])
                date = target_row.name

                self.samples.append((x, y, gid, str(date)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y, gid, date = self.samples[idx]
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            gid,
            date,
        )


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------

class LSTMModel(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        last = self.dropout(last)
        yhat = self.head(last).squeeze(-1)
        return yhat


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_basin_ab(predictions: pd.DataFrame,
                  gauge_id: str,
                  plot_dir: Path,
                  start_date: Optional[str] = PLOT_START,
                  end_date: Optional[str] = PLOT_END):
    """
    Plot Actual vs LSTM-A vs LSTM-B for one basin.
    """
    sub = predictions[predictions["gauge_id"] == gauge_id].copy()
    if len(sub) == 0:
        print(f"[WARN] No saved predictions available for basin {gauge_id}")
        return

    sub["date"] = pd.to_datetime(sub["date"])

    if start_date is not None:
        sub = sub[sub["date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        sub = sub[sub["date"] <= pd.to_datetime(end_date)]

    if len(sub) == 0:
        print(f"[WARN] No data in requested plot window for basin {gauge_id}")
        return

    actual = sub[sub["variant"] == "A"][["date", "y_true"]].drop_duplicates().sort_values("date")
    pred_a = sub[sub["variant"] == "A"][["date", "y_pred"]].rename(columns={"y_pred": "pred_A"}).sort_values("date")
    pred_b = sub[sub["variant"] == "B"][["date", "y_pred"]].rename(columns={"y_pred": "pred_B"}).sort_values("date")

    plot_df = actual.merge(pred_a, on="date", how="inner").merge(pred_b, on="date", how="inner")

    plt.figure(figsize=(14, 5))
    plt.plot(plot_df["date"], plot_df["y_true"], label="Actual", linewidth=1.6)
    plt.plot(plot_df["date"], plot_df["pred_A"], label="LSTM-A", linewidth=1.2)
    plt.plot(plot_df["date"], plot_df["pred_B"], label="LSTM-B", linewidth=1.2)

    plt.title(f"Actual vs LSTM-A vs LSTM-B | Basin {gauge_id}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()

    out_path = plot_dir / f"lstm_ab_basin_{gauge_id}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved plot: {out_path}")


# ---------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------

def train_one_model(ab_mode: str = "B"):
    basin_data, feature_cols, static_dim, prep_failures = prepare_all_basins(ab_mode=ab_mode)

    train_ds = CamelsSequenceDataset(
        basin_data=basin_data,
        split="train",
        feature_cols=feature_cols,
        static_cols=STATIC_FEATURES,
        seq_len=SEQ_LEN,
    )
    test_ds = CamelsSequenceDataset(
        basin_data=basin_data,
        split="test",
        feature_cols=feature_cols,
        static_cols=STATIC_FEATURES,
        seq_len=SEQ_LEN,
    )

    print(f"[INFO] LSTM-{ab_mode} train samples: {len(train_ds)}")
    print(f"[INFO] LSTM-{ab_mode} test samples:  {len(test_ds)}")

    _nw = min(8, os.cpu_count() or 1)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=_nw, pin_memory=torch.cuda.is_available(), persistent_workers=_nw > 0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=_nw, pin_memory=torch.cuda.is_available(), persistent_workers=_nw > 0)

    input_size = len(feature_cols) + static_dim
    model = LSTMModel(input_size=input_size).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    loss_history = []

    model.train()
    for epoch in range(1, EPOCHS + 1):
        running = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"LSTM-{ab_mode} Epoch {epoch}/{EPOCHS}")
        for xb, yb, _, _ in pbar:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

            running += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{running / n_batches:.5f}")

        epoch_loss = running / max(n_batches, 1)
        loss_history.append({"epoch": epoch, "train_loss": epoch_loss})
        print(f"[INFO] LSTM-{ab_mode} epoch {epoch} mean train loss: {epoch_loss:.6f}")

    model.eval()
    preds_by_basin = {}
    obs_by_basin = {}
    pred_rows = []

    with torch.no_grad():
        for xb, yb, gids, dates in tqdm(test_loader, desc=f"Evaluating LSTM-{ab_mode}"):
            xb = xb.to(DEVICE)
            pred = model(xb).cpu().numpy()
            obs = yb.numpy()

            for p, o, gid, dt in zip(pred, obs, gids, dates):
                preds_by_basin.setdefault(gid, []).append(float(p))
                obs_by_basin.setdefault(gid, []).append(float(o))
                pred_rows.append({
                    "gauge_id": gid,
                    "variant": ab_mode,
                    "date": dt,
                    "y_true": float(o),
                    "y_pred": float(p),
                })

    basin_scores = {}
    for gid in obs_by_basin:
        basin_scores[gid] = nse(np.array(obs_by_basin[gid]), np.array(preds_by_basin[gid]))

    label = "LSTM-A (target-memory allowed)" if ab_mode == "A" else "LSTM-B (benchmark-faithful)"
    report_scores(basin_scores, label)

    out = pd.DataFrame({
        "gauge_id": list(basin_scores.keys()),
        "nse": list(basin_scores.values()),
    }).sort_values("gauge_id")

    pred_df = pd.DataFrame(pred_rows).sort_values(["gauge_id", "date"])
    loss_df = pd.DataFrame(loss_history)

    failures = [{"variant": ab_mode, "gauge_id": gid, "error": err} for gid, err in prep_failures]

    return model, out, pred_df, loss_df, failures


# ---------------------------------------------------------------------
# Main A/B experiment
# ---------------------------------------------------------------------

def run_ab():
    run_id, run_dir = make_run_dir()
    save_run_metadata(run_id, run_dir)

    model_b, out_b, pred_b, loss_b, fail_b = train_one_model(ab_mode="B")
    model_a, out_a, pred_a, loss_a, fail_a = train_one_model(ab_mode="A")

    summary_df = pd.DataFrame([
        summarize_basin_nse(out_b, "LSTM-B (benchmark-faithful)", len(fail_b)),
        summarize_basin_nse(out_a, "LSTM-A (target-memory allowed)", len(fail_a)),
    ])

    print("\n" + "=" * 130)
    print("LSTM A/B SUMMARY")
    print("=" * 130)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print("=" * 130)

    predictions_df = pd.concat([pred_a, pred_b], axis=0, ignore_index=True)
    predictions_df["run_id"] = run_id

    loss_df = pd.concat([
        loss_a.assign(variant="A"),
        loss_b.assign(variant="B"),
    ], axis=0, ignore_index=True)

    fail_df = pd.DataFrame(fail_a + fail_b)

    # save outputs
    out_a.to_csv(run_dir / "lstm_A_basin_results.csv", index=False)
    out_b.to_csv(run_dir / "lstm_B_basin_results.csv", index=False)
    summary_df.to_csv(run_dir / "lstm_ab_summary.csv", index=False)
    predictions_df.to_csv(run_dir / "predictions_long.csv", index=False)
    loss_df.to_csv(run_dir / "training_loss.csv", index=False)
    fail_df.to_csv(run_dir / "lstm_failures.csv", index=False)

    torch.save(model_a.state_dict(), run_dir / "lstm_A.pt")
    torch.save(model_b.state_dict(), run_dir / "lstm_B.pt")

    print("[INFO] Saved:")
    print(f" - {run_dir / 'lstm_A_basin_results.csv'}")
    print(f" - {run_dir / 'lstm_B_basin_results.csv'}")
    print(f" - {run_dir / 'lstm_ab_summary.csv'}")
    print(f" - {run_dir / 'predictions_long.csv'}")
    print(f" - {run_dir / 'training_loss.csv'}")
    print(f" - {run_dir / 'lstm_failures.csv'}")
    print(f" - {run_dir / 'lstm_A.pt'}")
    print(f" - {run_dir / 'lstm_B.pt'}")

    plot_dir = run_dir / "plots"
    for gid in FIXED_PLOT_BASINS:
        try:
            plot_basin_ab(predictions_df, gid, plot_dir)
        except Exception as e:
            print(f"[WARN] Failed to plot basin {gid}: {e}")

    return summary_df, predictions_df, run_dir


if __name__ == "__main__":
    run_id, run_dir = make_run_dir()
    console_log_path = run_dir / "console.log"
    save_run_metadata(run_id, run_dir)

    with open(console_log_path, "w") as log_f:
        tee = Tee(sys.__stdout__, log_f)
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = tee, tee
        try:
            print(f"[INFO] Console log file: {console_log_path}")

            model_b, out_b, pred_b, loss_b, fail_b = train_one_model(ab_mode="B")
            model_a, out_a, pred_a, loss_a, fail_a = train_one_model(ab_mode="A")

            summary_df = pd.DataFrame([
                summarize_basin_nse(out_b, "LSTM-B (benchmark-faithful)", len(fail_b)),
                summarize_basin_nse(out_a, "LSTM-A (target-memory allowed)", len(fail_a)),
            ])

            print("\n" + "=" * 130)
            print("LSTM A/B SUMMARY")
            print("=" * 130)
            print(summary_df.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
            print("=" * 130)

            predictions_df = pd.concat([pred_a, pred_b], axis=0, ignore_index=True)
            predictions_df["run_id"] = run_id

            loss_df = pd.concat([
                loss_a.assign(variant="A"),
                loss_b.assign(variant="B"),
            ], axis=0, ignore_index=True)

            fail_df = pd.DataFrame(fail_a + fail_b)

            out_a.to_csv(run_dir / "lstm_A_basin_results.csv", index=False)
            out_b.to_csv(run_dir / "lstm_B_basin_results.csv", index=False)
            summary_df.to_csv(run_dir / "lstm_ab_summary.csv", index=False)
            predictions_df.to_csv(run_dir / "predictions_long.csv", index=False)
            loss_df.to_csv(run_dir / "training_loss.csv", index=False)
            fail_df.to_csv(run_dir / "lstm_failures.csv", index=False)

            torch.save(model_a.state_dict(), run_dir / "lstm_A.pt")
            torch.save(model_b.state_dict(), run_dir / "lstm_B.pt")

            print("[INFO] Saved:")
            print(f" - {run_dir / 'lstm_A_basin_results.csv'}")
            print(f" - {run_dir / 'lstm_B_basin_results.csv'}")
            print(f" - {run_dir / 'lstm_ab_summary.csv'}")
            print(f" - {run_dir / 'predictions_long.csv'}")
            print(f" - {run_dir / 'training_loss.csv'}")
            print(f" - {run_dir / 'lstm_failures.csv'}")
            print(f" - {run_dir / 'lstm_A.pt'}")
            print(f" - {run_dir / 'lstm_B.pt'}")

            plot_dir = run_dir / "plots"
            for gid in FIXED_PLOT_BASINS:
                try:
                    plot_basin_ab(predictions_df, gid, plot_dir)
                except Exception as e:
                    print(f"[WARN] Failed to plot basin {gid}: {e}")

        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr