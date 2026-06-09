"""
Basin-by-basin, memory-safe LSTM A/B experiment on the 531-basin CAMELS benchmark.

A = target-memory allowed
    - forcing history + static basin attributes + lagged qobs input

B = target-memory forbidden
    - forcing history + static basin attributes
    - NO past qobs input

Design principles
-----------------
1. No mega dataframe across basins.
2. No precomputed all-window dataset.
3. Each basin is stored independently.
4. Sample references are lightweight: (gauge_id, split, idx).
5. Sequence windows are sliced lazily in __getitem__.
6. Global normalization stats are computed by streaming across basins.
7. Static attributes are fused separately, not repeated across timesteps.
"""

from __future__ import annotations

import argparse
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

BATCH_SIZE = 64
HIDDEN_SIZE = 256
NUM_LAYERS = 2
DROPOUT = 0.2
LR = 1e-3
EPOCHS = 20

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

FIXED_PLOT_BASINS = [
    "01013500",
    "09497800",
    "13331500",
    "06332515",
    "07291000",
]

PLOT_START = "2000-01-01"
PLOT_END   = "2001-12-31"

PROJECT_ROOT = DATA_RAW.parents[1]
LOGS_ROOT = PROJECT_ROOT / "logs" / "lstm_ab"


# ---------------------------------------------------------------------
# Console tee logger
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


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def load_benchmark_ids() -> List[str]:
    path = DATA_RAW / "531_basin_ids.txt"
    with open(path) as f:
        basin_ids = [line.strip().zfill(8) for line in f if line.strip()]
    if MAX_BASINS is not None:
        basin_ids = basin_ids[:MAX_BASINS]
    return basin_ids


def load_static_metadata() -> pd.DataFrame:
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


def make_run_dir(mode: str) -> Tuple[str, Path]:
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = LOGS_ROOT / f"{run_id}_{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)
    return run_id, run_dir


def save_run_metadata(run_id: str, run_dir: Path, mode: str):
    meta = {
        "run_id": run_id,
        "mode": mode,
        "model_family": "lstm_ab_basin_by_basin",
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
        "note": "No mega dataframe. Per-basin arrays. Lazy slicing.",
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(meta, f, indent=2)


def add_qobs_lag(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # log1p so the lag feature is in the same space as the log1p-normalised target
    out["qobs_lag1"] = np.log1p(out["qobs_mm"].shift(1))
    return out


# ---------------------------------------------------------------------
# Streaming normalization stats
# ---------------------------------------------------------------------

def compute_global_feature_stats(
    basin_frames: Dict[str, pd.DataFrame],
    feature_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute global mean/std across basins without concatenating them.
    """
    total_count = 0
    sum_vec = np.zeros(len(feature_cols), dtype=np.float64)
    sumsq_vec = np.zeros(len(feature_cols), dtype=np.float64)

    for df in basin_frames.values():
        arr = df[feature_cols].to_numpy(dtype=np.float64, copy=False)
        total_count += arr.shape[0]
        sum_vec += arr.sum(axis=0)
        sumsq_vec += np.square(arr).sum(axis=0)

    means = sum_vec / max(total_count, 1)
    vars_ = (sumsq_vec / max(total_count, 1)) - np.square(means)
    vars_ = np.maximum(vars_, 1e-12)
    stds = np.sqrt(vars_)

    stds[np.isnan(stds)] = 1.0
    stds[stds == 0.0] = 1.0
    means[np.isnan(means)] = 0.0

    return means.astype(np.float32), stds.astype(np.float32)


def compute_global_static_stats(
    static_vectors: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute static mean/std without concatenating basin time series.
    """
    mat = np.stack(list(static_vectors.values()), axis=0).astype(np.float64)
    means = mat.mean(axis=0)
    stds = mat.std(axis=0)

    stds[np.isnan(stds)] = 1.0
    stds[stds == 0.0] = 1.0
    means[np.isnan(means)] = 0.0

    return means.astype(np.float32), stds.astype(np.float32)


# ---------------------------------------------------------------------
# Basin preparation
# ---------------------------------------------------------------------

def prepare_all_basins(ab_mode: str = "B"):
    """
    Prepare per-basin arrays only. No mega dataset.
    """
    basin_ids = load_benchmark_ids()
    static_df = load_static_metadata()

    print(f"[INFO] Preparing all basins for LSTM-{ab_mode}")
    print(f"[INFO] Benchmark basins requested: {len(basin_ids)}")
    print(f"[INFO] Device: {DEVICE}")

    feature_cols = BASE_DYNAMIC.copy()
    if ab_mode == "A":
        feature_cols += ["qobs_lag1"]

    usable = {}
    failures = []

    # pass 1: load and keep per-basin train/test frames + static vec
    for i, gid in enumerate(tqdm(basin_ids, desc=f"Loading basins for LSTM-{ab_mode}"), start=1):
        try:
            if gid not in static_df.index:
                failures.append((gid, "missing static metadata"))
                continue

            df = load_basin(gid)

            if ab_mode == "A":
                df = add_qobs_lag(df)

            needed_static = [c for c in STATIC_FEATURES if c in static_df.columns]
            static_vec = static_df.loc[gid, needed_static].to_numpy(dtype=np.float32)

            if np.isnan(static_vec).any():
                failures.append((gid, "static metadata contains NaN"))
                continue

            needed_cols = feature_cols + ["qobs_mm"]
            for col in needed_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            df = df.dropna(subset=needed_cols)

            train_df = df.loc[TRAIN_START:TRAIN_END, needed_cols].copy()
            test_df = df.loc[TEST_START:TEST_END, needed_cols].copy()

            if len(train_df) <= SEQ_LEN or len(test_df) <= SEQ_LEN:
                failures.append((gid, "too few rows after preprocessing"))
                continue

            usable[gid] = {
                "train_df": train_df,
                "test_df": test_df,
                "static_vec": static_vec,
            }

            if i % 50 == 0:
                print(f"[STATUS] Loaded {i}/{len(basin_ids)} basins")

        except Exception as e:
            failures.append((gid, str(e)))
            print(f"[WARN] Failed basin {gid}: {e}")

    if len(usable) == 0:
        raise RuntimeError("No usable basins after preprocessing.")

    # pass 2: compute global stats by streaming over per-basin train frames
    dyn_means, dyn_stds = compute_global_feature_stats(
        {gid: obj["train_df"] for gid, obj in usable.items()},
        feature_cols,
    )
    static_means, static_stds = compute_global_static_stats(
        {gid: obj["static_vec"] for gid, obj in usable.items()}
    )

    # pass 3: convert each basin to compact arrays and discard dataframes
    basin_data = {}

    for gid, obj in usable.items():
        train_df = obj["train_df"]
        test_df = obj["test_df"]
        static_vec = obj["static_vec"]

        train_x = train_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
        # log1p-normalise target so all basins contribute equally to MSE loss
        train_y = np.log1p(train_df["qobs_mm"].to_numpy(dtype=np.float32, copy=True))
        train_dates = train_df.index.astype(str).to_numpy()

        test_x = test_df[feature_cols].to_numpy(dtype=np.float32, copy=True)
        # test_y stays in original mm/day for NSE evaluation
        test_y = test_df["qobs_mm"].to_numpy(dtype=np.float32, copy=True)
        test_dates = test_df.index.astype(str).to_numpy()

        train_x = (train_x - dyn_means) / dyn_stds
        test_x = (test_x - dyn_means) / dyn_stds
        static_norm = (static_vec - static_means) / static_stds

        basin_data[gid] = {
            "train_x": train_x,
            "train_y": train_y,
            "train_dates": train_dates,
            "test_x": test_x,
            "test_y": test_y,
            "test_dates": test_dates,
            "static": static_norm.astype(np.float32),
        }

    print(f"[INFO] Usable basins after prep: {len(basin_data)}")
    print(f"[INFO] Dynamic feature count: {len(feature_cols)}")
    print(f"[INFO] Static feature count: {len(STATIC_FEATURES)}")

    return basin_data, feature_cols, len(STATIC_FEATURES), failures


# ---------------------------------------------------------------------
# Basin-by-basin lazy dataset
# ---------------------------------------------------------------------

class BasinSequenceDataset(Dataset):
    """
    Basin-by-basin storage, global sample index.

    Stores only:
    - per-basin arrays
    - list of (gauge_id, split_idx)
    """

    def __init__(
        self,
        basin_data: Dict[str, Dict[str, np.ndarray]],
        split: str,
        seq_len: int = SEQ_LEN,
    ):
        self.basin_data = basin_data
        self.split = split
        self.seq_len = seq_len
        self.samples: List[Tuple[str, int]] = []

        x_key = f"{split}_x"
        for gid, obj in basin_data.items():
            n = obj[x_key].shape[0]
            for idx in range(seq_len, n):
                self.samples.append((gid, idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        gid, row_idx = self.samples[idx]
        obj = self.basin_data[gid]

        x = obj[f"{self.split}_x"][row_idx - self.seq_len:row_idx]   # [seq_len, dyn_dim]
        y = obj[f"{self.split}_y"][row_idx]
        dt = obj[f"{self.split}_dates"][row_idx]
        s = obj["static"]

        return (
            torch.from_numpy(x),
            torch.from_numpy(s),
            torch.tensor(y, dtype=torch.float32),
            gid,
            dt,
        )


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------

class LSTMModel(nn.Module):
    """
    Dynamic sequence through LSTM.
    Static vector fused at the head.
    """

    def __init__(
        self,
        dynamic_input_size: int,
        static_input_size: int,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        static_proj_size: int = 32,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=dynamic_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        self.static_proj = nn.Sequential(
            nn.Linear(static_input_size, static_proj_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.head = nn.Linear(hidden_size + static_proj_size, 1)

    def forward(self, x_dyn, x_static):
        out, _ = self.lstm(x_dyn)
        last = out[:, -1, :]
        last = self.dropout(last)

        s = self.static_proj(x_static)
        fused = torch.cat([last, s], dim=1)

        yhat = self.head(fused).squeeze(-1)
        return yhat


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_single_mode(predictions: pd.DataFrame,
                     gauge_id: str,
                     mode: str,
                     plot_dir: Path,
                     start_date: Optional[str] = PLOT_START,
                     end_date: Optional[str] = PLOT_END):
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

    plt.figure(figsize=(14, 5))
    plt.plot(sub["date"], sub["y_true"], label="Actual", linewidth=1.6)
    plt.plot(sub["date"], sub["y_pred"], label=f"LSTM-{mode}", linewidth=1.2)
    plt.title(f"Actual vs LSTM-{mode} | Basin {gauge_id}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()

    out_path = plot_dir / f"lstm_{mode}_basin_{gauge_id}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved plot: {out_path}")


# ---------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------

def train_one_model(ab_mode: str = "B"):
    basin_data, feature_cols, static_dim, prep_failures = prepare_all_basins(ab_mode=ab_mode)

    train_ds = BasinSequenceDataset(
        basin_data=basin_data,
        split="train",
        seq_len=SEQ_LEN,
    )
    test_ds = BasinSequenceDataset(
        basin_data=basin_data,
        split="test",
        seq_len=SEQ_LEN,
    )

    print(f"[INFO] LSTM-{ab_mode} train samples: {len(train_ds)}")
    print(f"[INFO] LSTM-{ab_mode} test samples:  {len(test_ds)}")

    _nw = min(8, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=_nw,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=_nw > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=_nw,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=_nw > 0,
    )

    model = LSTMModel(
        dynamic_input_size=len(feature_cols),
        static_input_size=static_dim,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = nn.MSELoss()

    loss_history = []

    model.train()
    for epoch in range(1, EPOCHS + 1):
        running = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"LSTM-{ab_mode} Epoch {epoch}/{EPOCHS}")
        for x_dyn, x_static, yb, _, _ in pbar:
            x_dyn = x_dyn.to(DEVICE, non_blocking=True)
            x_static = x_static.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            pred = model(x_dyn, x_static)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

            running += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{running / n_batches:.5f}")

        epoch_loss = running / max(n_batches, 1)
        loss_history.append({"epoch": epoch, "train_loss": epoch_loss})
        print(f"[INFO] LSTM-{ab_mode} epoch {epoch} mean train loss: {epoch_loss:.6f}")
        scheduler.step()

    model.eval()
    preds_by_basin = {}
    obs_by_basin = {}
    pred_rows = []

    with torch.no_grad():
        for x_dyn, x_static, yb, gids, dates in tqdm(test_loader, desc=f"Evaluating LSTM-{ab_mode}"):
            x_dyn = x_dyn.to(DEVICE, non_blocking=True)
            x_static = x_static.to(DEVICE, non_blocking=True)

            pred = model(x_dyn, x_static).cpu().numpy()
            obs = yb.numpy()

            for p, o, gid, dt in zip(pred, obs, gids, dates):
                # expm1 inverts the log1p applied to train_y; test_y is raw mm/day
                p_mm = float(np.expm1(p))
                o_mm = float(o)
                preds_by_basin.setdefault(gid, []).append(p_mm)
                obs_by_basin.setdefault(gid, []).append(o_mm)
                pred_rows.append({
                    "gauge_id": gid,
                    "variant": ab_mode,
                    "date": dt,
                    "y_true": o_mm,
                    "y_pred": p_mm,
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
# Single-mode runner
# ---------------------------------------------------------------------

def run_mode(mode: str):
    run_id, run_dir = make_run_dir(mode)
    save_run_metadata(run_id, run_dir, mode)

    model, out_df, pred_df, loss_df, fail_df_rows = train_one_model(ab_mode=mode)

    label = "LSTM-A (target-memory allowed)" if mode == "A" else "LSTM-B (benchmark-faithful)"
    summary_df = pd.DataFrame([
        summarize_basin_nse(out_df, label, len(fail_df_rows))
    ])

    print("\n" + "=" * 130)
    print(f"LSTM {mode} SUMMARY")
    print("=" * 130)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print("=" * 130)

    pred_df = pred_df.copy()
    pred_df["run_id"] = run_id

    fail_df = pd.DataFrame(fail_df_rows)

    out_df.to_csv(run_dir / f"lstm_{mode}_basin_results.csv", index=False)
    summary_df.to_csv(run_dir / f"lstm_{mode}_summary.csv", index=False)
    pred_df.to_csv(run_dir / "predictions_long.csv", index=False)
    loss_df.to_csv(run_dir / "training_loss.csv", index=False)
    fail_df.to_csv(run_dir / "lstm_failures.csv", index=False)
    torch.save(model.state_dict(), run_dir / f"lstm_{mode}.pt")

    print("[INFO] Saved:")
    print(f" - {run_dir / f'lstm_{mode}_basin_results.csv'}")
    print(f" - {run_dir / f'lstm_{mode}_summary.csv'}")
    print(f" - {run_dir / 'predictions_long.csv'}")
    print(f" - {run_dir / 'training_loss.csv'}")
    print(f" - {run_dir / 'lstm_failures.csv'}")
    print(f" - {run_dir / f'lstm_{mode}.pt'}")

    plot_dir = run_dir / "plots"
    for gid in FIXED_PLOT_BASINS:
        try:
            plot_single_mode(pred_df, gid, mode, plot_dir)
        except Exception as e:
            print(f"[WARN] Failed to plot basin {gid}: {e}")

    return summary_df, pred_df, run_dir


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["A", "B"], required=True)
    args = parser.parse_args()

    run_id, run_dir = make_run_dir(args.mode)
    console_log_path = run_dir / "console.log"
    save_run_metadata(run_id, run_dir, args.mode)

    with open(console_log_path, "w") as log_f:
        tee = Tee(sys.__stdout__, log_f)
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = tee, tee
        try:
            print(f"[INFO] Console log file: {console_log_path}")
            print(f"[INFO] Running mode: {args.mode}")

            model, out_df, pred_df, loss_df, fail_df_rows = train_one_model(ab_mode=args.mode)

            label = "LSTM-A (target-memory allowed)" if args.mode == "A" else "LSTM-B (benchmark-faithful)"
            summary_df = pd.DataFrame([
                summarize_basin_nse(out_df, label, len(fail_df_rows))
            ])

            print("\n" + "=" * 130)
            print(f"LSTM {args.mode} SUMMARY")
            print("=" * 130)
            print(summary_df.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
            print("=" * 130)

            pred_df = pred_df.copy()
            pred_df["run_id"] = run_id
            fail_df = pd.DataFrame(fail_df_rows)

            out_df.to_csv(run_dir / f"lstm_{args.mode}_basin_results.csv", index=False)
            summary_df.to_csv(run_dir / f"lstm_{args.mode}_summary.csv", index=False)
            pred_df.to_csv(run_dir / "predictions_long.csv", index=False)
            loss_df.to_csv(run_dir / "training_loss.csv", index=False)
            fail_df.to_csv(run_dir / "lstm_failures.csv", index=False)
            torch.save(model.state_dict(), run_dir / f"lstm_{args.mode}.pt")

            print("[INFO] Saved:")
            print(f" - {run_dir / f'lstm_{args.mode}_basin_results.csv'}")
            print(f" - {run_dir / f'lstm_{args.mode}_summary.csv'}")
            print(f" - {run_dir / 'predictions_long.csv'}")
            print(f" - {run_dir / 'training_loss.csv'}")
            print(f" - {run_dir / 'lstm_failures.csv'}")
            print(f" - {run_dir / f'lstm_{args.mode}.pt'}")

            plot_dir = run_dir / "plots"
            for gid in FIXED_PLOT_BASINS:
                try:
                    plot_single_mode(pred_df, gid, args.mode, plot_dir)
                except Exception as e:
                    print(f"[WARN] Failed to plot basin {gid}: {e}")

        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr


if __name__ == "__main__":
    main()