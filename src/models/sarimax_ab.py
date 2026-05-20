"""
SARIMAX A/B experiment on the 531-basin CAMELS benchmark.

A = target-memory allowed
    - endogenous ARIMA structure enabled
    - exogenous forcing memory features included

B = target-memory forbidden
    - no endogenous ARIMA structure
    - exogenous forcing memory features still included

Important note
--------------
Standard SARIMAX does NOT support AR/MA terms directly on exogenous variables.
To give exogenous variables memory, we explicitly construct:
    - lagged exogenous features
    - rolling exogenous summaries
    - seasonal Fourier harmonics

Thus:
    A = endogenous memory + exogenous memory
    B = exogenous memory only

This refactored version also:
    - stores each run in a timestamped logs folder
    - saves forecasts + actuals for every basin/date
    - saves console output to console.log
    - saves plots for a fixed set of benchmark basins
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.paths import DATA_RAW, DATA_INTERIM
from src.data.load_camels import load_basin


# ---------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------

TRAIN_START = "1980-10-01"
TRAIN_END   = "1995-09-30"
TEST_START  = "1995-10-01"
TEST_END    = "2010-09-30"

BASE_EXOG = [
    "PRCP(mm/day)",
    "SRAD(W/m2)",
    "Tmax(C)",
    "Tmin(C)",
    "Vp(Pa)",
]

# exogenous memory
PRCP_LAGS = list(range(1, 15))   # 1..14
TMAX_LAGS = list(range(1, 8))    # 1..7
TMIN_LAGS = list(range(1, 8))    # 1..7
VP_LAGS   = list(range(1, 4))    # 1..3

ROLL_WINDOWS_PRCP = [3, 7, 14, 30]
ROLL_WINDOWS_TEMP = [7, 30]

FOURIER_PERIOD = 365.25
FOURIER_ORDER = 2

# Small AIC search space for A-track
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

# Fixed plotting basins across all runs.
# Replace these with your preferred canonical 5 if needed.
FIXED_PLOT_BASINS = [
    "01013500",
    "09497800",
    "13331500",
    "06332515",
    "07291000",
]

# Optional plot window. Set to None to plot full test range.
PLOT_START = "2000-01-01"
PLOT_END = "2001-12-31"

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------
# Paths for logging
# ---------------------------------------------------------------------

PROJECT_ROOT = DATA_RAW.parents[1]
LOGS_ROOT = PROJECT_ROOT / "logs" / "sarimax_ab"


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
# Helper classes / utilities
# ---------------------------------------------------------------------

@dataclass
class BasinResult:
    gauge_id: str
    variant: str   # "A" or "B"
    nse: float
    best_order: Optional[Tuple[int, int, int]]
    aic: Optional[float]
    n_train: int
    n_test: int
    status: str


def load_benchmark_ids() -> List[str]:
    """Load the exact 531 benchmark basin IDs from local disk."""
    path = DATA_RAW / "531_basin_ids.txt"
    with open(path) as f:
        return [line.strip().zfill(8) for line in f if line.strip()]


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    """Nash-Sutcliffe Efficiency computed per basin."""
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


def build_fourier_terms(index: pd.DatetimeIndex,
                        period: float = FOURIER_PERIOD,
                        order: int = FOURIER_ORDER) -> pd.DataFrame:
    """Build annual Fourier seasonal harmonics."""
    t = np.arange(len(index), dtype=float)
    out = {}
    for k in range(1, order + 1):
        out[f"sin_{k}"] = np.sin(2.0 * np.pi * k * t / period)
        out[f"cos_{k}"] = np.cos(2.0 * np.pi * k * t / period)
    return pd.DataFrame(out, index=index)


def make_run_dir() -> Tuple[str, Path]:
    """Create a timestamped run directory."""
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = LOGS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)
    return run_id, run_dir


def save_run_metadata(run_id: str, run_dir: Path):
    """Save config/metadata for reproducibility."""
    meta = {
        "run_id": run_id,
        "model_family": "sarimax_ab",
        "train_start": TRAIN_START,
        "train_end": TRAIN_END,
        "test_start": TEST_START,
        "test_end": TEST_END,
        "base_exog": BASE_EXOG,
        "prcp_lags": PRCP_LAGS,
        "tmax_lags": TMAX_LAGS,
        "tmin_lags": TMIN_LAGS,
        "vp_lags": VP_LAGS,
        "roll_windows_prcp": ROLL_WINDOWS_PRCP,
        "roll_windows_temp": ROLL_WINDOWS_TEMP,
        "fourier_period": FOURIER_PERIOD,
        "fourier_order": FOURIER_ORDER,
        "aic_order_grid": AIC_ORDER_GRID,
        "fixed_plot_basins": FIXED_PLOT_BASINS,
        "plot_start": PLOT_START,
        "plot_end": PLOT_END,
        "note": "A uses endogenous ARIMA structure; B uses exogenous-memory only.",
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(meta, f, indent=2)


# ---------------------------------------------------------------------
# Exogenous memory construction
# ---------------------------------------------------------------------

def add_exogenous_memory_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lagged and rolling exogenous features.

    This is the key mechanism that gives B-track memory WITHOUT using
    past target values.
    """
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

    fourier = build_fourier_terms(out.index)
    out = pd.concat([out, fourier], axis=1)

    return out


def get_exog_columns(df: pd.DataFrame) -> List[str]:
    """Collect the exogenous columns used in both A and B experiments."""
    exog_cols = []
    exog_cols.extend(BASE_EXOG)
    exog_cols.extend([c for c in df.columns if c.startswith("PRCP_lag_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Tmax_lag_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Tmin_lag_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Vp_lag_")])
    exog_cols.extend([c for c in df.columns if c.startswith("PRCP_sum_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Tmax_mean_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Tmin_mean_")])
    exog_cols.extend([c for c in df.columns if c.startswith("Vp_mean_")])
    exog_cols.extend([c for c in df.columns if c.startswith("sin_") or c.startswith("cos_")])
    return exog_cols


# ---------------------------------------------------------------------
# Basin data prep
# ---------------------------------------------------------------------

def prepare_basin_data(gauge_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Load one basin and prepare train/test data.
    """
    df = load_basin(gauge_id)
    df = add_exogenous_memory_features(df)

    exog_cols = get_exog_columns(df)

    df = df[~df["qobs_mm"].isna()].copy()

    train_df = df.loc[TRAIN_START:TRAIN_END].copy()
    test_df = df.loc[TEST_START:TEST_END].copy()

    train_df = train_df.dropna(subset=exog_cols + ["qobs_mm"])
    test_df = test_df.dropna(subset=exog_cols + ["qobs_mm"])

    return train_df, test_df, exog_cols


# ---------------------------------------------------------------------
# B-track: target-memory forbidden
# ---------------------------------------------------------------------

def fit_sarimax_b(train_df: pd.DataFrame,
                  test_df: pd.DataFrame,
                  exog_cols: List[str]):
    """
    B-track: no endogenous ARIMA memory.

    Note:
        This still has rich exogenous memory because the exogenous variables
        include lags and rolling summaries.
    """
    model = SARIMAX(
        endog=train_df["qobs_mm"],
        exog=train_df[exog_cols],
        order=(0, 0, 0),
        seasonal_order=(0, 0, 0, 0),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    res = model.fit(disp=False, maxiter=200)

    pred = res.get_forecast(
        steps=len(test_df),
        exog=test_df[exog_cols]
    ).predicted_mean

    return res, pred


# ---------------------------------------------------------------------
# A-track: target-memory allowed
# ---------------------------------------------------------------------

def fit_sarimax_a(train_df: pd.DataFrame,
                  test_df: pd.DataFrame,
                  exog_cols: List[str]):
    """
    A-track: endogenous ARIMA memory + exogenous memory features.

    Uses a small AIC search over ARIMA orders.
    """
    best_res = None
    best_order = None
    best_aic = np.inf

    for order in AIC_ORDER_GRID:
        try:
            model = SARIMAX(
                endog=train_df["qobs_mm"],
                exog=train_df[exog_cols],
                order=order,
                seasonal_order=(0, 0, 0, 0),
                trend="c",
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False, maxiter=200)

            if np.isfinite(res.aic) and res.aic < best_aic:
                best_aic = res.aic
                best_order = order
                best_res = res
        except Exception:
            continue

    if best_res is None:
        raise RuntimeError("No SARIMAX-A order converged for this basin")

    pred = best_res.get_forecast(
        steps=len(test_df),
        exog=test_df[exog_cols]
    ).predicted_mean

    return best_res, pred, best_order, best_aic


# ---------------------------------------------------------------------
# Basin-level runner
# ---------------------------------------------------------------------

def run_one_basin_ab(gauge_id: str) -> Tuple[BasinResult, BasinResult, pd.DataFrame, pd.DataFrame]:
    """
    Run SARIMAX-A and SARIMAX-B for one basin.

    Returns:
        basin_a, basin_b, pred_df_a, pred_df_b
    """
    train_df, test_df, exog_cols = prepare_basin_data(gauge_id)

    if len(train_df) < 365 or len(test_df) < 365:
        raise RuntimeError(f"Too few rows after preprocessing for basin {gauge_id}")

    # -------------------------
    # B-track
    # -------------------------
    res_b, pred_b = fit_sarimax_b(train_df, test_df, exog_cols)
    nse_b = nse(test_df["qobs_mm"].values, pred_b.values)

    basin_b = BasinResult(
        gauge_id=gauge_id,
        variant="B",
        nse=nse_b,
        best_order=(0, 0, 0),
        aic=float(res_b.aic) if np.isfinite(res_b.aic) else None,
        n_train=len(train_df),
        n_test=len(test_df),
        status="ok"
    )

    pred_df_b = pd.DataFrame({
        "gauge_id": gauge_id,
        "variant": "B",
        "date": test_df.index,
        "y_true": test_df["qobs_mm"].values,
        "y_pred": pred_b.values,
    })

    # -------------------------
    # A-track
    # -------------------------
    res_a, pred_a, best_order_a, best_aic_a = fit_sarimax_a(train_df, test_df, exog_cols)
    nse_a = nse(test_df["qobs_mm"].values, pred_a.values)

    basin_a = BasinResult(
        gauge_id=gauge_id,
        variant="A",
        nse=nse_a,
        best_order=best_order_a,
        aic=float(best_aic_a) if np.isfinite(best_aic_a) else None,
        n_train=len(train_df),
        n_test=len(test_df),
        status="ok"
    )

    pred_df_a = pd.DataFrame({
        "gauge_id": gauge_id,
        "variant": "A",
        "date": test_df.index,
        "y_true": test_df["qobs_mm"].values,
        "y_pred": pred_a.values,
    })

    return basin_a, basin_b, pred_df_a, pred_df_b


# ---------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------

def summarize_results(results: List[BasinResult], label: str) -> pd.DataFrame:
    vals = np.array([r.nse for r in results if r.status == "ok" and not np.isnan(r.nse)])

    return pd.DataFrame([{
        "Model": label,
        "Basins evaluated": len(vals),
        "Median NSE": np.median(vals) if len(vals) else np.nan,
        "Mean NSE": np.mean(vals) if len(vals) else np.nan,
        "Min NSE": np.min(vals) if len(vals) else np.nan,
        "Max NSE": np.max(vals) if len(vals) else np.nan,
        "NSE > 0.0 (%)": (vals > 0.0).mean() * 100 if len(vals) else np.nan,
        "NSE > 0.5 (%)": (vals > 0.5).mean() * 100 if len(vals) else np.nan,
        "NSE > 0.7 (%)": (vals > 0.7).mean() * 100 if len(vals) else np.nan,
    }])


def print_clean_summary(summary_a: pd.DataFrame, summary_b: pd.DataFrame):
    out = pd.concat([summary_a, summary_b], axis=0, ignore_index=True)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print("\n" + "=" * 120)
    print("SARIMAX A/B RESULTS")
    print("=" * 120)
    print(out.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print("=" * 120 + "\n")


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_basin_ab(predictions: pd.DataFrame,
                  gauge_id: str,
                  plot_dir: Path,
                  start_date: Optional[str] = PLOT_START,
                  end_date: Optional[str] = PLOT_END):
    """
    Plot Actual vs SARIMAX-A vs SARIMAX-B for one basin.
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
    plt.plot(plot_df["date"], plot_df["pred_A"], label="SARIMAX-A", linewidth=1.2)
    plt.plot(plot_df["date"], plot_df["pred_B"], label="SARIMAX-B", linewidth=1.2)

    plt.title(f"Actual vs SARIMAX-A vs SARIMAX-B | Basin {gauge_id}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()

    out_path = plot_dir / f"sarimax_ab_basin_{gauge_id}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved plot: {out_path}")


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def run_sarimax_ab_on_benchmark():
    run_id, run_dir = make_run_dir()
    save_run_metadata(run_id, run_dir)

    basin_ids = load_benchmark_ids()

    results_a: List[BasinResult] = []
    results_b: List[BasinResult] = []
    predictions_long: List[pd.DataFrame] = []
    failures: List[Dict[str, str]] = []

    print(f"[INFO] Run ID: {run_id}")
    print(f"[INFO] Run dir: {run_dir}")
    print(f"[INFO] Loaded benchmark basin IDs: {len(basin_ids)}")
    print("[INFO] Running SARIMAX A/B basin-by-basin")
    print("[INFO] A = target-memory allowed")
    print("[INFO] B = target-memory forbidden")
    print("[INFO] Both A and B include rich exogenous memory features")

    for i, gid in enumerate(tqdm(basin_ids, desc="Fitting SARIMAX A/B"), start=1):
        try:
            basin_a, basin_b, pred_df_a, pred_df_b = run_one_basin_ab(gid)

            results_a.append(basin_a)
            results_b.append(basin_b)
            predictions_long.append(pred_df_a)
            predictions_long.append(pred_df_b)

            if i % 25 == 0:
                print(f"[STATUS] Completed {i}/{len(basin_ids)} basins")

        except Exception as e:
            failures.append({"gauge_id": gid, "error": str(e)})
            if len(failures) <= 10:
                print(f"[WARN] Basin {gid} failed: {e}")

    summary_a = summarize_results(results_a, "SARIMAX-A (target-memory allowed)")
    summary_b = summarize_results(results_b, "SARIMAX-B (target-memory forbidden)")
    print_clean_summary(summary_a, summary_b)

    # -----------------------------------------------------------------
    # Save detailed outputs
    # -----------------------------------------------------------------

    out_a = pd.DataFrame([asdict(r) for r in results_a]).sort_values("gauge_id")
    out_b = pd.DataFrame([asdict(r) for r in results_b]).sort_values("gauge_id")
    fail_df = pd.DataFrame(failures)

    predictions_df = pd.concat(predictions_long, axis=0, ignore_index=True) if predictions_long else pd.DataFrame()
    if len(predictions_df):
        predictions_df["run_id"] = run_id

    out_a.to_csv(run_dir / "sarimax_A_basin_results.csv", index=False)
    out_b.to_csv(run_dir / "sarimax_B_basin_results.csv", index=False)
    fail_df.to_csv(run_dir / "sarimax_failures.csv", index=False)
    pd.concat([summary_a, summary_b], axis=0, ignore_index=True).to_csv(
        run_dir / "sarimax_ab_summary.csv", index=False
    )
    predictions_df.to_csv(run_dir / "predictions_long.csv", index=False)

    print("[INFO] Saved:")
    print(f" - {run_dir / 'sarimax_A_basin_results.csv'}")
    print(f" - {run_dir / 'sarimax_B_basin_results.csv'}")
    print(f" - {run_dir / 'sarimax_failures.csv'}")
    print(f" - {run_dir / 'sarimax_ab_summary.csv'}")
    print(f" - {run_dir / 'predictions_long.csv'}")
    print(f"[INFO] Failures: {len(failures)}")

    # -----------------------------------------------------------------
    # Save fixed-basin plots
    # -----------------------------------------------------------------

    plot_dir = run_dir / "plots"
    for gid in FIXED_PLOT_BASINS:
        try:
            plot_basin_ab(predictions_df, gid, plot_dir)
        except Exception as e:
            print(f"[WARN] Failed to plot basin {gid}: {e}")

    return results_a, results_b, failures, predictions_df, run_dir


if __name__ == "__main__":
    run_id, run_dir = make_run_dir()
    console_log_path = run_dir / "console.log"

    # Make sure config exists even if run crashes early
    save_run_metadata(run_id, run_dir)

    with open(console_log_path, "w") as log_f:
        tee = Tee(sys.__stdout__, log_f)
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = tee, tee
        try:
            print(f"[INFO] Console log file: {console_log_path}")
            # Reuse the run dir already created above by patching globals locally
            # Simpler approach: rerun with the existing function after monkey patching.
            # We'll call the main body inline to keep the same run folder.
            basin_ids = load_benchmark_ids()

            results_a: List[BasinResult] = []
            results_b: List[BasinResult] = []
            predictions_long: List[pd.DataFrame] = []
            failures: List[Dict[str, str]] = []

            print(f"[INFO] Run ID: {run_id}")
            print(f"[INFO] Run dir: {run_dir}")
            print(f"[INFO] Loaded benchmark basin IDs: {len(basin_ids)}")
            print("[INFO] Running SARIMAX A/B basin-by-basin")
            print("[INFO] A = target-memory allowed")
            print("[INFO] B = target-memory forbidden")
            print("[INFO] Both A and B include rich exogenous memory features")

            for i, gid in enumerate(tqdm(basin_ids, desc="Fitting SARIMAX A/B"), start=1):
                try:
                    basin_a, basin_b, pred_df_a, pred_df_b = run_one_basin_ab(gid)

                    results_a.append(basin_a)
                    results_b.append(basin_b)
                    predictions_long.append(pred_df_a)
                    predictions_long.append(pred_df_b)

                    if i % 25 == 0:
                        print(f"[STATUS] Completed {i}/{len(basin_ids)} basins")

                except Exception as e:
                    failures.append({"gauge_id": gid, "error": str(e)})
                    if len(failures) <= 10:
                        print(f"[WARN] Basin {gid} failed: {e}")

            summary_a = summarize_results(results_a, "SARIMAX-A (target-memory allowed)")
            summary_b = summarize_results(results_b, "SARIMAX-B (target-memory forbidden)")
            print_clean_summary(summary_a, summary_b)

            out_a = pd.DataFrame([asdict(r) for r in results_a]).sort_values("gauge_id")
            out_b = pd.DataFrame([asdict(r) for r in results_b]).sort_values("gauge_id")
            fail_df = pd.DataFrame(failures)

            predictions_df = pd.concat(predictions_long, axis=0, ignore_index=True) if predictions_long else pd.DataFrame()
            if len(predictions_df):
                predictions_df["run_id"] = run_id

            out_a.to_csv(run_dir / "sarimax_A_basin_results.csv", index=False)
            out_b.to_csv(run_dir / "sarimax_B_basin_results.csv", index=False)
            fail_df.to_csv(run_dir / "sarimax_failures.csv", index=False)
            pd.concat([summary_a, summary_b], axis=0, ignore_index=True).to_csv(
                run_dir / "sarimax_ab_summary.csv", index=False
            )
            predictions_df.to_csv(run_dir / "predictions_long.csv", index=False)

            print("[INFO] Saved:")
            print(f" - {run_dir / 'sarimax_A_basin_results.csv'}")
            print(f" - {run_dir / 'sarimax_B_basin_results.csv'}")
            print(f" - {run_dir / 'sarimax_failures.csv'}")
            print(f" - {run_dir / 'sarimax_ab_summary.csv'}")
            print(f" - {run_dir / 'predictions_long.csv'}")
            print(f"[INFO] Failures: {len(failures)}")

            plot_dir = run_dir / "plots"
            for gid in FIXED_PLOT_BASINS:
                try:
                    plot_basin_ab(predictions_df, gid, plot_dir)
                except Exception as e:
                    print(f"[WARN] Failed to plot basin {gid}: {e}")

        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr