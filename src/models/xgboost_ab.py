"""
XGBoost A/B experiment on the 531-basin CAMELS benchmark.

A = target-memory allowed
    - forcing variables
    - forcing lags / rolling summaries
    - static basin attributes
    - qobs_mm lags

B = target-memory forbidden
    - forcing variables
    - forcing lags / rolling summaries
    - static basin attributes
    - NO qobs_mm lags

This is a global tabular model:
- all basin-days are stacked into one supervised dataset
- train/test split follows Kratzert temporal split
- evaluation is still per-basin NSE, then aggregated

This refactored version also:
- stores each run in a timestamped logs folder
- saves forecasts + actuals for every basin/date
- saves console output to console.log
- saves plots for a fixed set of benchmark basins
- saves feature importances and summary metrics
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from xgboost import XGBRegressor

from src.paths import DATA_RAW, DATA_INTERIM
from src.data.load_camels import load_basin


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------

TRAIN_START = "1980-10-01"
TRAIN_END   = "1995-09-30"
TEST_START  = "1995-10-01"
TEST_END    = "2010-09-30"

# Set to None for full 531; set to e.g. 100 for debugging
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

# exogenous memory
PRCP_LAGS = list(range(1, 15))   # 1..14
TMAX_LAGS = list(range(1, 8))    # 1..7
TMIN_LAGS = list(range(1, 8))    # 1..7
VP_LAGS   = list(range(1, 4))    # 1..3

ROLL_WINDOWS_PRCP = [3, 7, 14, 30]
ROLL_WINDOWS_TEMP = [7, 30]

# target-memory allowed only in A
QOBS_LAGS = list(range(1, 8))    # 1..7

# fixed plotting basins across all models/runs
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
LOGS_ROOT = PROJECT_ROOT / "logs" / "xgboost_ab"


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
# Utility functions
# ---------------------------------------------------------------------

def load_benchmark_ids() -> List[str]:
    with open(DATA_RAW / "531_basin_ids.txt") as f:
        basin_ids = [line.strip().zfill(8) for line in f if line.strip()]
    if MAX_BASINS is not None:
        basin_ids = basin_ids[:MAX_BASINS]
    return basin_ids


def load_static_metadata() -> pd.DataFrame:
    """
    Load benchmark 531 static attributes and coerce modeling columns to numeric.
    """
    path = DATA_INTERIM / "benchmark_531_attributes.csv"
    df = pd.read_csv(path)
    df["gauge_id"] = df["gauge_id"].astype(str).str.zfill(8)

    keep_cols = ["gauge_id"] + [c for c in STATIC_FEATURES if c in df.columns]
    df = df[keep_cols].copy()

    for col in STATIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[keep_cols].copy()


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
        "model_family": "xgboost_ab",
        "train_start": TRAIN_START,
        "train_end": TRAIN_END,
        "test_start": TEST_START,
        "test_end": TEST_END,
        "max_basins": MAX_BASINS,
        "base_dynamic": BASE_DYNAMIC,
        "static_features": STATIC_FEATURES,
        "prcp_lags": PRCP_LAGS,
        "tmax_lags": TMAX_LAGS,
        "tmin_lags": TMIN_LAGS,
        "vp_lags": VP_LAGS,
        "roll_windows_prcp": ROLL_WINDOWS_PRCP,
        "roll_windows_temp": ROLL_WINDOWS_TEMP,
        "qobs_lags": QOBS_LAGS,
        "fixed_plot_basins": FIXED_PLOT_BASINS,
        "plot_start": PLOT_START,
        "plot_end": PLOT_END,
        "xgboost_params": {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": SEED,
        }
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(meta, f, indent=2)


# ---------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------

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

    return out


def add_qobs_lags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for lag in QOBS_LAGS:
        out[f"QOBS_lag_{lag}"] = out["qobs_mm"].shift(lag)
    return out


def get_feature_sets(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    base = BASE_DYNAMIC.copy()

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

    qobs_memory = [c for c in df.columns if c.startswith("QOBS_lag_")]

    b_features = base + exog_memory + [c for c in STATIC_FEATURES if c in df.columns]
    a_features = b_features + qobs_memory

    return a_features, b_features


# ---------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------

def make_basin_design_matrix(gauge_id: str, static_row: pd.Series) -> pd.DataFrame:
    df = load_basin(gauge_id)
    df = add_exogenous_memory_features(df)
    df = add_qobs_lags(df)

    for col in static_row.index:
        if col != "gauge_id":
            df[col] = pd.to_numeric(static_row[col], errors="coerce")

    df["gauge_id"] = gauge_id
    df["date"] = df.index

    numeric_cols = BASE_DYNAMIC + ["qobs_mm"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.reset_index(drop=True)


def build_global_dataset():
    basin_ids = load_benchmark_ids()
    static_df = load_static_metadata()

    print(f"[INFO] Loaded benchmark basin IDs: {len(basin_ids)}")
    print(f"[INFO] Static metadata shape: {static_df.shape}")

    frames = []
    failed = []

    for i, gid in enumerate(tqdm(basin_ids, desc="Building XGBoost design matrix"), start=1):
        try:
            static_row = static_df.loc[static_df["gauge_id"] == gid]
            if len(static_row) != 1:
                raise ValueError(f"Static row not unique for {gid}")

            basin_df = make_basin_design_matrix(gid, static_row.iloc[0])
            frames.append(basin_df)

            if i % 50 == 0:
                print(f"[STATUS] Processed {i}/{len(basin_ids)} basins")
        except Exception as e:
            failed.append((gid, str(e)))

    if len(frames) == 0:
        raise RuntimeError("No basin design matrices could be built.")

    big_df = pd.concat(frames, axis=0, ignore_index=True)

    print(f"[INFO] Global design matrix shape: {big_df.shape}")
    print(f"[INFO] Failed basins: {len(failed)}")
    if failed:
        print("[INFO] First 10 failures:")
        for x in failed[:10]:
            print("   ", x)

    return big_df, failed


def split_train_test(big_df: pd.DataFrame):
    big_df = big_df.copy()
    big_df["date"] = pd.to_datetime(big_df["date"])

    train_df = big_df[(big_df["date"] >= TRAIN_START) & (big_df["date"] <= TRAIN_END)].copy()
    test_df  = big_df[(big_df["date"] >= TEST_START) & (big_df["date"] <= TEST_END)].copy()

    print(f"[INFO] Train rows before filtering: {len(train_df)}")
    print(f"[INFO] Test rows before filtering:  {len(test_df)}")

    return train_df, test_df


# ---------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------

def fit_xgb_and_evaluate(model_name: str = "B"):
    """
    model_name:
        'A' => target-memory allowed
        'B' => target-memory forbidden

    Returns
    -------
    model, out, fi, failed, test_pred_df
    """
    big_df, failed = build_global_dataset()
    train_df, test_df = split_train_test(big_df)

    a_features, b_features = get_feature_sets(big_df)
    feature_cols = a_features if model_name == "A" else b_features

    target_col = "qobs_mm"

    train_df = train_df.dropna(subset=feature_cols + [target_col]).copy()
    test_df = test_df.dropna(subset=feature_cols + [target_col]).copy()

    print(f"[INFO] XGBoost-{model_name}")
    print(f"[INFO] Number of features: {len(feature_cols)}")
    print(f"[INFO] Train rows after dropna: {len(train_df)}")
    print(f"[INFO] Test rows after dropna:  {len(test_df)}")

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]

    model = XGBRegressor(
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

    print(f"[INFO] Fitting XGBoost-{model_name} ...")
    model.fit(X_train, y_train)
    print(f"[INFO] Model fit complete")

    y_pred = model.predict(X_test)

    test_df = test_df.copy()
    test_df["pred"] = y_pred

    basin_scores = {}
    for gid, sub in tqdm(test_df.groupby("gauge_id"), desc=f"Computing per-basin NSE for XGBoost-{model_name}"):
        basin_scores[gid] = nse(sub[target_col].values, sub["pred"].values)

    label = (
        "XGBoost-A (target-memory allowed)"
        if model_name == "A"
        else "XGBoost-B (target-memory forbidden)"
    )
    report_scores(basin_scores, label)

    out = pd.DataFrame({
        "gauge_id": list(basin_scores.keys()),
        "nse": list(basin_scores.values())
    }).sort_values("gauge_id")

    fi = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    test_pred_df = test_df[["gauge_id", "date", "qobs_mm", "pred"]].copy()
    test_pred_df["variant"] = model_name

    return model, out, fi, failed, test_pred_df


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_basin_ab(predictions: pd.DataFrame,
                  gauge_id: str,
                  plot_dir: Path,
                  start_date: Optional[str] = PLOT_START,
                  end_date: Optional[str] = PLOT_END):
    """
    Plot Actual vs XGBoost-A vs XGBoost-B for one basin.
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

    actual = sub[sub["variant"] == "A"][["date", "qobs_mm"]].drop_duplicates().sort_values("date")
    pred_a = sub[sub["variant"] == "A"][["date", "pred"]].rename(columns={"pred": "pred_A"}).sort_values("date")
    pred_b = sub[sub["variant"] == "B"][["date", "pred"]].rename(columns={"pred": "pred_B"}).sort_values("date")

    plot_df = actual.merge(pred_a, on="date", how="inner").merge(pred_b, on="date", how="inner")

    plt.figure(figsize=(14, 5))
    plt.plot(plot_df["date"], plot_df["qobs_mm"], label="Actual", linewidth=1.6)
    plt.plot(plot_df["date"], plot_df["pred_A"], label="XGBoost-A", linewidth=1.2)
    plt.plot(plot_df["date"], plot_df["pred_B"], label="XGBoost-B", linewidth=1.2)

    plt.title(f"Actual vs XGBoost-A vs XGBoost-B | Basin {gauge_id}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()

    out_path = plot_dir / f"xgboost_ab_basin_{gauge_id}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved plot: {out_path}")


# ---------------------------------------------------------------------
# Main A/B experiment
# ---------------------------------------------------------------------

def run_ab():
    run_id, run_dir = make_run_dir()
    save_run_metadata(run_id, run_dir)

    model_b, out_b, fi_b, failed_b, test_b = fit_xgb_and_evaluate(model_name="B")
    model_a, out_a, fi_a, failed_a, test_a = fit_xgb_and_evaluate(model_name="A")

    summary_df = pd.DataFrame([
        summarize_basin_nse(out_b, "XGBoost-B (target-memory forbidden)", len(failed_b)),
        summarize_basin_nse(out_a, "XGBoost-A (target-memory allowed)", len(failed_a)),
    ])

    print("\n" + "=" * 130)
    print("XGBOOST A/B SUMMARY")
    print("=" * 130)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print("=" * 130)

    predictions_df = pd.concat([test_a, test_b], axis=0, ignore_index=True)
    predictions_df["run_id"] = run_id

    # save outputs
    out_a.to_csv(run_dir / "xgboost_A_basin_results.csv", index=False)
    out_b.to_csv(run_dir / "xgboost_B_basin_results.csv", index=False)
    fi_a.to_csv(run_dir / "xgboost_A_feature_importance.csv", index=False)
    fi_b.to_csv(run_dir / "xgboost_B_feature_importance.csv", index=False)
    summary_df.to_csv(run_dir / "xgboost_ab_summary.csv", index=False)
    predictions_df.to_csv(run_dir / "predictions_long.csv", index=False)

    fail_rows = []
    for gid, err in failed_a:
        fail_rows.append({"variant": "A", "gauge_id": gid, "error": err})
    for gid, err in failed_b:
        fail_rows.append({"variant": "B", "gauge_id": gid, "error": err})
    fail_df = pd.DataFrame(fail_rows)
    fail_df.to_csv(run_dir / "xgboost_failures.csv", index=False)

    print("[INFO] Saved:")
    print(f" - {run_dir / 'xgboost_A_basin_results.csv'}")
    print(f" - {run_dir / 'xgboost_B_basin_results.csv'}")
    print(f" - {run_dir / 'xgboost_A_feature_importance.csv'}")
    print(f" - {run_dir / 'xgboost_B_feature_importance.csv'}")
    print(f" - {run_dir / 'xgboost_ab_summary.csv'}")
    print(f" - {run_dir / 'predictions_long.csv'}")
    print(f" - {run_dir / 'xgboost_failures.csv'}")

    # fixed plots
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

            model_b, out_b, fi_b, failed_b, test_b = fit_xgb_and_evaluate(model_name="B")
            model_a, out_a, fi_a, failed_a, test_a = fit_xgb_and_evaluate(model_name="A")

            summary_df = pd.DataFrame([
                summarize_basin_nse(out_b, "XGBoost-B (target-memory forbidden)", len(failed_b)),
                summarize_basin_nse(out_a, "XGBoost-A (target-memory allowed)", len(failed_a)),
            ])

            print("\n" + "=" * 130)
            print("XGBOOST A/B SUMMARY")
            print("=" * 130)
            print(summary_df.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
            print("=" * 130)

            predictions_df = pd.concat([test_a, test_b], axis=0, ignore_index=True)
            predictions_df["run_id"] = run_id

            out_a.to_csv(run_dir / "xgboost_A_basin_results.csv", index=False)
            out_b.to_csv(run_dir / "xgboost_B_basin_results.csv", index=False)
            fi_a.to_csv(run_dir / "xgboost_A_feature_importance.csv", index=False)
            fi_b.to_csv(run_dir / "xgboost_B_feature_importance.csv", index=False)
            summary_df.to_csv(run_dir / "xgboost_ab_summary.csv", index=False)
            predictions_df.to_csv(run_dir / "predictions_long.csv", index=False)

            fail_rows = []
            for gid, err in failed_a:
                fail_rows.append({"variant": "A", "gauge_id": gid, "error": err})
            for gid, err in failed_b:
                fail_rows.append({"variant": "B", "gauge_id": gid, "error": err})
            fail_df = pd.DataFrame(fail_rows)
            fail_df.to_csv(run_dir / "xgboost_failures.csv", index=False)

            print("[INFO] Saved:")
            print(f" - {run_dir / 'xgboost_A_basin_results.csv'}")
            print(f" - {run_dir / 'xgboost_B_basin_results.csv'}")
            print(f" - {run_dir / 'xgboost_A_feature_importance.csv'}")
            print(f" - {run_dir / 'xgboost_B_feature_importance.csv'}")
            print(f" - {run_dir / 'xgboost_ab_summary.csv'}")
            print(f" - {run_dir / 'predictions_long.csv'}")
            print(f" - {run_dir / 'xgboost_failures.csv'}")

            plot_dir = run_dir / "plots"
            for gid in FIXED_PLOT_BASINS:
                try:
                    plot_basin_ab(predictions_df, gid, plot_dir)
                except Exception as e:
                    print(f"[WARN] Failed to plot basin {gid}: {e}")

        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr