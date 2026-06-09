"""
TimesFM A/B batch experiment on the 531-basin CAMELS benchmark.

A = observed 1-step-ahead  (context_len=512, chunk_horizon=1).
B = self-fed rollout        (context_len=512, chunk_horizon=32, reference only).

Speed design
------------
Instead of 531 independent per-basin rollouts, all basins are batched into a
single GPU forward pass per timestep:

  model.forecast(inputs=[ctx_basin_0, ctx_basin_1, ..., ctx_basin_530], horizon=1)

This reduces forward passes from 531 × 5480 = 2.9 M  →  5480 batched calls,
using GPU parallelism across basins.  Estimated runtime: ~1-3 hours on a GPU.

NOTE: TimesFM-B is NOT equivalent to LSTM-B/XGBoost-B.
  LSTM-B never sees any streamflow; TimesFM-B is initialised with real
  training-period streamflow and self-feeds during the test window.
  B is included for reference only, not as a fair PUB comparison.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.paths import DATA_RAW, LOGS_DIR
from src.models.single_basin.config import (
    SEED, TRAIN_START, TRAIN_END, TEST_START, TEST_END,
)
from src.models.single_basin.metrics import metric_dict
from src.models.timesfm_model import (
    load_timesfm_model,
    load_timesfm_frame,
    set_seed,
    table_print,
    _safe_float_array,
)


# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------

CONTEXT_LEN    = 512
CHUNK_HORIZON_B = 32   # B is reference-only; larger chunks = faster rollout

FIXED_PLOT_BASINS = [
    "01013500",
    "09497800",
    "13331500",
    "06332515",
    "07291000",
]

LOGS_ROOT = LOGS_DIR / "timesfm_ab"


# ---------------------------------------------------------------------
# Console tee
# ---------------------------------------------------------------------

class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def load_benchmark_ids() -> List[str]:
    with open(DATA_RAW / "531_basin_ids.txt") as f:
        return [l.strip() for l in f if l.strip()]


def make_run_dir() -> Tuple[str, Path]:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = LOGS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


def save_run_metadata(run_id: str, run_dir: Path) -> None:
    meta = {
        "run_id": run_id,
        "context_len": CONTEXT_LEN,
        "chunk_horizon_A": 1,
        "chunk_horizon_B": CHUNK_HORIZON_B,
        "fixed_plot_basins": FIXED_PLOT_BASINS,
        "note_B": "TimesFM-B is self-fed rollout, NOT equivalent to LSTM-B/XGBoost-B.",
        "speed_note": "Batched: all basins processed in one GPU call per timestep.",
    }
    with open(run_dir / "run_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)


def summarize_nse(nse_vals: List[float]) -> Dict:
    arr = np.array([v for v in nse_vals if np.isfinite(v)])
    if len(arr) == 0:
        return {}
    return {
        "n_basins": int(len(arr)),
        "median_nse": float(np.median(arr)),
        "mean_nse": float(np.mean(arr)),
        "pct_above_0":   float(np.mean(arr > 0.0)  * 100),
        "pct_above_0.5": float(np.mean(arr > 0.5)  * 100),
        "pct_above_0.7": float(np.mean(arr > 0.7)  * 100),
        "min_nse": float(arr.min()),
        "max_nse": float(arr.max()),
    }


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

def load_all_basin_data(
    basin_ids: List[str],
    context_len: int,
) -> Tuple[Dict, List[str]]:
    """
    Pre-load all basins.  Returns:
        basin_data: {gauge_id: {"init_context": np.array[context_len],
                                "test_obs":     np.array[n_test],
                                "test_dates":   pd.DatetimeIndex}}
        failed: list of gauge_ids that could not be loaded
    """
    basin_data: Dict = {}
    failed: List[str] = []

    print(f"[INFO] Loading {len(basin_ids)} basins...")
    for gid in tqdm(basin_ids, desc="Loading basins"):
        try:
            df, _ = load_timesfm_frame(gid)
            train_obs = df.loc[TRAIN_START:TRAIN_END, "qobs_mm"].dropna().values.astype(np.float32)
            test_ser  = df.loc[TEST_START:TEST_END,   "qobs_mm"].dropna()
            test_obs  = test_ser.values.astype(np.float32)

            if len(train_obs) < context_len or len(test_obs) < 365:
                failed.append(gid)
                continue

            basin_data[gid] = {
                "init_context": train_obs[-context_len:],
                "test_obs":     test_obs,
                "test_dates":   test_ser.index,
            }
        except Exception as e:
            failed.append(gid)
            print(f"[WARN] Failed to load {gid}: {e}")

    print(f"[INFO] Loaded {len(basin_data)} basins, {len(failed)} failed.")
    return basin_data, failed


# ---------------------------------------------------------------------
# Batched rollouts
# ---------------------------------------------------------------------

def _point_to_array(point, n_basins: int, horizon: int) -> np.ndarray:
    """Parse model.forecast() point output → float array [n_basins, horizon]."""
    arr = np.asarray(point, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] != n_basins:
        arr = arr.reshape(n_basins, -1)
    return arr[:, -horizon:]


def batched_rollout_a(
    model,
    basin_data: Dict,
    context_len: int,
) -> Dict[str, pd.DataFrame]:
    """
    A-variant: 1-step-ahead, observed refresh.
    All basins batched into one GPU call per test day.
    """
    basin_ids = list(basin_data.keys())
    n = len(basin_ids)
    n_test = max(len(v["test_obs"]) for v in basin_data.values())

    # Rolling context windows — start with last context_len training values
    contexts = {gid: basin_data[gid]["init_context"].tolist() for gid in basin_ids}
    predictions: Dict[str, List[float]] = {gid: [] for gid in basin_ids}

    for t in tqdm(range(n_test), desc="TimesFM-A batched"):
        active = [gid for gid in basin_ids if t < len(basin_data[gid]["test_obs"])]
        if not active:
            break

        inputs = [_safe_float_array(contexts[gid]) for gid in active]
        point, _ = model.forecast(inputs=inputs, horizon=1)
        arr = _point_to_array(point, len(active), 1)

        for i, gid in enumerate(active):
            pred = float(max(arr[i, 0], 0.0))
            predictions[gid].append(pred)
            contexts[gid].append(float(basin_data[gid]["test_obs"][t]))
            contexts[gid] = contexts[gid][-context_len:]

    results = {}
    for gid in basin_ids:
        n_p = len(predictions[gid])
        results[gid] = pd.DataFrame({
            "gauge_id":  gid,
            "date":      [str(d) for d in basin_data[gid]["test_dates"][:n_p]],
            "y_true":    basin_data[gid]["test_obs"][:n_p].tolist(),
            "timesfm_A": predictions[gid],
            "variant":   "A",
        })
    return results


def batched_rollout_b(
    model,
    basin_data: Dict,
    context_len: int,
    chunk_horizon: int = CHUNK_HORIZON_B,
) -> Dict[str, pd.DataFrame]:
    """
    B-variant: self-fed rollout, chunk_horizon=32 for speed.
    All basins batched into one GPU call per chunk.
    """
    basin_ids = list(basin_data.keys())
    n_test = max(len(v["test_obs"]) for v in basin_data.values())

    contexts = {gid: basin_data[gid]["init_context"].tolist() for gid in basin_ids}
    predictions: Dict[str, List[float]] = {gid: [] for gid in basin_ids}

    chunks = range(0, n_test, chunk_horizon)
    for chunk_start in tqdm(chunks, desc="TimesFM-B batched"):
        chunk_end = min(chunk_start + chunk_horizon, n_test)
        horizon   = chunk_end - chunk_start

        active = [gid for gid in basin_ids if chunk_start < len(basin_data[gid]["test_obs"])]
        if not active:
            break

        inputs = [_safe_float_array(contexts[gid]) for gid in active]
        point, _ = model.forecast(inputs=inputs, horizon=horizon)
        arr = _point_to_array(point, len(active), horizon)

        for i, gid in enumerate(active):
            basin_len = len(basin_data[gid]["test_obs"])
            eff_end   = min(chunk_end, basin_len)
            eff_h     = eff_end - chunk_start
            preds     = np.maximum(arr[i, :eff_h], 0.0).tolist()

            predictions[gid].extend(preds)
            contexts[gid].extend(preds)
            contexts[gid] = contexts[gid][-context_len:]

    results = {}
    for gid in basin_ids:
        n_p = len(predictions[gid])
        results[gid] = pd.DataFrame({
            "gauge_id":  gid,
            "date":      [str(d) for d in basin_data[gid]["test_dates"][:n_p]],
            "y_true":    basin_data[gid]["test_obs"][:n_p].tolist(),
            "timesfm_B": predictions[gid],
            "variant":   "B",
        })
    return results


# ---------------------------------------------------------------------
# Metrics aggregation
# ---------------------------------------------------------------------

def compute_basin_metrics(results: Dict[str, pd.DataFrame], col: str) -> List[Dict]:
    rows = []
    for gid, df in results.items():
        if df.empty or col not in df.columns:
            continue
        scores = metric_dict(df["y_true"], df[col])
        rows.append({"gauge_id": gid, **scores})
    return rows


# ---------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------

def run_timesfm_ab_benchmark() -> Tuple[pd.DataFrame, pd.DataFrame, Path]:
    set_seed(SEED)
    LOGS_ROOT.mkdir(parents=True, exist_ok=True)

    run_id, run_dir = make_run_dir()
    save_run_metadata(run_id, run_dir)

    log_file = open(run_dir / "console.log", "w")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    basin_ids = load_benchmark_ids()

    print("=" * 120)
    print("TimesFM A/B batched benchmark | 531 CAMELS basins")
    print("=" * 120)
    print(f"[INFO] Run ID:       {run_id}")
    print(f"[INFO] Run dir:      {run_dir}")
    print(f"[INFO] Basins:       {len(basin_ids)}")
    print(f"[INFO] context_len:  {CONTEXT_LEN}")
    print(f"[INFO] A chunk:      1  (true 1-step-ahead, batched across all basins per step)")
    print(f"[INFO] B chunk:      {CHUNK_HORIZON_B}  (self-fed reference, batched)")
    print("[INFO] NOTE: TimesFM-B is NOT equivalent to LSTM-B/XGBoost-B")

    # Load data
    basin_data, load_failures = load_all_basin_data(basin_ids, CONTEXT_LEN)
    valid_ids = list(basin_data.keys())

    print(f"\n[INFO] Loading TimesFM model (once for all basins)...")
    model = load_timesfm_model()

    # Batched rollouts
    results_a = batched_rollout_a(model, basin_data, CONTEXT_LEN)
    results_b = batched_rollout_b(model, basin_data, CONTEXT_LEN, CHUNK_HORIZON_B)

    # Metrics
    metrics_a = compute_basin_metrics(results_a, "timesfm_A")
    metrics_b = compute_basin_metrics(results_b, "timesfm_B")

    results_a_df = pd.DataFrame(metrics_a).rename(columns={
        "nse": "test_nse", "smape": "test_smape", "rmse": "test_rmse", "mae": "test_mae"
    }).sort_values("gauge_id")
    results_b_df = pd.DataFrame(metrics_b).rename(columns={
        "nse": "test_nse", "smape": "test_smape", "rmse": "test_rmse", "mae": "test_mae"
    }).sort_values("gauge_id")

    summary_a = summarize_nse(results_a_df["test_nse"].tolist())
    summary_b = summarize_nse(results_b_df["test_nse"].tolist())
    summary_df = pd.DataFrame([
        {"variant": "A", "rollout": "observed_1step",              **summary_a},
        {"variant": "B", "rollout": "self_fed (reference only)",   **summary_b},
    ])

    # Predictions long format
    preds_long = pd.concat(
        list(results_a.values()) + list(results_b.values()),
        axis=0, ignore_index=True
    )
    preds_long["run_id"] = run_id

    fail_df = pd.DataFrame([{"gauge_id": g, "error": "load_failed"} for g in load_failures])

    # Save
    results_a_df.to_csv(run_dir / "timesfm_A_basin_results.csv", index=False)
    results_b_df.to_csv(run_dir / "timesfm_B_basin_results.csv", index=False)
    summary_df.to_csv(run_dir / "timesfm_ab_summary.csv", index=False)
    preds_long.to_csv(run_dir / "predictions_long.csv", index=False)
    fail_df.to_csv(run_dir / "timesfm_failures.csv", index=False)

    table_print(results_a_df.head(20), "TIMESFM-A PER-BASIN RESULTS (first 20)")
    table_print(results_b_df.head(20), "TIMESFM-B PER-BASIN RESULTS (first 20)")
    table_print(summary_df, "TIMESFM A/B AGGREGATE SUMMARY")

    print(f"\n[INFO] Saved: {run_dir}")
    print(f"[INFO] Load failures: {len(load_failures)}")

    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()

    return results_a_df, summary_df, run_dir


if __name__ == "__main__":
    run_timesfm_ab_benchmark()
