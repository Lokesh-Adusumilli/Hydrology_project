from __future__ import annotations

# ---------------------------------------------------------------------
# Thread control must happen before NumPy / statsmodels heavy imports.
# This prevents oversubscription when running parallel SARIMAX fits.
# ---------------------------------------------------------------------

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import itertools
import random
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tqdm import tqdm

from src.data.load_camels import load_basin
from src.models.single_basin.config import (
    BASIN_ID,
    RESULTS_DIR,
    FIGURES_DIR,
    TRAIN_START,
    TRAIN_END,
    TEST_START,
    TEST_END,
    HPO_TRAIN_START,
    HPO_TRAIN_END,
    VAL_START,
    VAL_END,
    BASE_DYNAMIC,
    SEED,
    PLOT_START,
    PLOT_END,
)
from src.models.single_basin.metrics import metric_dict


warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------
# Parallel settings
# ---------------------------------------------------------------------

# Use environment override if desired:
#   export SARIMAX_N_JOBS=18
N_JOBS = int(os.environ.get("SARIMAX_N_JOBS", min(18, max(1, (os.cpu_count() or 2) - 2))))
JOBLIB_VERBOSE = int(os.environ.get("SARIMAX_JOBLIB_VERBOSE", "10"))


# ---------------------------------------------------------------------
# SARIMAX search configuration
# ---------------------------------------------------------------------

# A-type: target-memory allowed.
# Search p and q broadly as requested.
A_P_CANDIDATES = list(range(0, 6))       # 0..10
A_D_CANDIDATES = [0, 1, 2]                # keep differencing sane
A_Q_CANDIDATES = list(range(0, 6))       # 0..10

# B-type: target-memory forbidden.
# In statsmodels SARIMAX, p/q are target/residual memory, not exogenous memory.
# So B keeps order=(0,0,0) and searches exogenous-memory features.
B_ORDER = (0, 0, 0)

# Exogenous-memory search space.
PRCP_LAG_MAX_CANDIDATES = [7, 14, 30]
TEMP_LAG_MAX_CANDIDATES = [3, 7, 14, 30]
VP_LAG_MAX_CANDIDATES = [3, 7, 14]

PRCP_ROLL_WINDOW_SETS = [
    (3, 7),
    (3, 7, 14),
    (7, 14, 30),
    (3, 7, 14, 30)
]

TEMP_ROLL_WINDOW_SETS = [
    (7,),
    (7, 14),
    (7, 30),
    (14, 30),
    (7, 14, 30),
]

VP_ROLL_WINDOW_SETS = [
    (),
    (7,),
    (7, 30),
]

FOURIER_ORDER_CANDIDATES = list(range(1, 11))  # 1..10
TREND_CANDIDATES = ["n", "c"]

# Full exogenous grid is huge. We sample a wide random subset for speed.
# Set to None for exhaustive exogenous search.
MAX_B_EXOG_CONFIGS = 180

# A uses top B exogenous configs, then searches broad p,d,q.
TOP_B_CONFIGS_FOR_A = 10

# Optimizer budget per SARIMAX fit.
MAXITER = 200


# ---------------------------------------------------------------------
# Utility / printing
# ---------------------------------------------------------------------

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def table_print(df: pd.DataFrame, title: str) -> None:
    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)
    if len(df) == 0:
        print("[EMPTY TABLE]")
    else:
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 120)


def _nan_score_fields() -> Dict:
    return {
        "n_forecast": np.nan,
        "aic": np.nan,
        "bic": np.nan,
        "nse": np.nan,
        "smape": np.nan,
        "rmse": np.nan,
        "mae": np.nan,
    }


# ---------------------------------------------------------------------
# Feature generation
# ---------------------------------------------------------------------

def build_fourier_terms(index: pd.DatetimeIndex, order: int) -> pd.DataFrame:
    """
    Smooth annual seasonality features.
    """
    t = np.arange(len(index), dtype=float)
    out = {}

    for k in range(1, order + 1):
        out[f"sin_{k}"] = np.sin(2.0 * np.pi * k * t / 365.25)
        out[f"cos_{k}"] = np.cos(2.0 * np.pi * k * t / 365.25)

    return pd.DataFrame(out, index=index)


def load_base_frame(gauge_id: str = BASIN_ID) -> pd.DataFrame:
    """
    Load single basin with base forcing variables and target.
    """
    df = load_basin(gauge_id).copy()

    for col in BASE_DYNAMIC + ["qobs_mm"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=BASE_DYNAMIC + ["qobs_mm"]).copy()
    return df


def generate_exog_configs() -> List[Dict]:
    """
    Generate exogenous-memory configs. Randomly shuffle and optionally cap.
    """
    configs = []

    for (
        prcp_lag_max,
        temp_lag_max,
        vp_lag_max,
        prcp_roll_windows,
        temp_roll_windows,
        vp_roll_windows,
        fourier_order,
        trend,
    ) in itertools.product(
        PRCP_LAG_MAX_CANDIDATES,
        TEMP_LAG_MAX_CANDIDATES,
        VP_LAG_MAX_CANDIDATES,
        PRCP_ROLL_WINDOW_SETS,
        TEMP_ROLL_WINDOW_SETS,
        VP_ROLL_WINDOW_SETS,
        FOURIER_ORDER_CANDIDATES,
        TREND_CANDIDATES,
    ):
        configs.append({
            "prcp_lag_max": int(prcp_lag_max),
            "temp_lag_max": int(temp_lag_max),
            "vp_lag_max": int(vp_lag_max),
            "prcp_roll_windows": tuple(prcp_roll_windows),
            "temp_roll_windows": tuple(temp_roll_windows),
            "vp_roll_windows": tuple(vp_roll_windows),
            "fourier_order": int(fourier_order),
            "trend": str(trend),
        })

    rng = random.Random(SEED)
    rng.shuffle(configs)

    if MAX_B_EXOG_CONFIGS is not None:
        configs = configs[:MAX_B_EXOG_CONFIGS]

    for i, cfg in enumerate(configs):
        cfg["exog_config_id"] = i

    return configs


def generate_a_order_grid() -> List[Tuple[int, int, int]]:
    """
    Broad A-type target-memory order grid.
    """
    return [
        (p, d, q)
        for p in A_P_CANDIDATES
        for d in A_D_CANDIDATES
        for q in A_Q_CANDIDATES
    ]


def add_exogenous_features(df: pd.DataFrame, cfg: Dict) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build exogenous-memory feature frame for a given config.

    These features are allowed in both A and B because they do not use target memory.
    """
    out = df.copy()
    exog_cols: List[str] = []

    # Base covariates.
    exog_cols.extend(BASE_DYNAMIC)

    # Precipitation lags.
    for lag in range(1, int(cfg["prcp_lag_max"]) + 1):
        col = f"PRCP_lag_{lag}"
        out[col] = out["PRCP(mm/day)"].shift(lag)
        exog_cols.append(col)

    # Temperature lags.
    for lag in range(1, int(cfg["temp_lag_max"]) + 1):
        col1 = f"Tmax_lag_{lag}"
        col2 = f"Tmin_lag_{lag}"
        out[col1] = out["Tmax(C)"].shift(lag)
        out[col2] = out["Tmin(C)"].shift(lag)
        exog_cols.extend([col1, col2])

    # Vapor pressure lags.
    for lag in range(1, int(cfg["vp_lag_max"]) + 1):
        col = f"Vp_lag_{lag}"
        out[col] = out["Vp(Pa)"].shift(lag)
        exog_cols.append(col)

    # Precipitation rolling sums.
    for w in cfg["prcp_roll_windows"]:
        col = f"PRCP_sum_{w}"
        out[col] = out["PRCP(mm/day)"].rolling(window=int(w)).sum()
        exog_cols.append(col)

    # Temperature rolling means.
    for w in cfg["temp_roll_windows"]:
        col1 = f"Tmax_mean_{w}"
        col2 = f"Tmin_mean_{w}"
        out[col1] = out["Tmax(C)"].rolling(window=int(w)).mean()
        out[col2] = out["Tmin(C)"].rolling(window=int(w)).mean()
        exog_cols.extend([col1, col2])

    # Vapor pressure rolling means.
    for w in cfg["vp_roll_windows"]:
        col = f"Vp_mean_{w}"
        out[col] = out["Vp(Pa)"].rolling(window=int(w)).mean()
        exog_cols.append(col)

    # Fourier annual seasonality.
    fourier = build_fourier_terms(out.index, order=int(cfg["fourier_order"]))
    out = pd.concat([out, fourier], axis=1)
    exog_cols.extend(list(fourier.columns))

    return out, exog_cols


def split_scale_for_forecast(
    df: pd.DataFrame,
    exog_cols: List[str],
    train_start: str,
    train_end: str,
    forecast_start: str,
    forecast_end: str,
):
    """
    Split into train/forecast periods and scale exog using train only.
    Target is not scaled.
    """
    required = exog_cols + ["qobs_mm"]
    clean = df.dropna(subset=required).copy()

    train_df = clean.loc[train_start:train_end].copy()
    forecast_df = clean.loc[forecast_start:forecast_end].copy()

    if len(train_df) < 365:
        raise RuntimeError("Too few training rows.")
    if len(forecast_df) < 30:
        raise RuntimeError("Too few forecast rows.")

    mu = train_df[exog_cols].mean(axis=0)
    sd = train_df[exog_cols].std(axis=0).replace(0.0, 1.0).fillna(1.0)

    train_exog = (train_df[exog_cols] - mu) / sd
    forecast_exog = (forecast_df[exog_cols] - mu) / sd

    # Fill any remaining numerical issues defensively.
    train_exog = train_exog.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    forecast_exog = forecast_exog.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return train_df, forecast_df, train_exog, forecast_exog


# ---------------------------------------------------------------------
# SARIMAX fitting/evaluation
# ---------------------------------------------------------------------

def fit_forecast_sarimax(
    train_y: pd.Series,
    train_exog: pd.DataFrame,
    forecast_exog: pd.DataFrame,
    order: Tuple[int, int, int],
    trend: str,
):
    """
    Fit SARIMAX and forecast the whole forecast period (multi-step).
    Safe for B-variant (order=(0,0,0)) because there is no integration to diverge.
    """
    model = SARIMAX(
        endog=train_y,
        exog=train_exog,
        order=order,
        seasonal_order=(0, 0, 0, 0),
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    res = model.fit(disp=False, maxiter=MAXITER)
    pred = res.get_forecast(
        steps=len(forecast_exog),
        exog=forecast_exog,
    ).predicted_mean

    return res, np.asarray(pred, dtype=float)


def fit_onestep_sarimax(
    train_y: pd.Series,
    train_exog: pd.DataFrame,
    forecast_y: pd.Series,
    forecast_exog: pd.DataFrame,
    order: Tuple[int, int, int],
    trend: str,
):
    """
    Fit SARIMAX on training data, then compute 1-step-ahead predictions on the
    forecast period by running the Kalman filter over train+forecast with the
    trained (frozen) parameters.

    fittedvalues = E[y_t | y_{t-1}, ..., y_1, params], so the filter sees each
    actual observation before predicting the next day — exactly what the A-variant
    promises (gauged basin with daily observation access).

    This avoids the divergence caused by multi-step integration (d>0) over a
    15-year horizon.
    """
    train_model = SARIMAX(
        endog=train_y,
        exog=train_exog,
        order=order,
        seasonal_order=(0, 0, 0, 0),
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = train_model.fit(disp=False, maxiter=MAXITER)

    full_y    = pd.concat([train_y,    forecast_y])
    full_exog = pd.concat([train_exog, forecast_exog])

    full_model = SARIMAX(
        endog=full_y,
        exog=full_exog,
        order=order,
        seasonal_order=(0, 0, 0, 0),
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    full_res = full_model.filter(res.params)

    pred = full_res.fittedvalues.iloc[len(train_y):]
    return res, np.asarray(pred, dtype=float)


def evaluate_config(
    base_df: pd.DataFrame,
    cfg: Dict,
    order: Tuple[int, int, int],
    train_start: str,
    train_end: str,
    forecast_start: str,
    forecast_end: str,
    variant: str = "B",
) -> Dict:
    """
    Fit/evaluate one candidate config on the requested validation or test interval.

    variant="B": multi-step forecast (safe — order is always (0,0,0))
    variant="A": 1-step-ahead Kalman filter using actual observations
    """
    feat_df, exog_cols = add_exogenous_features(base_df, cfg)

    train_df, forecast_df, train_exog, forecast_exog = split_scale_for_forecast(
        df=feat_df,
        exog_cols=exog_cols,
        train_start=train_start,
        train_end=train_end,
        forecast_start=forecast_start,
        forecast_end=forecast_end,
    )

    if variant == "A":
        res, pred = fit_onestep_sarimax(
            train_y=train_df["qobs_mm"],
            train_exog=train_exog,
            forecast_y=forecast_df["qobs_mm"],
            forecast_exog=forecast_exog,
            order=order,
            trend=cfg["trend"],
        )
    else:
        res, pred = fit_forecast_sarimax(
            train_y=train_df["qobs_mm"],
            train_exog=train_exog,
            forecast_exog=forecast_exog,
            order=order,
            trend=cfg["trend"],
        )

    scores = metric_dict(forecast_df["qobs_mm"].values, pred)

    return {
        "n_forecast": len(forecast_df),
        "aic": float(res.aic) if np.isfinite(res.aic) else np.nan,
        "bic": float(res.bic) if np.isfinite(res.bic) else np.nan,
        **scores,
    }


def forecast_final(
    base_df: pd.DataFrame,
    cfg: Dict,
    order: Tuple[int, int, int],
    pred_col: str,
    variant: str = "B",
) -> Tuple[pd.DataFrame, Dict]:
    """
    Fit on full training period and evaluate on final test period.

    variant="B": multi-step forecast
    variant="A": 1-step-ahead Kalman filter using actual test observations
    """
    feat_df, exog_cols = add_exogenous_features(base_df, cfg)

    train_df, test_df, train_exog, test_exog = split_scale_for_forecast(
        df=feat_df,
        exog_cols=exog_cols,
        train_start=TRAIN_START,
        train_end=TRAIN_END,
        forecast_start=TEST_START,
        forecast_end=TEST_END,
    )

    if variant == "A":
        res, pred = fit_onestep_sarimax(
            train_y=train_df["qobs_mm"],
            train_exog=train_exog,
            forecast_y=test_df["qobs_mm"],
            forecast_exog=test_exog,
            order=order,
            trend=cfg["trend"],
        )
    else:
        res, pred = fit_forecast_sarimax(
            train_y=train_df["qobs_mm"],
            train_exog=train_exog,
            forecast_exog=test_exog,
            order=order,
            trend=cfg["trend"],
        )

    pred_df = pd.DataFrame({
        "date": test_df.index.astype(str),
        "y_true": test_df["qobs_mm"].values,
        pred_col: pred,
    })

    scores = metric_dict(pred_df["y_true"], pred_df[pred_col])

    fit_info = {
        "aic": float(res.aic) if np.isfinite(res.aic) else np.nan,
        "bic": float(res.bic) if np.isfinite(res.bic) else np.nan,
        **scores,
    }

    return pred_df, fit_info


# ---------------------------------------------------------------------
# Config flattening/parsing
# ---------------------------------------------------------------------

def _flatten_exog_cfg(cfg: Dict) -> Dict:
    return {
        "prcp_lag_max": int(cfg["prcp_lag_max"]),
        "temp_lag_max": int(cfg["temp_lag_max"]),
        "vp_lag_max": int(cfg["vp_lag_max"]),
        "prcp_roll_windows": "|".join(map(str, cfg["prcp_roll_windows"])),
        "temp_roll_windows": "|".join(map(str, cfg["temp_roll_windows"])),
        "vp_roll_windows": "|".join(map(str, cfg["vp_roll_windows"])),
        "fourier_order": int(cfg["fourier_order"]),
        "trend": str(cfg["trend"]),
    }


def _parse_windows(x) -> Tuple[int, ...]:
    if pd.isna(x):
        return tuple()

    s = str(x).strip()
    if s == "":
        return tuple()

    return tuple(int(v) for v in s.split("|") if v != "")


def _row_to_exog_cfg(row: pd.Series) -> Dict:
    return {
        "exog_config_id": int(row["exog_config_id"]),
        "prcp_lag_max": int(row["prcp_lag_max"]),
        "temp_lag_max": int(row["temp_lag_max"]),
        "vp_lag_max": int(row["vp_lag_max"]),
        "prcp_roll_windows": _parse_windows(row["prcp_roll_windows"]),
        "temp_roll_windows": _parse_windows(row["temp_roll_windows"]),
        "vp_roll_windows": _parse_windows(row["vp_roll_windows"]),
        "fourier_order": int(row["fourier_order"]),
        "trend": str(row["trend"]),
    }


# ---------------------------------------------------------------------
# Parallel workers
# ---------------------------------------------------------------------

def _eval_b_worker(base_df: pd.DataFrame, cfg: Dict) -> Dict:
    """
    Parallel worker for SARIMAX-B.

    B is target-memory forbidden:
        order=(0,0,0)

    It still searches exogenous-memory structure.
    """
    row = {
        "variant": "B",
        "exog_config_id": cfg["exog_config_id"],
        "p": 0,
        "d": 0,
        "q": 0,
        **_flatten_exog_cfg(cfg),
    }

    try:
        scores = evaluate_config(
            base_df=base_df,
            cfg=cfg,
            order=B_ORDER,
            train_start=HPO_TRAIN_START,
            train_end=HPO_TRAIN_END,
            forecast_start=VAL_START,
            forecast_end=VAL_END,
            variant="B",
        )
        row.update(scores)
        row["status"] = "ok"

    except Exception as e:
        row.update(_nan_score_fields())
        row["status"] = f"failed: {type(e).__name__}: {e}"

    return row


def _eval_a_worker(base_df: pd.DataFrame, cfg: Dict, order: Tuple[int, int, int]) -> Dict:
    """
    Parallel worker for SARIMAX-A.

    A is target-memory allowed:
        order=(p,d,q)

    It uses one exogenous-memory config plus one target-memory ARIMA order.
    """
    p, d, q = order

    row = {
        "variant": "A",
        "exog_config_id": cfg["exog_config_id"],
        "p": p,
        "d": d,
        "q": q,
        **_flatten_exog_cfg(cfg),
    }

    try:
        scores = evaluate_config(
            base_df=base_df,
            cfg=cfg,
            order=order,
            train_start=HPO_TRAIN_START,
            train_end=HPO_TRAIN_END,
            forecast_start=VAL_START,
            forecast_end=VAL_END,
            variant="A",
        )
        row.update(scores)
        row["status"] = "ok"

    except Exception as e:
        row.update(_nan_score_fields())
        row["status"] = f"failed: {type(e).__name__}: {e}"

    return row


# ---------------------------------------------------------------------
# HPO search
# ---------------------------------------------------------------------

def search_b_type(base_df: pd.DataFrame) -> Tuple[Dict, pd.DataFrame]:
    """
    B-type:
    target-memory forbidden. order=(0,0,0).

    Search exogenous-memory structure in parallel.
    """
    exog_configs = generate_exog_configs()

    print("\n" + "=" * 120)
    print("SARIMAX-B HPO | target-memory forbidden | parallel exogenous-memory search")
    print("=" * 120)
    print(f"[SARIMAX-B] Exogenous configs searched: {len(exog_configs)}")
    print(f"[SARIMAX-B] Parallel jobs: {N_JOBS}")
    print("=" * 120)

    rows = Parallel(
        n_jobs=N_JOBS,
        backend="loky",
        verbose=JOBLIB_VERBOSE,
        batch_size=1,
    )(
        delayed(_eval_b_worker)(base_df, cfg)
        for cfg in exog_configs
    )

    hpo_df = pd.DataFrame(rows)

    valid = hpo_df[hpo_df["status"] == "ok"].dropna(subset=["nse"]).copy()
    if len(valid) == 0:
        raise RuntimeError("No valid SARIMAX-B configs.")

    valid = valid.sort_values(
        ["nse", "smape", "aic"],
        ascending=[False, True, True],
    )

    best_row = valid.iloc[0]
    best_cfg = _row_to_exog_cfg(best_row)

    # Keep full results, sorted usefully.
    hpo_df["is_ok"] = hpo_df["status"].eq("ok")
    hpo_df = hpo_df.sort_values(
        ["is_ok", "nse", "smape", "aic"],
        ascending=[False, False, True, True],
    ).drop(columns=["is_ok"])

    return best_cfg, hpo_df


def search_a_type(base_df: pd.DataFrame, b_hpo_df: pd.DataFrame) -> Tuple[Dict, Tuple[int, int, int], pd.DataFrame]:
    """
    A-type:
    target-memory allowed.

    Broad parallel search over:
        p = 0..10
        d = 0..2
        q = 0..10

    Uses top exogenous configs discovered by B.
    """
    order_grid = generate_a_order_grid()

    valid_b = b_hpo_df[b_hpo_df["status"] == "ok"].dropna(subset=["nse"]).copy()
    valid_b = valid_b.sort_values(
        ["nse", "smape", "aic"],
        ascending=[False, True, True],
    ).head(TOP_B_CONFIGS_FOR_A)

    exog_cfgs = [_row_to_exog_cfg(row) for _, row in valid_b.iterrows()]

    tasks = [
        (cfg, order)
        for cfg in exog_cfgs
        for order in order_grid
    ]

    print("\n" + "=" * 120)
    print("SARIMAX-A HPO | target-memory allowed | parallel broad p,d,q search")
    print("=" * 120)
    print(f"[SARIMAX-A] Exogenous configs used from B top-k: {len(exog_cfgs)}")
    print(f"[SARIMAX-A] ARIMA target orders searched per exog config: {len(order_grid)}")
    print(f"[SARIMAX-A] Total candidate fits: {len(tasks)}")
    print(f"[SARIMAX-A] Parallel jobs: {N_JOBS}")
    print("=" * 120)

    rows = Parallel(
        n_jobs=N_JOBS,
        backend="loky",
        verbose=JOBLIB_VERBOSE,
        batch_size=1,
    )(
        delayed(_eval_a_worker)(base_df, cfg, order)
        for cfg, order in tasks
    )

    hpo_df = pd.DataFrame(rows)

    valid = hpo_df[hpo_df["status"] == "ok"].dropna(subset=["nse"]).copy()
    if len(valid) == 0:
        raise RuntimeError("No valid SARIMAX-A configs.")

    valid = valid.sort_values(
        ["nse", "smape", "aic"],
        ascending=[False, True, True],
    )

    best_row = valid.iloc[0]
    best_cfg = _row_to_exog_cfg(best_row)
    best_order = (int(best_row["p"]), int(best_row["d"]), int(best_row["q"]))

    hpo_df["is_ok"] = hpo_df["status"].eq("ok")
    hpo_df = hpo_df.sort_values(
        ["is_ok", "nse", "smape", "aic"],
        ascending=[False, False, True, True],
    ).drop(columns=["is_ok"])

    return best_cfg, best_order, hpo_df


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_sarimax_ab(pred_a: pd.DataFrame, pred_b: pd.DataFrame) -> pd.DataFrame:
    merged = pred_a.merge(
        pred_b[["date", "sarimax_B"]],
        on="date",
        how="inner",
    )

    merged["date"] = pd.to_datetime(merged["date"])

    pred_path = RESULTS_DIR / "sarimax_ab_predictions.csv"
    merged.to_csv(pred_path, index=False)

    # Full plot.
    plt.figure(figsize=(16, 7))
    plt.plot(merged["date"], merged["y_true"], label="Actual", linewidth=2.0)
    plt.plot(merged["date"], merged["sarimax_A"], label="SARIMAX-A", linewidth=1.2)
    plt.plot(merged["date"], merged["sarimax_B"], label="SARIMAX-B", linewidth=1.2)
    plt.title(f"SARIMAX A/B | Basin {BASIN_ID}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()
    full_path = FIGURES_DIR / f"sarimax_ab_full_{BASIN_ID}.png"
    plt.savefig(full_path, dpi=200, bbox_inches="tight")
    plt.close()

    # Zoom plot.
    zoom = merged[
        (merged["date"] >= pd.to_datetime(PLOT_START)) &
        (merged["date"] <= pd.to_datetime(PLOT_END))
    ]

    plt.figure(figsize=(16, 7))
    plt.plot(zoom["date"], zoom["y_true"], label="Actual", linewidth=2.0)
    plt.plot(zoom["date"], zoom["sarimax_A"], label="SARIMAX-A", linewidth=1.2)
    plt.plot(zoom["date"], zoom["sarimax_B"], label="SARIMAX-B", linewidth=1.2)
    plt.title(f"SARIMAX A/B Zoom | Basin {BASIN_ID} | {PLOT_START} to {PLOT_END}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()
    zoom_path = FIGURES_DIR / f"sarimax_ab_zoom_{BASIN_ID}.png"
    plt.savefig(zoom_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved SARIMAX predictions: {pred_path}")
    print(f"[INFO] Saved SARIMAX full plot: {full_path}")
    print(f"[INFO] Saved SARIMAX zoom plot: {zoom_path}")

    return merged


# ---------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------

def run_sarimax_ab():
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 120)
    print(f"Single-basin SARIMAX benchmark for basin {BASIN_ID}")
    print("=" * 120)

    base_df = load_base_frame(BASIN_ID)

    print(f"[INFO] Rows loaded: {len(base_df)}")
    print(f"[INFO] Train split: {TRAIN_START} to {TRAIN_END}")
    print(f"[INFO] Test split:  {TEST_START} to {TEST_END}")
    print(f"[INFO] Parallel jobs: {N_JOBS}")
    print(f"[INFO] B exogenous config cap: {MAX_B_EXOG_CONFIGS}")
    print(f"[INFO] A search p: {min(A_P_CANDIDATES)}..{max(A_P_CANDIDATES)}")
    print(f"[INFO] A search d: {A_D_CANDIDATES}")
    print(f"[INFO] A search q: {min(A_Q_CANDIDATES)}..{max(A_Q_CANDIDATES)}")
    print(f"[INFO] A top B exog configs used: {TOP_B_CONFIGS_FOR_A}")

    # -----------------------------------------------------------------
    # HPO
    # -----------------------------------------------------------------

    best_b_cfg, b_hpo_df = search_b_type(base_df)
    b_hpo_path = RESULTS_DIR / "sarimax_B_hpo_trials.csv"
    b_hpo_df.to_csv(b_hpo_path, index=False)

    best_a_cfg, best_a_order, a_hpo_df = search_a_type(base_df, b_hpo_df)
    a_hpo_path = RESULTS_DIR / "sarimax_A_hpo_trials.csv"
    a_hpo_df.to_csv(a_hpo_path, index=False)

    # -----------------------------------------------------------------
    # Final test fit/eval
    # -----------------------------------------------------------------

    pred_b, info_b = forecast_final(
        base_df=base_df,
        cfg=best_b_cfg,
        order=B_ORDER,
        pred_col="sarimax_B",
        variant="B",
    )

    pred_a, info_a = forecast_final(
        base_df=base_df,
        cfg=best_a_cfg,
        order=best_a_order,
        pred_col="sarimax_A",
        variant="A",
    )

    pred_a_path = RESULTS_DIR / "sarimax_A_predictions.csv"
    pred_b_path = RESULTS_DIR / "sarimax_B_predictions.csv"
    pred_a.to_csv(pred_a_path, index=False)
    pred_b.to_csv(pred_b_path, index=False)

    # -----------------------------------------------------------------
    # Metrics table
    # -----------------------------------------------------------------

    metric_rows = []

    metric_rows.append({
        "model": "sarimax_B",
        "variant": "B",
        "target_memory": "forbidden",
        "p": 0,
        "d": 0,
        "q": 0,
        **_flatten_exog_cfg(best_b_cfg),
        "test_nse": info_b["nse"],
        "test_smape": info_b["smape"],
        "test_rmse": info_b["rmse"],
        "test_mae": info_b["mae"],
        "test_aic": info_b["aic"],
        "test_bic": info_b["bic"],
    })

    metric_rows.append({
        "model": "sarimax_A",
        "variant": "A",
        "target_memory": "allowed",
        "p": best_a_order[0],
        "d": best_a_order[1],
        "q": best_a_order[2],
        **_flatten_exog_cfg(best_a_cfg),
        "test_nse": info_a["nse"],
        "test_smape": info_a["smape"],
        "test_rmse": info_a["rmse"],
        "test_mae": info_a["mae"],
        "test_aic": info_a["aic"],
        "test_bic": info_a["bic"],
    })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df = metrics_df.sort_values("test_nse", ascending=False)

    metrics_path = RESULTS_DIR / "sarimax_ab_summary_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # -----------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------

    plot_sarimax_ab(pred_a, pred_b)

    # -----------------------------------------------------------------
    # Console tables
    # -----------------------------------------------------------------

    display_cols = [
        "model",
        "variant",
        "target_memory",
        "p",
        "d",
        "q",
        "prcp_lag_max",
        "temp_lag_max",
        "vp_lag_max",
        "fourier_order",
        "trend",
        "test_nse",
        "test_smape",
        "test_rmse",
        "test_mae",
        "test_aic",
        "test_bic",
    ]

    table_print(metrics_df[display_cols], "SARIMAX FINAL TEST METRICS")

    hpo_display_cols = [
        "variant",
        "p",
        "d",
        "q",
        "prcp_lag_max",
        "temp_lag_max",
        "vp_lag_max",
        "fourier_order",
        "trend",
        "nse",
        "smape",
        "rmse",
        "mae",
        "aic",
        "bic",
    ]

    b_top = (
        b_hpo_df[b_hpo_df["status"] == "ok"]
        .sort_values(["nse", "smape", "aic"], ascending=[False, True, True])
        .head(10)
        .copy()
    )
    a_top = (
        a_hpo_df[a_hpo_df["status"] == "ok"]
        .sort_values(["nse", "smape", "aic"], ascending=[False, True, True])
        .head(10)
        .copy()
    )

    table_print(b_top[hpo_display_cols], "TOP 10 SARIMAX-B VALIDATION CONFIGS")
    table_print(a_top[hpo_display_cols], "TOP 10 SARIMAX-A VALIDATION CONFIGS")

    print(f"[INFO] Saved SARIMAX-B HPO: {b_hpo_path}")
    print(f"[INFO] Saved SARIMAX-A HPO: {a_hpo_path}")
    print(f"[INFO] Saved SARIMAX metrics: {metrics_path}")
    print(f"[INFO] Saved SARIMAX-A predictions: {pred_a_path}")
    print(f"[INFO] Saved SARIMAX-B predictions: {pred_b_path}")

    return metrics_df