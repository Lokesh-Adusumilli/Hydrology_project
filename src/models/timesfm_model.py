from __future__ import annotations

import inspect
import random
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
    STATIC_FEATURES,
    SEED,
    PLOT_START,
    PLOT_END,
)
from src.models.single_basin.data import load_static_metadata_raw
from src.models.single_basin.metrics import metric_dict


# ---------------------------------------------------------------------
# TimesFM settings
# ---------------------------------------------------------------------

TIMESFM_REPO_ID = "google/timesfm-2.5-200m-pytorch"

# Compile once at a generous max_context / max_horizon.
# Context actually used is controlled by CONTEXT_LEN_CANDIDATES.
MAX_CONTEXT_COMPILE = 4096
MAX_HORIZON_COMPILE = 256

CONTEXT_LEN_CANDIDATES = [512, 1024, 2048]
CHUNK_HORIZON_CANDIDATES = [32, 64, 128]

# "plain" means no covariates, i.e. model.forecast().
# The XReg modes are attempted if forecast_with_covariates exists.
XREG_MODE_CANDIDATES = [
    "plain",
    "xreg + timesfm",
    "timesfm + xreg",
]

# Set False if XReg install remains flaky.
TRY_XREG = True

# ForecastConfig options
NORMALIZE_INPUTS = True
USE_CONTINUOUS_QUANTILE_HEAD = True
FORCE_FLIP_INVARIANCE = True
INFER_IS_POSITIVE = True
FIX_QUANTILE_CROSSING = True


# ---------------------------------------------------------------------
# Reproducibility / helpers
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


def _safe_float_array(x) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=np.nanmean(arr) if np.isfinite(np.nanmean(arr)) else 0.0)
    return arr.astype(np.float32)


# ---------------------------------------------------------------------
# Loading TimesFM safely
# ---------------------------------------------------------------------

def load_timesfm_package():
    try:
        import torch
        import timesfm
    except Exception as e:
        raise RuntimeError(
            "Could not import TimesFM. Activate your TimesFM env and install the current repo path:\n\n"
            "  source ~/Hydrology/timesfm_bench/.venv/bin/activate\n"
            "  cd ~/Hydrology/timesfm_bench/timesfm\n"
            "  pip install -e '.[torch]'\n"
            "  pip install -e '.[xreg]'\n"
            "  cd ~/Hydrology/camels_project\n"
            "  PYTHONPATH=. python -m src.models.single_basin.run_01013500 --model timesfm\n"
        ) from e

    return torch, timesfm


def load_timesfm_model():
    torch, timesfm = load_timesfm_package()

    torch.set_float32_matmul_precision("high")

    if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):
        raise RuntimeError(
            "Your installed `timesfm` package does not expose `TimesFM_2p5_200M_torch`.\n"
            "You are likely on an old package / v1 install path. Reinstall from the current repo:\n\n"
            "  cd ~/Hydrology/timesfm_bench/timesfm\n"
            "  pip install -e '.[torch]'\n"
        )

    print("[INFO] Loading TimesFM 2.5 PyTorch checkpoint...")
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(TIMESFM_REPO_ID)

    print("[INFO] Compiling TimesFM model...")
    model.compile(
        timesfm.ForecastConfig(
            max_context=MAX_CONTEXT_COMPILE,
            max_horizon=MAX_HORIZON_COMPILE,
            normalize_inputs=NORMALIZE_INPUTS,
            use_continuous_quantile_head=USE_CONTINUOUS_QUANTILE_HEAD,
            force_flip_invariance=FORCE_FLIP_INVARIANCE,
            infer_is_positive=INFER_IS_POSITIVE,
            fix_quantile_crossing=FIX_QUANTILE_CROSSING,
        )
    )

    has_xreg = hasattr(model, "forecast_with_covariates")
    print(f"[INFO] TimesFM loaded. forecast_with_covariates available: {has_xreg}")

    return model


# ---------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------

def load_timesfm_frame(gauge_id: str = BASIN_ID) -> Tuple[pd.DataFrame, Dict[str, float]]:
    df = load_basin(gauge_id).copy()

    for col in BASE_DYNAMIC + ["qobs_mm"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=BASE_DYNAMIC + ["qobs_mm"]).copy()

    static_df = load_static_metadata_raw()
    gid = str(gauge_id).zfill(8)

    static_vals: Dict[str, float] = {}
    if gid in static_df.index:
        # Normalize static values across all CAMELS basins for numerical stability.
        means = static_df.mean(axis=0)
        stds = static_df.std(axis=0).replace(0.0, 1.0).fillna(1.0)
        row = ((static_df.loc[gid] - means) / stds).fillna(0.0)

        for col in STATIC_FEATURES:
            if col in row.index:
                static_vals[col] = float(row[col])

    return df, static_vals


def split_context_and_forecast(
    df: pd.DataFrame,
    context_start: str,
    context_end: str,
    forecast_start: str,
    forecast_end: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    context_df = df.loc[context_start:context_end].copy()
    forecast_df = df.loc[forecast_start:forecast_end].copy()

    if len(context_df) < 64:
        raise RuntimeError("TimesFM needs at least a modest context length; got too few rows.")
    if len(forecast_df) < 1:
        raise RuntimeError("Forecast split is empty.")

    return context_df, forecast_df


# ---------------------------------------------------------------------
# Covariate wrappers
# ---------------------------------------------------------------------

def _build_static_numerical_covariates(static_vals: Dict[str, float]) -> Dict[str, List[float]]:
    return {
        k: [float(v)]
        for k, v in static_vals.items()
        if np.isfinite(v)
    }


def _build_dynamic_covariates_full(
    context_cov_df: pd.DataFrame,
    future_df: pd.DataFrame,
) -> Dict[str, List[np.ndarray]]:
    full = pd.concat([context_cov_df[BASE_DYNAMIC], future_df[BASE_DYNAMIC]], axis=0)

    out = {}
    for col in BASE_DYNAMIC:
        out[col] = [_safe_float_array(full[col].values)]

    return out


def _build_dynamic_covariates_train_test(
    context_cov_df: pd.DataFrame,
    future_df: pd.DataFrame,
) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[np.ndarray]]]:
    train_dyn = {}
    test_dyn = {}

    for col in BASE_DYNAMIC:
        train_dyn[col] = [_safe_float_array(context_cov_df[col].values)]
        test_dyn[col] = [_safe_float_array(future_df[col].values)]

    return train_dyn, test_dyn


def _extract_point_forecast(point, horizon: int) -> np.ndarray:
    arr = np.asarray(point, dtype=float)

    if arr.ndim == 1:
        pred = arr
    elif arr.ndim == 2:
        pred = arr[0]
    else:
        pred = arr.reshape(arr.shape[0], -1)[0]

    # Some covariate APIs may return context+horizon; use the last horizon.
    if len(pred) >= horizon:
        pred = pred[-horizon:]
    else:
        raise RuntimeError(f"Forecast too short: got {len(pred)}, needed {horizon}")

    return np.asarray(pred, dtype=float)


def _extract_quantiles(quantiles, horizon: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    if quantiles is None:
        return None, None, None

    q = np.asarray(quantiles, dtype=float)

    if q.ndim != 3:
        return None, None, None

    q0 = q[0]

    if q0.shape[0] >= horizon:
        q0 = q0[-horizon:, :]
    else:
        return None, None, None

    # TimesFM convention in docs: index 0 = mean, 1 = q10, 5 = q50, 9 = q90.
    q10 = q0[:, 1] if q0.shape[1] > 1 else None
    q50 = q0[:, 5] if q0.shape[1] > 5 else None
    q90 = q0[:, 9] if q0.shape[1] > 9 else None

    return q10, q50, q90


def forecast_plain_chunk(model, context_values: List[float], horizon: int):
    inputs = [_safe_float_array(context_values[-MAX_CONTEXT_COMPILE:])]

    point, quantiles = model.forecast(
        horizon=horizon,
        inputs=inputs,
    )

    pred = _extract_point_forecast(point, horizon)
    q10, q50, q90 = _extract_quantiles(quantiles, horizon)

    return pred, q10, q50, q90, "plain"


def forecast_xreg_chunk(
    model,
    context_values: List[float],
    future_df: pd.DataFrame,
    context_cov_df: pd.DataFrame,
    static_vals: Dict[str, float],
    xreg_mode: str,
):
    """
    Tries multiple known TimesFM 2.5 XReg call signatures.

    If all fail, falls back to plain forecast().
    """
    horizon = len(future_df)
    context_arr = _safe_float_array(context_values[-MAX_CONTEXT_COMPILE:])

    # Align covariate context to exact context length used.
    context_cov_tail = context_cov_df.iloc[-len(context_arr):].copy()

    if (not TRY_XREG) or xreg_mode == "plain" or (not hasattr(model, "forecast_with_covariates")):
        return forecast_plain_chunk(model, context_values, horizon)

    inputs = [context_arr]
    static_num = _build_static_numerical_covariates(static_vals)
    full_dyn = _build_dynamic_covariates_full(context_cov_tail, future_df)
    train_dyn, test_dyn = _build_dynamic_covariates_train_test(context_cov_tail, future_df)

    # Signature 1: current skill-style API with full dynamic covariates.
    try:
        point, quantiles = model.forecast_with_covariates(
            inputs=inputs,
            dynamic_numerical_covariates=full_dyn,
            static_numerical_covariates=static_num,
            xreg_mode=xreg_mode,
            normalize_xreg_target_per_input=True,
        )
        pred = _extract_point_forecast(point, horizon)
        q10, q50, q90 = _extract_quantiles(quantiles, horizon)
        return pred, q10, q50, q90, xreg_mode
    except Exception as e1:
        err1 = e1

    # Signature 2: train/test dynamic covariates.
    try:
        point, quantiles = model.forecast_with_covariates(
            horizon=horizon,
            inputs=inputs,
            train_dynamic_numerical_covariates=train_dyn,
            test_dynamic_numerical_covariates=test_dyn,
            static_numerical_covariates=static_num,
            xreg_mode=xreg_mode,
            normalize_xreg_target_per_input=True,
        )
        pred = _extract_point_forecast(point, horizon)
        q10, q50, q90 = _extract_quantiles(quantiles, horizon)
        return pred, q10, q50, q90, xreg_mode
    except Exception as e2:
        err2 = e2

    # Signature 3: variant without horizon.
    try:
        point, quantiles = model.forecast_with_covariates(
            inputs=inputs,
            train_dynamic_numerical_covariates=train_dyn,
            test_dynamic_numerical_covariates=test_dyn,
            static_numerical_covariates=static_num,
            xreg_mode=xreg_mode,
            normalize_xreg_target_per_input=True,
        )
        pred = _extract_point_forecast(point, horizon)
        q10, q50, q90 = _extract_quantiles(quantiles, horizon)
        return pred, q10, q50, q90, xreg_mode
    except Exception as e3:
        print(
            "[WARN] XReg failed for this chunk; falling back to plain forecast. "
            f"errors=({type(err1).__name__}, {type(err2).__name__}, {type(e3).__name__})"
        )
        return forecast_plain_chunk(model, context_values, horizon)


# ---------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------

def rollout_timesfm_variant(
    model,
    context_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    static_vals: Dict[str, float],
    variant: str,
    context_len: int,
    chunk_horizon: int,
    xreg_mode: str,
) -> pd.DataFrame:
    """
    A = append observed future targets after each chunk.
    B = append predicted future targets after each chunk.

    TimesFM always needs target context; B is therefore a self-fed recursive
    rollout after the train/test boundary.
    """
    if variant not in {"A", "B"}:
        raise ValueError("variant must be A or B")

    context_values = context_df["qobs_mm"].astype(float).tolist()[-context_len:]
    context_cov_df = context_df[BASE_DYNAMIC].copy().iloc[-context_len:]

    rows = []
    n = len(forecast_df)

    for start in tqdm(range(0, n, chunk_horizon), desc=f"TimesFM-{variant} rollout"):
        end = min(start + chunk_horizon, n)
        future_chunk = forecast_df.iloc[start:end].copy()
        horizon = len(future_chunk)

        pred, q10, q50, q90, actual_mode_used = forecast_xreg_chunk(
            model=model,
            context_values=context_values,
            future_df=future_chunk,
            context_cov_df=context_cov_df,
            static_vals=static_vals,
            xreg_mode=xreg_mode,
        )

        pred = np.maximum(pred, 0.0)

        for i, (dt, y_true, y_pred) in enumerate(zip(future_chunk.index, future_chunk["qobs_mm"].values, pred)):
            row = {
                "date": str(dt),
                "y_true": float(y_true),
                f"timesfm_{variant}": float(y_pred),
                "variant": variant,
                "requested_xreg_mode": xreg_mode,
                "actual_mode_used": actual_mode_used,
                "context_len": context_len,
                "chunk_horizon": chunk_horizon,
            }
            if q10 is not None:
                row[f"timesfm_{variant}_q10"] = float(q10[i])
            if q50 is not None:
                row[f"timesfm_{variant}_q50"] = float(q50[i])
            if q90 is not None:
                row[f"timesfm_{variant}_q90"] = float(q90[i])
            rows.append(row)

        # Update target context.
        if variant == "A":
            context_values.extend(future_chunk["qobs_mm"].astype(float).tolist())
        else:
            context_values.extend(pred.astype(float).tolist())

        # Update covariate context with known covariates for that future period.
        context_cov_df = pd.concat([context_cov_df, future_chunk[BASE_DYNAMIC]], axis=0)
        context_values = context_values[-context_len:]
        context_cov_df = context_cov_df.iloc[-context_len:]

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Validation search
# ---------------------------------------------------------------------

def candidate_configs() -> List[Dict]:
    configs = []

    for context_len in CONTEXT_LEN_CANDIDATES:
        for chunk_horizon in CHUNK_HORIZON_CANDIDATES:
            for xreg_mode in XREG_MODE_CANDIDATES:
                configs.append({
                    "context_len": int(context_len),
                    "chunk_horizon": int(chunk_horizon),
                    "xreg_mode": str(xreg_mode),
                })

    return configs


def search_timesfm_variant(
    model,
    df: pd.DataFrame,
    static_vals: Dict[str, float],
    variant: str,
) -> Tuple[Dict, pd.DataFrame]:
    context_df, val_df = split_context_and_forecast(
        df=df,
        context_start=HPO_TRAIN_START,
        context_end=HPO_TRAIN_END,
        forecast_start=VAL_START,
        forecast_end=VAL_END,
    )

    rows = []

    print("\n" + "=" * 120)
    print(f"TimesFM-{variant} validation search")
    print("=" * 120)

    for trial_id, cfg in enumerate(candidate_configs(), start=1):
        try:
            pred_df = rollout_timesfm_variant(
                model=model,
                context_df=context_df,
                forecast_df=val_df,
                static_vals=static_vals,
                variant=variant,
                context_len=cfg["context_len"],
                chunk_horizon=cfg["chunk_horizon"],
                xreg_mode=cfg["xreg_mode"],
            )

            pred_col = f"timesfm_{variant}"
            scores = metric_dict(pred_df["y_true"], pred_df[pred_col])

            actual_modes = "|".join(sorted(pred_df["actual_mode_used"].astype(str).unique()))

            rows.append({
                "variant": variant,
                "trial_id": trial_id,
                **cfg,
                "actual_modes_used": actual_modes,
                "val_nse": scores["nse"],
                "val_smape": scores["smape"],
                "val_rmse": scores["rmse"],
                "val_mae": scores["mae"],
                "status": "ok",
            })

        except Exception as e:
            rows.append({
                "variant": variant,
                "trial_id": trial_id,
                **cfg,
                "actual_modes_used": "",
                "val_nse": np.nan,
                "val_smape": np.nan,
                "val_rmse": np.nan,
                "val_mae": np.nan,
                "status": f"failed: {type(e).__name__}: {e}",
            })

    hpo_df = pd.DataFrame(rows)

    valid = hpo_df[hpo_df["status"] == "ok"].dropna(subset=["val_nse"]).copy()
    if len(valid) == 0:
        raise RuntimeError(f"No valid TimesFM-{variant} configs.")

    valid = valid.sort_values(["val_nse", "val_smape"], ascending=[False, True])
    best = valid.iloc[0].to_dict()

    best_cfg = {
        "context_len": int(best["context_len"]),
        "chunk_horizon": int(best["chunk_horizon"]),
        "xreg_mode": str(best["xreg_mode"]),
    }

    hpo_df = hpo_df.sort_values(["status", "val_nse", "val_smape"], ascending=[True, False, True])

    return best_cfg, hpo_df


# ---------------------------------------------------------------------
# Final forecast + plotting
# ---------------------------------------------------------------------

def final_forecast_variant(
    model,
    df: pd.DataFrame,
    static_vals: Dict[str, float],
    variant: str,
    cfg: Dict,
) -> Tuple[pd.DataFrame, Dict]:
    context_df, test_df = split_context_and_forecast(
        df=df,
        context_start=TRAIN_START,
        context_end=TRAIN_END,
        forecast_start=TEST_START,
        forecast_end=TEST_END,
    )

    pred_df = rollout_timesfm_variant(
        model=model,
        context_df=context_df,
        forecast_df=test_df,
        static_vals=static_vals,
        variant=variant,
        context_len=cfg["context_len"],
        chunk_horizon=cfg["chunk_horizon"],
        xreg_mode=cfg["xreg_mode"],
    )

    pred_col = f"timesfm_{variant}"
    scores = metric_dict(pred_df["y_true"], pred_df[pred_col])

    actual_modes = "|".join(sorted(pred_df["actual_mode_used"].astype(str).unique()))

    info = {
        **scores,
        "context_len": cfg["context_len"],
        "chunk_horizon": cfg["chunk_horizon"],
        "requested_xreg_mode": cfg["xreg_mode"],
        "actual_modes_used": actual_modes,
    }

    return pred_df, info


def plot_timesfm_ab(pred_a: pd.DataFrame, pred_b: pd.DataFrame) -> pd.DataFrame:
    a_cols = ["date", "y_true", "timesfm_A"]
    b_cols = ["date", "timesfm_B"]

    a = pred_a[a_cols].copy()
    b = pred_b[b_cols].copy()

    merged = a.merge(b, on="date", how="inner")
    merged["date"] = pd.to_datetime(merged["date"])

    merged_path = RESULTS_DIR / "timesfm_ab_predictions.csv"
    merged.to_csv(merged_path, index=False)

    # Full plot
    plt.figure(figsize=(16, 7))
    plt.plot(merged["date"], merged["y_true"], label="Actual", linewidth=2.0)
    plt.plot(merged["date"], merged["timesfm_A"], label="TimesFM-A", linewidth=1.2)
    plt.plot(merged["date"], merged["timesfm_B"], label="TimesFM-B", linewidth=1.2)
    plt.title(f"TimesFM A/B | Basin {BASIN_ID}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()
    full_path = FIGURES_DIR / f"timesfm_ab_full_{BASIN_ID}.png"
    plt.savefig(full_path, dpi=200, bbox_inches="tight")
    plt.close()

    # Zoom plot
    zoom = merged[
        (merged["date"] >= pd.to_datetime(PLOT_START)) &
        (merged["date"] <= pd.to_datetime(PLOT_END))
    ]

    plt.figure(figsize=(16, 7))
    plt.plot(zoom["date"], zoom["y_true"], label="Actual", linewidth=2.0)
    plt.plot(zoom["date"], zoom["timesfm_A"], label="TimesFM-A", linewidth=1.2)
    plt.plot(zoom["date"], zoom["timesfm_B"], label="TimesFM-B", linewidth=1.2)
    plt.title(f"TimesFM A/B Zoom | Basin {BASIN_ID} | {PLOT_START} to {PLOT_END}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()
    zoom_path = FIGURES_DIR / f"timesfm_ab_zoom_{BASIN_ID}.png"
    plt.savefig(zoom_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved TimesFM predictions: {merged_path}")
    print(f"[INFO] Saved TimesFM full plot: {full_path}")
    print(f"[INFO] Saved TimesFM zoom plot: {zoom_path}")

    return merged


# ---------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------

def run_timesfm_ab():
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 120)
    print(f"Single-basin TimesFM 2.5 benchmark for basin {BASIN_ID}")
    print("=" * 120)

    df, static_vals = load_timesfm_frame(BASIN_ID)
    model = load_timesfm_model()

    print(f"[INFO] Rows loaded: {len(df)}")
    print(f"[INFO] Train split: {TRAIN_START} to {TRAIN_END}")
    print(f"[INFO] Test split:  {TEST_START} to {TEST_END}")
    print(f"[INFO] Candidate configs: {len(candidate_configs())}")

    # Search A and B separately because their rollout mechanisms differ.
    best_b_cfg, b_hpo_df = search_timesfm_variant(
        model=model,
        df=df,
        static_vals=static_vals,
        variant="B",
    )
    b_hpo_path = RESULTS_DIR / "timesfm_B_hpo_trials.csv"
    b_hpo_df.to_csv(b_hpo_path, index=False)

    best_a_cfg, a_hpo_df = search_timesfm_variant(
        model=model,
        df=df,
        static_vals=static_vals,
        variant="A",
    )
    a_hpo_path = RESULTS_DIR / "timesfm_A_hpo_trials.csv"
    a_hpo_df.to_csv(a_hpo_path, index=False)

    # Final forecasts
    pred_b, info_b = final_forecast_variant(
        model=model,
        df=df,
        static_vals=static_vals,
        variant="B",
        cfg=best_b_cfg,
    )

    pred_a, info_a = final_forecast_variant(
        model=model,
        df=df,
        static_vals=static_vals,
        variant="A",
        cfg=best_a_cfg,
    )

    pred_a_path = RESULTS_DIR / "timesfm_A_predictions.csv"
    pred_b_path = RESULTS_DIR / "timesfm_B_predictions.csv"

    pred_a.to_csv(pred_a_path, index=False)
    pred_b.to_csv(pred_b_path, index=False)

    metric_rows = [
        {
            "model": "timesfm_B",
            "variant": "B",
            "rollout": "recursive_self_fed",
            "test_nse": info_b["nse"],
            "test_smape": info_b["smape"],
            "test_rmse": info_b["rmse"],
            "test_mae": info_b["mae"],
            "context_len": info_b["context_len"],
            "chunk_horizon": info_b["chunk_horizon"],
            "requested_xreg_mode": info_b["requested_xreg_mode"],
            "actual_modes_used": info_b["actual_modes_used"],
        },
        {
            "model": "timesfm_A",
            "variant": "A",
            "rollout": "observed_history",
            "test_nse": info_a["nse"],
            "test_smape": info_a["smape"],
            "test_rmse": info_a["rmse"],
            "test_mae": info_a["mae"],
            "context_len": info_a["context_len"],
            "chunk_horizon": info_a["chunk_horizon"],
            "requested_xreg_mode": info_a["requested_xreg_mode"],
            "actual_modes_used": info_a["actual_modes_used"],
        },
    ]

    metrics_df = pd.DataFrame(metric_rows).sort_values("test_nse", ascending=False)
    metrics_path = RESULTS_DIR / "timesfm_ab_summary_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    merged = plot_timesfm_ab(pred_a, pred_b)

    display_cols = [
        "model",
        "variant",
        "rollout",
        "test_nse",
        "test_smape",
        "test_rmse",
        "test_mae",
        "context_len",
        "chunk_horizon",
        "requested_xreg_mode",
        "actual_modes_used",
    ]

    table_print(metrics_df[display_cols], "TIMESFM FINAL TEST METRICS")

    hpo_display_cols = [
        "variant",
        "context_len",
        "chunk_horizon",
        "xreg_mode",
        "actual_modes_used",
        "val_nse",
        "val_smape",
        "val_rmse",
        "val_mae",
        "status",
    ]

    table_print(
        b_hpo_df.head(10)[hpo_display_cols],
        "TOP 10 TIMESFM-B VALIDATION CONFIGS",
    )
    table_print(
        a_hpo_df.head(10)[hpo_display_cols],
        "TOP 10 TIMESFM-A VALIDATION CONFIGS",
    )

    print(f"[INFO] Saved TimesFM-B HPO: {b_hpo_path}")
    print(f"[INFO] Saved TimesFM-A HPO: {a_hpo_path}")
    print(f"[INFO] Saved TimesFM metrics: {metrics_path}")
    print(f"[INFO] Saved TimesFM-A predictions: {pred_a_path}")
    print(f"[INFO] Saved TimesFM-B predictions: {pred_b_path}")

    return metrics_df, merged