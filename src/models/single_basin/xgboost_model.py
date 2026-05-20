from __future__ import annotations

import itertools
import random
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from xgboost import XGBRegressor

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
# XGBoost feature engineering settings
# ---------------------------------------------------------------------

PRCP_LAGS = list(range(1, 15))   # 1..14
TMAX_LAGS = list(range(1, 8))    # 1..7
TMIN_LAGS = list(range(1, 8))    # 1..7
VP_LAGS = list(range(1, 4))      # 1..3

ROLL_WINDOWS_PRCP = [3, 7, 14, 30]
ROLL_WINDOWS_TEMP = [7, 30]
ROLL_WINDOWS_VP = [7, 30]

QOBS_LAGS = list(range(1, 8))    # 1..7, only for A

# HPO search budget
XGB_MAX_HPARAM_TRIALS = 72


# ---------------------------------------------------------------------
# XGBoost hyperparameter candidates
# ---------------------------------------------------------------------

XGB_HPARAM_GRID = {
    "n_estimators": [200, 400, 700, 1000],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.08],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5, 10],
    "gamma": [0.0, 0.01, 0.1],
    "reg_alpha": [0.0, 0.001, 0.01, 0.1],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
}


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------
# Static attributes
# ---------------------------------------------------------------------

def get_normalized_static_row(gauge_id: str = BASIN_ID) -> pd.Series:
    """
    Static attributes normalized across all CAMELS basins.

    For a single-basin model these attributes are constant over time, so they
    do not add time variation. We still include them for consistency with the
    multi-basin benchmark pipeline.
    """
    attrs = load_static_metadata_raw()
    gid = str(gauge_id).zfill(8)

    if gid not in attrs.index:
        raise ValueError(f"{gid} not found in static metadata.")

    keep_cols = [c for c in STATIC_FEATURES if c in attrs.columns]

    means = attrs[keep_cols].mean(axis=0)
    stds = attrs[keep_cols].std(axis=0).replace(0.0, 1.0).fillna(1.0)

    row = attrs.loc[gid, keep_cols].copy()
    row = (row - means) / stds
    row = row.fillna(0.0)

    return row.astype(float)


# ---------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------

def add_exogenous_memory_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add exogenous memory features.

    These are allowed in both:
    - XGBoost-B: target-memory forbidden
    - XGBoost-A: target-memory allowed

    They do not use qobs_mm.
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

    for w in ROLL_WINDOWS_VP:
        out[f"Vp_mean_{w}"] = out["Vp(Pa)"].rolling(window=w).mean()

    # Smooth annual seasonality
    out["month"] = out.index.month
    out["dayofyear_sin"] = np.sin(2.0 * np.pi * out.index.dayofyear / 365.25)
    out["dayofyear_cos"] = np.cos(2.0 * np.pi * out.index.dayofyear / 365.25)

    return out


def add_qobs_lags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add target-memory features.

    These are used only in XGBoost-A.
    """
    out = df.copy()

    for lag in QOBS_LAGS:
        out[f"QOBS_lag_{lag}"] = out["qobs_mm"].shift(lag)

    return out


def add_static_features(df: pd.DataFrame, gauge_id: str = BASIN_ID) -> pd.DataFrame:
    """
    Add normalized static attributes as constant columns.
    """
    out = df.copy()
    static_row = get_normalized_static_row(gauge_id)

    for col, val in static_row.items():
        out[col] = float(val)

    return out


def load_feature_frame(gauge_id: str = BASIN_ID) -> pd.DataFrame:
    """
    Load one basin and build the full feature frame containing:
    - base dynamic variables
    - exogenous lags / rolling summaries
    - target lags
    - static attributes
    - qobs_mm target
    """
    df = load_basin(gauge_id).copy()

    for col in BASE_DYNAMIC + ["qobs_mm"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=BASE_DYNAMIC + ["qobs_mm"]).copy()

    df = add_exogenous_memory_features(df)
    df = add_qobs_lags(df)
    df = add_static_features(df, gauge_id)

    return df


def get_feature_sets(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Returns:
        a_features: target-memory allowed
        b_features: target-memory forbidden
    """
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
    qobs_memory = [c for c in df.columns if c.startswith("QOBS_lag_")]

    b_features = BASE_DYNAMIC + exog_memory + static_present
    a_features = b_features + qobs_memory

    return a_features, b_features


# ---------------------------------------------------------------------
# HPO config generation
# ---------------------------------------------------------------------

def generate_hparam_configs() -> List[Dict]:
    keys = list(XGB_HPARAM_GRID.keys())
    values = [XGB_HPARAM_GRID[k] for k in keys]

    all_configs = []
    for combo in itertools.product(*values):
        cfg = dict(zip(keys, combo))
        all_configs.append(cfg)

    rng = random.Random(SEED)
    rng.shuffle(all_configs)

    if XGB_MAX_HPARAM_TRIALS is not None:
        all_configs = all_configs[:XGB_MAX_HPARAM_TRIALS]

    return all_configs


def make_xgb_model(cfg: Dict) -> XGBRegressor:
    """
    Conservative CPU-compatible XGBoost setup.

    If your installed XGBoost supports GPU and you want to enable it later,
    add device="cuda" here. For this one-basin run, CPU hist is usually fine.
    """
    return XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
        **cfg,
    )


# ---------------------------------------------------------------------
# Train / validation / test helpers
# ---------------------------------------------------------------------

def split_for_hpo(df: pd.DataFrame, features: List[str]):
    train_df = df.loc[HPO_TRAIN_START:HPO_TRAIN_END].dropna(subset=features + ["qobs_mm"]).copy()
    val_df = df.loc[VAL_START:VAL_END].dropna(subset=features + ["qobs_mm"]).copy()
    return train_df, val_df


def split_for_final(df: pd.DataFrame, features: List[str]):
    train_df = df.loc[TRAIN_START:TRAIN_END].dropna(subset=features + ["qobs_mm"]).copy()
    test_df = df.loc[TEST_START:TEST_END].dropna(subset=features + ["qobs_mm"]).copy()
    return train_df, test_df


def evaluate_predictions(y_true, y_pred) -> Dict:
    return metric_dict(y_true, y_pred)


def run_hpo_for_variant(
    mode: str,
    df: pd.DataFrame,
    features: List[str],
) -> Tuple[Dict, pd.DataFrame]:
    """
    Tune XGBoost hyperparameters using validation NSE.
    """
    print("\n" + "=" * 100)
    print(f"XGBoost-{mode} hyperparameter search")
    print("=" * 100)

    train_df, val_df = split_for_hpo(df, features)

    print(f"[XGBoost-{mode}] Train rows: {len(train_df)}")
    print(f"[XGBoost-{mode}] Val rows:   {len(val_df)}")
    print(f"[XGBoost-{mode}] Features:   {len(features)}")

    configs = generate_hparam_configs()
    rows = []

    X_train = train_df[features]
    y_train = train_df["qobs_mm"]
    X_val = val_df[features]
    y_val = val_df["qobs_mm"]

    for trial_id, cfg in enumerate(tqdm(configs, desc=f"XGBoost-{mode} HPO"), start=1):
        try:
            model = make_xgb_model(cfg)
            model.fit(X_train, y_train)

            pred_val = model.predict(X_val)
            scores = evaluate_predictions(y_val, pred_val)

            rows.append({
                "mode": mode,
                "trial_id": trial_id,
                **cfg,
                "val_nse": scores["nse"],
                "val_smape": scores["smape"],
                "val_rmse": scores["rmse"],
                "val_mae": scores["mae"],
                "status": "ok",
            })

        except Exception as e:
            rows.append({
                "mode": mode,
                "trial_id": trial_id,
                **cfg,
                "val_nse": np.nan,
                "val_smape": np.nan,
                "val_rmse": np.nan,
                "val_mae": np.nan,
                "status": f"failed: {e}",
            })

    hpo_df = pd.DataFrame(rows)

    valid = hpo_df[hpo_df["status"] == "ok"].copy()
    valid = valid.dropna(subset=["val_nse"])

    if len(valid) == 0:
        raise RuntimeError(f"No successful XGBoost-{mode} HPO trials.")

    valid = valid.sort_values(["val_nse", "val_smape"], ascending=[False, True])
    best_row = valid.iloc[0].to_dict()

    best_cfg = {
        k: best_row[k]
        for k in XGB_HPARAM_GRID.keys()
    }

    print(f"[XGBoost-{mode}] Best validation NSE: {best_row['val_nse']:.4f}")
    print(f"[XGBoost-{mode}] Best validation sMAPE: {best_row['val_smape']:.4f}")
    print(f"[XGBoost-{mode}] Best config: {best_cfg}")

    return best_cfg, hpo_df.sort_values("val_nse", ascending=False)


def train_final_xgb(
    mode: str,
    df: pd.DataFrame,
    features: List[str],
    best_cfg: Dict,
):
    """
    Train final model on full train period and evaluate on test.
    """
    train_df, test_df = split_for_final(df, features)

    print("\n" + "=" * 100)
    print(f"Training final XGBoost-{mode}")
    print("=" * 100)
    print(f"[XGBoost-{mode}] Train rows: {len(train_df)}")
    print(f"[XGBoost-{mode}] Test rows:  {len(test_df)}")
    print(f"[XGBoost-{mode}] Features:   {len(features)}")

    model = make_xgb_model(best_cfg)
    model.fit(train_df[features], train_df["qobs_mm"])

    y_pred = model.predict(test_df[features])
    y_true = test_df["qobs_mm"].values

    scores = evaluate_predictions(y_true, y_pred)

    pred_df = pd.DataFrame({
        "date": test_df.index.astype(str),
        "y_true": y_true,
        f"xgboost_{mode}": y_pred,
    })

    fi_df = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    metric_row = {
        "model": f"xgboost_{mode}",
        **scores,
        "best_config": str(best_cfg),
        "n_features": len(features),
    }

    return model, pred_df, fi_df, metric_row


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_xgboost_ab(pred_a: pd.DataFrame, pred_b: pd.DataFrame):
    a = pred_a[["date", "y_true", "xgboost_A"]].copy()
    b = pred_b[["date", "xgboost_B"]].copy()

    merged = a.merge(b, on="date", how="inner")
    merged["date"] = pd.to_datetime(merged["date"])

    merged_path = RESULTS_DIR / "xgboost_ab_predictions.csv"
    merged.to_csv(merged_path, index=False)

    plt.figure(figsize=(16, 7))
    plt.plot(merged["date"], merged["y_true"], label="Actual", linewidth=2.0)
    plt.plot(merged["date"], merged["xgboost_A"], label="XGBoost-A", linewidth=1.2)
    plt.plot(merged["date"], merged["xgboost_B"], label="XGBoost-B", linewidth=1.2)
    plt.title(f"XGBoost A/B | Basin {BASIN_ID}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()
    full_path = FIGURES_DIR / f"xgboost_ab_full_{BASIN_ID}.png"
    plt.savefig(full_path, dpi=200, bbox_inches="tight")
    plt.close()

    zoom = merged[
        (merged["date"] >= pd.to_datetime(PLOT_START)) &
        (merged["date"] <= pd.to_datetime(PLOT_END))
    ]

    plt.figure(figsize=(16, 7))
    plt.plot(zoom["date"], zoom["y_true"], label="Actual", linewidth=2.0)
    plt.plot(zoom["date"], zoom["xgboost_A"], label="XGBoost-A", linewidth=1.2)
    plt.plot(zoom["date"], zoom["xgboost_B"], label="XGBoost-B", linewidth=1.2)
    plt.title(f"XGBoost A/B Zoom | Basin {BASIN_ID} | {PLOT_START} to {PLOT_END}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()
    zoom_path = FIGURES_DIR / f"xgboost_ab_zoom_{BASIN_ID}.png"
    plt.savefig(zoom_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved XGBoost predictions: {merged_path}")
    print(f"[INFO] Saved XGBoost full plot: {full_path}")
    print(f"[INFO] Saved XGBoost zoom plot: {zoom_path}")

    return merged


def plot_feature_importance(fi_df: pd.DataFrame, mode: str, top_k: int = 25):
    top = fi_df.head(top_k).copy()

    plt.figure(figsize=(10, 8))
    plt.barh(top["feature"][::-1], top["importance"][::-1])
    plt.title(f"Top {top_k} XGBoost-{mode} Feature Importances | Basin {BASIN_ID}")
    plt.xlabel("Importance")
    plt.tight_layout()

    out_path = FIGURES_DIR / f"xgboost_{mode}_feature_importance_top{top_k}_{BASIN_ID}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved feature importance plot: {out_path}")


# ---------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------

def run_xgboost_variant(mode: str, df: pd.DataFrame, features: List[str]):
    best_cfg, hpo_df = run_hpo_for_variant(mode=mode, df=df, features=features)

    hpo_path = RESULTS_DIR / f"xgboost_{mode}_hpo_trials.csv"
    hpo_df.to_csv(hpo_path, index=False)

    model, pred_df, fi_df, metric_row = train_final_xgb(
        mode=mode,
        df=df,
        features=features,
        best_cfg=best_cfg,
    )

    pred_path = RESULTS_DIR / f"xgboost_{mode}_predictions.csv"
    fi_path = RESULTS_DIR / f"xgboost_{mode}_feature_importance.csv"

    pred_df.to_csv(pred_path, index=False)
    fi_df.to_csv(fi_path, index=False)

    plot_feature_importance(fi_df, mode=mode)

    print(f"[INFO] Saved XGBoost-{mode} HPO trials: {hpo_path}")
    print(f"[INFO] Saved XGBoost-{mode} predictions: {pred_path}")
    print(f"[INFO] Saved XGBoost-{mode} feature importance: {fi_path}")

    return pred_df, fi_df, metric_row, hpo_df


def run_xgboost_ab():
    set_seed(SEED)

    print("=" * 100)
    print(f"Single-basin XGBoost benchmark for basin {BASIN_ID}")
    print("=" * 100)

    df = load_feature_frame(BASIN_ID)
    a_features, b_features = get_feature_sets(df)

    print(f"[INFO] Total rows after feature engineering: {len(df)}")
    print(f"[INFO] XGBoost-B feature count: {len(b_features)}")
    print(f"[INFO] XGBoost-A feature count: {len(a_features)}")

    pred_b, fi_b, metrics_b, hpo_b = run_xgboost_variant(
        mode="B",
        df=df,
        features=b_features,
    )

    pred_a, fi_a, metrics_a, hpo_a = run_xgboost_variant(
        mode="A",
        df=df,
        features=a_features,
    )

    metrics_df = pd.DataFrame([metrics_b, metrics_a])
    metrics_path = RESULTS_DIR / "xgboost_ab_summary_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    merged = plot_xgboost_ab(pred_a, pred_b)

    print("\n" + "=" * 100)
    print("XGBoost A/B SUMMARY")
    print("=" * 100)
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 100)

    print("\n" + "=" * 100)
    print("XGBoost sMAPE SUMMARY")
    print("=" * 100)
    print(
        metrics_df[["model", "smape"]]
        .sort_values("smape")
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print("=" * 100)

    print(f"[INFO] Saved XGBoost summary metrics: {metrics_path}")

    return metrics_df, merged