from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.load_camels import load_basin
from src.models.single_basin.config import (
    BASIN_ID,
    DATA_RAW,
    BASE_DYNAMIC,
    STATIC_FEATURES,
)


def _clean_gauge_id_series(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def load_static_metadata_raw() -> pd.DataFrame:
    """
    Load raw CAMELS attributes directly from camels_*.txt files.
    This avoids relying on any previously generated metadata CSV.
    """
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
        df["gauge_id"] = _clean_gauge_id_series(df["gauge_id"])
        parts.append(df.set_index("gauge_id"))

    merged = pd.concat(parts, axis=1)

    keep_cols = [c for c in STATIC_FEATURES if c in merged.columns]
    out = merged[keep_cols].copy()

    for col in keep_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def get_static_vector_for_basin(gauge_id: str = BASIN_ID) -> np.ndarray:
    """
    Static features normalized relative to all available CAMELS basins.

    For a single-basin model, static attributes are constant over time, but
    we still include them for architectural consistency with global models.
    """
    attrs = load_static_metadata_raw()
    gid = str(gauge_id).zfill(8)

    if gid not in attrs.index:
        raise ValueError(f"{gid} not found in static attribute table.")

    means = attrs.mean(axis=0)
    stds = attrs.std(axis=0).replace(0.0, 1.0).fillna(1.0)

    vec = attrs.loc[gid].copy()
    vec = (vec - means) / stds
    vec = vec.fillna(0.0)

    return vec.to_numpy(dtype=np.float32)


def load_single_basin_frame(mode: str, gauge_id: str = BASIN_ID) -> Tuple[pd.DataFrame, List[str], np.ndarray]:
    """
    Load one basin and prepare the model dataframe.

    Parameters
    ----------
    mode:
        "B" = target-memory forbidden
        "A" = target-memory allowed via qobs_lag1
    """
    if mode not in {"A", "B"}:
        raise ValueError("mode must be 'A' or 'B'")

    df = load_basin(gauge_id).copy()

    for col in BASE_DYNAMIC + ["qobs_mm"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    feature_cols = BASE_DYNAMIC.copy()

    if mode == "A":
        df["qobs_lag1"] = df["qobs_mm"].shift(1)
        feature_cols.append("qobs_lag1")

    df = df.dropna(subset=feature_cols + ["qobs_mm"]).copy()

    static_vec = get_static_vector_for_basin(gauge_id)

    return df, feature_cols, static_vec


def fit_dynamic_scaler(df: pd.DataFrame, feature_cols: List[str], start: str, end: str) -> Dict[str, np.ndarray]:
    """
    Fit mean/std scaler using only a specified training interval.
    """
    train = df.loc[start:end, feature_cols].copy()

    means = train.mean(axis=0).fillna(0.0)
    stds = train.std(axis=0).replace(0.0, 1.0).fillna(1.0)

    return {
        "mean": means.to_numpy(dtype=np.float32),
        "std": stds.to_numpy(dtype=np.float32),
        "columns": feature_cols,
    }


def make_pack(
    df: pd.DataFrame,
    feature_cols: List[str],
    scaler: Dict[str, np.ndarray],
    start: str,
    end: str,
    seq_len: int,
) -> Dict[str, np.ndarray]:
    """
    Build compact arrays for a split.

    Important:
    We include pre-start context so the first prediction in the split can use
    the preceding seq_len-1 days as context whenever available.
    """
    context_start = pd.to_datetime(start) - pd.Timedelta(days=seq_len - 1)

    sub = df.loc[context_start:end].copy()
    sub = sub.dropna(subset=feature_cols + ["qobs_mm"]).copy()

    x = sub[feature_cols].to_numpy(dtype=np.float32)
    y = sub["qobs_mm"].to_numpy(dtype=np.float32)
    dates = sub.index.astype(str).to_numpy()

    x = (x - scaler["mean"]) / scaler["std"]

    return {
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "dates": dates,
        "eval_start": str(pd.to_datetime(start).date()),
        "eval_end": str(pd.to_datetime(end).date()),
        "seq_len": seq_len,
    }