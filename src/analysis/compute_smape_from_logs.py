from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path.home() / "Hydrology/camels_project"
LOGS_ROOT = PROJECT_ROOT / "logs"


def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        return np.nan

    denom = np.abs(y_true) + np.abs(y_pred) + 1e-8
    return float(100.0 * np.mean(2.0 * np.abs(y_pred - y_true) / denom))


def latest_file(glob_pattern: str) -> Path | None:
    files = sorted(LOGS_ROOT.glob(glob_pattern))
    return files[-1] if files else None


def compute_from_predictions_long(path: Path, model_family: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"gauge_id", "variant", "y_true", "y_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")

    rows = []
    for variant, sub in df.groupby("variant"):
        basin_scores = []
        for gid, basin_df in sub.groupby("gauge_id"):
            score = smape(basin_df["y_true"], basin_df["y_pred"])
            basin_scores.append(score)

        basin_scores = np.asarray([x for x in basin_scores if not np.isnan(x)], dtype=float)

        rows.append({
            "ModelClass": model_family,
            "Variant": variant,
            "Basins": len(basin_scores),
            "Mean_sMAPE": np.mean(basin_scores) if len(basin_scores) else np.nan,
            "Median_sMAPE": np.median(basin_scores) if len(basin_scores) else np.nan,
            "Min_sMAPE": np.min(basin_scores) if len(basin_scores) else np.nan,
            "Max_sMAPE": np.max(basin_scores) if len(basin_scores) else np.nan,
            "PredLog": str(path),
        })

    return pd.DataFrame(rows)


def main():
    targets = [
        ("SARIMAX", latest_file("sarimax_ab/*/predictions_long.csv")),
        ("XGBoost", latest_file("xgboost_ab/*/predictions_long.csv")),
        ("LSTM", latest_file("lstm_ab/*/predictions_long.csv")),
    ]

    out_frames = []

    for model_family, path in targets:
        if path is None:
            print(f"[WARN] No prediction log found for {model_family}")
            continue

        print(f"[INFO] Using {model_family} log: {path}")
        out_frames.append(compute_from_predictions_long(path, model_family))

    if not out_frames:
        print("[ERROR] No prediction logs found.")
        return

    result = pd.concat(out_frames, axis=0, ignore_index=True)

    print("\n" + "=" * 120)
    print("sMAPE SUMMARY FROM SAVED PREDICTION LOGS")
    print("=" * 120)
    print(result.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print("=" * 120)

    out_path = PROJECT_ROOT / "data" / "interim" / "smape_summary_from_logs.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    print(f"[INFO] Saved summary to: {out_path}")


if __name__ == "__main__":
    main()