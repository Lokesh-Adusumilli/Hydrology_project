import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.paths import DATA_INTERIM, DATA_RAW
from src.data.load_camels import load_basin


TRAIN_START = "1980-10-01"
TRAIN_END   = "1995-09-30"
TEST_START  = "1995-10-01"
TEST_END    = "2010-09-30"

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

BASE_DYNAMIC = [
    "PRCP(mm/day)",
    "SRAD(W/m2)",
    "Tmax(C)",
    "Tmin(C)",
    "Vp(Pa)",
]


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


def report_scores(scores, name):
    vals = np.array([v for v in scores.values() if not np.isnan(v)])
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    print(f"Basins evaluated: {len(vals)}")
    print(f"Median NSE:       {np.median(vals):.4f}")
    print(f"Mean NSE:         {np.mean(vals):.4f}")
    print(f"Min NSE:          {np.min(vals):.4f}")
    print(f"Max NSE:          {np.max(vals):.4f}")
    print(f"NSE > 0.0:        {(vals > 0).mean() * 100:.1f}%")
    print(f"NSE > 0.5:        {(vals > 0.5).mean() * 100:.1f}%")
    print(f"NSE > 0.7:        {(vals > 0.7).mean() * 100:.1f}%")
    print("=" * 60)


def load_benchmark_ids():
    with open(DATA_RAW / "531_basin_ids.txt") as f:
        return [line.strip().zfill(8) for line in f if line.strip()]


def load_static_metadata():
    path = DATA_INTERIM / "benchmark_531_attributes.csv"
    df = pd.read_csv(path)
    df["gauge_id"] = df["gauge_id"].astype(str).str.zfill(8)

    # keep only usable modeling columns
    keep_cols = ["gauge_id"] + [c for c in STATIC_FEATURES if c in df.columns]
    return df[keep_cols].copy()


def add_lag_features(df):
    df = df.copy()

    # precipitation lags 1..7
    for lag in range(1, 8):
        df[f"PRCP_lag_{lag}"] = df["PRCP(mm/day)"].shift(lag)

    # temperature lags 1..3
    for lag in range(1, 4):
        df[f"Tmax_lag_{lag}"] = df["Tmax(C)"].shift(lag)
        df[f"Tmin_lag_{lag}"] = df["Tmin(C)"].shift(lag)

    return df


def make_basin_design_matrix(gauge_id, static_row):
    df = load_basin(gauge_id)
    df = add_lag_features(df)

    for col in static_row.index:
        if col != "gauge_id":
            df[col] = static_row[col]

    df["gauge_id"] = gauge_id
    df["date"] = df.index

    return df.reset_index(drop=True)


def build_global_dataset():
    basin_ids = load_benchmark_ids()
    static_df = load_static_metadata()

    print(f"[INFO] Loaded benchmark basin IDs: {len(basin_ids)}")
    print(f"[INFO] Static metadata shape: {static_df.shape}")

    all_frames = []
    failed = []

    for i, gid in enumerate(tqdm(basin_ids, desc="Building basin design matrices"), start=1):
        try:
            static_row = static_df.loc[static_df["gauge_id"] == gid]
            if len(static_row) != 1:
                raise ValueError(f"Static row not unique for {gid}")

            basin_df = make_basin_design_matrix(gid, static_row.iloc[0])
            all_frames.append(basin_df)

            if i % 50 == 0:
                print(f"[STATUS] Processed {i}/{len(basin_ids)} basins")
        except Exception as e:
            failed.append((gid, str(e)))

    big_df = pd.concat(all_frames, axis=0, ignore_index=True)

    print(f"[INFO] Global design matrix shape: {big_df.shape}")
    print(f"[INFO] Failed basins: {len(failed)}")
    if failed:
        print("[INFO] First 10 failures:")
        for x in failed[:10]:
            print("   ", x)

    return big_df, failed


def split_train_test(big_df):
    train_df = big_df[(big_df["date"] >= TRAIN_START) & (big_df["date"] <= TRAIN_END)].copy()
    test_df  = big_df[(big_df["date"] >= TEST_START) & (big_df["date"] <= TEST_END)].copy()

    print(f"[INFO] Train rows before dropna: {len(train_df)}")
    print(f"[INFO] Test rows before dropna:  {len(test_df)}")

    return train_df, test_df


def get_feature_columns(df):
    lag_cols = [c for c in df.columns if c.startswith("PRCP_lag_") or c.startswith("Tmax_lag_") or c.startswith("Tmin_lag_")]
    feature_cols = BASE_DYNAMIC + lag_cols + [c for c in STATIC_FEATURES if c in df.columns]
    return feature_cols


def fit_and_evaluate(model_name="ols"):
    big_df, failed = build_global_dataset()
    train_df, test_df = split_train_test(big_df)

    feature_cols = get_feature_columns(big_df)
    target_col = "qobs_mm"

    # keep rows where target exists
    train_df = train_df[~train_df[target_col].isna()].copy()
    test_df  = test_df[~test_df[target_col].isna()].copy()

    print(f"[INFO] Train rows after target filtering: {len(train_df)}")
    print(f"[INFO] Test rows after target filtering:  {len(test_df)}")
    print(f"[INFO] Number of features: {len(feature_cols)}")

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    if model_name == "ols":
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression())
        ])
    elif model_name == "ridge":
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", RidgeCV(alphas=np.logspace(-4, 4, 20)))
        ])
    else:
        raise ValueError("model_name must be 'ols' or 'ridge'")

    print(f"[INFO] Fitting model: {model_name}")
    model.fit(X_train, y_train)
    print("[INFO] Model fit complete")

    y_pred_test = model.predict(X_test)
    test_df = test_df.copy()
    test_df["pred"] = y_pred_test

    basin_scores = {}
    for gid, sub in tqdm(test_df.groupby("gauge_id"), desc="Computing per-basin NSE"):
        basin_scores[gid] = nse(sub[target_col].values, sub["pred"].values)

    report_scores(basin_scores, f"Global {model_name.upper()} with forcing lags + static attrs")

    out = pd.DataFrame({
        "gauge_id": list(basin_scores.keys()),
        "nse": list(basin_scores.values())
    }).sort_values("gauge_id")

    out_path = DATA_INTERIM / f"global_{model_name}_basin_nse.csv"
    out.to_csv(out_path, index=False)
    print(f"[INFO] Saved basin NSEs to: {out_path}")

    return model, test_df, out, failed


if __name__ == "__main__":
    fit_and_evaluate(model_name="ols")
    fit_and_evaluate(model_name="ridge")