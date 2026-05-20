import numpy as np
import pandas as pd

from src.paths import FORCING_DIR, STREAMFLOW_DIR, ATTRS_DIR

FORCING_COLS = [
    "Year", "Mnth", "Day", "Hr",
    "Dayl(s)", "PRCP(mm/day)", "SRAD(W/m2)",
    "SWE(mm)", "Tmax(C)", "Tmin(C)", "Vp(Pa)"
]

MODEL_FEATURES = [
    "PRCP(mm/day)", "SRAD(W/m2)", "Tmax(C)", "Tmin(C)", "Vp(Pa)"
]


def load_forcing(gauge_id: str):
    files = list(FORCING_DIR.rglob(f"{gauge_id.zfill(8)}_lump_nldas_forcing_leap.txt"))
    if not files:
        raise FileNotFoundError(f"No forcing file found for gauge_id={gauge_id}")

    path = files[0]

    with open(path, "r") as f:
        lines = f.readlines()

    area_m2 = float(lines[2].strip())

    df = pd.read_csv(
        path,
        skiprows=4,
        sep=r"\s+",
        header=None,
        names=FORCING_COLS,
    )

    df["date"] = pd.to_datetime(
        df["Year"].astype(str) + "-" +
        df["Mnth"].astype(str).str.zfill(2) + "-" +
        df["Day"].astype(str).str.zfill(2)
    )

    df = df.set_index("date")[MODEL_FEATURES]
    return df, area_m2


def load_streamflow(gauge_id: str, area_m2: float):
    files = list(STREAMFLOW_DIR.rglob(f"{gauge_id.zfill(8)}_streamflow_qc.txt"))
    if not files:
        raise FileNotFoundError(f"No streamflow file found for gauge_id={gauge_id}")

    path = files[0]

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["gauge_id", "year", "month", "day", "qobs_cfs", "flag"],
        dtype={"gauge_id": str, "flag": str},
    )

    df["date"] = pd.to_datetime(df[["year", "month", "day"]])
    df = df.set_index("date")

    df["qobs_cfs"] = pd.to_numeric(df["qobs_cfs"], errors="coerce")
    df.loc[df["qobs_cfs"] == -999, "qobs_cfs"] = np.nan
    df.loc[df["flag"] == "M", "qobs_cfs"] = np.nan

    df["qobs_mm"] = df["qobs_cfs"] * 0.0283168 * 86400 / area_m2 * 1000
    df.loc[df["qobs_mm"] < 0, "qobs_mm"] = np.nan

    return df[["qobs_mm", "flag"]]


def load_basin(gauge_id: str):
    forcing, area_m2 = load_forcing(gauge_id)
    streamflow = load_streamflow(gauge_id, area_m2)
    df = forcing.join(streamflow, how="inner")
    return df


def load_attributes():
    fnames = [
        "camels_clim",
        "camels_geol",
        "camels_hydro",
        "camels_soil",
        "camels_topo",
        "camels_vege",
    ]

    dfs = []
    for fname in fnames:
        d = pd.read_csv(ATTRS_DIR / f"{fname}.txt", sep=";")
        d["gauge_id"] = d["gauge_id"].astype(str).str.zfill(8)
        dfs.append(d.set_index("gauge_id"))

    return pd.concat(dfs, axis=1)