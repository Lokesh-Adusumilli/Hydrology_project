import pandas as pd
from pathlib import Path
from tqdm import tqdm

from src.paths import FORCING_DIR, STREAMFLOW_DIR


FORCING_COLS = [
    "Year", "Mnth", "Day", "Hr",
    "Dayl(s)", "PRCP(mm/day)", "SRAD(W/m2)",
    "SWE(mm)", "Tmax(C)", "Tmin(C)", "Vp(Pa)"
]


def get_local_basin_ids():
    basin_ids = sorted({
        p.name.split("_")[0]
        for p in FORCING_DIR.rglob("*_lump_nldas_forcing_leap.txt")
    })
    return basin_ids


def get_forcing_file(gauge_id: str):
    files = list(FORCING_DIR.rglob(f"{gauge_id}_lump_nldas_forcing_leap.txt"))
    if not files:
        return None
    return files[0]


def get_streamflow_file(gauge_id: str):
    files = list(STREAMFLOW_DIR.rglob(f"{gauge_id}_streamflow_qc.txt"))
    if not files:
        return None
    return files[0]


def forcing_date_range(path: Path):
    df = pd.read_csv(
        path,
        skiprows=4,
        sep=r"\s+",
        header=None,
        names=FORCING_COLS
    )
    dates = pd.to_datetime(
        df["Year"].astype(str) + "-" +
        df["Mnth"].astype(str).str.zfill(2) + "-" +
        df["Day"].astype(str).str.zfill(2)
    )
    return dates.min(), dates.max(), len(df)


def streamflow_date_range(path: Path):
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["gauge_id", "year", "month", "day", "qobs_cfs", "flag"]
    )
    dates = pd.to_datetime(df[["year", "month", "day"]])
    return dates.min(), dates.max(), len(df)


def build_inventory():
    basin_ids = get_local_basin_ids()
    rows = []

    for gid in tqdm(basin_ids, desc="Inventorying basins"):
        forcing_path = get_forcing_file(gid)
        streamflow_path = get_streamflow_file(gid)

        row = {"gauge_id": gid}

        if forcing_path is not None:
            f_start, f_end, f_n = forcing_date_range(forcing_path)
            row["forcing_start"] = f_start
            row["forcing_end"] = f_end
            row["n_forcing_rows"] = f_n
        else:
            row["forcing_start"] = None
            row["forcing_end"] = None
            row["n_forcing_rows"] = None

        if streamflow_path is not None:
            s_start, s_end, s_n = streamflow_date_range(streamflow_path)
            row["streamflow_start"] = s_start
            row["streamflow_end"] = s_end
            row["n_streamflow_rows"] = s_n
        else:
            row["streamflow_start"] = None
            row["streamflow_end"] = None
            row["n_streamflow_rows"] = None

        rows.append(row)

    return pd.DataFrame(rows).sort_values("gauge_id")


if __name__ == "__main__":
    from src.paths import DATA_INTERIM

    DATA_INTERIM.mkdir(parents=True, exist_ok=True)

    inventory = build_inventory()
    out_path = DATA_INTERIM / "basin_inventory.csv"
    inventory.to_csv(out_path, index=False)

    print(inventory.head())
    print(f"\nSaved: {out_path}")
    print(f"Total basins: {len(inventory)}")