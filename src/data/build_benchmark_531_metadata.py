import pandas as pd

from src.paths import DATA_RAW, DATA_INTERIM
from src.data.load_camels import load_attributes


def load_benchmark_ids():
    path = DATA_RAW / "531_basin_ids.txt"
    with open(path) as f:
        basin_ids = [line.strip().zfill(8) for line in f if line.strip()]
    return basin_ids


def load_inventory():
    path = DATA_INTERIM / "basin_inventory.csv"
    return pd.read_csv(path)


def build_benchmark_metadata():
    basin_ids = load_benchmark_ids()
    attrs = load_attributes().reset_index()   # gauge_id becomes a column
    inv = load_inventory()

    attrs["gauge_id"] = attrs["gauge_id"].astype(str).str.zfill(8)
    inv["gauge_id"] = inv["gauge_id"].astype(str).str.zfill(8)

    # Keep only the 531 benchmark basins
    bench = pd.DataFrame({"gauge_id": basin_ids})

    # Merge static attributes
    bench = bench.merge(attrs, on="gauge_id", how="left")

    # Merge QC inventory fields
    qc_cols = [
        "gauge_id",
        "forcing_start",
        "forcing_end",
        "streamflow_start",
        "streamflow_end",
        "n_forcing_rows",
        "n_streamflow_rows",
    ]
    bench = bench.merge(inv[qc_cols], on="gauge_id", how="left")

    return bench


if __name__ == "__main__":
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)

    bench = build_benchmark_metadata()

    csv_path = DATA_INTERIM / "benchmark_531_attributes.csv"
    pq_path = DATA_INTERIM / "benchmark_531_attributes.parquet"

    bench.to_csv(csv_path, index=False)
    bench.to_parquet(pq_path, index=False)

    print("Saved:")
    print(" -", csv_path)
    print(" -", pq_path)
    print("\nShape:", bench.shape)
    print("\nFirst rows:")
    print(bench.head())

    print("\nMissing values by column (top 20):")
    print(bench.isna().sum().sort_values(ascending=False).head(20))