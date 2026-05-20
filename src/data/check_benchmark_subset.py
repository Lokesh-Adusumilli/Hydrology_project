from src.paths import DATA_RAW, FORCING_DIR


def get_local_basin_ids():
    return sorted({
        p.name.split("_")[0]
        for p in FORCING_DIR.rglob("*_lump_nldas_forcing_leap.txt")
    })


def get_benchmark_basin_ids():
    path = DATA_RAW / "531_basin_ids.txt"
    with open(path) as f:
        return sorted([line.strip().zfill(8) for line in f if line.strip()])


if __name__ == "__main__":
    local_ids = set(get_local_basin_ids())
    benchmark_ids = set(get_benchmark_basin_ids())

    overlap = sorted(local_ids & benchmark_ids)
    missing = sorted(benchmark_ids - local_ids)
    extra = sorted(local_ids - benchmark_ids)

    print("=" * 60)
    print("LOCAL VS KRATZERT 531 BENCHMARK")
    print("=" * 60)
    print(f"Local basin count:      {len(local_ids)}")
    print(f"Benchmark basin count:  {len(benchmark_ids)}")
    print(f"Overlap count:          {len(overlap)}")
    print(f"Missing benchmark IDs:  {len(missing)}")
    print(f"Extra local IDs:        {len(extra)}")

    print("\nFirst 20 benchmark IDs:")
    print(sorted(list(benchmark_ids))[:20])

    print("\nFirst 20 overlapping IDs:")
    print(overlap[:20])

    if missing:
        print("\nFirst 20 missing benchmark IDs:")
        print(missing[:20])

    if extra:
        print("\nFirst 20 extra local IDs:")
        print(extra[:20])