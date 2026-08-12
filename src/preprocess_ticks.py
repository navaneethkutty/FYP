"""
Optimized tick-level preprocessing for large (multi-month) BTC spot+futures
trade datasets.

Why this version doesn't blow up your machine, unlike a naive
"load everything, sort, then slice" approach:

  Stage 1 (CSV -> Parquet cache)
    Each raw CSV is streamed through Polars' streaming engine straight to a
    small Parquet file (symbol_id, price, trade_time only). Nothing about
    a whole file, let alone the whole 2-month dataset, is ever held in RAM
    at once. This stage is cached: reruns (e.g. while you tune slicing
    params) skip files that are already converted.

  Stage 2 (Parquet -> per-slice .bin)
    Instead of sorting the entire merged dataset once and slicing it in
    memory, each 6-hour (or whatever) slice is pulled directly out of the
    Parquet cache with a `trade_time` filter. Parquet row-group statistics
    let Polars skip row groups outside the requested window, so this is
    fast and only ever materializes one slice's worth of rows at a time.
    Slices are independent, so a small bounded process pool parallelizes
    across cores without letting memory usage grow with dataset size.

Peak memory therefore scales with slice size (thousands-to-low-millions of
rows) rather than with total dataset size (hundreds of millions of rows).
"""

import argparse
import gc
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import polars as pl

from fixed_point import (
    quantize,
    INT_BITS_DEFAULT,
    FRAC_BITS_DEFAULT,
)

MAX_UINT32 = (1 << 32) - 1

TICK_COLUMNS = [
    "trade_id",
    "price",
    "quantity",
    "quote_quantity",
    "trade_time",
    "buyer_maker_flag",
    "best_match_flag",
]

TICK_DTYPE = np.dtype(
    {
        "names": ["symbol_id", "log_q", "ts_rel"],
        "formats": ["u1", "<i4", "<u4"],
        "offsets": [0, 1, 5],
        "itemsize": 9,
    }
)

# Row group size for the Parquet cache. Kept small-ish relative to a typical
# slice so that row-group pruning during slice reads is fine-grained instead
# of pulling in a whole neighboring slice's worth of extra data.
CACHE_ROW_GROUP_SIZE = 200_000


# --------------------------------------------------------------------------
# CSV parsing helpers (unchanged behavior from the original script)
# --------------------------------------------------------------------------

def normalize_col(name):
    return name.strip().lower().replace(" ", "_")


def detect_header(path):
    with open(path, "r") as f:
        first_token = f.readline().split(",")[0].strip()

    try:
        float(first_token)
        return False
    except ValueError:
        return True


def discover_files(indir, pattern):
    files = sorted(indir.glob(pattern))

    if not files:
        raise SystemExit(f"No files matched '{pattern}' in {indir}")

    return files


def file_lazyframe(path):
    has_header = detect_header(path)

    if has_header:
        lf = pl.scan_csv(path)

        columns = lf.collect_schema().names()
        lf = lf.rename({c: normalize_col(c) for c in columns})

        columns = lf.collect_schema().names()
        rename_map = {}

        if "time" in columns:
            rename_map["time"] = "trade_time"
        if "id" in columns:
            rename_map["id"] = "trade_id"

        if rename_map:
            lf = lf.rename(rename_map)
    else:
        lf = pl.scan_csv(path, has_header=False, new_columns=TICK_COLUMNS)

    return lf.select(
        pl.col("price").cast(pl.Float64),
        pl.col("trade_time").cast(pl.Int64),
    )


# --------------------------------------------------------------------------
# Stage 1: CSV -> cached Parquet, streamed, bounded memory, resumable
# --------------------------------------------------------------------------

def csv_to_parquet_cache(path, symbol_id, start_ms, end_ms, cache_dir):
    out_path = cache_dir / f"{symbol_id}_{path.stem}.parquet"

    if out_path.exists():
        return out_path, True

    lf = file_lazyframe(path)

    # Cheap sample to detect us/ns vs ms timestamps, same heuristic as before.
    sample = lf.select("trade_time").head(2000).collect()

    if sample.height == 0:
        pl.DataFrame(
            {"trade_time": [], "price": [], "symbol_id": []},
            schema={
                "trade_time": pl.Int64,
                "price": pl.Float64,
                "symbol_id": pl.UInt8,
            },
        ).write_parquet(out_path)
        return out_path, False

    median_ts = sample["trade_time"].median()

    if median_ts > 10**14:
        lf = lf.with_columns((pl.col("trade_time") // 1000).alias("trade_time"))

    lf = (
        lf.filter(pl.col("trade_time").is_between(start_ms, end_ms, closed="left"))
        .with_columns(pl.lit(symbol_id, dtype=pl.UInt8).alias("symbol_id"))
        .select("trade_time", "price", "symbol_id")
    )

    # Streaming sink: writes Parquet incrementally, never holds the whole
    # file's worth of rows in memory at once.
    lf.sink_parquet(
        out_path,
        compression="zstd",
        row_group_size=CACHE_ROW_GROUP_SIZE,
    )

    return out_path, False


def build_parquet_cache(indir, pattern, symbol_id, start_ms, end_ms, cache_dir, label):
    files = discover_files(indir, pattern)
    print(f"  {len(files)} {label} file(s) to check against cache")

    out_paths = []

    for path in files:
        out_path, cached = csv_to_parquet_cache(
            path, symbol_id, start_ms, end_ms, cache_dir
        )
        out_paths.append(out_path)
        tag = "cached (reused)" if cached else "converted"
        print(f"    {path.name} -> {out_path.name} [{tag}]")

    return out_paths


# --------------------------------------------------------------------------
# Cheap global stats, computed via streaming aggregation (no full collect)
# --------------------------------------------------------------------------

def global_stats(parquet_paths):
    if not parquet_paths:
        return {"count": 0, "min_ts": None, "max_ts": None}

    lf = pl.scan_parquet(parquet_paths)

    stats = lf.select(
        pl.len().alias("count"),
        pl.col("trade_time").min().alias("min_ts"),
        pl.col("trade_time").max().alias("max_ts"),
    ).collect(engine="streaming")

    row = stats.row(0, named=True)
    return row


# --------------------------------------------------------------------------
# Stage 2: per-slice extraction, run in a bounded worker pool
# --------------------------------------------------------------------------

def pack_records(symbol_id, log_q, ts_rel):
    records = np.zeros(len(symbol_id), dtype=TICK_DTYPE)
    records["symbol_id"] = symbol_id
    records["log_q"] = log_q
    records["ts_rel"] = ts_rel
    return records


def inter_arrival_stats(ts):
    if len(ts) < 2:
        return {"min_gap_ms": None, "max_gap_ms": None, "mean_gap_ms": None}

    gaps = np.diff(ts)

    return {
        "min_gap_ms": float(gaps.min()),
        "max_gap_ms": float(gaps.max()),
        "mean_gap_ms": float(gaps.mean()),
    }


def process_slice(
    slice_index,
    slice_start,
    slice_end,
    parquet_paths,
    int_bits,
    frac_bits,
    outdir,
    spot_files,
    futures_files,
):
    # Row-group statistics on `trade_time` let Polars skip irrelevant chunks
    # of the cache here, so this only ever pulls this slice's rows into RAM.
    lf = pl.scan_parquet(parquet_paths)

    slice_df = (
        lf.filter(pl.col("trade_time").is_between(slice_start, slice_end, closed="left"))
        .sort("trade_time", maintain_order=True)
        .collect(engine="streaming")
    )

    count = slice_df.height

    if count == 0:
        return {"slice_index": slice_index, "empty": True}

    timestamps = slice_df["trade_time"].to_numpy().astype(np.int64)
    prices = slice_df["price"].to_numpy().astype(np.float64)
    symbols = slice_df["symbol_id"].to_numpy().astype(np.uint8)

    del slice_df
    gc.collect()

    t0 = int(timestamps[0])
    ts_rel = timestamps - t0
    span_ms = int(ts_rel[-1])

    if span_ms > MAX_UINT32:
        raise SystemExit(f"Slice {slice_index} exceeds uint32 capacity.")

    # In-place log to avoid the extra full-size temporaries np.where() would
    # allocate (it evaluates np.log(prices) over the whole array plus a
    # separate output array). Non-positive prices are clamped to 1.0 first
    # so log(1.0) == 0.0, matching the original np.where(..., 0.0) fallback.
    invalid = prices <= 0.0

    if np.any(invalid):
        prices[invalid] = 1.0

    del invalid
    np.log(prices, out=prices)

    log_q, overflow = quantize(prices, int_bits, frac_bits)
    overflow_count = int(overflow.sum())

    del prices
    gc.collect()

    records = pack_records(symbols, log_q, ts_rel.astype(np.uint32))

    out_path = outdir / f"ticks_{slice_index:04d}.bin"
    out_path.write_bytes(records.tobytes())

    spot_count = int(np.count_nonzero(symbols == 0))
    futures_count = int(np.count_nonzero(symbols == 1))

    slice_metadata = {
        "slice_index": slice_index,
        "file": out_path.name,
        "window": {
            "requested_start_ms": slice_start,
            "requested_end_ms": slice_end,
            "actual_start_ms": t0,
            "actual_end_ms": int(timestamps[-1]),
            "span_ms": span_ms,
        },
        "counts": {
            "total_ticks": count,
            "BTC_spot_ticks": spot_count,
            "BTC_futures_ticks": futures_count,
        },
        "inter_arrival_ms": {"interleaved": inter_arrival_stats(timestamps)},
        "quantization_overflows": {"total": overflow_count},
        "format": {
            "record_bytes": 9,
            "layout": (
                "symbol_id(1B) | "
                "log_price_q8_24(int32 LE) | "
                "timestamp_relative_ms(uint32 LE)"
            ),
            "int_bits": int_bits,
            "frac_bits": frac_bits,
            "endianness": "little",
            "symbol_id_map": {"0": "BTCUSDT_SPOT", "1": "BTCUSDT_FUTURES"},
        },
        "source_files": {"spot": spot_files, "futures": futures_files},
        "size_bytes": records.nbytes,
    }

    metadata_path = outdir / f"tick_metadata_{slice_index:04d}.json"
    metadata_path.write_text(json.dumps(slice_metadata, indent=2))

    slice_metadata["empty"] = False
    return slice_metadata


def parse_start_ms(value):
    parsed = pl.Series("start", [value]).str.to_datetime(strict=True)
    return int(parsed.dt.epoch("ms")[0])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--indir", required=True, type=Path)
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--spot-glob", default="BTCUSDT-trades-*.csv")
    ap.add_argument("--futures-glob", default="BTCUSDT-trades-*.csv")
    ap.add_argument("--start", required=True, type=str)
    ap.add_argument("--end", required=True, type=str)
    ap.add_argument("--slice-minutes", type=float, default=360.0)
    ap.add_argument("--int-bits", type=int, default=INT_BITS_DEFAULT)
    ap.add_argument("--frac-bits", type=int, default=FRAC_BITS_DEFAULT)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Where the intermediate Parquet cache lives. "
        "Defaults to <outdir>/_parquet_cache. Reused across runs.",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel slice workers. Each worker only ever holds one "
        "slice's worth of data in memory, so raising this trades RAM "
        "for speed roughly linearly -- keep it modest on small machines.",
    )

    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    cache_dir = args.cache_dir or (args.outdir / "_parquet_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.slice_minutes <= 0:
        raise SystemExit("--slice-minutes must be greater than zero.")

    start_ms = parse_start_ms(args.start)
    end_ms = parse_start_ms(args.end)

    if end_ms <= start_ms:
        raise SystemExit("--end must be after --start.")

    slice_ms = int(args.slice_minutes * 60_000)
    num_slices = (end_ms - start_ms + slice_ms - 1) // slice_ms

    print("=" * 80)
    print("OPTIMIZED ALL-SLICE TICK PREPROCESSING (streamed + cached)")
    print("=" * 80)
    print(f"Start        = {args.start}")
    print(f"End          = {args.end}")
    print(f"Slice length = {args.slice_minutes} minutes")
    print(f"Slice count  = {num_slices}")
    print(f"Workers      = {args.workers}")
    print(f"Cache dir    = {cache_dir}")
    print("=" * 80)

    print()
    print("Stage 1: building/checking Parquet cache for BTC spot...")
    spot_parquet = build_parquet_cache(
        args.indir / "spot", args.spot_glob, 0, start_ms, end_ms, cache_dir, "spot"
    )

    print()
    print("Stage 1: building/checking Parquet cache for BTC futures...")
    futures_parquet = build_parquet_cache(
        args.indir / "futures", args.futures_glob, 1, start_ms, end_ms, cache_dir, "futures"
    )

    all_parquet = spot_parquet + futures_parquet

    print()
    print("Computing dataset-wide stats (streamed, no full materialization)...")

    spot_stats = global_stats(spot_parquet)
    futures_stats = global_stats(futures_parquet)

    if spot_stats["count"] == 0:
        raise SystemExit("No BTC spot ticks found.")
    if futures_stats["count"] == 0:
        raise SystemExit("No BTC futures ticks found.")

    total_ticks = spot_stats["count"] + futures_stats["count"]
    actual_start = min(spot_stats["min_ts"], futures_stats["min_ts"])
    actual_end = max(spot_stats["max_ts"], futures_stats["max_ts"])

    print(f"  Spot ticks     = {spot_stats['count']:,}")
    print(f"  Futures ticks  = {futures_stats['count']:,}")
    print(f"  Total ticks    = {total_ticks:,}")
    print(f"  Actual start   = {actual_start}")
    print(f"  Actual end     = {actual_end}")

    print()
    print(f"Stage 2: extracting {num_slices} slice(s), {args.workers} at a time...")

    spot_names = [p.name for p in discover_files(args.indir / "spot", args.spot_glob)]
    futures_names = [p.name for p in discover_files(args.indir / "futures", args.futures_glob)]

    all_metadata = []
    total_overflow = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}

        for slice_index in range(num_slices):
            slice_start = start_ms + slice_index * slice_ms
            slice_end = min(slice_start + slice_ms, end_ms)

            fut = pool.submit(
                process_slice,
                slice_index,
                slice_start,
                slice_end,
                all_parquet,
                args.int_bits,
                args.frac_bits,
                args.outdir,
                spot_names,
                futures_names,
            )
            futures[fut] = slice_index

        for fut in as_completed(futures):
            slice_index = futures[fut]
            result = fut.result()

            if result.get("empty"):
                print(f"Slice {slice_index:04d}: EMPTY")
                continue

            total_overflow += result["quantization_overflows"]["total"]
            all_metadata.append(result)

            counts = result["counts"]
            print(
                f"Slice {slice_index:04d}: "
                f"{counts['total_ticks']:,} ticks | "
                f"spot={counts['BTC_spot_ticks']:,} | "
                f"futures={counts['BTC_futures_ticks']:,} | "
                f"{result['size_bytes']:,} bytes"
            )

    all_metadata.sort(key=lambda m: m["slice_index"])

    summary = {
        "mode": "all_slices_optimized_streamed",
        "requested_start_ms": start_ms,
        "requested_end_ms": end_ms,
        "slice_minutes": args.slice_minutes,
        "slice_duration_ms": slice_ms,
        "requested_slice_count": num_slices,
        "generated_slice_count": len(all_metadata),
        "source": {
            "spot_dir": str(args.indir / "spot"),
            "futures_dir": str(args.indir / "futures"),
            "parquet_cache_dir": str(cache_dir),
        },
        "counts": {
            "total_ticks": total_ticks,
            "spot_ticks": int(spot_stats["count"]),
            "futures_ticks": int(futures_stats["count"]),
        },
        "quantization": {
            "int_bits": args.int_bits,
            "frac_bits": args.frac_bits,
            "total_overflows": total_overflow,
        },
        "slices": [
            {
                "slice_index": item["slice_index"],
                "file": item["file"],
                "metadata": f"tick_metadata_{item['slice_index']:04d}.json",
                "total_ticks": item["counts"]["total_ticks"],
                "spot_ticks": item["counts"]["BTC_spot_ticks"],
                "futures_ticks": item["counts"]["BTC_futures_ticks"],
                "span_ms": item["window"]["span_ms"],
            }
            for item in all_metadata
        ],
    }

    summary_path = args.outdir / "tick_slices_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 80)
    print("PREPROCESSING COMPLETE")
    print("=" * 80)
    print(f"Generated slices = {len(all_metadata)}/{num_slices}")
    print(f"Total ticks      = {total_ticks:,}")
    print(f"Spot ticks       = {spot_stats['count']:,}")
    print(f"Futures ticks    = {futures_stats['count']:,}")
    print(f"Q8.24 overflows  = {total_overflow:,}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()