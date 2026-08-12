"""
preprocess_klines.py — Build the packed BTC SPOT/BTC FUTURES 1-minute kline dataset.

Final architecture:
    BTC spot close, BTC futures close
        -> log(BTC spot), log(BTC futures)
        -> Q8.24
        -> packed 9-byte records

The train/validation/test split is already represented by the input
directory. This script does not create or reshuffle splits.

Expected input examples:
    data/training/extracted/spot/BTCUSDT-1m-2024-01.csv
    data/training/extracted/futures/BTCUSDT-1m-2024-01.csv

Run once per split:

    python3 preprocess_klines.py \
        --indir data/training/extracted \
        --outdir data/training/processed

    python3 preprocess_klines.py \
        --indir data/validation/extracted \
        --outdir data/validation/processed

    python3 preprocess_klines.py \
        --indir data/testing/extracted \
        --outdir data/testing/processed

Only Open Time and Close are used.

Output:
    klines.bin
        9 bytes per one-minute record:

        byte 0    : flags
                    bit 0 = BTC spot valid
                    bit 1 = BTC futures valid
                    bits 2-7 = 0

        bytes 1-4 : BTC spot log-price, signed Q8.24 int32 LE
        bytes 5-8 : BTC futures log-price, signed Q8.24 int32 LE

    kline_metadata.json
        Source files, record counts, time range, gap statistics,
        quantization overflow statistics, and binary layout.

Missing bars are represented by valid=0 and log-price=0. The placeholder
value is never treated as a real price by downstream software. Runtime
forward-fill/gap handling is a separate stage of the final architecture.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from fixed_point import (
    quantize,
    INT_BITS_DEFAULT,
    FRAC_BITS_DEFAULT,
)

BAR_MS = 60_000

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "num_trades",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
    "ignore",
]


def normalize_col(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def detect_header(path: Path) -> bool:
    with open(path, "r") as f:
        first_token = f.readline().split(",")[0].strip()

    try:
        float(first_token)
        return False
    except ValueError:
        return True


def discover_files(indir: Path, pattern: str) -> list[Path]:
    files = sorted(indir.glob(pattern))

    if not files:
        raise SystemExit(
            f"No files matched '{pattern}' in {indir}"
        )

    return files


def load_klines_one(path: Path) -> pl.DataFrame:
    has_header = detect_header(path)

    if has_header:
        df = pl.read_csv(path)

        df = df.rename(
            {c: normalize_col(c) for c in df.columns}
        )

        rename_map = {}

        if "opentime" in df.columns:
            rename_map["opentime"] = "open_time"

        if "closetime" in df.columns:
            rename_map["closetime"] = "close_time"

        if rename_map:
            df = df.rename(rename_map)

    else:
        df = pl.read_csv(
            path,
            has_header=False,
            new_columns=KLINE_COLUMNS,
        )

    df = df.select(
        [
            "open_time",
            "close",
        ]
    ).with_columns(
        pl.col("open_time").cast(pl.Int64),
        pl.col("close").cast(pl.Float64),
    )

    if df["open_time"].median() > 10**14:
        df = df.with_columns(
            (pl.col("open_time") // 1000).alias("open_time")
        )

    return df


def load_klines_dir(
    indir: Path,
    pattern: str,
) -> pl.DataFrame:
    files = discover_files(indir, pattern)

    print(
        f"  {len(files)} file(s): "
        f"{', '.join(f.name for f in files)}"
    )

    frames = [
        load_klines_one(path)
        for path in files
    ]

    return (
        pl.concat(frames)
        .sort("open_time")
        .unique(
            subset=["open_time"],
            keep="first",
            maintain_order=True,
        )
    )


def build_grid(
    BTC_spot: pl.DataFrame,
    BTC_futures: pl.DataFrame,
) -> pl.DataFrame:
    t_min = min(
        BTC_spot["open_time"].min(),
        BTC_futures["open_time"].min(),
    )

    t_max = max(
        BTC_spot["open_time"].max(),
        BTC_futures["open_time"].max(),
    )

    n = (t_max - t_min) // BAR_MS + 1

    times = (
        pl.arange(0, n, eager=True) * BAR_MS
        + t_min
    )

    return pl.DataFrame(
        {"open_time": times}
    )


def align_to_grid(
    grid: pl.DataFrame,
    df: pl.DataFrame,
):
    joined = grid.join(
        df,
        on="open_time",
        how="left",
    )

    valid = (
        joined["close"]
        .is_not_null()
        .to_numpy()
    )

    close = (
        joined["close"]
        .fill_null(0.0)
        .to_numpy()
    )

    return close, valid


def max_consecutive_gaps(
    valid: np.ndarray,
) -> int:
    if valid.all():
        return 0

    invalid = ~valid

    padded = np.concatenate(
        (
            np.array([False]),
            invalid,
            np.array([False]),
        )
    )

    changes = np.flatnonzero(
        np.diff(padded.astype(np.int8))
    )

    if len(changes) == 0:
        return 0

    runs = changes.reshape(-1, 2)

    return int(
        (runs[:, 1] - runs[:, 0]).max()
    )


KLINE_DTYPE = np.dtype(
    {
        "names": [
            "flags",
            "BTC_spot_q",
            "BTC_futures_q",
        ],
        "formats": [
            "u1",
            "<i4",
            "<i4",
        ],
        "offsets": [
            0,
            1,
            5,
        ],
        "itemsize": 9,
    }
)


def pack_records(
    BTC_spot_valid: np.ndarray,
    BTC_futures_valid: np.ndarray,
    BTC_spot_q: np.ndarray,
    BTC_futures_q: np.ndarray,
) -> np.ndarray:
    n = len(BTC_spot_valid)

    records = np.zeros(
        n,
        dtype=KLINE_DTYPE,
    )

    records["flags"] = (
        BTC_spot_valid.astype(np.uint8)
        | (
            BTC_futures_valid.astype(np.uint8)
            << 1
        )
    )

    records["BTC_spot_q"] = BTC_spot_q
    records["BTC_futures_q"] = BTC_futures_q

    return records


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    ap.add_argument(
        "--indir",
        required=True,
        type=Path,
        help="Directory containing spot/ and futures/ subdirectories.",
    )

    ap.add_argument(
        "--outdir",
        required=True,
        type=Path,
    )

    ap.add_argument(
        "--spot-glob",
        default="BTCUSDT-1m-*.csv",
    )

    ap.add_argument(
        "--futures-glob",
        default="BTCUSDT-1m-*.csv",
    )

    ap.add_argument(
        "--int-bits",
        type=int,
        default=INT_BITS_DEFAULT,
    )

    ap.add_argument(
        "--frac-bits",
        type=int,
        default=FRAC_BITS_DEFAULT,
    )

    args = ap.parse_args()

    args.outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Loading BTC spot files from {args.indir / 'spot'} "
        f"(pattern: {args.spot_glob})"
    )

    spot_files = discover_files(
        args.indir / "spot",
        args.spot_glob,
    )

    BTC_spot_df = load_klines_dir(
        args.indir / "spot",
        args.spot_glob,
    )

    print(
        f"Loading BTC futures files from {args.indir / 'futures'} "
        f"(pattern: {args.futures_glob})"
    )

    futures_files = discover_files(
        args.indir / "futures",
        args.futures_glob,
    )

    BTC_futures_df = load_klines_dir(
        args.indir / "futures",
        args.futures_glob,
    )

    grid = build_grid(
        BTC_spot_df,
        BTC_futures_df,
    )

    n_bars = grid.height

    grid_np = grid["open_time"].to_numpy()

    t0 = int(grid_np[0])
    t1 = int(grid_np[-1])

    start_dt = pl.from_epoch(
        pl.Series([t0]),
        time_unit="ms",
    )[0]

    end_dt = pl.from_epoch(
        pl.Series([t1]),
        time_unit="ms",
    )[0]

    print(
        f"Grid spans {n_bars:,} one-minute bars "
        f"({start_dt} -> {end_dt})"
    )

    BTC_spot_close, BTC_spot_valid = align_to_grid(
        grid,
        BTC_spot_df,
    )

    BTC_futures_close, BTC_futures_valid = align_to_grid(
        grid,
        BTC_futures_df,
    )

    BTC_spot_gap_pct = (
        100.0 * (~BTC_spot_valid).sum() / n_bars
    )

    BTC_futures_gap_pct = (
        100.0 * (~BTC_futures_valid).sum() / n_bars
    )

    BTC_spot_max_gap = max_consecutive_gaps(
        BTC_spot_valid
    )

    BTC_futures_max_gap = max_consecutive_gaps(
        BTC_futures_valid
    )

    print(
        f"BTC Spot: {BTC_spot_gap_pct:.4f}% missing bars, "
        f"longest run = {BTC_spot_max_gap}"
    )

    print(
        f"BTC Futures: {BTC_futures_gap_pct:.4f}% missing bars, "
        f"longest run = {BTC_futures_max_gap}"
    )

    with np.errstate(
        divide="ignore",
        invalid="ignore",
    ):
        BTC_spot_log = np.where(
            BTC_spot_valid,
            np.log(
                np.where(
                    BTC_spot_close > 0,
                    BTC_spot_close,
                    1.0,
                )
            ),
            0.0,
        )

        BTC_futures_log = np.where(
            BTC_futures_valid,
            np.log(
                np.where(
                    BTC_futures_close > 0,
                    BTC_futures_close,
                    1.0,
                )
            ),
            0.0,
        )

    BTC_spot_q, BTC_spot_overflow = quantize(
        BTC_spot_log,
        args.int_bits,
        args.frac_bits,
    )

    BTC_futures_q, BTC_futures_overflow = quantize(
        BTC_futures_log,
        args.int_bits,
        args.frac_bits,
    )

    BTC_spot_overflow_count = int(
        BTC_spot_overflow.sum()
    )

    BTC_futures_overflow_count = int(
        BTC_futures_overflow.sum()
    )

    if (
        BTC_spot_overflow_count
        or BTC_futures_overflow_count
    ):
        print(
            "WARNING: quantization overflow — "
            f"BTC_spot {BTC_spot_overflow_count}, "
            f"BTC_futures {BTC_futures_overflow_count} records saturated."
        )

    records = pack_records(
        BTC_spot_valid,
        BTC_futures_valid,
        BTC_spot_q,
        BTC_futures_q,
    )

    out_path = args.outdir / "klines.bin"

    out_path.write_bytes(
        records.tobytes()
    )

    print(
        f"Wrote {out_path} "
        f"({n_bars:,} bars, "
        f"{records.nbytes:,} bytes)"
    )

    metadata = {
        "source_dir": str(args.indir),
        "BTC_spot_files": [
            p.name for p in spot_files
        ],
        "BTC_futures_files": [
            p.name for p in futures_files
        ],
        "asset_pair": [
            "BTCUSDT_SPOT",
            "BTCUSDT_FUTURES",
        ],
        "format": {
            "record_bytes": 9,
            "layout": (
                "flags(1B) | "
                "BTC_spot_log_q8_24(int32 LE) | "
                "BTC_futures_log_q8_24(int32 LE)"
            ),
            "int_bits": args.int_bits,
            "frac_bits": args.frac_bits,
            "endianness": "little",
        },
        "bar_ms": BAR_MS,
        "total_bars": n_bars,
        "grid_start_ms": t0,
        "grid_end_ms": t1,
        "gap_stats": {
            "BTC_spot_missing_pct": round(
                float(BTC_spot_gap_pct),
                6,
            ),
            "BTC_futures_missing_pct": round(
                float(BTC_futures_gap_pct),
                6,
            ),
            "BTC_spot_max_consecutive_gap_bars": (
                BTC_spot_max_gap
            ),
            "BTC_futures_max_consecutive_gap_bars": (
                BTC_futures_max_gap
            ),
        },
        "quantization_overflows": {
            "BTCUSDT_SPOT": BTC_spot_overflow_count,
            "BTCUSDT_FUTURES": BTC_futures_overflow_count,
        },
        "file": out_path.name,
        "size_bytes": records.nbytes,
    }

    meta_path = (
        args.outdir / "kline_metadata.json"
    )

    meta_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        )
    )

    print(
        f"Wrote {meta_path}"
    )


if __name__ == "__main__":
    main()