"""
preprocess_klines.py — build the packed 9-byte-per-minute kline dataset
described in README.md Section 3 ("Kline path").

Matches the project's actual layout, where each split already lives in its
own directory as multiple monthly files, e.g.:

    data/training/extracted/BTCUSDT-1m-2024-01.csv
    data/training/extracted/BTCUSDT-1m-2024-02.csv
    ...
    data/training/extracted/ETHUSDT-1m-2024-01.csv
    ...

Run once per split (training / validation / testing) — the split boundary
is already the directory, so this script does NOT do its own fractional
train/val/test split:

    python3 preprocess_klines.py --indir data/training/extracted   --outdir data/training/processed
    python3 preprocess_klines.py --indir data/validation/extracted --outdir data/validation/processed
    python3 preprocess_klines.py --indir data/testing/extracted    --outdir data/testing/processed

All monthly files matching --btc-glob / --eth-glob inside --indir are
discovered, sorted (filenames sort chronologically thanks to the
YYYY-MM naming), and concatenated before building the continuous
one-minute grid. Only Open Time and Close are used (Section 1: "Only the
Close price per bar per symbol is used").

Output:
    klines.bin        — packed binary, 9 bytes/record:
                          byte 0    : flags (bit0=BTC valid, bit1=BCH valid, bits2-7=0)
                          bytes 1-4 : BTC log-price, Q8.24, int32 little-endian
                          bytes 5-8 : BCH log-price, Q8.24, int32 little-endian
    kline_metadata.json — record counts, time range, gap statistics, source files

A missing bar is written with valid=0 and log-price=0 (placeholder —
never used downstream; the hardware forward-fills from the last valid
value, per Section 7, not from this placeholder).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from fixed_point import quantize, INT_BITS_DEFAULT, FRAC_BITS_DEFAULT

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_asset_volume", "num_trades", "taker_buy_base_vol",
    "taker_buy_quote_vol", "ignore",
]

BAR_MS = 60_000  # 1 minute


def _normalize_col(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def detect_header(path: Path) -> bool:
    with open(path, "r") as f:
        first_token = f.readline().split(",")[0].strip()
    try:
        float(first_token)
        return False  # numeric first cell -> no header
    except ValueError:
        return True


def discover_files(indir: Path, pattern: str) -> list[Path]:
    files = sorted(indir.glob(pattern))
    if not files:
        raise SystemExit(f"No files matched '{pattern}' in {indir}")
    return files


def load_klines_one(path: Path) -> pl.DataFrame:
    has_header = detect_header(path)
    if has_header:
        df = pl.read_csv(path)
        df = df.rename({c: _normalize_col(c) for c in df.columns})
        df = df.rename({k: v for k, v in
                         {"opentime": "open_time", "closetime": "close_time"}.items()
                         if k in df.columns})
    else:
        df = pl.read_csv(path, has_header=False, new_columns=KLINE_COLUMNS)

    df = df.select(["open_time", "close"]).with_columns(
        pl.col("open_time").cast(pl.Int64),
        pl.col("close").cast(pl.Float64),
    )
    if df["open_time"].median() > 10 ** 14:
        df = df.with_columns((pl.col("open_time") // 1000).alias("open_time"))
    return df


def load_klines_dir(indir: Path, pattern: str) -> pl.DataFrame:
    files = discover_files(indir, pattern)
    print(f"  {len(files)} file(s): {', '.join(f.name for f in files)}")
    df = pl.concat([load_klines_one(p) for p in files])
    return df.sort("open_time").unique(subset=["open_time"], keep="first", maintain_order=True)


def build_grid(btc: pl.DataFrame, bch: pl.DataFrame) -> pl.DataFrame:
    t_min = min(btc["open_time"].min(), bch["open_time"].min())
    t_max = max(btc["open_time"].max(), bch["open_time"].max())
    n = (t_max - t_min) // BAR_MS + 1
    times = pl.arange(0, n, eager=True) * BAR_MS + t_min
    return pl.DataFrame({"open_time": times})


def align_to_grid(grid: pl.DataFrame, df: pl.DataFrame):
    joined = grid.join(df, on="open_time", how="left")
    valid = joined["close"].is_not_null().to_numpy()
    close = joined["close"].fill_null(0.0).to_numpy()
    return close, valid


def max_consecutive_gaps(valid: np.ndarray) -> int:
    if valid.all():
        return 0
    inv = ~valid
    changes = np.flatnonzero(np.diff(np.concatenate(([0], inv.view(np.int8), [0]))))
    if len(changes) == 0:
        return 0
    runs = changes.reshape(-1, 2)
    return int((runs[:, 1] - runs[:, 0]).max())


# No-padding 9-byte record layout, fully vectorized (no per-row Python loop).
_KLINE_DTYPE = np.dtype({
    "names": ["flags", "btc_q", "bch_q"],
    "formats": ["u1", "<i4", "<i4"],
    "offsets": [0, 1, 5],
    "itemsize": 9,
})


def pack_records(btc_valid, bch_valid, btc_q, bch_q) -> np.ndarray:
    n = len(btc_valid)
    rec = np.zeros(n, dtype=_KLINE_DTYPE)
    rec["flags"] = btc_valid.astype(np.uint8) | (bch_valid.astype(np.uint8) << 1)
    rec["btc_q"] = btc_q
    rec["bch_q"] = bch_q
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", required=True, type=Path,
                     help="Directory holding this split's monthly kline CSVs, "
                          "e.g. data/training/extracted")
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--btc-glob", default="BTCUSDT-1m-*.csv")
    ap.add_argument("--bch-glob", default="BCHUSDT-1m-*.csv")
    ap.add_argument("--int-bits", type=int, default=INT_BITS_DEFAULT)
    ap.add_argument("--frac-bits", type=int, default=FRAC_BITS_DEFAULT)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading BTC files from {args.indir} (pattern: {args.btc_glob})")
    btc_df = load_klines_dir(args.indir, args.btc_glob)
    print(f"Loading BCH files from {args.indir} (pattern: {args.bch_glob})")
    bch_df = load_klines_dir(args.indir, args.bch_glob)

    grid = build_grid(btc_df, bch_df)
    n_bars = grid.height
    grid_np = grid["open_time"].to_numpy()
    t0, t1 = int(grid_np[0]), int(grid_np[-1])
    print(f"Grid spans {n_bars:,} one-minute bars "
          f"({pl.Series([t0]).cast(pl.Datetime('ms'))[0]} -> {pl.Series([t1]).cast(pl.Datetime('ms'))[0]})")

    btc_close, btc_valid = align_to_grid(grid, btc_df)
    bch_close, bch_valid = align_to_grid(grid, bch_df)

    btc_gap_pct = 100 * (~btc_valid).sum() / n_bars
    bch_gap_pct = 100 * (~bch_valid).sum() / n_bars
    btc_max_gap = max_consecutive_gaps(btc_valid)
    bch_max_gap = max_consecutive_gaps(bch_valid)
    print(f"BTC: {btc_gap_pct:.4f}% missing bars, longest run = {btc_max_gap}")
    print(f"BCH: {bch_gap_pct:.4f}% missing bars, longest run = {bch_max_gap}")

    with np.errstate(divide="ignore"):
        btc_log = np.where(btc_valid, np.log(np.where(btc_close > 0, btc_close, 1.0)), 0.0)
        bch_log = np.where(bch_valid, np.log(np.where(bch_close > 0, bch_close, 1.0)), 0.0)

    btc_q, btc_of = quantize(btc_log, args.int_bits, args.frac_bits)
    bch_q, bch_of = quantize(bch_log, args.int_bits, args.frac_bits)
    if btc_of.any() or bch_of.any():
        print(f"WARNING: quantization overflow — BTC {btc_of.sum()}, BCH {bch_of.sum()} "
              f"records saturated. Re-check int_bits for this symbol's log-price range.")

    records = pack_records(btc_valid, bch_valid, btc_q, bch_q)
    out_path = args.outdir / "klines.bin"
    out_path.write_bytes(records.tobytes())
    print(f"Wrote {out_path} ({n_bars:,} bars, {records.nbytes:,} bytes)")

    metadata = {
        "source_dir": str(args.indir),
        "btc_files": [p.name for p in discover_files(args.indir, args.btc_glob)],
        "bch_files": [p.name for p in discover_files(args.indir, args.bch_glob)],
        "format": {
            "record_bytes": 9,
            "layout": "flags(1B) | btc_log_q8_24(int32 LE) | bch_log_q8_24(int32 LE)",
            "int_bits": args.int_bits,
            "frac_bits": args.frac_bits,
            "endianness": "little",
        },
        "bar_ms": BAR_MS,
        "total_bars": n_bars,
        "grid_start_ms": t0,
        "grid_end_ms": t1,
        "gap_stats": {
            "btc_missing_pct": round(float(btc_gap_pct), 6),
            "bch_missing_pct": round(float(bch_gap_pct), 6),
            "btc_max_consecutive_gap_bars": btc_max_gap,
            "bch_max_consecutive_gap_bars": bch_max_gap,
        },
        "quantization_overflows": {"btc": int(btc_of.sum()), "bch": int(bch_of.sum())},
        "file": out_path.name,
        "size_bytes": records.nbytes,
    }

    meta_path = args.outdir / "kline_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2))
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()