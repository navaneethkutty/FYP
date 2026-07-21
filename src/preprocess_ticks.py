"""
preprocess_ticks.py — build the packed 9-byte-per-tick interleaved dataset
described in README.md Section 3 ("Tick path"), used exclusively for the
hardware ingestion stress test (Section 5 Part D). Does NOT feed strategy
calibration.

Matches the project's actual layout — monthly tick files in one directory:

    data/fpga/extracted/BTCUSDT-trades-2026-02.csv
    data/fpga/extracted/BTCUSDT-trades-2026-03.csv
    data/fpga/extracted/BCHUSDT-trades-2026-02.csv
    data/fpga/extracted/BCHUSDT-trades-2026-03.csv

All monthly files matching --btc-glob / --bch-glob inside --indir are
lazily scanned and concatenated (polars scan_csv, not loaded eagerly), and
your --start/--duration-minutes window is pushed down into that scan — so
picking a short window still doesn't require materializing the full
multi-month, multi-file tick history in memory.

Usage:
    python3 preprocess_ticks.py \\
        --indir data/fpga/extracted --outdir data/fpga/processed \\
        --start "2026-02-01 00:00:00" --duration-minutes 60

Output:
    ticks.bin      — packed binary, 9 bytes/record, ascending-time
                      interleaved across both symbols:
                        byte 0    : symbol_id (0=BTC, 1=ETH)
                        bytes 1-4 : log-price, Q8.24, int32 little-endian
                        bytes 5-8 : timestamp_relative_ms, uint32 little-endian
    tick_metadata.json — tick counts, window bounds, inter-arrival stats, source files
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from fixed_point import quantize, INT_BITS_DEFAULT, FRAC_BITS_DEFAULT

TICK_COLUMNS = [
    "trade_id", "price", "quantity", "quote_quantity",
    "trade_time", "buyer_maker_flag", "best_match_flag",
]

MAX_UINT32 = (1 << 32) - 1


def _normalize_col(name: str) -> str:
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
        raise SystemExit(f"No files matched '{pattern}' in {indir}")
    return files


def _file_lazyframe(path: Path) -> pl.LazyFrame:
    has_header = detect_header(path)
    if has_header:
        lf = pl.scan_csv(path)
        lf = lf.rename({c: _normalize_col(c) for c in lf.collect_schema().names()})
        cols = lf.collect_schema().names()
        rename_map = {k: v for k, v in {"time": "trade_time", "id": "trade_id"}.items() if k in cols}
        if rename_map:
            lf = lf.rename(rename_map)
    else:
        lf = pl.scan_csv(path, has_header=False, new_columns=TICK_COLUMNS)

    return lf.select(
        pl.col("price").cast(pl.Float64),
        pl.col("trade_time").cast(pl.Int64),
    )


def _dir_lazyframe(indir: Path, pattern: str) -> tuple[pl.LazyFrame, list[Path]]:
    files = discover_files(indir, pattern)
    lf = pl.concat([_file_lazyframe(p) for p in files])
    return lf, files


def detect_time_unit_is_micro(lf: pl.LazyFrame) -> bool:
    """Sample cheaply (no full scan) to check ms vs microsecond timestamps."""
    sample = lf.select("trade_time").head(2000).collect()
    return sample["trade_time"].median() > 10 ** 14


def load_ticks_windowed(indir: Path, pattern: str, start_ms, end_ms):
    lf, files = _dir_lazyframe(indir, pattern)
    if detect_time_unit_is_micro(lf):
        lf = lf.with_columns((pl.col("trade_time") // 1000).alias("trade_time"))

    if start_ms is not None:
        # Filter pushdown: only matching rows are materialized, across every
        # monthly file in this directory, regardless of total file size.
        lf = lf.filter(pl.col("trade_time").is_between(start_ms, end_ms))

    df = lf.sort("trade_time").collect(engine="streaming")
    return df, files


# No-padding 9-byte record layout, fully vectorized (no per-row Python loop).
_TICK_DTYPE = np.dtype({
    "names": ["symbol_id", "log_q", "ts_rel"],
    "formats": ["u1", "<i4", "<u4"],
    "offsets": [0, 1, 5],
    "itemsize": 9,
})


def pack_records(symbol_id, log_q, ts_rel) -> np.ndarray:
    n = len(symbol_id)
    rec = np.zeros(n, dtype=_TICK_DTYPE)
    rec["symbol_id"] = symbol_id
    rec["log_q"] = log_q
    rec["ts_rel"] = ts_rel
    return rec


def inter_arrival_stats(ts_ms: np.ndarray) -> dict:
    if len(ts_ms) < 2:
        return {"min_gap_ms": None, "max_gap_ms": None, "mean_gap_ms": None}
    gaps = np.diff(ts_ms)
    return {
        "min_gap_ms": float(gaps.min()),
        "max_gap_ms": float(gaps.max()),
        "mean_gap_ms": float(gaps.mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", required=True, type=Path,
                     help="Directory holding monthly tick CSVs, e.g. data/fpga/extracted")
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--btc-glob", default="BTCUSDT-trades-*.csv")
    ap.add_argument("--bch-glob", default="BCHUSDT-trades-*.csv")
    ap.add_argument("--start", type=str, default=None,
                     help="Window start, e.g. '2026-02-01 00:00:00' (UTC). "
                          "Always set this for the real multi-month, multi-GB files — "
                          "omitting it forces a full collect of every matching file.")
    ap.add_argument("--duration-minutes", type=float, default=None,
                     help="Window length in minutes from --start.")
    ap.add_argument("--int-bits", type=int, default=INT_BITS_DEFAULT)
    ap.add_argument("--frac-bits", type=int, default=FRAC_BITS_DEFAULT)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    start_ms = int(pl.Series([args.start]).str.to_datetime().dt.epoch("ms")[0]) if args.start else None
    end_ms = None
    if start_ms is not None:
        end_ms = start_ms + int(args.duration_minutes * 60_000) if args.duration_minutes else 2**62

    print(f"Loading BTC files from {args.indir} (pattern: {args.btc_glob})")
    btc, btc_files = load_ticks_windowed(args.indir, args.btc_glob, start_ms, end_ms)
    print(f"  {len(btc_files)} file(s): {', '.join(f.name for f in btc_files)}")
    print(f"Loading BCH files from {args.indir} (pattern: {args.bch_glob})")
    bch, bch_files = load_ticks_windowed(args.indir, args.bch_glob, start_ms, end_ms)
    print(f"  {len(bch_files)} file(s): {', '.join(f.name for f in bch_files)}")

    if btc.height == 0 or bch.height == 0:
        raise SystemExit("Selected window produced zero ticks for one or both symbols — "
                          "check --start / --duration-minutes against the data's actual range.")

    btc = btc.with_columns(pl.lit(0, dtype=pl.UInt8).alias("symbol_id"))
    bch = bch.with_columns(pl.lit(1, dtype=pl.UInt8).alias("symbol_id"))

    merged = pl.concat([btc, bch]).sort("trade_time", maintain_order=True)

    t0 = merged["trade_time"][0]
    merged = merged.with_columns((pl.col("trade_time") - t0).alias("ts_rel"))

    span_ms = int(merged["ts_rel"][-1])
    if span_ms > MAX_UINT32:
        raise SystemExit(
            f"Window spans {span_ms} ms, which overflows the 32-bit relative timestamp "
            f"(max {MAX_UINT32} ms ~= 49.7 days). Shrink --duration-minutes."
        )

    price_np = merged["price"].to_numpy()
    with np.errstate(divide="ignore"):
        log_price = np.log(np.where(price_np > 0, price_np, 1.0))

    log_q, overflow = quantize(log_price, args.int_bits, args.frac_bits)
    if overflow.any():
        print(f"WARNING: {overflow.sum()} ticks saturated during quantization — "
              f"re-check int_bits for this price range.")

    symbol_id_np = merged["symbol_id"].to_numpy()
    ts_rel_np = merged["ts_rel"].to_numpy().astype(np.uint32)

    records = pack_records(symbol_id_np, log_q, ts_rel_np)
    out_path = args.outdir / "ticks.bin"
    out_path.write_bytes(records.tobytes())

    btc_gaps = inter_arrival_stats(btc["trade_time"].to_numpy())
    bch_gaps = inter_arrival_stats(bch["trade_time"].to_numpy())
    interleaved_gaps = inter_arrival_stats(merged["trade_time"].to_numpy())

    metadata = {
        "source_dir": str(args.indir),
        "btc_files": [p.name for p in btc_files],
        "bch_files": [p.name for p in bch_files],
        "format": {
            "record_bytes": 9,
            "layout": "symbol_id(1B) | log_price_q8_24(int32 LE) | timestamp_relative_ms(uint32 LE)",
            "int_bits": args.int_bits,
            "frac_bits": args.frac_bits,
            "endianness": "little",
            "symbol_id_map": {"0": "BTCUSDT", "1": "BCHUSDT"},
        },
        "window": {"start_ms": int(t0), "end_ms": int(merged["trade_time"][-1]), "span_ms": span_ms},
        "counts": {"btc_ticks": btc.height, "bch_ticks": bch.height, "total_ticks": merged.height},
        "inter_arrival_ms": {"btc_only": btc_gaps, "bch_only": bch_gaps, "interleaved": interleaved_gaps},
        "quantization_overflows": int(overflow.sum()),
        "file": out_path.name,
        "size_bytes": records.nbytes,
    }

    meta_path = args.outdir / "tick_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2))

    print(f"Wrote {out_path} ({merged.height:,} ticks, {records.nbytes:,} bytes)")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()