"""
scan_cointegration_windows.py — diagnostic follow-up to calibrate_ou.py.

The full-train-split Engle-Granger test failed cleanly in both directions
(test stats nowhere near critical values, both series confirmed I(1)).
That's a real finding, not noise -- but it doesn't answer the practical
question: does BTC/ETH cointegrate on *shorter* sub-windows within the
train split, even though a single static hedge ratio can't hold across
all 20 months? This scans non-overlapping windows and reports where (if
anywhere) local cointegration holds, which is the evidence needed to
decide between (a) calibrating on a shorter, more recent sub-window, or
(b) an adaptive/rolling hedge ratio (a bigger design change, and already
a Roadmap item).

Reuses calibrate_ou.py's loader/fit functions directly rather than
reloading the file per window -- one load, then cheap in-memory slicing.
Each window's Engle-Granger test uses a low --adf-maxlag by default since
this is a scan across many windows, not the final headline number; if a
window looks promising, re-check it with calibrate_ou.py directly at the
default (more thorough) maxlag.

Usage:
    python3 scan_cointegration_windows.py \\
        --bin ../data/training/processed/klines.bin \\
        --metadata ../data/training/processed/kline_metadata.json \\
        --outdir ../data/training/processed \\
        --window-days 90 --step-days 90
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from statsmodels.tsa.stattools import coint

from calibrate_ou import load_log_prices, ols_hedge_ratio, fit_ou_ar1

BARS_PER_DAY = 1440  # 1-minute bars


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, type=Path)
    ap.add_argument("--metadata", type=Path, default=None,
                     help="kline_metadata.json from preprocess_klines.py, used only to label "
                          "each window with real calendar dates. Optional.")
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--window-days", type=float, default=90,
                     help="Window length in days (default 90 = quarterly).")
    ap.add_argument("--step-days", type=float, default=None,
                     help="Step between window starts, in days. Defaults to --window-days "
                          "(non-overlapping). Set smaller than --window-days for overlapping "
                          "(finer-grained but slower) scanning.")
    ap.add_argument("--adf-maxlag", type=int, default=3,
                     help="Kept low by default since this scan runs the test many times; "
                          "re-verify any promising window with calibrate_ou.py's default "
                          "(thorough) maxlag before relying on it.")
    ap.add_argument("--frac-bits", type=int, default=24)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    step_days = args.step_days if args.step_days is not None else args.window_days
    window_bars = int(args.window_days * BARS_PER_DAY)
    step_bars = int(step_days * BARS_PER_DAY)

    grid_start_ms = None
    if args.metadata is not None and args.metadata.exists():
        meta = json.loads(args.metadata.read_text())
        grid_start_ms = meta.get("grid_start_ms")

    print(f"Loading {args.bin} ...")
    btc_log, bch_log, n = load_log_prices(args.bin, args.frac_bits)
    n_windows = (n - window_bars) // step_bars + 1
    print(f"{n:,} bars loaded. Scanning {n_windows} window(s) of {args.window_days:g} days "
          f"({window_bars:,} bars), step {step_days:g} days ({step_bars:,} bars), "
          f"adf_maxlag={args.adf_maxlag}.\n")

    results = []
    t_start = time.perf_counter()
    n_pass_5pct = 0

    for i in range(n_windows):
        lo = i * step_bars
        hi = lo + window_bars
        btc_w, bch_w = btc_log[lo:hi], bch_log[lo:hi]

        alpha, beta = ols_hedge_ratio(btc_w, bch_w)
        stat, pvalue, crit = coint(btc_w, bch_w, trend="c", maxlag=args.adf_maxlag, autolag="aic")
        passed_5pct = bool(pvalue < 0.05)
        passed_10pct = bool(pvalue < 0.10)
        n_pass_5pct += passed_5pct

        entry = {
            "window_index": i,
            "bar_range": [lo, hi],
            "alpha": alpha, "beta": beta,
            "statistic": float(stat), "pvalue": float(pvalue),
            "cointegrated_5pct": passed_5pct, "cointegrated_10pct": passed_10pct,
        }

        if grid_start_ms is not None:
            import datetime
            start_date = datetime.datetime.fromtimestamp((grid_start_ms + lo * 60_000) / 1000, datetime.timezone.utc)
            end_date = datetime.datetime.fromtimestamp((grid_start_ms + hi * 60_000) / 1000, datetime.timezone.utc)
            entry["start_date"] = start_date.isoformat()
            entry["end_date"] = end_date.isoformat()
            date_label = f"{start_date.date()} -> {end_date.date()}"
        else:
            date_label = f"bars {lo:,}-{hi:,}"

        if passed_5pct:
            try:
                spread_w = btc_w - (alpha + beta * bch_w)
                ou = fit_ou_ar1(spread_w)
                entry["ou_parameters"] = ou
                extra = f"  theta={ou['theta']:.5f} half_life={ou['half_life_bars']:.1f} bars"
            except ValueError:
                extra = "  (OU fit failed despite cointegration -- phi out of range)"
        else:
            extra = ""

        flag = "PASS" if passed_5pct else ("weak" if passed_10pct else "")
        print(f"  [{i:3d}] {date_label:35s} stat={stat:8.4f} p={pvalue:.4f} "
              f"beta={beta:7.4f} {flag}{extra}")

        results.append(entry)

    elapsed = time.perf_counter() - t_start
    print(f"\n{n_pass_5pct}/{n_windows} window(s) cointegrated at the 5% level. ({elapsed:.2f}s)")

    out_path = args.outdir / "cointegration_window_scan.json"
    out_path.write_text(json.dumps({
        "source_bin": str(args.bin),
        "window_days": args.window_days,
        "step_days": step_days,
        "adf_maxlag": args.adf_maxlag,
        "n_windows": n_windows,
        "n_pass_5pct": n_pass_5pct,
        "windows": results,
    }, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()