"""
rolling_hedge_spread.py — tests whether a rolling (time-varying) hedge
ratio produces a stationary spread where a single static hedge ratio
didn't (calibrate_ou.py / scan_cointegration_windows.py found neither
BTC~ETH nor ETH~BTC cointegrated at any of 90/30/20/14-day window
lengths, with the handful of "passing" windows failing a Bonferroni
correction for multiple testing).

This is NOT a full Kalman filter (no state-space noise model, no
uncertainty propagation) -- it's the cheaper, standard first check: a
rolling OLS hedge ratio beta_t, fit causally on the trailing
--window-days of history strictly before each bar t, applied to build
spread_t = y_t - (alpha_t + beta_t * x_t). If THIS spread doesn't test
as stationary either, a full Kalman filter is very unlikely to save the
pair -- the rolling OLS is already more adaptive than any realistic
hardware-side recalibration cadence would be.

Fully vectorized via cumulative sums: O(n) total, no per-bar Python loop
and no per-window refit (unlike scan_cointegration_windows.py, which
legitimately re-fits per window because it's testing MANY window
placements; here there's exactly one continuous rolling series).

Usage:
    python3 rolling_hedge_spread.py \\
        --bin ../data/training/processed/klines.bin \\
        --outdir ../data/training/processed --window-days 30
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from statsmodels.tsa.stattools import adfuller

from calibrate_ou import load_log_prices, fit_ou_ar1

BARS_PER_DAY = 1440


def rolling_ols(y: np.ndarray, x: np.ndarray, window: int):
    """
    Causal rolling OLS: beta[t], alpha[t] fit on x[t-window:t], y[t-window:t]
    (i.e. window bars strictly before t). Returns arrays valid for
    t in [window, n); index 0 of the returned arrays corresponds to t=window.

    Vectorized via cumulative sums -- O(n) total, not O(n*window).
    """
    n = len(y)
    cs_x = np.concatenate(([0.0], np.cumsum(x)))
    cs_y = np.concatenate(([0.0], np.cumsum(y)))
    cs_xx = np.concatenate(([0.0], np.cumsum(x * x)))
    cs_xy = np.concatenate(([0.0], np.cumsum(x * y)))

    # For t in [window, n): trailing window is indices [t-window, t)
    sum_x = cs_x[window:n] - cs_x[0:n - window]
    sum_y = cs_y[window:n] - cs_y[0:n - window]
    sum_xx = cs_xx[window:n] - cs_xx[0:n - window]
    sum_xy = cs_xy[window:n] - cs_xy[0:n - window]

    denom = window * sum_xx - sum_x ** 2
    # Guard against a degenerate (near-zero-variance) window rather than
    # silently dividing by ~0 and producing an exploding beta.
    denom_safe = np.where(np.abs(denom) < 1e-12, np.nan, denom)

    beta = (window * sum_xy - sum_x * sum_y) / denom_safe
    alpha = (sum_y - beta * sum_x) / window
    return alpha, beta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, type=Path)
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--window-days", type=float, default=30)
    ap.add_argument("--adf-maxlag", type=int, default=8)
    ap.add_argument("--frac-bits", type=int, default=24)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    window = int(args.window_days * BARS_PER_DAY)

    print(f"Loading {args.bin} ...")
    btc_log, eth_log, n = load_log_prices(args.bin, args.frac_bits)
    print(f"{n:,} bars loaded.")

    print(f"Fitting causal rolling OLS hedge ratio (window={args.window_days:g} days, {window:,} bars) ...")
    t0 = time.perf_counter()
    alpha_t, beta_t = rolling_ols(btc_log, eth_log, window)
    y_eval, x_eval = btc_log[window:], eth_log[window:]
    spread = y_eval - (alpha_t + beta_t * x_eval)
    n_nan = int(np.isnan(spread).sum())
    if n_nan:
        print(f"  WARNING: {n_nan} degenerate window(s) dropped (near-zero regressor variance).")
        valid = ~np.isnan(spread)
        spread, alpha_t, beta_t = spread[valid], alpha_t[valid], beta_t[valid]
    t_fit = time.perf_counter() - t0
    print(f"  {len(spread):,} rolling-spread points computed in {t_fit:.3f}s")

    beta_stats = {
        "mean": float(np.mean(beta_t)), "std": float(np.std(beta_t)),
        "min": float(np.min(beta_t)), "max": float(np.max(beta_t)),
        "p05": float(np.percentile(beta_t, 5)), "p50": float(np.percentile(beta_t, 50)),
        "p95": float(np.percentile(beta_t, 95)),
    }
    print(f"  beta_t: mean={beta_stats['mean']:.4f} std={beta_stats['std']:.4f} "
          f"[p05={beta_stats['p05']:.4f}, median={beta_stats['p50']:.4f}, p95={beta_stats['p95']:.4f}]")

    print(f"Running ADF unit-root test on the rolling-detrended spread (maxlag={args.adf_maxlag}) ...")
    t0 = time.perf_counter()
    adf_stat, adf_p, _, _, adf_crit, _ = adfuller(spread, maxlag=args.adf_maxlag, autolag="aic", regression="c")
    t_adf = time.perf_counter() - t0
    is_stationary = adf_p < 0.05
    print(f"  ADF stat={adf_stat:.4f}  p={adf_p:.6f}  critical(1%/5%/10%)="
          f"{[round(v, 4) for v in [adf_crit['1%'], adf_crit['5%'], adf_crit['10%']]]}  ({t_adf:.3f}s)")
    print(f"  {'STATIONARY' if is_stationary else 'NOT STATIONARY'} at the 5% level")

    ou_result = None
    if is_stationary:
        print("Fitting OU process on the rolling-detrended spread ...")
        try:
            ou_result = fit_ou_ar1(spread)
            print(f"  theta={ou_result['theta']:.6f}  half_life={ou_result['half_life_bars']:.2f} bars")

            # A rolling window always partially absorbs a smooth trend locally, which can
            # make the ADF test look stationary even when there's no real mean-reverting
            # relationship -- the detrending itself can manufacture apparent stationarity.
            # Two checks catch this: an implied half-life that isn't short relative to the
            # window (real mean reversion should resolve well within one window), and a
            # hedge ratio unstable enough to be tracking noise/trend rather than a stable
            # relationship (here judged by whether it swings through zero -- a real hedge
            # ratio for a genuine BTC-pair relationship shouldn't flip sign).
            half_life_frac_of_window = ou_result["half_life_bars"] / window
            beta_swings_sign = beta_stats["p05"] < 0 < beta_stats["p95"]
            suspect = half_life_frac_of_window > 0.25 or beta_swings_sign
            if suspect:
                print("\n  CAUTION: this 'STATIONARY' result may be a rolling-detrending "
                      "artifact rather than real mean reversion:")
                if half_life_frac_of_window > 0.25:
                    print(f"    - implied half-life is {half_life_frac_of_window:.1%} of the "
                          f"{args.window_days:g}-day window itself (real mean reversion should "
                          f"resolve well within one window, not take a comparable amount of time).")
                if beta_swings_sign:
                    print(f"    - beta_t ranges from {beta_stats['p05']:.3f} to {beta_stats['p95']:.3f} "
                          f"and crosses zero -- not a stable hedge ratio, more consistent with the "
                          f"rolling window chasing a local trend.")
                print("    Don't treat this as validated cointegration without checking these numbers "
                      "directly in the JSON output.")
        except ValueError as e:
            print(f"  OU fit failed: {e}")
    else:
        print("\nNOT stationary even with a causal 30-day rolling hedge ratio. This is a stronger "
              "adaptivity than any realistic hardware recalibration cadence would provide, so a full "
              "Kalman filter is unlikely to rescue this pair either -- the bottleneck looks structural "
              "(the ratio trends rather than mean-reverts), not a hedge-ratio-staleness problem.")

    results = {
        "source_bin": str(args.bin),
        "window_days": args.window_days,
        "window_bars": window,
        "n_spread_points": len(spread),
        "n_degenerate_windows_dropped": n_nan,
        "beta_stats": beta_stats,
        "adf": {
            "statistic": float(adf_stat), "pvalue": float(adf_p),
            "critical_values": {k: float(v) for k, v in adf_crit.items()},
            "stationary_5pct": bool(is_stationary),
            "maxlag": args.adf_maxlag,
        },
        "ou_parameters": ou_result,
    }

    out_path = args.outdir / "rolling_hedge_spread.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()