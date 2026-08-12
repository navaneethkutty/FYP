"""
range_study.py — Phase 0: fixed-point range study.

Answers the question locked in README.md Section 7: is Q8.24 adequate
for residual, residual^2, k^2*V, V, and z, using the ACTUAL frozen
architecture (30-day causal rolling hedge, AR(1)-derived a/b OU
predictor, clipped-EWMA variance) run against the real train split in
double precision -- not the static/mislabeled BTC~"ETH" test in
calibrate_ou.py, and not the 60-day rolling_hedge_spread.json already
on disk (that run predates the window-length decision).

Percentile rule (locked): a signal is accepted at Q8.24 if P99.9 sits
with headroom inside the format's +-128 range. Saturation only between
P99.9 and P100 is an acceptable, documented clip rate. If P99.9 itself
saturates, report the alternative int_bits needed.

k and lambda are NOT finalized yet (pending the validation-split
threshold sweep) -- this script sweeps a provisional grid and reports
the WORST CASE across it, so the format choice doesn't need to be
re-derived once the sweep lands, only re-checked.

Usage:
    python3 range_study.py \\
        --bin ../data/training/processed/klines.bin \\
        --outdir ../data/training/processed \\
        --window-days 30
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from calibrate_ou import load_log_prices, fit_ou_ar1
from rolling_hedge_spread import rolling_ols
from fixed_point import FRAC_BITS_DEFAULT, INT_BITS_DEFAULT

BARS_PER_DAY = 1440

# Provisional grid -- k and lambda are not finalized (Section 7 open item:
# the validation-split threshold/sensitivity/Monte Carlo sweep). Widened
# here on purpose so the fixed-point format doesn't need re-deriving once
# the real sweep picks a point inside this range.
K_GRID = [2.5, 3.0, 3.5]
LAMBDA_GRID = [0.94, 0.97, 0.99]

PERCENTILES = [99.0, 99.9, 99.99, 100.0]


def clipped_ewma_series(residual: list, k: float, lam: float):
    """
    Sequential clipped-EWMA variance recursion, double precision,
    exactly matching README.md Section 3:
        contribution = min(residual^2, k^2 * V_old)
        V_new = (1-lambda)*V_old + lambda*contribution
    Returns (V_series, residual_sq_series, k2V_series) as python lists --
    the nonlinear clip makes this inherently sequential, can't vectorize.
    V[0] initialized to residual[0]^2 (first-sample bootstrap).
    """
    n = len(residual)
    k2 = k * k
    V = residual[0] ** 2 if n else 0.0

    V_series = [0.0] * n
    resid_sq_series = [0.0] * n
    k2v_series = [0.0] * n

    for t in range(n):
        r2 = residual[t] * residual[t]
        k2v = k2 * V
        contribution = r2 if r2 < k2v else k2v
        V = (1.0 - lam) * V + lam * contribution

        V_series[t] = V
        resid_sq_series[t] = r2
        k2v_series[t] = k2v

    return V_series, resid_sq_series, k2v_series


def needed_int_bits(max_abs_value: float) -> int:
    """
    Signed two's-complement integer bits (including sign) needed to
    represent up to +-max_abs_value without overflow.
    """
    if max_abs_value < 1.0:
        return 1  # sign bit only, all magnitude in the fractional part
    return int(np.ceil(np.log2(max_abs_value))) + 1


def percentile_report(name: str, values: np.ndarray, current_int_bits: int):
    abs_values = np.abs(values)
    pcts = {p: float(np.percentile(abs_values, p)) for p in PERCENTILES}
    max_abs = pcts[100.0]
    p999 = pcts[99.9]

    current_range = 2 ** (current_int_bits - 1)  # max magnitude at this int_bits
    fits_at_p999 = p999 < current_range
    saturates_at_max = max_abs >= current_range

    verdict = "ACCEPT" if fits_at_p999 else "REJECT"
    recommended_bits = current_int_bits if fits_at_p999 else needed_int_bits(p999)

    print(f"\n  {name}:")
    for p in PERCENTILES:
        flag = " <-- saturates at Q{}.{}" .format(current_int_bits, 32 - current_int_bits) \
            if pcts[p] >= current_range else ""
        print(f"    P{p:<6g} = {pcts[p]:.6f}{flag}")
    print(f"    verdict at current int_bits={current_int_bits}: {verdict}"
          f"{'' if fits_at_p999 else f'  (recommend int_bits={recommended_bits})'}")
    if fits_at_p999 and saturates_at_max:
        clip_frac = float(np.mean(abs_values >= current_range))
        print(f"    note: thin tail saturates beyond P99.9 "
              f"(clip rate {clip_frac:.6%}) -- acceptable per the locked rule.")

    return {
        "percentiles": pcts,
        "current_int_bits": current_int_bits,
        "fits_at_p999": fits_at_p999,
        "verdict": verdict,
        "recommended_int_bits": recommended_bits,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, type=Path, help="TRAIN split klines.bin")
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--window-days", type=float, default=30,
                     help="Locked decision: 30 days (README.md Section 7).")
    ap.add_argument("--frac-bits", type=int, default=FRAC_BITS_DEFAULT)
    ap.add_argument("--int-bits", type=int, default=INT_BITS_DEFAULT,
                     help="Current candidate format's integer bits, for the accept/reject check.")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    window = int(args.window_days * BARS_PER_DAY)

    print(f"Loading {args.bin} ...")
    btc_log, bch_log, n = load_log_prices(args.bin, args.frac_bits)
    print(f"  {n:,} bars loaded.")

    print(f"Fitting causal rolling OLS hedge ratio (window={args.window_days:g} days, {window:,} bars) ...")
    alpha_t, beta_t = rolling_ols(btc_log, bch_log, window)
    y_eval, x_eval = btc_log[window:], bch_log[window:]
    spread = y_eval - (alpha_t + beta_t * x_eval)
    valid = ~np.isnan(spread)
    n_dropped = int((~valid).sum())
    if n_dropped:
        print(f"  WARNING: {n_dropped} degenerate window(s) dropped.")
        spread = spread[valid]
    print(f"  {len(spread):,} rolling-spread points.")

    print("Fitting OU AR(1) on the rolling-detrended spread to derive a, b ...")
    ou = fit_ou_ar1(spread)
    a, b = ou["phi"], ou["c"]  # phi IS a (=e^{-theta*dt}), c IS b, directly -- no extra derivation needed
    print(f"  a (phi) = {a:.6f}   b (c) = {b:.6f}   theta = {ou['theta']:.6f}   "
          f"half_life = {ou['half_life_bars']:.2f} bars")

    print("Computing OU-predictor residuals (pred[t] = a*spread[t-1] + b) ...")
    pred = a * spread[:-1] + b
    residual = (spread[1:] - pred)
    residual_list = residual.tolist()
    print(f"  {len(residual_list):,} residual points, |residual| max={np.max(np.abs(residual)):.6f}")

    print(f"\nRunning clipped-EWMA sweep over k={K_GRID}, lambda={LAMBDA_GRID} "
          f"({len(K_GRID) * len(LAMBDA_GRID)} combos, {len(residual_list):,} points each) ...")
    t0 = time.perf_counter()

    worst_V = np.zeros(len(residual_list))
    worst_resid_sq = np.zeros(len(residual_list))
    worst_k2v = np.zeros(len(residual_list))

    for k in K_GRID:
        for lam in LAMBDA_GRID:
            V_series, r2_series, k2v_series = clipped_ewma_series(residual_list, k, lam)
            V_arr = np.abs(V_series)
            worst_V = np.maximum(worst_V, V_arr)
            worst_resid_sq = np.maximum(worst_resid_sq, np.abs(r2_series))
            worst_k2v = np.maximum(worst_k2v, np.abs(k2v_series))

    print(f"  swept in {time.perf_counter() - t0:.1f}s")

    # z-score: use the worst-case V per point (most conservative denominator)
    # for the WIDEST z tail; guard div-by-zero.
    safe_V = np.where(worst_V > 1e-18, worst_V, 1e-18)
    z_unsaturated = np.abs(residual) / np.sqrt(safe_V)

    print("\n" + "=" * 60)
    print("PERCENTILE REPORT (worst-case across k/lambda grid)")
    print("=" * 60)

    report = {}
    report["residual"] = percentile_report("residual", residual, args.int_bits)
    report["residual_squared"] = percentile_report("residual^2 (wide, pre-round)", worst_resid_sq, args.int_bits)
    report["k2_V"] = percentile_report("k^2 * V_old (wide, pre-round)", worst_k2v, args.int_bits)
    report["V"] = percentile_report("V (EWMA accumulator, post-round)", worst_V, args.int_bits)
    report["z_unsaturated"] = percentile_report("z = residual / sqrt(V), BEFORE +-8 saturation", z_unsaturated, args.int_bits)

    z_sat_rate = float(np.mean(np.abs(z_unsaturated) > 8.0))
    print(f"\n  z saturation rate at +-8.0 threshold: {z_sat_rate:.6%} of bars "
          f"({'fine, this is the designed saturation, not a format failure' if z_sat_rate < 0.01 else 'HIGH -- check +-8.0 saturation bound against strategy thresholds'})")

    print("\n" + "=" * 60)
    any_reject = any(v["verdict"] == "REJECT" for v in report.values())
    if any_reject:
        print(f"OVERALL: at least one signal needs WIDER int_bits than {args.int_bits} "
              f"-- do not declare Q8.24 final uniformly. See recommended_int_bits per signal above.")
    else:
        print(f"OVERALL: Q{args.int_bits}.{32 - args.int_bits} accepted for all signals "
              f"at the P99.9 rule, across the full provisional k/lambda grid.")

    out = {
        "source_bin": str(args.bin),
        "window_days": args.window_days,
        "window_bars": window,
        "n_residual_points": len(residual_list),
        "ou_parameters_used": {"a_phi": a, "b_c": b, "theta": ou["theta"], "half_life_bars": ou["half_life_bars"]},
        "k_grid": K_GRID,
        "lambda_grid": LAMBDA_GRID,
        "candidate_int_bits": args.int_bits,
        "z_saturation_rate_at_8": z_sat_rate,
        "signals": report,
    }
    out_path = args.outdir / "range_study.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()