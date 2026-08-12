import argparse
import json
import time
from pathlib import Path

import numpy as np
from statsmodels.tsa.stattools import adfuller

from fixed_point import dequantize, FRAC_BITS_DEFAULT

BARS_PER_DAY = 1440

_KLINE_DTYPE = np.dtype(
    {
        "names": ["flags", "spot_q", "futures_q"],
        "formats": ["u1", "<i4", "<i4"],
        "offsets": [0, 1, 5],
        "itemsize": 9,
    }
)


def load_log_prices(bin_path: Path, frac_bits: int):
    """
    Load packed BTC Spot/Futures log prices and dequantize to float64.
    """

    records = np.fromfile(
        bin_path,
        dtype=_KLINE_DTYPE,
    )

    if records.size == 0:
        raise SystemExit(
            f"{bin_path} is empty or not a multiple of 9 bytes."
        )

    flags = records["flags"]

    spot_valid = (flags & 0b01).astype(bool)
    futures_valid = (flags & 0b10).astype(bool)

    both_valid = spot_valid & futures_valid

    n_dropped = int((~both_valid).sum())

    if n_dropped:
        print(
            f"  Dropping {n_dropped:,} bar(s) where "
            f"BTC Spot/Futures is invalid "
            f"({100 * n_dropped / records.size:.4f}%)."
        )

    spot_log = dequantize(
        records["spot_q"][both_valid],
        frac_bits,
    )

    futures_log = dequantize(
        records["futures_q"][both_valid],
        frac_bits,
    )

    return (
        spot_log,
        futures_log,
        int(both_valid.sum()),
    )


def build_basis_spread(
    spot_log: np.ndarray,
    futures_log: np.ndarray,
):
    """
    Construct the BTC Spot/Futures basis:

        spread_t = log(Futures_t) - log(Spot_t)

    No hedge ratio is estimated.
    Equivalent fixed hedge ratio: beta = 1.
    """

    if len(spot_log) != len(futures_log):
        raise ValueError(
            "Spot and futures arrays must have equal length."
        )

    valid = (
        np.isfinite(spot_log)
        & np.isfinite(futures_log)
    )

    spot = spot_log[valid]
    futures = futures_log[valid]

    spread = futures - spot

    return spread


def fit_ou_ar1(
    spread: np.ndarray,
    dt: float = 1.0,
):
    """
    Fit:

        S_t = a*S_(t-1) + b + eps_t

    and map the AR(1) coefficient to:

        a = exp(-theta*dt)

    Runtime coefficients are a and b.
    """

    if len(spread) < 3:
        raise ValueError(
            "Need at least 3 spread samples."
        )

    s_t = spread[1:]
    s_tm1 = spread[:-1]

    tm1_mean = s_tm1.mean()
    t_mean = s_t.mean()

    d_tm1 = s_tm1 - tm1_mean
    d_t = s_t - t_mean

    denominator = np.dot(
        d_tm1,
        d_tm1,
    )

    if denominator <= 0.0:
        raise ValueError(
            "Spread has zero variance; "
            "OU fit is undefined."
        )

    a = float(
        np.dot(
            d_tm1,
            d_t,
        ) / denominator
    )

    b = float(
        t_mean - a * tm1_mean
    )

    if not (0.0 < a < 1.0):
        raise ValueError(
            f"AR(1) coefficient a={a:.10f} "
            "is outside (0,1). "
            "Mean-reverting OU calibration "
            "is not valid for this split/window."
        )

    theta = -np.log(a) / dt

    mu = b / (1.0 - a)

    residual = (
        s_t
        - (a * s_tm1 + b)
    )

    residual_variance = float(
        np.var(
            residual,
            ddof=2,
        )
    )

    sigma = float(
        np.sqrt(
            residual_variance
            * 2.0
            * theta
            / (1.0 - a * a)
        )
    )

    half_life_bars = (
        np.log(2.0) / theta
    )

    return {
        "a": a,
        "b": b,
        "theta": float(theta),
        "mu": float(mu),
        "sigma": sigma,
        "half_life_bars": float(
            half_life_bars
        ),
        "residual_variance": residual_variance,
    }


def adf_test(spread: np.ndarray):
    """
    Augmented Dickey-Fuller test on the
    selected training basis window.
    """

    sample_size = min(
        100_000,
        len(spread),
    )

    adf_sample = spread[-sample_size:]

    maxlag = min(
        1440,
        max(1, sample_size // 10),
    )

    result = adfuller(
        adf_sample,
        maxlag=maxlag,
        autolag=None,
    )

    return {
        "statistic": float(result[0]),
        "p_value": float(result[1]),
        "used_lag": int(result[2]),
        "n_observations": int(result[3]),
        "sample_size": int(sample_size),
        "critical_values": {
            key: float(value)
            for key, value in result[4].items()
        },
    }


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Train-split calibration for the "
            "BTC Spot/Futures basis."
        )
    )

    ap.add_argument(
        "--bin",
        required=True,
        type=Path,
        help="TRAIN split BTC Spot/Futures klines.bin",
    )

    ap.add_argument(
        "--outdir",
        required=True,
        type=Path,
    )

    ap.add_argument(
        "--window-days",
        type=float,
        default=60.0,
        help=(
            "Number of most recent training days "
            "used for OU calibration."
        ),
    )

    ap.add_argument(
        "--frac-bits",
        type=int,
        default=FRAC_BITS_DEFAULT,
    )

    ap.add_argument(
        "--dt",
        type=float,
        default=1.0,
    )

    args = ap.parse_args()

    args.outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    window = int(
        round(
            args.window_days
            * BARS_PER_DAY
        )
    )

    print(
        f"Loading {args.bin} ..."
    )

    spot_log, futures_log, n = load_log_prices(
        args.bin,
        args.frac_bits,
    )

    print(
        f"  {n:,} valid BTC Spot/Futures bars loaded."
    )

    if n < window:
        raise SystemExit(
            f"Need at least {window:,} bars "
            f"for a {args.window_days:g}-day "
            f"calibration window. "
            f"Only {n:,} available."
        )

    print()
    print(
        f"Building BTC Spot/Futures basis "
        f"over the most recent "
        f"{args.window_days:g} days "
        f"({window:,} bars) ..."
    )

    spread = build_basis_spread(
        spot_log,
        futures_log,
    )

    calibration_spread = spread[-window:]

    print(
        f"  {len(calibration_spread):,} "
        f"calibration-spread points."
    )

    print(
        f"  basis mean="
        f"{np.mean(calibration_spread):.10f} "
        f"min="
        f"{np.min(calibration_spread):.10f} "
        f"max="
        f"{np.max(calibration_spread):.10f}"
    )

    print()
    print(
        "Running Augmented Dickey-Fuller "
        "test on calibration basis ..."
    )

    adf = adf_test(
        calibration_spread
    )

    print(
        f"  ADF statistic = "
        f"{adf['statistic']:.6f}"
    )

    print(
        f"  p-value       = "
        f"{adf['p_value']:.6e}"
    )

    print(
        f"  used lags     = "
        f"{adf['used_lag']}"
    )

    print(
        f"  observations  = "
        f"{adf['n_observations']:,}"
    )

    for level, value in adf[
        "critical_values"
    ].items():
        print(
            f"  critical {level} = "
            f"{value:.6f}"
        )

    if adf["p_value"] < 0.05:
        print(
            "  ADF verdict   = "
            "REJECT UNIT ROOT at 5% significance"
        )
    else:
        print(
            "  ADF verdict   = "
            "FAIL TO REJECT UNIT ROOT "
            "at 5% significance"
        )

    print()
    print(
        "Fitting OU AR(1) on the "
        "training basis ..."
    )

    t0 = time.perf_counter()

    ou = fit_ou_ar1(
        calibration_spread,
        dt=args.dt,
    )

    elapsed = (
        time.perf_counter()
        - t0
    )

    print(
        f"  a={ou['a']:.10f} "
        f"b={ou['b']:.10f} "
        f"theta={ou['theta']:.10f} "
        f"half-life="
        f"{ou['half_life_bars']:.4f} bars"
    )

    print(
        f"  mu={ou['mu']:.10f} "
        f"sigma={ou['sigma']:.10f}"
    )

    results = {
        "source_bin": str(args.bin),
        "asset_pair": [
            "BTC_SPOT",
            "BTC_FUTURES",
        ],
        "architecture": {
            "spread": (
                "log(BTC_Futures) - "
                "log(BTC_Spot)"
            ),
            "hedge_ratio": 1.0,
            "hedge_ratio_estimated": False,
            "calibration_window_days": (
                args.window_days
            ),
            "calibration_window_bars": window,
            "ou_predictor": (
                "a * spread_prev + b"
            ),
            "runtime_coefficients": [
                "a",
                "b",
            ],
        },
        "n_input_bars": n,
        "n_spread_points": int(
            len(spread)
        ),
        "calibration": {
            "basis_mean": float(
                np.mean(
                    calibration_spread
                )
            ),
            "basis_min": float(
                np.min(
                    calibration_spread
                )
            ),
            "basis_max": float(
                np.max(
                    calibration_spread
                )
            ),
            "basis_std": float(
                np.std(
                    calibration_spread
                )
            ),
        },
        "ou_parameters": ou,
        "adf": adf,
        "timing_seconds": {
            "ou_fit": elapsed,
        },
    }

    out_path = (
        args.outdir
        / "ou_calibration.json"
    )

    out_path.write_text(
        json.dumps(
            results,
            indent=2,
        )
    )

    print()
    print(
        f"Wrote {out_path}"
    )


if __name__ == "__main__":
    main()