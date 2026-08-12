import argparse
from pathlib import Path

import numpy as np
from statsmodels.tsa.stattools import adfuller

from calibrate_ou import load_log_prices
from fixed_point import FRAC_BITS_DEFAULT

BARS_PER_DAY = 1440

WINDOWS_DAYS = [
    7,
    14,
    21,
    30,
    60,
    90,
]


def adf_test(series, sample_size=100_000):
    n = len(series)

    if n < 10:
        return None

    sample_size = min(sample_size, n)
    sample = series[-sample_size:]

    maxlag = min(1440, sample_size // 10)

    result = adfuller(
        sample,
        maxlag=maxlag,
        autolag=None,
    )

    return {
        "statistic": float(result[0]),
        "p_value": float(result[1]),
        "used_lag": int(result[2]),
        "observations": int(result[3]),
        "critical_values": {
            key: float(value)
            for key, value in result[4].items()
        },
    }


def fit_ou(spread):
    if len(spread) < 3:
        return None

    s_t = spread[1:]
    s_tm1 = spread[:-1]

    x_mean = np.mean(s_tm1)
    y_mean = np.mean(s_t)

    dx = s_tm1 - x_mean
    dy = s_t - y_mean

    denominator = np.dot(dx, dx)

    if denominator <= 0.0:
        return None

    a = float(np.dot(dx, dy) / denominator)
    b = float(y_mean - a * x_mean)

    if not (0.0 < a < 1.0):
        return {
            "a": a,
            "b": b,
            "theta": None,
            "half_life_bars": None,
        }

    theta = float(-np.log(a))
    half_life = float(np.log(2.0) / theta)

    return {
        "a": a,
        "b": b,
        "theta": theta,
        "half_life_bars": half_life,
    }


def build_basis_spread(spot, futures):
    if len(spot) != len(futures):
        raise ValueError(
            "Spot and futures arrays must have equal length."
        )

    valid = (
        np.isfinite(spot)
        & np.isfinite(futures)
    )

    spot = spot[valid]
    futures = futures[valid]

    spread = futures - spot

    return spread


def main():
    ap = argparse.ArgumentParser(
        description="Training-only BTC Spot/Futures basis stationarity sweep."
    )

    ap.add_argument(
        "--bin",
        required=True,
        type=Path,
        help="TRAIN split BTC Spot/Futures klines.bin",
    )

    ap.add_argument(
        "--frac-bits",
        type=int,
        default=FRAC_BITS_DEFAULT,
    )

    ap.add_argument(
        "--sample-size",
        type=int,
        default=100_000,
        help="Number of latest spread observations used for ADF.",
    )

    args = ap.parse_args()

    print(f"Loading {args.bin} ...")

    spot, futures, n = load_log_prices(
        args.bin,
        args.frac_bits,
    )

    print(
        f"Loaded {n:,} valid BTC Spot/Futures bars."
    )

    print()
    print("=" * 100)
    print("TRAINING-ONLY BTC SPOT/FUTURES BASIS STATIONARITY SWEEP")
    print("=" * 100)
    print()
    print(
        "Spread definition:"
    )
    print(
        "    spread = log(BTC Futures) - log(BTC Spot)"
    )
    print()
    print(
        "No rolling hedge ratio is used."
    )
    print(
        "No validation/test data is used."
    )
    print(
        f"ADF sample size: {args.sample_size:,}"
    )
    print()

    spread = build_basis_spread(
        spot,
        futures,
    )

    print(
        f"Basis spread points: {len(spread):,}"
    )

    print(
        f"Basis mean = {np.mean(spread):.10f}"
    )

    print(
        f"Basis min  = {np.min(spread):.10f}"
    )

    print(
        f"Basis max  = {np.max(spread):.10f}"
    )

    print()

    results = []

    for days in WINDOWS_DAYS:
        window = int(round(days * BARS_PER_DAY))

        if window > len(spread):
            continue

        print(
            f"Testing observation window = "
            f"{days} days ({window:,} bars) ..."
        )

        window_spread = spread[-window:]

        adf = adf_test(
            window_spread,
            args.sample_size,
        )

        ou = fit_ou(
            window_spread
        )

        result = {
            "window_days": days,
            "window_bars": window,
            "n_spread": len(window_spread),
            "basis_mean": float(np.mean(window_spread)),
            "basis_min": float(np.min(window_spread)),
            "basis_max": float(np.max(window_spread)),
            "basis_std": float(np.std(window_spread)),
            "adf": adf,
            "ou": ou,
        }

        results.append(result)

        print(
            f"  basis mean = "
            f"{result['basis_mean']:.10f}"
        )

        print(
            f"  basis min  = "
            f"{result['basis_min']:.10f}"
        )

        print(
            f"  basis max  = "
            f"{result['basis_max']:.10f}"
        )

        print(
            f"  basis std  = "
            f"{result['basis_std']:.10f}"
        )

        print(
            f"  ADF stat   = "
            f"{adf['statistic']:.6f}"
        )

        print(
            f"  ADF p      = "
            f"{adf['p_value']:.6e}"
        )

        print(
            f"  OU a       = "
            f"{ou['a']:.10f}"
        )

        if ou["half_life_bars"] is not None:
            print(
                f"  half-life  = "
                f"{ou['half_life_bars']:.2f} bars "
                f"({ou['half_life_bars'] / BARS_PER_DAY:.2f} days)"
            )
        else:
            print(
                "  half-life  = undefined"
            )

        if adf["p_value"] < 0.05:
            print(
                "  ADF        = REJECT UNIT ROOT"
            )
        else:
            print(
                "  ADF        = FAIL TO REJECT UNIT ROOT"
            )

        print()

    print("=" * 100)
    print("SUMMARY")
    print("=" * 100)
    print()

    print(
        f"{'Window':>8} "
        f"{'Basis Mean':>14} "
        f"{'ADF p':>14} "
        f"{'ADF stat':>12} "
        f"{'OU a':>14} "
        f"{'Half-life':>16}"
    )

    print("-" * 100)

    for result in results:
        ou = result["ou"]
        adf = result["adf"]

        if ou["half_life_bars"] is None:
            half_life = "undefined"
        else:
            half_life = (
                f"{ou['half_life_bars']:.2f}"
            )

        print(
            f"{result['window_days']:>6}d "
            f"{result['basis_mean']:>14.8f} "
            f"{adf['p_value']:>14.6e} "
            f"{adf['statistic']:>12.6f} "
            f"{ou['a']:>14.10f} "
            f"{half_life:>16}"
        )

    print()

    stationary = [
        r
        for r in results
        if r["adf"]["p_value"] < 0.05
    ]

    if stationary:
        print(
            "Windows rejecting the unit-root null at 5%:"
        )

        for r in stationary:
            print(
                f"  {r['window_days']} days"
            )
    else:
        print(
            "No tested window rejects the unit-root null at 5%."
        )

    print()
    print(
        "This is a TRAINING-ONLY diagnostic."
    )
    print(
        "No hedge-ratio window or OU coefficients are frozen by this sweep."
    )


if __name__ == "__main__":
    main()