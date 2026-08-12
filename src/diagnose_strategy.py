import argparse
import json
from pathlib import Path

import numpy as np

from fixed_point import dequantize, FRAC_BITS_DEFAULT


KLINE_DTYPE = np.dtype(
    {
        "names": ["flags", "spot_q", "futures_q"],
        "formats": ["u1", "<i4", "<i4"],
        "offsets": [0, 1, 5],
        "itemsize": 9,
    }
)


def load_log_prices(bin_path, frac_bits):
    records = np.fromfile(
        bin_path,
        dtype=KLINE_DTYPE,
    )

    if records.size == 0:
        raise SystemExit(
            f"{bin_path} is empty or invalid."
        )

    flags = records["flags"]

    spot_valid = (flags & 0b01).astype(bool)
    futures_valid = (flags & 0b10).astype(bool)

    valid = spot_valid & futures_valid

    spot = dequantize(
        records["spot_q"][valid],
        frac_bits,
    )

    futures = dequantize(
        records["futures_q"][valid],
        frac_bits,
    )

    return spot, futures


def build_basis(spot, futures):
    return futures - spot


def load_training_ou(path):
    with open(path, "r") as f:
        data = json.load(f)

    ou = data["ou_parameters"]

    return (
        float(ou["a"]),
        float(ou["b"]),
    )


def clipped_ewma(residual, k, lam):
    V = np.zeros(
        len(residual),
        dtype=np.float64,
    )

    if len(residual) == 0:
        return V

    V[0] = residual[0] ** 2

    k2 = k * k

    for t in range(1, len(residual)):
        r2 = residual[t] ** 2

        limit = k2 * V[t - 1]

        contribution = min(
            r2,
            limit,
        )

        V[t] = (
            (1.0 - lam) * V[t - 1]
            + lam * contribution
        )

    return V


def generate_zscore(
    spread,
    a,
    b,
    k,
    lam,
):
    pred = (
        a * spread[:-1]
        + b
    )

    residual = (
        spread[1:]
        - pred
    )

    V = clipped_ewma(
        residual,
        k,
        lam,
    )

    V_safe = np.maximum(
        V,
        1e-18,
    )

    z = residual / np.sqrt(V_safe)

    z = np.clip(
        z,
        -8.0,
        8.0,
    )

    return z, residual, V


def print_distribution(name, x):
    print()
    print(name)
    print("-" * 60)

    print(
        f"mean       = {np.mean(x):.10f}"
    )

    print(
        f"std        = {np.std(x):.10f}"
    )

    print(
        f"min        = {np.min(x):.10f}"
    )

    print(
        f"max        = {np.max(x):.10f}"
    )

    print(
        f"P01        = {np.percentile(x, 1):.10f}"
    )

    print(
        f"P05        = {np.percentile(x, 5):.10f}"
    )

    print(
        f"P25        = {np.percentile(x, 25):.10f}"
    )

    print(
        f"P50        = {np.percentile(x, 50):.10f}"
    )

    print(
        f"P75        = {np.percentile(x, 75):.10f}"
    )

    print(
        f"P95        = {np.percentile(x, 95):.10f}"
    )

    print(
        f"P99        = {np.percentile(x, 99):.10f}"
    )


def future_move_analysis(
    spread,
    z,
    threshold,
    horizon,
):
    positive = z >= threshold
    negative = z <= -threshold

    positive_indices = np.where(
        positive
    )[0]

    negative_indices = np.where(
        negative
    )[0]

    def calculate(indices):
        moves = []

        for i in indices:
            future_index = i + horizon

            if future_index >= len(spread):
                continue

            move = (
                spread[future_index + 1]
                - spread[i + 1]
            )

            moves.append(move)

        if not moves:
            return None

        moves = np.asarray(
            moves,
            dtype=np.float64,
        )

        return {
            "count": int(len(moves)),
            "mean_move": float(
                np.mean(moves)
            ),
            "median_move": float(
                np.median(moves)
            ),
            "std_move": float(
                np.std(moves)
            ),
            "positive_fraction": float(
                np.mean(moves > 0)
            ),
            "negative_fraction": float(
                np.mean(moves < 0)
            ),
        }

    return (
        calculate(positive_indices),
        calculate(negative_indices),
    )


def signal_direction_analysis(
    spread,
    z,
    entry,
    horizon,
):
    long_indices = np.where(
        z <= -entry
    )[0]

    short_indices = np.where(
        z >= entry
    )[0]

    def analyse(indices, expected_direction):
        moves = []

        for i in indices:
            future_index = i + horizon

            if future_index >= len(spread):
                continue

            move = (
                spread[future_index + 1]
                - spread[i + 1]
            )

            pnl = (
                expected_direction
                * move
            )

            moves.append(pnl)

        if not moves:
            return None

        moves = np.asarray(
            moves,
            dtype=np.float64,
        )

        return {
            "count": int(len(moves)),
            "mean_pnl": float(
                np.mean(moves)
            ),
            "median_pnl": float(
                np.median(moves)
            ),
            "positive_fraction": float(
                np.mean(moves > 0)
            ),
            "negative_fraction": float(
                np.mean(moves < 0)
            ),
            "total_pnl": float(
                np.sum(moves)
            ),
        }

    return (
        analyse(
            long_indices,
            1.0,
        ),
        analyse(
            short_indices,
            -1.0,
        ),
    )
def simple_entry_backtest(spread, z, entry):
    position = 0
    pnl = []

    for i in range(len(z)):
        if i + 1 >= len(spread):
            break

        if i > 0:
            if position == 0:
                if z[i - 1] <= -entry:
                    position = 1
                elif z[i - 1] >= entry:
                    position = -1

        pnl.append(
            position
            * (spread[i + 1] - spread[i])
        )

    pnl = np.asarray(
        pnl,
        dtype=np.float64,
    )

    if len(pnl) == 0:
        return

    cumulative = np.cumsum(pnl)

    print()
    print("=" * 70)
    print("NO-EXIT ENTRY-ONLY BACKTEST")
    print("=" * 70)

    print(f"Entry threshold = {entry}")
    print(f"Total PnL       = {np.sum(pnl):.10f}")
    print(f"Mean PnL        = {np.mean(pnl):.10f}")
    print(f"Std PnL         = {np.std(pnl):.10f}")
    print(f"Final cumulative= {cumulative[-1]:.10f}")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bin",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path(
            r"..\data\training\processed\ou_calibration.json"
        ),
    )

    parser.add_argument(
        "--frac-bits",
        type=int,
        default=FRAC_BITS_DEFAULT,
    )

    parser.add_argument(
        "--k",
        type=float,
        default=4.0,
    )

    parser.add_argument(
        "--lambda",
        dest="lam",
        type=float,
        default=0.94,
    )

    parser.add_argument(
        "--entry",
        type=float,
        default=3.0,
    )

    args = parser.parse_args()

    print(
        f"Loading validation data "
        f"from {args.bin} ..."
    )

    spot, futures = load_log_prices(
        args.bin,
        args.frac_bits,
    )

    spread = build_basis(
        spot,
        futures,
    )

    print(
        f"Loaded {len(spread):,} "
        f"BTC Spot/Futures basis points."
    )

    a, b = load_training_ou(
        args.calibration
    )

    print()
    print(
        "Frozen training OU parameters:"
    )

    print(
        f"a = {a:.12f}"
    )

    print(
        f"b = {b:.12f}"
    )

    print()
    print(
        "Diagnostic parameters:"
    )

    print(
        f"k      = {args.k}"
    )

    print(
        f"lambda = {args.lam}"
    )

    print(
        f"entry  = {args.entry}"
    )

    print_distribution(
        "BASIS DISTRIBUTION",
        spread,
    )

    z, residual, V = generate_zscore(
        spread,
        a,
        b,
        args.k,
        args.lam,
    )

    print_distribution(
        "RESIDUAL DISTRIBUTION",
        residual,
    )

    print_distribution(
        "Z-SCORE DISTRIBUTION",
        z,
    )

    print()
    print(
        "Z-SCORE THRESHOLD COUNTS"
    )
    print("-" * 60)

    for threshold in [
        1.0,
        1.5,
        2.0,
        2.5,
        3.0,
        3.5,
        4.0,
    ]:
        positive_count = int(
            np.sum(
                z >= threshold
            )
        )

        negative_count = int(
            np.sum(
                z <= -threshold
            )
        )

        print(
            f"|z| >= {threshold:.1f} : "
            f"positive={positive_count:6d} "
            f"negative={negative_count:6d} "
            f"total={positive_count + negative_count:6d}"
        )

    print()
    print(
        "POST-SIGNAL SPREAD MOVEMENT"
    )
    print("-" * 60)

    for horizon in [
        1,
        5,
        15,
        30,
        60,
        120,
    ]:
        positive, negative = (
            future_move_analysis(
                spread,
                z,
                args.entry,
                horizon,
            )
        )

        print()
        print(
            f"Horizon = {horizon} bars"
        )

        if positive is not None:
            print(
                f"  z >= +{args.entry:.1f}: "
                f"n={positive['count']} "
                f"mean move={positive['mean_move']:.10f}"
            )

        else:
            print(
                f"  z >= +{args.entry:.1f}: no samples"
            )

        if negative is not None:
            print(
                f"  z <= -{args.entry:.1f}: "
                f"n={negative['count']} "
                f"mean move={negative['mean_move']:.10f}"
            )

        else:
            print(
                f"  z <= -{args.entry:.1f}: no samples"
            )

    print()
    print(
        "EXPECTED TRADE DIRECTION"
    )
    print("-" * 60)

    for horizon in [
            1,
            5,
            15,
            30,
            60,
            120,
        ]:
            long_result, short_result = (
                signal_direction_analysis(
                    spread,
                    z,
                    args.entry,
                    horizon,
                )
            )

            print()
            print(
                f"Horizon = {horizon} bars"
            )

            if long_result is not None:
                print(
                    f"  LONG  z<=-{args.entry:.1f}: "
                    f"n={long_result['count']} "
                    f"mean PnL={long_result['mean_pnl']:.10f} "
                    f"win={long_result['positive_fraction']:.4f}"
                )

            if short_result is not None:
                print(
                    f"  SHORT z>=+{args.entry:.1f}: "
                    f"n={short_result['count']} "
                    f"mean PnL={short_result['mean_pnl']:.10f} "
                    f"win={short_result['positive_fraction']:.4f}"
                )

    simple_entry_backtest(
            spread,
            z,
            args.entry,
        )

    print()
    print(
            f"Horizon = {horizon} bars"
        )

    if long_result is not None:
        print(
            f"  LONG  z<=-{args.entry:.1f}: "
            f"n={long_result['count']} "
            f"mean PnL={long_result['mean_pnl']:.10f} "
            f"win={long_result['positive_fraction']:.4f}"
        )

    if short_result is not None:
        print(
            f"  SHORT z>=+{args.entry:.1f}: "
            f"n={short_result['count']} "
            f"mean PnL={short_result['mean_pnl']:.10f} "
            f"win={short_result['positive_fraction']:.4f}"
        )

    print()
    print("=" * 70)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()