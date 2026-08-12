import argparse
import json
from pathlib import Path

import numpy as np

from calibrate_ou import load_log_prices
from fixed_point import FRAC_BITS_DEFAULT


VAR_EPS = 1e-18
Z_CLIP = 8.0


def load_basis(bin_path, frac_bits):
    spot, futures, n = load_log_prices(
        bin_path,
        frac_bits,
    )

    basis = futures - spot

    return basis, n


def get_month_ranges(n):
    expected = 132480

    if n != expected:
        raise ValueError(
            f"Expected {expected} testing bars, got {n}"
        )

    return [
        ("2025-11", 0, 30 * 1440),
        ("2025-12", 30 * 1440, 61 * 1440),
        ("2026-01", 61 * 1440, 92 * 1440),
    ]


def clipped_ewma(residual, k, lam):
    variance = np.zeros(
        len(residual),
        dtype=np.float64,
    )

    if len(residual) == 0:
        return variance

    variance[0] = residual[0] ** 2

    k2 = k * k

    for t in range(1, len(residual)):
        r2 = residual[t] ** 2
        limit = k2 * variance[t - 1]

        contribution = min(
            r2,
            limit,
        )

        variance[t] = (
            (1.0 - lam) * variance[t - 1]
            + lam * contribution
        )

    return variance


def generate_zscore(
    basis,
    a,
    b,
    k,
    lam,
):
    prediction = (
        a * basis[:-1]
        + b
    )

    residual = (
        basis[1:]
        - prediction
    )

    variance = clipped_ewma(
        residual,
        k,
        lam,
    )

    variance_safe = np.maximum(
        variance,
        VAR_EPS,
    )

    z = (
        residual
        / np.sqrt(variance_safe)
    )

    return np.clip(
        z,
        -Z_CLIP,
        Z_CLIP,
    )


def generate_signal(
    z,
    entry,
    exit_threshold,
):
    position = 0

    signals = np.zeros(
        len(z),
        dtype=np.int8,
    )

    for i, value in enumerate(z):
        if position == 0:
            if value >= entry:
                position = -1

            elif value <= -entry:
                position = 1

        elif position == 1:
            if value >= -exit_threshold:
                position = 0

        elif position == -1:
            if value <= exit_threshold:
                position = 0

        signals[i] = position

    return signals


def calculate_metrics(
    basis,
    signals,
):
    if len(basis) < 3 or len(signals) < 2:
        return {
            "total_pnl": 0.0,
            "mean_pnl": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "trade_count": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate": 0.0,
            "avg_trade_pnl": 0.0,
            "median_trade_pnl": 0.0,
            "avg_hold": 0.0,
            "median_hold": 0.0,
            "max_hold": 0,
            "long_trades": 0,
            "short_trades": 0,
        }

    position = signals[:-1]

    basis_change = (
        basis[2:]
        - basis[1:-1]
    )

    n = min(
        len(position),
        len(basis_change),
    )

    position = position[:n]
    basis_change = basis_change[:n]

    pnl = (
        position
        * basis_change
    )

    cumulative = np.cumsum(pnl)

    running_max = np.maximum.accumulate(
        np.concatenate(
            ([0.0], cumulative)
        )
    )

    drawdown = (
        running_max[1:]
        - cumulative
    )

    pnl_std = float(
        np.std(
            pnl,
            ddof=1,
        )
    )

    if pnl_std > 0.0:
        sharpe = float(
            np.mean(pnl)
            / pnl_std
            * np.sqrt(525600.0)
        )
    else:
        sharpe = 0.0

    trade_pnls = []
    trade_holds = []

    winning = 0
    losing = 0

    long_trades = 0
    short_trades = 0

    current_position = 0
    current_pnl = 0.0
    current_hold = 0

    for i, pos in enumerate(position):
        if current_position == 0:
            if pos != 0:
                current_position = int(pos)
                current_pnl = float(pnl[i])
                current_hold = 1

                if current_position == 1:
                    long_trades += 1
                else:
                    short_trades += 1

        else:
            current_pnl += float(pnl[i])
            current_hold += 1

            if pos == 0:
                trade_pnls.append(
                    current_pnl
                )

                trade_holds.append(
                    current_hold
                )

                if current_pnl > 0.0:
                    winning += 1
                else:
                    losing += 1

                current_position = 0
                current_pnl = 0.0
                current_hold = 0

    if current_position != 0:
        trade_pnls.append(
            current_pnl
        )

        trade_holds.append(
            current_hold
        )

        if current_pnl > 0.0:
            winning += 1
        else:
            losing += 1

    trade_count = (
        winning + losing
    )

    win_rate = (
        winning / trade_count
        if trade_count > 0
        else 0.0
    )

    return {
        "total_pnl": float(
            np.sum(pnl)
        ),
        "mean_pnl": float(
            np.mean(pnl)
        ),
        "sharpe": sharpe,
        "max_drawdown": float(
            np.max(drawdown)
        ),
        "trade_count": trade_count,
        "winning_trades": winning,
        "losing_trades": losing,
        "win_rate": float(
            win_rate
        ),
        "avg_trade_pnl": float(
            np.mean(trade_pnls)
        ) if trade_pnls else 0.0,
        "median_trade_pnl": float(
            np.median(trade_pnls)
        ) if trade_pnls else 0.0,
        "avg_hold": float(
            np.mean(trade_holds)
        ) if trade_holds else 0.0,
        "median_hold": float(
            np.median(trade_holds)
        ) if trade_holds else 0.0,
        "max_hold": int(
            max(trade_holds)
        ) if trade_holds else 0,
        "long_trades": long_trades,
        "short_trades": short_trades,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Temporal stability analysis of "
            "the frozen BTC Spot/Futures strategy."
        )
    )

    parser.add_argument(
        "--bin",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--training-ou",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--validation-config",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(
            "../data/testing/processed"
        ),
    )

    parser.add_argument(
        "--frac-bits",
        type=int,
        default=FRAC_BITS_DEFAULT,
    )

    args = parser.parse_args()

    args.outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Loading testing data from "
        f"{args.bin} ..."
    )

    basis, n = load_basis(
        args.bin,
        args.frac_bits,
    )

    print(
        f"Loaded {n:,} valid "
        f"BTC Spot/Futures bars."
    )

    month_ranges = get_month_ranges(
        len(basis)
    )

    with open(
        args.training_ou,
        "r",
    ) as f:
        ou_data = json.load(f)

    a = float(
        ou_data[
            "ou_parameters"
        ]["a"]
    )

    b = float(
        ou_data[
            "ou_parameters"
        ]["b"]
    )

    with open(
        args.validation_config,
        "r",
    ) as f:
        validation_data = json.load(f)

    selected = validation_data[
        "selected_parameters"
    ]

    k = float(
        selected["k"]
    )

    lam = float(
        selected["lambda"]
    )

    entry = float(
        selected["entry"]
    )

    exit_threshold = float(
        selected["exit"]
    )

    print()
    print(
        "Frozen parameters:"
    )

    print(
        f"a      = {a:.12f}"
    )

    print(
        f"b      = {b:.12f}"
    )

    print(
        f"k      = {k}"
    )

    print(
        f"lambda = {lam}"
    )

    print(
        f"entry  = {entry}"
    )

    print(
        f"exit   = {exit_threshold}"
    )

    print()
    print(
        "Generating frozen testing z-score..."
    )

    z = generate_zscore(
        basis,
        a,
        b,
        k,
        lam,
    )

    signals = generate_signal(
        z,
        entry,
        exit_threshold,
    )

    results = []

    print()
    print(
        "=" * 100
    )
    print(
        "TEMPORAL STABILITY"
    )
    print(
        "=" * 100
    )

    for label, start, end in month_ranges:
        basis_month = basis[
            start:end
        ]

        z_start = max(
            start - 1,
            0,
        )

        z_end = min(
            end,
            len(z),
        )

        z_month = z[
            z_start:z_end
        ]

        signals_month = signals[
            z_start:z_end
        ]

        metrics = calculate_metrics(
            basis_month,
            signals_month,
        )

        result = {
            "period": label,
            "start_bar": start,
            "end_bar": end,
            "bars": int(
                len(basis_month)
            ),
            "metrics": metrics,
        }

        results.append(result)

        print()
        print(label)

        print(
            f"Bars             = "
            f"{len(basis_month):,}"
        )

        print(
            f"Total PnL        = "
            f"{metrics['total_pnl']:.10f}"
        )

        print(
            f"Sharpe           = "
            f"{metrics['sharpe']:.6f}"
        )

        print(
            f"Max drawdown     = "
            f"{metrics['max_drawdown']:.10f}"
        )

        print(
            f"Trades           = "
            f"{metrics['trade_count']}"
        )

        print(
            f"Winning trades   = "
            f"{metrics['winning_trades']}"
        )

        print(
            f"Losing trades    = "
            f"{metrics['losing_trades']}"
        )

        print(
            f"Win rate         = "
            f"{metrics['win_rate'] * 100:.4f}%"
        )

        print(
            f"Avg trade PnL    = "
            f"{metrics['avg_trade_pnl']:.10f}"
        )

        print(
            f"Median trade PnL = "
            f"{metrics['median_trade_pnl']:.10f}"
        )

        print(
            f"Avg hold         = "
            f"{metrics['avg_hold']:.2f} bars"
        )

        print(
            f"Median hold      = "
            f"{metrics['median_hold']:.2f} bars"
        )

        print(
            f"Max hold         = "
            f"{metrics['max_hold']} bars"
        )

        print(
            f"Long trades      = "
            f"{metrics['long_trades']}"
        )

        print(
            f"Short trades     = "
            f"{metrics['short_trades']}"
        )

    print()
    print(
        "=" * 100
    )
    print(
        "SUMMARY"
    )
    print(
        "=" * 100
    )

    print()
    print(
        f"{'Period':<12}"
        f"{'PnL':>14}"
        f"{'Sharpe':>14}"
        f"{'Trades':>10}"
        f"{'Win %':>10}"
        f"{'Max DD':>14}"
    )

    print(
        "-" * 80
    )

    for result in results:
        metrics = result[
            "metrics"
        ]

        print(
            f"{result['period']:<12}"
            f"{metrics['total_pnl']:>14.8f}"
            f"{metrics['sharpe']:>14.4f}"
            f"{metrics['trade_count']:>10}"
            f"{metrics['win_rate'] * 100:>9.2f}%"
            f"{metrics['max_drawdown']:>14.8f}"
        )

    output = {
        "split": "testing",
        "asset_pair": [
            "BTC_SPOT",
            "BTC_FUTURES",
        ],
        "frozen_parameters": {
            "a": a,
            "b": b,
            "k": k,
            "lambda": lam,
            "entry": entry,
            "exit": exit_threshold,
        },
        "periods": results,
        "note": (
            "Testing period divided into "
            "calendar months using fixed "
            "known dataset boundaries. "
            "No parameter selection or "
            "modification was performed."
        ),
    }

    out_path = (
        args.outdir
        / "temp_stability.json"
    )

    out_path.write_text(
        json.dumps(
            output,
            indent=2,
        )
    )

    print()
    print(
        f"Wrote {out_path}"
    )


if __name__ == "__main__":
    main()