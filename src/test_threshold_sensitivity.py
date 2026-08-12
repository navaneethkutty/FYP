import argparse
import json
from pathlib import Path

import numpy as np

from calibrate_ou import load_log_prices
from fixed_point import FRAC_BITS_DEFAULT


ENTRY_THRESHOLDS = [
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
]

VAR_EPS = 1e-18
Z_CLIP = 8.0


def load_basis(bin_path, frac_bits):
    spot, futures, n = load_log_prices(
        bin_path,
        frac_bits,
    )

    basis = futures - spot

    return basis, n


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

    z = np.clip(
        z,
        -Z_CLIP,
        Z_CLIP,
    )

    return z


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


def calculate_trade_metrics(
    basis,
    signals,
):
    if len(basis) < 3:
        raise ValueError(
            "Not enough basis data."
        )

    if len(signals) < 2:
        raise ValueError(
            "Not enough signal data."
        )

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

    cumulative_pnl = np.cumsum(
        pnl
    )

    running_max = np.maximum.accumulate(
        np.concatenate(
            ([0.0], cumulative_pnl)
        )
    )

    drawdown = (
        running_max[1:]
        - cumulative_pnl
    )

    max_drawdown = float(
        np.max(drawdown)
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

    entries = 0
    exits = 0

    long_trades = 0
    short_trades = 0

    winning_trades = 0
    losing_trades = 0

    trade_pnls = []
    trade_holds = []

    current_position = 0
    current_pnl = 0.0
    current_hold = 0

    for i, pos in enumerate(position):
        if current_position == 0:
            if pos != 0:
                entries += 1
                current_position = int(pos)
                current_pnl = float(pnl[i])
                current_hold = 1

                if current_position == 1:
                    long_trades += 1
                else:
                    short_trades += 1

        else:
            current_pnl += float(
                pnl[i]
            )
            current_hold += 1

            if pos == 0:
                exits += 1

                trade_pnls.append(
                    current_pnl
                )

                trade_holds.append(
                    current_hold
                )

                if current_pnl > 0.0:
                    winning_trades += 1

                else:
                    losing_trades += 1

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
            winning_trades += 1

        else:
            losing_trades += 1

    completed_trades = len(
        trade_pnls
    )

    if completed_trades > 0:
        avg_trade_pnl = float(
            np.mean(trade_pnls)
        )

        median_trade_pnl = float(
            np.median(trade_pnls)
        )

        avg_hold = float(
            np.mean(trade_holds)
        )

        median_hold = float(
            np.median(trade_holds)
        )

    else:
        avg_trade_pnl = 0.0
        median_trade_pnl = 0.0
        avg_hold = 0.0
        median_hold = 0.0

    if winning_trades + losing_trades > 0:
        win_rate = (
            winning_trades
            / (
                winning_trades
                + losing_trades
            )
        )
    else:
        win_rate = 0.0

    return {
        "total_pnl": float(
            np.sum(pnl)
        ),
        "mean_pnl": float(
            np.mean(pnl)
        ),
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "trade_count": completed_trades,
        "entries": entries,
        "exits": exits,
        "long_trades": long_trades,
        "short_trades": short_trades,
        "winning_trades": winning_trades,
        "losing_trades": losing_trades,
        "win_rate": float(
            win_rate
        ),
        "avg_trade_pnl": avg_trade_pnl,
        "median_trade_pnl": median_trade_pnl,
        "avg_hold": avg_hold,
        "median_hold": median_hold,
        "max_hold": (
            int(max(trade_holds))
            if trade_holds
            else 0
        ),
        "long_bars": int(
            np.sum(position == 1)
        ),
        "short_bars": int(
            np.sum(position == -1)
        ),
        "flat_bars": int(
            np.sum(position == 0)
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Testing-only entry-threshold "
            "sensitivity analysis."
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

    print()
    print(
        "Loading frozen training OU "
        "calibration ..."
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

    print(
        f"a      = {a:.12f}"
    )

    print(
        f"b      = {b:.12f}"
    )

    print()
    print(
        "Loading frozen validation "
        "configuration ..."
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

    frozen_entry = float(
        selected["entry"]
    )

    exit_threshold = float(
        selected["exit"]
    )

    print(
        f"k      = {k}"
    )

    print(
        f"lambda = {lam}"
    )

    print(
        f"Frozen entry = "
        f"{frozen_entry}"
    )

    print(
        f"exit   = {exit_threshold}"
    )

    print()
    print(
        "=" * 70
    )
    print(
        "FROZEN OUT-OF-SAMPLE "
        "THRESHOLD SENSITIVITY"
    )
    print(
        "=" * 70
    )

    print()
    print(
        "Generating testing z-score ..."
    )

    z = generate_zscore(
        basis,
        a,
        b,
        k,
        lam,
    )

    results = []

    for entry in ENTRY_THRESHOLDS:
        print(
            f"Testing entry = "
            f"{entry:.2f}"
        )

        signals = generate_signal(
            z,
            entry,
            exit_threshold,
        )

        metrics = calculate_trade_metrics(
            basis,
            signals,
        )

        result = {
            "entry": entry,
            "exit": exit_threshold,
            "k": k,
            "lambda": lam,
            "metrics": metrics,
        }

        results.append(
            result
        )

    print()
    print(
        "=" * 100
    )
    print(
        "TESTING THRESHOLD SENSITIVITY"
    )
    print(
        "=" * 100
    )

    print()
    print(
        f"{'Entry':>8} "
        f"{'PnL':>14} "
        f"{'Sharpe':>14} "
        f"{'Trades':>10} "
        f"{'Win %':>10} "
        f"{'Avg Hold':>10} "
        f"{'Max DD':>14}"
    )

    print(
        "-" * 100
    )

    for result in results:
        metrics = result[
            "metrics"
        ]

        marker = (
            " <-- FROZEN"
            if np.isclose(
                result["entry"],
                frozen_entry,
            )
            else ""
        )

        print(
            f"{result['entry']:>8.2f} "
            f"{metrics['total_pnl']:>14.8f} "
            f"{metrics['sharpe']:>14.4f} "
            f"{metrics['trade_count']:>10} "
            f"{metrics['win_rate'] * 100:>9.2f}% "
            f"{metrics['avg_hold']:>10.2f} "
            f"{metrics['max_drawdown']:>14.8f}"
            f"{marker}"
        )

    frozen_result = None

    for result in results:
        if np.isclose(
            result["entry"],
            frozen_entry,
        ):
            frozen_result = result
            break

    print()
    print(
        "=" * 70
    )
    print(
        "FROZEN CONFIGURATION"
    )
    print(
        "=" * 70
    )

    if frozen_result is not None:
        metrics = frozen_result[
            "metrics"
        ]

        print(
            f"Entry         = "
            f"{frozen_result['entry']}"
        )

        print(
            f"Total PnL     = "
            f"{metrics['total_pnl']:.10f}"
        )

        print(
            f"Sharpe        = "
            f"{metrics['sharpe']:.6f}"
        )

        print(
            f"Trades        = "
            f"{metrics['trade_count']}"
        )

        print(
            f"Win rate      = "
            f"{metrics['win_rate'] * 100:.4f}%"
        )

        print(
            f"Avg trade PnL = "
            f"{metrics['avg_trade_pnl']:.10f}"
        )

        print(
            f"Avg hold      = "
            f"{metrics['avg_hold']:.2f} bars"
        )

    print()
    print(
        "No parameter selection was "
        "performed on testing data."
    )

    output = {
        "split": "testing",
        "asset_pair": [
            "BTC_SPOT",
            "BTC_FUTURES",
        ],
        "frozen_training_ou": {
            "a": a,
            "b": b,
        },
        "frozen_validation_parameters": {
            "k": k,
            "lambda": lam,
            "entry": frozen_entry,
            "exit": exit_threshold,
        },
        "thresholds_tested": (
            ENTRY_THRESHOLDS
        ),
        "results": results,
        "note": (
            "Testing data used only for "
            "sensitivity analysis. No "
            "parameter selection performed."
        ),
    }

    out_path = (
        args.outdir
        / "threshold_sensitivity.json"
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