import argparse
import json
from pathlib import Path

import numpy as np

from calibrate_ou import load_log_prices
from fixed_point import FRAC_BITS_DEFAULT


def load_basis(bin_path, frac_bits):
    spot, futures, n = load_log_prices(
        bin_path,
        frac_bits,
    )

    basis = futures - spot

    return basis, n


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
    basis,
    a,
    b,
    k,
    lam,
):
    pred = (
        a * basis[:-1]
        + b
    )

    residual = (
        basis[1:]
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

    z = (
        residual
        / np.sqrt(V_safe)
    )

    z = np.clip(
        z,
        -8.0,
        8.0,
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


def backtest_strategy(
    basis,
    signals,
    fee_rate=0.0004,
    slippage_rate=0.0001,
):
    if len(basis) < 3 or len(signals) < 2:
        raise ValueError(
            "Not enough data for backtest."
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

    pnl = position * basis_change

    cumulative_pnl = np.cumsum(pnl)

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
    completed_trades = 0

    long_trades = 0
    short_trades = 0

    winning_trades = 0
    losing_trades = 0

    trade_pnls = []
    holding_periods = []

    current_position = 0
    current_pnl = 0.0
    current_holding = 0

    for i in range(len(position)):

        new_position = int(position[i])

        if current_position == 0:

            if new_position != 0:
                entries += 1
                current_position = new_position
                current_pnl = float(pnl[i])
                current_holding = 1

        elif new_position == current_position:

            current_pnl += float(pnl[i])
            current_holding += 1

        elif new_position == 0:

            exits += 1

            current_pnl += float(pnl[i])
            current_holding += 1

            completed_trades += 1

            trade_pnls.append(
                current_pnl
            )

            holding_periods.append(
                current_holding
            )

            if current_position == 1:
                long_trades += 1
            else:
                short_trades += 1

            if current_pnl > 0.0:
                winning_trades += 1
            elif current_pnl < 0.0:
                losing_trades += 1

            current_position = 0
            current_pnl = 0.0
            current_holding = 0

        else:

            exits += 1
            entries += 1

            current_pnl += float(pnl[i])
            current_holding += 1

            completed_trades += 1

            trade_pnls.append(
                current_pnl
            )

            holding_periods.append(
                current_holding
            )

            if current_position == 1:
                long_trades += 1
            else:
                short_trades += 1

            if current_pnl > 0.0:
                winning_trades += 1
            elif current_pnl < 0.0:
                losing_trades += 1

            current_position = new_position
            current_pnl = 0.0
            current_holding = 1

    trade_pnls = np.asarray(
        trade_pnls,
        dtype=np.float64,
    )

    holding_periods = np.asarray(
        holding_periods,
        dtype=np.int64,
    )

    if completed_trades > 0:

        win_rate = (
            winning_trades
            / completed_trades
        )

        average_trade_pnl = float(
            np.mean(trade_pnls)
        )

        median_trade_pnl = float(
            np.median(trade_pnls)
        )

        average_holding = float(
            np.mean(holding_periods)
        )

        median_holding = float(
            np.median(holding_periods)
        )

        max_holding = int(
            np.max(holding_periods)
        )

    else:

        win_rate = 0.0
        average_trade_pnl = 0.0
        median_trade_pnl = 0.0
        average_holding = 0.0
        median_holding = 0.0
        max_holding = 0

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
        "win_rate": float(win_rate),
        "average_trade_pnl": average_trade_pnl,
        "median_trade_pnl": median_trade_pnl,
        "average_holding_bars": average_holding,
        "median_holding_bars": median_holding,
        "max_holding_bars": max_holding,
        "bars": len(pnl),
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
    parser = argparse.ArgumentParser()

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
        required=True,
        type=Path,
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
        f"Loading testing data from {args.bin} ..."
    )

    basis, n = load_basis(
        args.bin,
        args.frac_bits,
    )

    print(
        f"Loaded {n:,} valid BTC Spot/Futures bars."
    )

    print()
    print(
        "Loading frozen training OU calibration ..."
    )

    with open(
        args.training_ou,
        "r",
    ) as f:
        ou_data = json.load(f)

    a = float(
        ou_data["ou_parameters"]["a"]
    )

    b = float(
        ou_data["ou_parameters"]["b"]
    )

    print(
        f"Training a = {a:.12f}"
    )

    print(
        f"Training b = {b:.12f}"
    )

    print()
    print(
        "Loading frozen validation configuration ..."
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
        "=" * 70
    )
    print(
        "FROZEN OUT-OF-SAMPLE TEST"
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

    signals = generate_signal(
        z,
        entry,
        exit_threshold,
    )

    metrics = backtest_strategy(
        basis,
        signals,
    )

    print()
    print(
        "=" * 70
    )
    print(
        "TESTING RESULTS"
    )
    print(
        "=" * 70
    )

    print(
        f"Total PnL     = "
        f"{metrics['total_pnl']:.10f}"
    )

    print(
        f"Mean PnL      = "
        f"{metrics['mean_pnl']:.10f}"
    )

    print(
        f"Sharpe        = "
        f"{metrics['sharpe']:.6f}"
    )

    print(
        f"Max drawdown  = "
        f"{metrics['max_drawdown']:.10f}"
    )

    print(
        f"Trade count   = "
        f"{metrics['trade_count']}"
    )
    print(
        f"Entries       = "
        f"{metrics['entries']}"
    )

    print(
        f"Exits         = "
        f"{metrics['exits']}"
    )

    print(
        f"Long trades   = "
        f"{metrics['long_trades']}"
    )

    print(
        f"Short trades  = "
        f"{metrics['short_trades']}"
    )

    print(
        f"Winning trades= "
        f"{metrics['winning_trades']}"
    )

    print(
        f"Losing trades = "
        f"{metrics['losing_trades']}"
    )

    print(
        f"Win rate      = "
        f"{metrics['win_rate']:.4%}"
    )

    print(
        f"Avg trade PnL = "
        f"{metrics['average_trade_pnl']:.10f}"
    )

    print(
        f"Median trade = "
        f"{metrics['median_trade_pnl']:.10f}"
    )

    print(
        f"Avg hold      = "
        f"{metrics['average_holding_bars']:.2f} bars"
    )

    print(
        f"Median hold   = "
        f"{metrics['median_holding_bars']:.2f} bars"
    )

    print(
        f"Max hold      = "
        f"{metrics['max_holding_bars']} bars"
    )

    print(
        f"Long bars     = "
        f"{metrics['long_bars']}"
    )

    print(
        f"Short bars    = "
        f"{metrics['short_bars']}"
    )

    print(
        f"Flat bars     = "
        f"{metrics['flat_bars']}"
    )

    print()
    print(
        f"Z mean        = "
        f"{np.mean(z):.10f}"
    )

    print(
        f"Z std         = "
        f"{np.std(z):.10f}"
    )

    print(
        f"Z min         = "
        f"{np.min(z):.10f}"
    )

    print(
        f"Z max         = "
        f"{np.max(z):.10f}"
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
            "entry": entry,
            "exit": exit_threshold,
        },
        "metrics": metrics,
        "zscore": {
            "mean": float(np.mean(z)),
            "std": float(np.std(z)),
            "min": float(np.min(z)),
            "max": float(np.max(z)),
        },
    }

    out_path = (
        args.outdir
        / "testing_result.json"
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