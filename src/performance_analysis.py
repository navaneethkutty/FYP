import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate_ou import load_log_prices
from fixed_point import FRAC_BITS_DEFAULT


BARS_PER_DAY = 1440
ANNUAL_MINUTES = 365 * 24 * 60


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


def generate_zscore(basis, a, b, k, lam):
    predicted = (
        a * basis[:-1]
        + b
    )

    residual = (
        basis[1:]
        - predicted
    )

    variance = clipped_ewma(
        residual,
        k,
        lam,
    )

    variance_safe = np.maximum(
        variance,
        1e-18,
    )

    z = residual / np.sqrt(variance_safe)

    return np.clip(
        z,
        -8.0,
        8.0,
    )


def generate_signal(z, entry, exit_threshold):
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


def build_pnl(basis, signals):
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

    return position, pnl


def extract_trades(basis, position):
    trades = []

    current_position = 0
    entry_index = None
    entry_basis = None

    for i, current in enumerate(position):
        current = int(current)

        if current == current_position:
            continue

        execution_index = i + 1

        if current_position != 0:
            exit_index = execution_index

            if exit_index >= len(basis):
                break

            exit_basis = basis[exit_index]

            if current_position == 1:
                trade_pnl = exit_basis - entry_basis
            else:
                trade_pnl = entry_basis - exit_basis

            trades.append(
                {
                    "direction": (
                        "LONG"
                        if current_position == 1
                        else "SHORT"
                    ),
                    "entry_index": entry_index,
                    "exit_index": exit_index,
                    "hold_bars": exit_index - entry_index,
                    "pnl": float(trade_pnl),
                }
            )

        if current != 0:
            entry_index = execution_index

            if entry_index >= len(basis):
                break

            entry_basis = basis[entry_index]

        current_position = current

    return trades


def max_drawdown(pnl):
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

    if len(drawdown) == 0:
        return 0.0

    return float(np.max(drawdown))


def raw_minute_sharpe(pnl):
    if len(pnl) < 2:
        return 0.0

    std = float(np.std(pnl, ddof=1))

    if std <= 0.0:
        return 0.0

    return float(
        np.mean(pnl)
        / std
        * np.sqrt(ANNUAL_MINUTES)
    )


def daily_sharpe(pnl, start_date):
    timestamps = pd.date_range(
        start=start_date,
        periods=len(pnl),
        freq="min",
        tz="UTC",
    )

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "pnl": pnl,
        }
    )

    daily = frame.groupby(
        frame["timestamp"].dt.date
    )["pnl"].sum()

    if len(daily) < 2:
        return 0.0, daily

    std = float(
        daily.std(ddof=1)
    )

    if std <= 0.0:
        return 0.0, daily

    sharpe = float(
        daily.mean()
        / std
        * np.sqrt(365.0)
    )

    return sharpe, daily


def autocorrelations(pnl, max_lag):
    if len(pnl) < 3:
        return {}

    series = pd.Series(pnl)

    result = {}

    max_lag = min(
        max_lag,
        len(pnl) - 2,
    )

    for lag in range(1, max_lag + 1):
        result[lag] = float(
            series.autocorr(lag=lag)
        )

    return result


def lo_adjusted_sharpe(
    raw_sharpe,
    autocorr,
    q,
):
    if q <= 0:
        return raw_sharpe, 1.0

    q = min(
        q,
        len(autocorr),
    )

    if q == 0:
        return raw_sharpe, 1.0

    variance_factor = 1.0

    for k in range(1, q + 1):
        rho = autocorr.get(
            k,
            0.0,
        )

        weight = (
            1.0
            - k / (q + 1.0)
        )

        variance_factor += (
            2.0
            * weight
            * rho
        )

    variance_factor = max(
        variance_factor,
        1e-12,
    )

    eta = float(
        np.sqrt(variance_factor)
    )

    adjusted = float(
        raw_sharpe / eta
    )

    return adjusted, eta


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Post-test HFT performance analysis."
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
        "--start-date",
        default="2025-11-01",
        help=(
            "UTC start timestamp of the testing split."
        ),
    )

    parser.add_argument(
        "--max-lag",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--q",
        type=int,
        default=30,
        help=(
            "Lo autocorrelation truncation lag."
        ),
    )

    parser.add_argument(
        "--frac-bits",
        type=int,
        default=FRAC_BITS_DEFAULT,
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "../data/testing/processed/"
            "performance_analysis.json"
        ),
    )

    args = parser.parse_args()

    print(
        f"Loading testing data from {args.bin} ..."
    )

    basis, n = load_basis(
        args.bin,
        args.frac_bits,
    )

    print(
        f"Loaded {n:,} BTC Spot/Futures bars."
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

    with open(
        args.validation_config,
        "r",
    ) as f:
        validation_data = json.load(f)

    selected = validation_data[
        "selected_parameters"
    ]

    k = float(selected["k"])
    lam = float(selected["lambda"])
    entry = float(selected["entry"])
    exit_threshold = float(selected["exit"])

    print()
    print("Frozen parameters:")
    print(f"a      = {a:.12f}")
    print(f"b      = {b:.12f}")
    print(f"k      = {k}")
    print(f"lambda = {lam}")
    print(f"entry  = {entry}")
    print(f"exit   = {exit_threshold}")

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

    position, pnl = build_pnl(
        basis,
        signals,
    )

    trades = extract_trades(
        basis,
        position,
    )

    trade_pnl = np.array(
        [
            trade["pnl"]
            for trade in trades
        ],
        dtype=np.float64,
    )

    hold_times = np.array(
        [
            trade["hold_bars"]
            for trade in trades
        ],
        dtype=np.float64,
    )

    raw_sharpe = raw_minute_sharpe(
        pnl
    )

    daily_sr, daily_pnl = daily_sharpe(
        pnl,
        args.start_date,
    )

    autocorr = autocorrelations(
        pnl,
        args.max_lag,
    )

    lo_sr, eta = lo_adjusted_sharpe(
        raw_sharpe,
        autocorr,
        args.q,
    )

    total_pnl = float(
        np.sum(pnl)
    )

    mean_bar_pnl = float(
        np.mean(pnl)
    )

    std_bar_pnl = float(
        np.std(
            pnl,
            ddof=1,
        )
    )

    wins = int(
        np.sum(trade_pnl > 0)
    )

    losses = int(
        np.sum(trade_pnl < 0)
    )

    win_rate = (
        wins / len(trades)
        if trades
        else 0.0
    )

    result = {
        "split": "testing",
        "asset_pair": [
            "BTC_SPOT",
            "BTC_FUTURES",
        ],
        "zero_cost_research": True,
        "frozen_parameters": {
            "a": a,
            "b": b,
            "k": k,
            "lambda": lam,
            "entry": entry,
            "exit": exit_threshold,
        },
        "sample": {
            "start_date_utc": args.start_date,
            "bars": int(len(pnl)),
            "minutes_per_bar": 1,
            "days": int(len(daily_pnl)),
        },
        "performance": {
            "total_pnl": total_pnl,
            "mean_pnl_per_bar": mean_bar_pnl,
            "std_pnl_per_bar": std_bar_pnl,
            "max_drawdown": max_drawdown(pnl),
            "raw_minute_sharpe": raw_sharpe,
            "daily_aggregated_sharpe": daily_sr,
            "lo_adjusted_sharpe": lo_sr,
            "lo_eta": eta,
        },
        "trades": {
            "count": len(trades),
            "winning": wins,
            "losing": losses,
            "win_rate": win_rate,
            "mean_pnl": (
                float(np.mean(trade_pnl))
                if len(trade_pnl)
                else 0.0
            ),
            "median_pnl": (
                float(np.median(trade_pnl))
                if len(trade_pnl)
                else 0.0
            ),
            "mean_hold_bars": (
                float(np.mean(hold_times))
                if len(hold_times)
                else 0.0
            ),
            "median_hold_bars": (
                float(np.median(hold_times))
                if len(hold_times)
                else 0.0
            ),
            "max_hold_bars": (
                int(np.max(hold_times))
                if len(hold_times)
                else 0
            ),
        },
        "autocorrelation": {
            str(k): v
            for k, v in autocorr.items()
        },
        "daily_pnl": [
            {
                "date": str(date),
                "pnl": float(value),
            }
            for date, value in daily_pnl.items()
        ],
    }

    args.out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.out.write_text(
        json.dumps(
            result,
            indent=2,
        )
    )

    print()
    print("=" * 70)
    print("HFT PERFORMANCE ANALYSIS")
    print("=" * 70)

    print()
    print("PERFORMANCE")
    print(
        f"Total PnL                 = "
        f"{total_pnl:.10f}"
    )
    print(
        f"Mean PnL/bar              = "
        f"{mean_bar_pnl:.10f}"
    )
    print(
        f"Max drawdown              = "
        f"{max_drawdown(pnl):.10f}"
    )

    print()
    print("SHARPE COMPARISON")
    print(
        f"1-minute annualized       = "
        f"{raw_sharpe:.6f}"
    )
    print(
        f"Daily aggregated         = "
        f"{daily_sr:.6f}"
    )
    print(
        f"Lo-adjusted ({args.q} lags)       = "
        f"{lo_sr:.6f}"
    )
    print(
        f"Lo eta                   = "
        f"{eta:.6f}"
    )

    print()
    print("TRADE STATISTICS")
    print(
        f"Trades                   = "
        f"{len(trades):,}"
    )
    print(
        f"Winning trades           = "
        f"{wins:,}"
    )
    print(
        f"Losing trades            = "
        f"{losses:,}"
    )
    print(
        f"Win rate                 = "
        f"{win_rate * 100:.4f}%"
    )

    if len(trades):
        print(
            f"Mean trade PnL           = "
            f"{np.mean(trade_pnl):.10f}"
        )
        print(
            f"Median trade PnL         = "
            f"{np.median(trade_pnl):.10f}"
        )
        print(
            f"Mean hold                = "
            f"{np.mean(hold_times):.2f} bars"
        )
        print(
            f"Median hold              = "
            f"{np.median(hold_times):.2f} bars"
        )
        print(
            f"Maximum hold             = "
            f"{np.max(hold_times):.0f} bars"
        )

    print()
    print("AUTOCORRELATION")

    for lag, rho in autocorr.items():
        print(
            f"rho[{lag:2d}] = {rho:+.8f}"
        )

    print()
    print(
        f"Wrote {args.out}"
    )


if __name__ == "__main__":
    main()