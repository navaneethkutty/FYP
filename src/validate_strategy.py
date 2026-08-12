import argparse
import json
from pathlib import Path

import numpy as np

from fixed_point import dequantize, FRAC_BITS_DEFAULT


_KLINE_DTYPE = np.dtype(
    {
        "names": ["flags", "spot_q", "futures_q"],
        "formats": ["u1", "<i4", "<i4"],
        "offsets": [0, 1, 5],
        "itemsize": 9,
    }
)


K_GRID = [2.0, 2.5, 3.0, 3.5, 4.0]
LAMBDA_GRID = [
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.88,
    0.90,
    0.92,
    0.94,
    0.95,
    0.96,
    0.97,
    0.98,
    0.99,
]
ENTRY_GRID = [1.5, 2.0, 2.5, 3.0]
EXIT_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def load_log_prices(bin_path, frac_bits):
    records = np.fromfile(
        bin_path,
        dtype=_KLINE_DTYPE,
    )

    if records.size == 0:
        raise SystemExit(
            f"{bin_path} is empty or invalid."
        )

    flags = records["flags"]

    spot_valid = (flags & 0b01).astype(bool)
    futures_valid = (flags & 0b10).astype(bool)

    valid = spot_valid & futures_valid

    spot_log = dequantize(
        records["spot_q"][valid],
        frac_bits,
    )

    futures_log = dequantize(
        records["futures_q"][valid],
        frac_bits,
    )

    return (
        spot_log,
        futures_log,
        int(valid.sum()),
    )


def build_basis_spread(spot_log, futures_log):
    if len(spot_log) != len(futures_log):
        raise ValueError(
            "Spot and futures arrays must have equal length."
        )

    return futures_log - spot_log


def load_training_ou(path):
    with open(path, "r") as f:
        calibration = json.load(f)

    ou = calibration["ou_parameters"]

    a = float(ou["a"])
    b = float(ou["b"])

    return a, b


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

    z = (
        residual
        / np.sqrt(V_safe)
    )

    z = np.clip(
        z,
        -8.0,
        8.0,
    )

    return z, residual, V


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


def backtest_strategy(spread, signals):
    if len(spread) < 3 or len(signals) < 2:
        return {
            "total_pnl": 0.0,
            "mean_pnl": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "trade_count": 0,
        }

    position = signals[:-1]

    spread_change = (
        spread[2:]
        - spread[1:-1]
    )

    n = min(
        len(position),
        len(spread_change),
    )

    position = position[:n]
    spread_change = spread_change[:n]

    pnl = position * spread_change

    cumulative_pnl = np.cumsum(pnl)

    running_max = np.maximum.accumulate(
        np.concatenate(([0.0], cumulative_pnl))
    )

    drawdown = (
        running_max[1:] - cumulative_pnl
    )

    max_drawdown = float(
        np.max(drawdown)
    )

    pnl_std = (
        float(np.std(pnl, ddof=1))
        if len(pnl) > 1
        else 0.0
    )

    sharpe = (
        float(np.mean(pnl) / pnl_std * np.sqrt(525600.0))
        if pnl_std > 0.0
        else 0.0
    )

    trade_count = int(
        np.sum(
            np.abs(
                np.diff(
                    np.concatenate(([0], position))
                )
            ) > 0
        )
    )

    return {
        "total_pnl": float(np.sum(pnl)),
        "mean_pnl": float(np.mean(pnl)),
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "trade_count": trade_count,
    }

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bin",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--outdir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--train-calibration",
        type=Path,
        default=Path(
            r"..\data\training\processed\ou_calibration.json"
        ),
        help=(
            "Training OU calibration JSON."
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
        f"Loading validation data "
        f"from {args.bin} ..."
    )

    spot_log, futures_log, n = load_log_prices(
        args.bin,
        args.frac_bits,
    )

    print(
        f"Loaded {n:,} valid "
        f"BTC Spot/Futures bars."
    )

    print()
    print(
        "Building BTC Spot/Futures basis ..."
    )

    spread = build_basis_spread(
        spot_log,
        futures_log,
    )

    print(
        f"Spread points: {len(spread):,}"
    )

    print(
        f"Basis mean = "
        f"{np.mean(spread):.10f}"
    )

    print(
        f"Basis std  = "
        f"{np.std(spread):.10f}"
    )

    print()

    print(
        f"Loading frozen training OU "
        f"calibration from "
        f"{args.train_calibration} ..."
    )

    a, b = load_training_ou(
        args.train_calibration
    )

    print(
        f"Training a = {a:.12f}"
    )

    print(
        f"Training b = {b:.12f}"
    )

    print()
    print(
        "OU parameters are FROZEN from "
        "training."
    )

    results = []

    for k in K_GRID:

        for lam in LAMBDA_GRID:

            print(
                f"Testing k={k:.2f}, "
                f"lambda={lam:.2f}"
            )

            z, residual, V = generate_zscore(
                spread,
                a,
                b,
                k,
                lam,
            )

            for entry in ENTRY_GRID:

                for exit_threshold in EXIT_GRID:

                    if exit_threshold >= entry:
                        continue

                    signals = generate_signal(
                        z,
                        entry,
                        exit_threshold,
                    )

                    metrics = backtest_strategy(
                        spread,
                        signals,
                    )

                    results.append(
                        {
                            "k": k,
                            "lambda": lam,
                            "entry": entry,
                            "exit": exit_threshold,
                            **metrics,
                        }
                    )

    valid_results = [
        r
        for r in results
        if r["trade_count"] > 0
        and np.isfinite(
            r["sharpe"]
        )
    ]

    if not valid_results:
        raise SystemExit(
            "No valid parameter combination "
            "produced any trades."
        )

    best = max(
        valid_results,
        key=lambda r: (
            r["sharpe"],
            r["total_pnl"],
            -r["max_drawdown"],
        ),
    )

    print()
    print(
        "=" * 70
    )
    print(
        "BEST VALIDATION CONFIGURATION"
    )
    print(
        "=" * 70
    )

    print(
        f"k             = "
        f"{best['k']}"
    )

    print(
        f"lambda        = "
        f"{best['lambda']}"
    )

    print(
        f"entry         = "
        f"{best['entry']}"
    )

    print(
        f"exit          = "
        f"{best['exit']}"
    )

    print(
        f"total PnL     = "
        f"{best['total_pnl']:.10f}"
    )

    print(
        f"Sharpe        = "
        f"{best['sharpe']:.6f}"
    )

    print(
        f"max drawdown  = "
        f"{best['max_drawdown']:.10f}"
    )

    print(
        f"trade count   = "
        f"{best['trade_count']}"
    )

    output = {
        "split": "validation",
        "asset_pair": [
            "BTC_SPOT",
            "BTC_FUTURES",
        ],
        "spread": (
            "log(BTC_Futures) - "
            "log(BTC_Spot)"
        ),
        "hedge_ratio": 1.0,
        "hedge_ratio_estimated": False,
        "training_calibration": str(
            args.train_calibration
        ),
        "frozen_ou": {
            "a": a,
            "b": b,
        },
        "selected_parameters": {
            "k": best["k"],
            "lambda": best["lambda"],
            "entry": best["entry"],
            "exit": best["exit"],
        },
        "selected_metrics": {
            "total_pnl": best["total_pnl"],
            "mean_pnl": best["mean_pnl"],
            "sharpe": best["sharpe"],
            "max_drawdown": best["max_drawdown"],
            "trade_count": best["trade_count"],
        },
        "k_grid": K_GRID,
        "lambda_grid": LAMBDA_GRID,
        "entry_grid": ENTRY_GRID,
        "exit_grid": EXIT_GRID,
        "results": results,
    }

    out_path = (
        args.outdir
        / "validation_sweep.json"
    )

    out_path.write_text(
        json.dumps(
            output,
            indent=2,
        )
    )

    print(
        f"Wrote {out_path}"
    )


if __name__ == "__main__":
    main()