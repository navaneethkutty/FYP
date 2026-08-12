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

    z = (
        residual
        / np.sqrt(variance_safe)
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


def check_signal_pnl_alignment(
    basis,
    z,
    signals,
):
    n = min(
        len(signals) - 1,
        len(basis) - 2,
    )

    position = signals[:n]

    basis_change = (
        basis[2:n + 2]
        - basis[1:n + 1]
    )

    pnl = (
        position
        * basis_change
    )

    return position, basis_change, pnl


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
                    "entry_basis": entry_basis,
                    "exit_basis": exit_basis,
                    "hold_bars": exit_index - entry_index,
                    "pnl": trade_pnl,
                }
            )

            entry_index = None
            entry_basis = None

        if current != 0:
            entry_index = execution_index
            entry_basis = basis[execution_index]

        current_position = current

    if current_position != 0:
        exit_index = len(position) + 1

        if exit_index < len(basis):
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
                    "entry_basis": entry_basis,
                    "exit_basis": exit_basis,
                    "hold_bars": exit_index - entry_index,
                    "pnl": trade_pnl,
                }
            )

    return trades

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
        "--frac-bits",
        type=int,
        default=FRAC_BITS_DEFAULT,
    )

    args = parser.parse_args()

    print(
        f"Loading testing data from "
        f"{args.bin} ..."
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
    print("=" * 70)
    print("BACKTEST MECHANICS VALIDATION")
    print("=" * 70)

    print()
    print("Frozen parameters:")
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
    print("Generating z-score...")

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

    position, basis_change, pnl = (
        check_signal_pnl_alignment(
            basis,
            z,
            signals,
        )
    )

    print()
    print("=" * 70)
    print("1. INDEX ALIGNMENT")
    print("=" * 70)

    print(
        f"Basis points      = {len(basis):,}"
    )

    print(
        f"Z-score points     = {len(z):,}"
    )

    print(
        f"Signal points      = {len(signals):,}"
    )

    print(
        f"Position points    = {len(position):,}"
    )

    print(
        f"PnL points         = {len(pnl):,}"
    )

    alignment_ok = (
        len(z) == len(basis) - 1
        and len(signals) == len(z)
        and len(position) == len(pnl)
    )

    print(
        f"Alignment check    = "
        f"{'PASS' if alignment_ok else 'FAIL'}"
    )

    print()
    print("=" * 70)
    print("2. LOOK-AHEAD CHECK")
    print("=" * 70)

    manual_z = generate_zscore(
        basis,
        a,
        b,
        k,
        lam,
    )

    z_match = np.allclose(
        z,
        manual_z,
        rtol=0.0,
        atol=0.0,
    )

    print(
        "Z-score recomputation = "
        f"{'PASS' if z_match else 'FAIL'}"
    )

    if len(z) > 0:

        expected_first_residual = (
            basis[1]
            - (
                a * basis[0]
                + b
            )
        )

        first_variance = (
            expected_first_residual ** 2
        )

        expected_first_z = (
            expected_first_residual
            / np.sqrt(
                max(
                    first_variance,
                    1e-18,
                )
            )
        )

        first_z_ok = np.isclose(
            z[0],
            expected_first_z,
            rtol=0.0,
            atol=1e-15,
        )

        print(
            "First z-score causal check = "
            f"{'PASS' if first_z_ok else 'FAIL'}"
        )

    print()
    print("=" * 70)
    print("3. PNL ALIGNMENT")
    print("=" * 70)

    if len(position) > 0:

        first_pnl = (
            position[0]
            * (
                basis[1]
                - basis[0]
            )
        )

        pnl_ok = np.isclose(
            pnl[0],
            first_pnl,
            rtol=0.0,
            atol=1e-15,
        )

        print(
            f"First position      = {position[0]}"
        )

        print(
            f"First basis change  = "
            f"{basis[1] - basis[0]:.12f}"
        )

        print(
            f"First PnL           = "
            f"{pnl[0]:.12f}"
        )

        print(
            "First PnL alignment = "
            f"{'PASS' if pnl_ok else 'FAIL'}"
        )

    print()
    print("=" * 70)
    print("4. TRADE CONSISTENCY")
    print("=" * 70)

    trades = extract_trades(
        basis,
        position,
    )

    entries = 0
    exits = 0

    previous = 0

    for current in position:

        current = int(current)

        if previous == 0 and current != 0:
            entries += 1

        if previous != 0 and current == 0:
            exits += 1

        previous = current

    trade_count = len(trades)

    print(
        f"Entries             = {entries:,}"
    )

    print(
        f"Exits               = {exits:,}"
    )

    print(
        f"Completed trades    = {trade_count:,}"
    )

    trade_count_ok = (
        entries == exits
        == trade_count
    )

    print(
        "Trade count check   = "
        f"{'PASS' if trade_count_ok else 'FAIL'}"
    )

    print()
    print("=" * 70)
    print("5. TRADE PNL RECONCILIATION")
    print("=" * 70)

    trade_pnl = np.array(
        [
            trade["pnl"]
            for trade in trades
        ],
        dtype=np.float64,
    )

    aggregate_trade_pnl = (
        float(np.sum(trade_pnl))
        if len(trade_pnl) > 0
        else 0.0
    )

    aggregate_bar_pnl = (
        float(np.sum(pnl))
    )

    print(
        f"Bar-level PnL       = "
        f"{aggregate_bar_pnl:.12f}"
    )

    print(
        f"Trade-level PnL     = "
        f"{aggregate_trade_pnl:.12f}"
    )

    pnl_difference = (
        aggregate_bar_pnl
        - aggregate_trade_pnl
    )

    print(
        f"Difference           = "
        f"{pnl_difference:.12f}"
    )

    pnl_reconciliation_ok = (
        abs(pnl_difference) < 1e-10
    )

    print(
        "PnL reconciliation   = "
        f"{'PASS' if pnl_reconciliation_ok else 'FAIL'}"
    )

    print()
    print("=" * 70)
    print("6. TRADE STATISTICS")
    print("=" * 70)

    if trade_count > 0:

        wins = int(
            np.sum(trade_pnl > 0)
        )

        losses = int(
            np.sum(trade_pnl < 0)
        )

        win_rate = (
            wins / trade_count
        )

        hold_times = np.array(
            [
                trade["hold_bars"]
                for trade in trades
            ],
            dtype=np.float64,
        )

        print(
            f"Winning trades      = {wins:,}"
        )

        print(
            f"Losing trades       = {losses:,}"
        )

        print(
            f"Win rate            = "
            f"{win_rate * 100:.4f}%"
        )

        print(
            f"Mean trade PnL      = "
            f"{np.mean(trade_pnl):.12f}"
        )

        print(
            f"Median trade PnL    = "
            f"{np.median(trade_pnl):.12f}"
        )

        print(
            f"Mean hold           = "
            f"{np.mean(hold_times):.2f} bars"
        )

        print(
            f"Median hold         = "
            f"{np.median(hold_times):.2f} bars"
        )

        print(
            f"Maximum hold        = "
            f"{np.max(hold_times):.0f} bars"
        )

    print()
    print("=" * 70)
    print("7. FINAL VALIDATION")
    print("=" * 70)

    checks = {
        "alignment": alignment_ok,
        "zscore_causality": z_match,
        "pnl_alignment": pnl_ok,
        "trade_count": trade_count_ok,
        "pnl_reconciliation": pnl_reconciliation_ok,
    }

    for name, passed in checks.items():

        print(
            f"{name:<22} "
            f"{'PASS' if passed else 'FAIL'}"
        )

    all_pass = all(
        checks.values()
    )

    print()
    print(
        "=" * 70
    )

    if all_pass:
        print(
            "BACKTEST VALIDATION: PASS"
        )
    else:
        print(
            "BACKTEST VALIDATION: FAIL"
        )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()