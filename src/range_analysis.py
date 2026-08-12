import argparse
import json
from pathlib import Path

import numpy as np

from calibrate_ou import load_log_prices
from fixed_point import FRAC_BITS_DEFAULT


A = 0.9073682170440448
B = -3.1820891854910185e-05
K = 2.0
LAMBDA = 0.99

ENTRY = 1.5
EXIT = 0.0

Z_CLIP = 8.0
VAR_EPS = 1e-18

PERCENTILES = [
    0.01,
    0.1,
    1.0,
    5.0,
    25.0,
    50.0,
    75.0,
    95.0,
    99.0,
    99.9,
    99.99,
]


def load_basis(bin_path, frac_bits):
    spot, futures, n = load_log_prices(
        bin_path,
        frac_bits,
    )

    basis = futures - spot

    return basis, n


def clipped_ewma(residual):
    variance = np.zeros(
        len(residual),
        dtype=np.float64,
    )

    if len(residual) == 0:
        return variance

    variance[0] = residual[0] ** 2

    k2 = K * K

    for t in range(1, len(residual)):
        r2 = residual[t] ** 2

        limit = k2 * variance[t - 1]

        contribution = min(
            r2,
            limit,
        )

        variance[t] = (
            (1.0 - LAMBDA)
            * variance[t - 1]
            + LAMBDA
            * contribution
        )

    return variance


def generate_intermediates(basis):
    prediction = (
        A * basis[:-1]
        + B
    )

    residual = (
        basis[1:]
        - prediction
    )

    variance = clipped_ewma(
        residual,
    )

    variance_safe = np.maximum(
        variance,
        VAR_EPS,
    )

    std = np.sqrt(
        variance_safe
    )

    inv_std = (
        1.0 / std
    )

    z = (
        residual
        * inv_std
    )

    z = np.clip(
        z,
        -Z_CLIP,
        Z_CLIP,
    )

    return {
        "basis": basis,
        "prediction": prediction,
        "residual": residual,
        "variance": variance,
        "std": std,
        "inv_std": inv_std,
        "zscore": z,
    }


def required_integer_bits_signed(max_abs):
    if max_abs <= 0.0:
        return 1

    return int(
        np.ceil(
            np.log2(max_abs + 1.0)
        )
    ) + 1


def required_integer_bits_unsigned(max_value):
    if max_value <= 0.0:
        return 0

    return int(
        np.ceil(
            np.log2(max_value + 1.0)
        )
    )


def q_format_for_signed(
    max_abs,
    frac_bits,
):
    integer_bits = (
        required_integer_bits_signed(
            max_abs
        )
    )

    total_bits = (
        integer_bits
        + frac_bits
    )

    return (
        f"Q{integer_bits - 1}."
        f"{frac_bits}"
        f" ({total_bits} bits)"
    )


def q_format_for_unsigned(
    max_value,
    frac_bits,
):
    integer_bits = (
        required_integer_bits_unsigned(
            max_value
        )
    )

    total_bits = (
        integer_bits
        + frac_bits
    )

    return (
        f"UQ{integer_bits}."
        f"{frac_bits}"
        f" ({total_bits} bits)"
    )


def recommended_fractional_bits(
    max_abs,
    tolerance,
):
    if max_abs <= 0.0:
        return 1

    if tolerance <= 0.0:
        raise ValueError(
            "Tolerance must be positive."
        )

    return max(
        1,
        int(
            np.ceil(
                -np.log2(
                    2.0 * tolerance
                )
            )
        ),
    )


def summarize(name, values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    finite = values[
        np.isfinite(values)
    ]

    if len(finite) == 0:
        return {
            "name": name,
            "count": 0,
        }

    abs_max = float(
        np.max(
            np.abs(finite)
        )
    )

    result = {
        "name": name,
        "count": int(len(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "abs_max": abs_max,
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "percentiles": {
            str(p): float(
                np.percentile(
                    finite,
                    p,
                )
            )
            for p in PERCENTILES
        },
        "signed_integer_bits": (
            required_integer_bits_signed(
                abs_max
            )
        ),
        "recommended_q8_24": q_format_for_signed(
            abs_max,
            24,
        ),
        "recommended_q16_16": q_format_for_signed(
            abs_max,
            16,
        ),
        "recommended_q24_8": q_format_for_signed(
            abs_max,
            8,
        ),
    }

    return result


def print_summary(result):
    print()
    print(
        f"## {result['name'].upper()}"
    )

    print(
        f"count      = "
        f"{result['count']:,}"
    )

    print(
        f"min        = "
        f"{result['min']:.12e}"
    )

    print(
        f"max        = "
        f"{result['max']:.12e}"
    )

    print(
        f"abs max    = "
        f"{result['abs_max']:.12e}"
    )

    print(
        f"mean       = "
        f"{result['mean']:.12e}"
    )

    print(
        f"std        = "
        f"{result['std']:.12e}"
    )

    print()
    print("percentiles:")

    for p, value in result[
        "percentiles"
    ].items():
        print(
            f"  P{p:<6} = "
            f"{value:.12e}"
        )

    print()
    print(
        f"signed integer bits = "
        f"{result['signed_integer_bits']}"
    )

    print(
        f"Q8.24  = "
        f"{result['recommended_q8_24']}"
    )

    print(
        f"Q16.16 = "
        f"{result['recommended_q16_16']}"
    )

    print(
        f"Q24.8  = "
        f"{result['recommended_q24_8']}"
    )


def process_split(
    name,
    path,
    frac_bits,
):
    print()
    print(
        "=" * 80
    )
    print(
        f"{name.upper()} SPLIT"
    )
    print(
        "=" * 80
    )

    print(
        f"Loading {path} ..."
    )

    basis, n = load_basis(
        path,
        frac_bits,
    )

    print(
        f"Loaded {n:,} valid "
        f"BTC Spot/Futures bars."
    )

    intermediates = (
        generate_intermediates(
            basis
        )
    )

    results = {}

    for key, values in intermediates.items():
        result = summarize(
            key,
            values,
        )

        results[key] = result

        print_summary(
            result
        )

    return results


def combine_arrays(all_splits, key):
    arrays = []

    for split in all_splits.values():
        arrays.append(
            split[key]
        )

    return np.concatenate(
        arrays
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Range and precision analysis "
            "for the frozen BTC Spot/Futures "
            "HFT strategy."
        )
    )

    parser.add_argument(
        "--training",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--validation",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--testing",
        required=True,
        type=Path,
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
            "range_analysis.json"
        ),
    )

    args = parser.parse_args()

    print(
        "=" * 80
    )
    print(
        "FROZEN STRATEGY RANGE ANALYSIS"
    )
    print(
        "=" * 80
    )

    print()
    print(
        "Frozen parameters:"
    )

    print(
        f"A       = {A:.15f}"
    )

    print(
        f"B       = {B:.15e}"
    )

    print(
        f"K       = {K:.6f}"
    )

    print(
        f"LAMBDA  = {LAMBDA:.6f}"
    )

    print(
        f"ENTRY   = {ENTRY:.6f}"
    )

    print(
        f"EXIT    = {EXIT:.6f}"
    )

    print(
        f"Z CLIP  = +/-{Z_CLIP:.6f}"
    )

    splits = {}

    splits["training"] = process_split(
        "training",
        args.training,
        args.frac_bits,
    )

    splits["validation"] = process_split(
        "validation",
        args.validation,
        args.frac_bits,
    )

    splits["testing"] = process_split(
        "testing",
        args.testing,
        args.frac_bits,
    )

    print()
    print(
        "=" * 80
    )
    print(
        "COMBINED RANGE"
    )
    print(
        "=" * 80
    )

    combined = {}

    keys = [
        "basis",
        "prediction",
        "residual",
        "variance",
        "std",
        "inv_std",
        "zscore",
    ]

    for key in keys:
        arrays = []

        for split_name in [
            "training",
            "validation",
            "testing",
        ]:
            split_path = {
                "training": args.training,
                "validation": args.validation,
                "testing": args.testing,
            }[split_name]

            basis, _ = load_basis(
                split_path,
                args.frac_bits,
            )

            values = generate_intermediates(
                basis
            )[key]

            arrays.append(values)

        combined_values = np.concatenate(
            arrays
        )

        combined[key] = summarize(
            key,
            combined_values,
        )

        print_summary(
            combined[key]
        )

    print()
    print(
        "=" * 80
    )
    print(
        "FIXED-POINT FORMAT CANDIDATES"
    )
    print(
        "=" * 80
    )

    for key in keys:
        result = combined[key]

        print(
            f"{key:<12} "
            f"max_abs={result['abs_max']:.12e} "
            f"Q8.24={result['recommended_q8_24']}"
        )

    output = {
        "strategy": {
            "asset_pair": [
                "BTC_SPOT",
                "BTC_FUTURES",
            ],
            "basis": (
                "log(BTC_Futures) - "
                "log(BTC_Spot)"
            ),
            "a": A,
            "b": B,
            "k": K,
            "lambda": LAMBDA,
            "entry": ENTRY,
            "exit": EXIT,
            "z_clip": Z_CLIP,
        },
        "splits": {
            split_name: {
                key: value
                for key, value in split.items()
            }
            for split_name, split in splits.items()
        },
        "combined": combined,
    }

    args.out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.out.write_text(
        json.dumps(
            output,
            indent=2,
        )
    )

    print()
    print(
        "=" * 80
    )
    print(
        f"Wrote {args.out}"
    )
    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()