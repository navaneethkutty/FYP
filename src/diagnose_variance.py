import argparse
import json
from pathlib import Path

import numpy as np

from calibrate_ou import load_log_prices
from fixed_point import FRAC_BITS_DEFAULT


def clipped_ewma_diagnostic(residual, k, lam):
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
        contribution = min(r2, limit)

        variance[t] = (
            (1.0 - lam) * variance[t - 1]
            + lam * contribution
        )

    return variance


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
        "--lambda",
        dest="lambda_value",
        type=float,
        default=0.90,
    )

    parser.add_argument(
        "--k",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--frac-bits",
        type=int,
        default=FRAC_BITS_DEFAULT,
    )

    parser.add_argument(
        "--top",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    spot, futures, n = load_log_prices(
        args.bin,
        args.frac_bits,
    )

    spot = np.asarray(
        spot,
        dtype=np.float64,
    )

    futures = np.asarray(
        futures,
        dtype=np.float64,
    )

    basis = futures - spot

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

    k = float(args.k)
    lam = float(args.lambda_value)

    prediction = (
        a * basis[:-1]
        + b
    )

    residual = (
        basis[1:]
        - prediction
    )

    variance = clipped_ewma_diagnostic(
        residual,
        k,
        lam,
    )

    std = np.sqrt(
        np.maximum(
            variance,
            1e-18,
        )
    )

    z_raw = (
        residual
        / std
    )

    print()
    print("=" * 80)
    print("VARIANCE / RSQRT DIAGNOSTIC")
    print("=" * 80)

    print()
    print("PARAMETERS")
    print(
        f"a       = {a:.12f}"
    )
    print(
        f"b       = {b:.12f}"
    )
    print(
        f"k       = {k:.6f}"
    )
    print(
        f"lambda  = {lam:.6f}"
    )

    print()
    print("GLOBAL STATISTICS")

    print(
        f"Residual std       = "
        f"{np.std(residual):.12e}"
    )

    print(
        f"Residual variance  = "
        f"{np.var(residual):.12e}"
    )

    print(
        f"EWMA variance min  = "
        f"{np.min(variance):.12e}"
    )

    print(
        f"EWMA variance max  = "
        f"{np.max(variance):.12e}"
    )

    print(
        f"EWMA variance mean = "
        f"{np.mean(variance):.12e}"
    )

    print(
        f"Std min            = "
        f"{np.min(std):.12e}"
    )

    print(
        f"Std max            = "
        f"{np.max(std):.12e}"
    )

    print(
        f"RSQRT max          = "
        f"{np.max(1.0 / std):.12e}"
    )

    print(
        f"|z_raw| max        = "
        f"{np.max(np.abs(z_raw)):.12e}"
    )

    print()
    print("=" * 80)
    print(
        f"SMALLEST {args.top} VARIANCE SAMPLES"
    )
    print("=" * 80)

    indices = np.argsort(
        variance
    )[:args.top]

    print()
    print(
        "idx                 residual"
        "              V_prev"
        "              r²"
        "              k²V_prev"
        "              contribution"
        "              V"
        "              std"
        "              z_raw"
    )

    for idx in indices:
        if idx == 0:
            v_prev = np.nan
            limit = np.nan
            contribution = np.nan
        else:
            v_prev = variance[idx - 1]

            r2 = (
                residual[idx]
                ** 2
            )

            limit = (
                k * k
                * v_prev
            )

            contribution = min(
                r2,
                limit,
            )

        r2 = (
            residual[idx]
            ** 2
        )

        print(
            f"{idx:8d} "
            f"{residual[idx]: .12e} "
            f"{v_prev: .12e} "
            f"{r2: .12e} "
            f"{limit: .12e} "
            f"{contribution: .12e} "
            f"{variance[idx]: .12e} "
            f"{std[idx]: .12e} "
            f"{z_raw[idx]: .8f}"
        )

    print()
    print("=" * 80)
    print("VARIANCE DECAY CHECK")
    print("=" * 80)

    threshold = np.percentile(
        variance,
        1.0,
    )

    low = (
        variance
        <= threshold
    )

    print(
        f"1st percentile V = "
        f"{threshold:.12e}"
    )

    print(
        f"Bars below it   = "
        f"{np.sum(low):,}"
    )

    runs = []
    start = None

    for i, value in enumerate(low):
        if value and start is None:
            start = i

        elif not value and start is not None:
            runs.append(
                (start, i - 1)
            )
            start = None

    if start is not None:
        runs.append(
            (start, len(low) - 1)
        )

    runs.sort(
        key=lambda x: x[1] - x[0],
        reverse=True,
    )

    print()
    print("Longest low-variance runs:")

    for start, end in runs[:10]:
        print(
            f"{start:8d} -> "
            f"{end:8d} "
            f"length={end - start + 1:5d} "
            f"minV={np.min(variance[start:end+1]):.6e}"
        )


if __name__ == "__main__":
    main()