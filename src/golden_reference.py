import argparse
import json
from pathlib import Path

import numpy as np

from calibrate_ou import load_log_prices
from fixed_point import FRAC_BITS_DEFAULT


VAR_SCALE_BITS = 22
RSQRT_SCALE_BITS = 15

VAR_SCALE = float(2 ** VAR_SCALE_BITS)
RSQRT_SCALE = float(2 ** RSQRT_SCALE_BITS)

VAR_EPS = 1e-18
Z_CLIP = 8.0


def load_basis(bin_path, frac_bits):
    spot, futures, n = load_log_prices(
        bin_path,
        frac_bits,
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

    return spot, futures, basis, n


def clipped_ewma(residual, k, lam):
    residual = np.asarray(
        residual,
        dtype=np.float64,
    )

    variance = np.zeros(
        len(residual),
        dtype=np.float64,
    )

    if len(residual) == 0:
        return variance

    variance[0] = residual[0] ** 2

    k2 = np.float64(k) * np.float64(k)
    lam = np.float64(lam)

    one_minus_lam = (
        np.float64(1.0) - lam
    )

    for t in range(1, len(residual)):
        r2 = (
            residual[t]
            * residual[t]
        )

        limit = (
            k2
            * variance[t - 1]
        )

        contribution = min(
            r2,
            limit,
        )

        variance[t] = (
            one_minus_lam
            * variance[t - 1]
            + lam
            * contribution
        )

    return variance


def generate_reference(
    spot,
    futures,
    a,
    b,
    k,
    lam,
    entry,
    exit_threshold,
):
    basis = (
        futures
        - spot
    )

    basis_prev = basis[:-1]
    basis_curr = basis[1:]

    prediction = (
        np.float64(a)
        * basis_prev
        + np.float64(b)
    )

    residual = (
        basis_curr
        - prediction
    )

    variance = clipped_ewma(
        residual,
        np.float64(k),
        np.float64(lam),
    )

    variance_safe = np.maximum(
        variance,
        np.float64(VAR_EPS),
    )

    std = np.sqrt(
        variance_safe,
    )

    rsqrt = (
        np.float64(1.0)
        / std
    )

    z_raw = (
        residual
        * rsqrt
    )

    z = np.clip(
        z_raw,
        -np.float64(Z_CLIP),
        np.float64(Z_CLIP),
    )

    signal = np.zeros(
        len(z),
        dtype=np.int8,
    )

    position = 0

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

        signal[i] = position

    basis_change = (
        basis[2:]
        - basis[1:-1]
    )

    position_for_pnl = (
        signal[:-1]
    )

    pnl = (
        position_for_pnl
        * basis_change
    )

    variance_q_representation = (
        variance
        * VAR_SCALE
    )

    rsqrt_q_representation = (
        rsqrt
        / RSQRT_SCALE
    )

    return {
        "spot": spot,
        "futures": futures,
        "basis": basis,
        "basis_prev": basis_prev,
        "basis_curr": basis_curr,
        "prediction": prediction,
        "residual": residual,
        "variance": variance,
        "variance_q_representation": (
            variance_q_representation
        ),
        "std": std,
        "rsqrt": rsqrt,
        "rsqrt_q_representation": (
            rsqrt_q_representation
        ),
        "z_raw": z_raw,
        "z": z,
        "signal": signal,
        "position_for_pnl": position_for_pnl,
        "basis_change": basis_change,
        "pnl": pnl,
    }


def print_statistics(reference):
    print()
    print("=" * 80)
    print("DOUBLE-PRECISION GOLDEN REFERENCE")
    print("=" * 80)

    fields = [
        "basis",
        "prediction",
        "residual",
        "variance",
        "variance_q_representation",
        "std",
        "rsqrt",
        "rsqrt_q_representation",
        "z_raw",
        "z",
        "signal",
        "pnl",
    ]

    for name in fields:
        values = reference[name]

        if len(values) == 0:
            continue

        print()
        print(name)

        print(
            f"  dtype      = {values.dtype}"
        )

        print(
            f"  count      = {len(values):,}"
        )

        if np.issubdtype(
            values.dtype,
            np.floating,
        ):
            print(
                f"  min        = "
                f"{np.min(values):.16e}"
            )

            print(
                f"  max        = "
                f"{np.max(values):.16e}"
            )

            print(
                f"  mean       = "
                f"{np.mean(values):.16e}"
            )

            print(
                f"  std        = "
                f"{np.std(values):.16e}"
            )

        else:
            unique, counts = np.unique(
                values,
                return_counts=True,
            )

            for value, count in zip(
                unique,
                counts,
            ):
                print(
                    f"  {value:>3} = "
                    f"{count:,}"
                )

    print()
    print("=" * 80)
    print("REFERENCE SUMMARY")
    print("=" * 80)

    print(
        f"Basis points       = "
        f"{len(reference['basis']):,}"
    )

    print(
        f"Prediction points  = "
        f"{len(reference['prediction']):,}"
    )

    print(
        f"Residual points    = "
        f"{len(reference['residual']):,}"
    )

    print(
        f"Variance points    = "
        f"{len(reference['variance']):,}"
    )

    print(
        f"Z-score points     = "
        f"{len(reference['z']):,}"
    )

    print(
        f"Signal points      = "
        f"{len(reference['signal']):,}"
    )

    print(
        f"PnL points         = "
        f"{len(reference['pnl']):,}"
    )

    print(
        f"Total PnL          = "
        f"{np.sum(reference['pnl']):.16e}"
    )

    print(
        f"Mean PnL           = "
        f"{np.mean(reference['pnl']):.16e}"
    )

    print(
        f"Long bars          = "
        f"{np.sum(reference['signal'] == 1):,}"
    )

    print(
        f"Short bars         = "
        f"{np.sum(reference['signal'] == -1):,}"
    )

    print(
        f"Flat bars          = "
        f"{np.sum(reference['signal'] == 0):,}"
    )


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
        "--outdir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--frac-bits",
        type=int,
        default=FRAC_BITS_DEFAULT,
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
        "--entry",
        type=float,
        default=1.5,
    )

    parser.add_argument(
        "--exit",
        dest="exit_threshold",
        type=float,
        default=0.0,
    )

    args = parser.parse_args()

    args.outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Loading {args.bin} ..."
    )

    spot, futures, basis, n = load_basis(
        args.bin,
        args.frac_bits,
    )

    print(
        f"Loaded {n:,} valid "
        f"BTC Spot/Futures bars."
    )

    with open(
        args.training_ou,
        "r",
    ) as f:
        ou_data = json.load(f)

    a = np.float64(
        ou_data[
            "ou_parameters"
        ]["a"]
    )

    b = np.float64(
        ou_data[
            "ou_parameters"
        ]["b"]
    )

    k = np.float64(
        args.k
    )

    lam = np.float64(
        args.lambda_value
    )

    entry = np.float64(
        args.entry
    )

    exit_threshold = np.float64(
        args.exit_threshold
    )

    print()
    print("FROZEN PARAMETERS")

    print(
        f"a      = {a:.16e}"
    )

    print(
        f"b      = {b:.16e}"
    )

    print(
        f"k      = {k:.16e}"
    )

    print(
        f"lambda = {lam:.16e}"
    )

    print(
        f"entry  = {entry:.16e}"
    )

    print(
        f"exit   = {exit_threshold:.16e}"
    )

    print()
    print("Q8.24 REPRESENTATION SCALING")

    print(
        f"Variance scale bits = "
        f"{VAR_SCALE_BITS}"
    )

    print(
        f"Variance scale      = "
        f"2^{VAR_SCALE_BITS}"
    )

    print(
        f"RSQRT scale bits    = "
        f"{RSQRT_SCALE_BITS}"
    )

    print(
        f"RSQRT scale         = "
        f"2^{RSQRT_SCALE_BITS}"
    )

    print()
    print(
        "Generating double-precision "
        "reference..."
    )

    reference = generate_reference(
        spot,
        futures,
        a,
        b,
        k,
        lam,
        entry,
        exit_threshold,
    )

    print_statistics(
        reference
    )

    output_path = (
        args.outdir
        / "golden_vectors.npz"
    )

    np.savez(
        output_path,
        spot=reference["spot"],
        futures=reference["futures"],
        basis=reference["basis"],
        basis_prev=reference["basis_prev"],
        basis_curr=reference["basis_curr"],
        prediction=reference["prediction"],
        residual=reference["residual"],
        variance=reference["variance"],
        variance_q_representation=reference[
            "variance_q_representation"
        ],
        std=reference["std"],
        rsqrt=reference["rsqrt"],
        rsqrt_q_representation=reference[
            "rsqrt_q_representation"
        ],
        z_raw=reference["z_raw"],
        z=reference["z"],
        signal=reference["signal"],
        position_for_pnl=reference[
            "position_for_pnl"
        ],
        basis_change=reference[
            "basis_change"
        ],
        pnl=reference["pnl"],
    )

    metadata = {
        "reference": (
            "double_precision_python"
        ),
        "dtype": "float64",
        "asset_pair": [
            "BTC_SPOT",
            "BTC_FUTURES",
        ],
        "spread": (
            "log(BTC_Futures) - "
            "log(BTC_Spot)"
        ),
        "parameters": {
            "a": float(a),
            "b": float(b),
            "k": float(k),
            "lambda": float(lam),
            "entry": float(entry),
            "exit": float(
                exit_threshold
            ),
        },
        "numerical": {
            "variance_epsilon": VAR_EPS,
            "z_clip": Z_CLIP,
            "rsqrt": "1 / sqrt(variance)",
        },
        "q8_24_representation": {
            "basis": {
                "format": "Q8.24",
                "scale": 1.0,
            },
            "prediction": {
                "format": "Q8.24",
                "scale": 1.0,
            },
            "residual": {
                "format": "Q8.24",
                "scale": 1.0,
            },
            "variance": {
                "format": "Q8.24",
                "physical_scale": (
                    f"2^{VAR_SCALE_BITS}"
                ),
                "encoding": (
                    "stored_value = "
                    "physical_value * 2^22"
                ),
            },
            "rsqrt": {
                "format": "Q8.24",
                "physical_scale": (
                    f"2^{RSQRT_SCALE_BITS}"
                ),
                "encoding": (
                    "stored_value = "
                    "physical_value / 2^15"
                ),
            },
            "z_raw": {
                "format": "Q8.24",
                "scale": 1.0,
            },
            "z": {
                "format": "Q8.24",
                "scale": 1.0,
            },
        },
        "vectors": {
            name: len(values)
            for name, values in reference.items()
        },
    }

    metadata_path = (
        args.outdir
        / "golden_reference.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        )
    )

    print()
    print(
        f"Wrote {output_path}"
    )

    print(
        f"Wrote {metadata_path}"
    )


if __name__ == "__main__":
    main()