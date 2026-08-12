import argparse
import json
from pathlib import Path

import numpy as np

from calibrate_ou import load_log_prices
from fixed_point import FRAC_BITS_DEFAULT


Q_BITS = 24
Q_SCALE = 1 << Q_BITS

Q_MIN = -(1 << 31)
Q_MAX = (1 << 31) - 1

VAR_SCALE_BITS = 22
RSQRT_SCALE_BITS = 16

VAR_SCALE = 1 << VAR_SCALE_BITS
RSQRT_SCALE = 1 << RSQRT_SCALE_BITS

Z_LIMIT = 8.0


def quantize_q824(x):
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    q = np.rint(
        x * Q_SCALE
    ).astype(
        np.int64
    )

    q = np.clip(
        q,
        Q_MIN,
        Q_MAX,
    )

    return q


def dequantize_q824(q):
    return (
        np.asarray(
            q,
            dtype=np.float64,
        )
        / Q_SCALE
    )


def quantize_scalar(x):
    q = int(
        np.rint(
            float(x) * Q_SCALE
        )
    )

    return int(
        np.clip(
            q,
            Q_MIN,
            Q_MAX,
        )
    )


def q824_mul(a_q, b_q):
    product = (
        np.int64(a_q)
        * np.int64(b_q)
    )

    if product >= 0:
        return int(
            product
            >> Q_BITS
        )

    return int(
        -(
            (-product)
            >> Q_BITS
        )
    )


def q824_mul_array(a_q, b_q):
    product = (
        np.asarray(a_q, dtype=np.int64)
        * np.asarray(b_q, dtype=np.int64)
    )

    result = np.where(
        product >= 0,
        product >> Q_BITS,
        -((-product) >> Q_BITS),
    )

    return np.clip(
        result,
        Q_MIN,
        Q_MAX,
    ).astype(np.int64)


def q824_add(a_q, b_q):
    result = (
        np.int64(a_q)
        + np.int64(b_q)
    )

    return int(
        np.clip(
            result,
            Q_MIN,
            Q_MAX,
        )
    )


def q824_sub(a_q, b_q):
    result = (
        np.int64(a_q)
        - np.int64(b_q)
    )

    return int(
        np.clip(
            result,
            Q_MIN,
            Q_MAX,
        )
    )


def quantize_scaled_variance(v):
    return quantize_q824(
        np.asarray(v)
        * VAR_SCALE
    )


def dequantize_scaled_variance(v_q):
    return (
        dequantize_q824(v_q)
        / VAR_SCALE
    )


def quantize_scaled_rsqrt(r):
    return quantize_q824(
        np.asarray(r)
        / RSQRT_SCALE
    )


def dequantize_scaled_rsqrt(r_q):
    return (
        dequantize_q824(r_q)
        * RSQRT_SCALE
    )


def clipped_ewma_fixed(
    residual_q,
    k,
    lam,
):
    n = len(residual_q)

    variance_q = np.zeros(
        n,
        dtype=np.int64,
    )

    if n == 0:
        return variance_q

    k_q = quantize_scalar(k)
    lam_q = quantize_scalar(lam)
    one_minus_lam_q = quantize_scalar(
        1.0 - lam
    )

    r0 = dequantize_q824(
        residual_q[0]
    )

    v0 = (
        r0
        * r0
    )

    variance_q[0] = int(
        np.clip(
            np.rint(
                v0
                * VAR_SCALE
                * Q_SCALE
            ),
            Q_MIN,
            Q_MAX,
        )
    )

    for t in range(1, n):
        r_q = int(
            residual_q[t]
        )

        r = dequantize_q824(
            r_q
        )

        r2 = (
            r
            * r
        )

        previous_v = (
            dequantize_q824(
                variance_q[t - 1]
            )
            / VAR_SCALE
        )

        k_value = dequantize_q824(
            k_q
        )

        limit = (
            k_value
            * k_value
            * previous_v
        )

        contribution = min(
            r2,
            limit,
        )

        lam_value = dequantize_q824(
            lam_q
        )

        one_minus_value = (
            dequantize_q824(
                one_minus_lam_q
            )
        )

        v = (
            one_minus_value
            * previous_v
            + lam_value
            * contribution
        )

        variance_q[t] = int(
            np.clip(
                np.rint(
                    v
                    * VAR_SCALE
                    * Q_SCALE
                ),
                Q_MIN,
                Q_MAX,
            )
        )

    return variance_q


def rsqrt_fixed(
    variance_q,
):
    variance = (
        dequantize_scaled_variance(
            variance_q
        )
    )

    variance = np.maximum(
        variance,
        1e-18,
    )

    rsqrt = (
        1.0
        / np.sqrt(
            variance
        )
    )

    return quantize_scaled_rsqrt(
        rsqrt
    )


def generate_fixed_reference(
    spot,
    futures,
    a,
    b,
    k,
    lam,
    entry,
    exit_threshold,
):
    spot_q = quantize_q824(
        spot
    )

    futures_q = quantize_q824(
        futures
    )

    basis_q = (
        futures_q
        - spot_q
    )

    basis_q = np.clip(
        basis_q,
        Q_MIN,
        Q_MAX,
    ).astype(np.int64)

    a_q = quantize_scalar(a)
    b_q = quantize_scalar(b)

    prediction_q = np.zeros(
        len(basis_q) - 1,
        dtype=np.int64,
    )

    residual_q = np.zeros(
        len(basis_q) - 1,
        dtype=np.int64,
    )

    a_value = dequantize_q824(
        a_q
    )

    b_value = dequantize_q824(
        b_q
    )

    for t in range(
        len(basis_q) - 1
    ):
        prediction = (
            a_value
            * dequantize_q824(
                basis_q[t]
            )
            + b_value
        )

        prediction_q[t] = quantize_scalar(
            prediction
        )

        residual = (
            dequantize_q824(
                basis_q[t + 1]
            )
            - dequantize_q824(
                prediction_q[t]
            )
        )

        residual_q[t] = quantize_scalar(
            residual
        )

    variance_q = clipped_ewma_fixed(
        residual_q,
        k,
        lam,
    )

    rsqrt_q = rsqrt_fixed(
        variance_q
    )

    rsqrt = dequantize_scaled_rsqrt(
        rsqrt_q
    )

    residual = dequantize_q824(
        residual_q
    )

    z_raw = (
        residual
        * rsqrt
    )

    z_raw_q = quantize_q824(
        z_raw
    )

    z_raw_q_value = dequantize_q824(
        z_raw_q
    )

    z_q_value = np.clip(
        z_raw_q_value,
        -Z_LIMIT,
        Z_LIMIT,
    )

    z_q = quantize_q824(
        z_q_value
    )

    entry_q = quantize_scalar(
        entry
    )

    exit_q = quantize_scalar(
        exit_threshold
    )

    entry_value = dequantize_q824(
        entry_q
    )

    exit_value = dequantize_q824(
        exit_q
    )

    signal = np.zeros(
        len(z_q),
        dtype=np.int8,
    )

    position = 0

    for i in range(len(z_q)):
        z_value = dequantize_q824(
            z_q[i]
        )

        if position == 0:
            if z_value >= entry_value:
                position = -1

            elif z_value <= -entry_value:
                position = 1

        elif position == 1:
            if z_value >= -exit_value:
                position = 0

        elif position == -1:
            if z_value <= exit_value:
                position = 0

        signal[i] = position

    position = signal[:-1]

    basis_value = dequantize_q824(
        basis_q
    )

    basis_change = (
        basis_value[2:]
        - basis_value[1:-1]
    )

    position = position[:len(
        basis_change
    )]

    pnl = (
        position
        * basis_change
    )

    return {
        "spot_q": spot_q,
        "futures_q": futures_q,
        "basis_q": basis_q,
        "prediction_q": prediction_q,
        "residual_q": residual_q,
        "variance_q": variance_q,
        "rsqrt_q": rsqrt_q,
        "z_raw_q": z_raw_q,
        "z_q": z_q,
        "signal": signal,
        "basis_change": basis_change,
        "pnl": pnl,
    }


def compare(
    fixed,
    golden,
):
    print()
    print("=" * 80)
    print("FIXED-POINT VS FLOAT64")
    print("=" * 80)

    comparisons = [
        (
            "basis",
            fixed["basis_q"],
            golden["basis"],
            dequantize_q824,
        ),
        (
            "prediction",
            fixed["prediction_q"],
            golden["prediction"],
            dequantize_q824,
        ),
        (
            "residual",
            fixed["residual_q"],
            golden["residual"],
            dequantize_q824,
        ),
        (
            "variance",
            fixed["variance_q"],
            golden["variance"],
            dequantize_scaled_variance,
        ),
        (
            "rsqrt",
            fixed["rsqrt_q"],
            golden["rsqrt"],
            dequantize_scaled_rsqrt,
        ),
        (
            "z_raw",
            fixed["z_raw_q"],
            golden["z_raw"],
            dequantize_q824,
        ),
        (
            "z",
            fixed["z_q"],
            golden["z"],
            dequantize_q824,
        ),
    ]

    for name, fixed_q, reference, decoder in comparisons:
        n = min(
            len(fixed_q),
            len(reference),
        )

        fixed_value = decoder(
            fixed_q[:n]
        )

        reference_value = (
            np.asarray(
                reference[:n],
                dtype=np.float64,
            )
        )

        error = (
            fixed_value
            - reference_value
        )

        print()
        print(name)

        print(
            f"  max abs error = "
            f"{np.max(np.abs(error)):.12e}"
        )

        print(
            f"  mean abs error = "
            f"{np.mean(np.abs(error)):.12e}"
        )

        print(
            f"  RMSE          = "
            f"{np.sqrt(np.mean(error ** 2)):.12e}"
        )

    n = min(
        len(fixed["signal"]),
        len(golden["signal"]),
    )

    signal_mismatch = (
        fixed["signal"][:n]
        != golden["signal"][:n]
    )

    mismatch_count = int(
        np.sum(signal_mismatch)
    )

    print()
    print("SIGNAL")

    print(
        f"  mismatches     = "
        f"{mismatch_count:,}"
    )

    print(
        f"  mismatch rate  = "
        f"{100.0 * mismatch_count / n:.8f}%"
    )

    n = min(
        len(fixed["pnl"]),
        len(golden["pnl"]),
    )

    pnl_difference = (
        np.sum(fixed["pnl"][:n])
        - np.sum(golden["pnl"][:n])
    )

    print()
    print("PNL")

    print(
        f"  fixed PnL      = "
        f"{np.sum(fixed['pnl'][:n]):.12e}"
    )

    print(
        f"  golden PnL     = "
        f"{np.sum(golden['pnl'][:n]):.12e}"
    )

    print(
        f"  difference     = "
        f"{pnl_difference:.12e}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bin",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--golden",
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

    parser.add_argument(
        "--frac-bits",
        type=int,
        default=FRAC_BITS_DEFAULT,
    )

    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(
            "../data/training/processed"
        ),
    )

    args = parser.parse_args()

    args.outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Loading {args.bin} ..."
    )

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

    print(
        f"Loaded {n:,} valid "
        f"BTC Spot/Futures bars."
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

    print()
    print("FIXED-POINT PARAMETERS")

    print(
        f"a      = {a:.12f}"
    )

    print(
        f"b      = {b:.12f}"
    )

    print(
        f"k      = {args.k:.6f}"
    )

    print(
        f"lambda = {args.lambda_value:.6f}"
    )

    print(
        f"entry  = {args.entry:.6f}"
    )

    print(
        f"exit   = {args.exit_threshold:.6f}"
    )

    print()
    print(
        "Generating propagated Q8.24 reference..."
    )

    fixed = generate_fixed_reference(
        spot,
        futures,
        a,
        b,
        args.k,
        args.lambda_value,
        args.entry,
        args.exit_threshold,
    )

    print(
        "Loading float64 golden vectors..."
    )

    golden_data = np.load(
        args.golden
    )

    golden = {
        key: golden_data[key]
        for key in golden_data.files
    }

    compare(
        fixed,
        golden,
    )

    output_path = (
        args.outdir
        / "fixed_point_reference.npz"
    )

    np.savez(
        output_path,
        **fixed,
    )

    metadata = {
        "format": "Q8.24",
        "frac_bits": Q_BITS,
        "variance_scale_bits": VAR_SCALE_BITS,
        "rsqrt_scale_bits": RSQRT_SCALE_BITS,
        "parameters": {
            "a": a,
            "b": b,
            "k": args.k,
            "lambda": args.lambda_value,
            "entry": args.entry,
            "exit": args.exit_threshold,
        },
        "q8_24_range": [
            -128.0,
            127.99999994039536,
        ],
        "source_golden": str(
            args.golden
        ),
    }

    metadata_path = (
        args.outdir
        / "fixed_point_reference.json"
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