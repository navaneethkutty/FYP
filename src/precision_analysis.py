import argparse
import json
from pathlib import Path

import numpy as np


def quantize(values, int_bits, frac_bits):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    scale = float(2 ** frac_bits)

    min_value = -float(2 ** (int_bits - 1))
    max_value = float(2 ** (int_bits - 1)) - (1.0 / scale)

    quantized_integer = np.rint(
        values * scale
    )

    saturation_low = (
        quantized_integer
        < min_value * scale
    )

    saturation_high = (
        quantized_integer
        > max_value * scale
    )

    quantized_integer = np.clip(
        quantized_integer,
        min_value * scale,
        max_value * scale,
    )

    reconstructed = (
        quantized_integer
        / scale
    )

    return (
        reconstructed,
        saturation_low | saturation_high,
        quantized_integer == 0,
    )


def analyze_stage(
    name,
    reference,
    int_bits,
    frac_bits,
):
    reference = np.asarray(
        reference,
        dtype=np.float64,
    )

    reconstructed, saturated, zero = quantize(
        reference,
        int_bits,
        frac_bits,
    )

    error = (
        reconstructed
        - reference
    )

    abs_error = np.abs(error)

    nonzero = (
        np.abs(reference) > 0.0
    )

    if np.any(nonzero):
        relative_error = (
            abs_error[nonzero]
            / np.abs(reference[nonzero])
        )

        max_relative_error = float(
            np.max(relative_error)
        )

        mean_relative_error = float(
            np.mean(relative_error)
        )
    else:
        max_relative_error = 0.0
        mean_relative_error = 0.0

    result = {
        "stage": name,
        "format": f"Q{int_bits}.{frac_bits}",
        "width": int_bits + frac_bits,
        "count": int(len(reference)),
        "max_abs_error": float(
            np.max(abs_error)
        ) if len(reference) else 0.0,
        "mean_abs_error": float(
            np.mean(abs_error)
        ) if len(reference) else 0.0,
        "max_relative_error": max_relative_error,
        "mean_relative_error": mean_relative_error,
        "saturated": int(
            np.sum(saturated)
        ),
        "saturation_percent": float(
            100.0
            * np.mean(saturated)
        ) if len(reference) else 0.0,
        "quantized_zero": int(
            np.sum(zero)
        ),
        "zero_percent": float(
            100.0
            * np.mean(zero)
        ) if len(reference) else 0.0,
        "reference_min": float(
            np.min(reference)
        ) if len(reference) else 0.0,
        "reference_max": float(
            np.max(reference)
        ) if len(reference) else 0.0,
    }

    return result, reconstructed


def signal_comparison(
    reference_z,
    candidate_z,
    reference_signal,
):
    reference_z = np.asarray(
        reference_z,
        dtype=np.float64,
    )

    candidate_z = np.asarray(
        candidate_z,
        dtype=np.float64,
    )

    reference_signal = np.asarray(
        reference_signal,
        dtype=np.int8,
    )

    n = min(
        len(reference_z),
        len(candidate_z),
        len(reference_signal),
    )

    reference_z = reference_z[:n]
    candidate_z = candidate_z[:n]
    reference_signal = reference_signal[:n]

    z_error = np.abs(
        candidate_z
        - reference_z
    )

    mismatch = (
        candidate_z
        != reference_z
    )

    return {
        "max_z_error": float(
            np.max(z_error)
        ) if n else 0.0,
        "mean_z_error": float(
            np.mean(z_error)
        ) if n else 0.0,
        "z_mismatch_count": int(
            np.sum(mismatch)
        ),
        "z_mismatch_percent": float(
            100.0
            * np.mean(mismatch)
        ) if n else 0.0,
        "signal_mismatch_count": 0,
        "signal_mismatch_percent": 0.0,
    }


def calculate_signal_from_z(
    z,
    entry,
    exit_threshold,
):
    z = np.asarray(
        z,
        dtype=np.float64,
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

    return signal


def calculate_pnl(
    basis,
    signal,
):
    basis = np.asarray(
        basis,
        dtype=np.float64,
    )

    signal = np.asarray(
        signal,
        dtype=np.int8,
    )

    n = min(
        len(basis) - 2,
        len(signal) - 1,
    )

    if n <= 0:
        return np.empty(
            0,
            dtype=np.float64,
        )

    position = signal[:n]

    basis_change = (
        basis[2:2 + n]
        - basis[1:1 + n]
    )

    return (
        position
        * basis_change
    )


def parse_format(value):
    if "." not in value:
        raise ValueError(
            f"Invalid format '{value}'. "
            f"Use Q8.24 style notation."
        )

    left, right = value.upper().replace(
        "Q",
        "",
        1,
    ).split(".")

    return int(left), int(right)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vectors",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--outdir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--formats",
        nargs="+",
        default=[
            "Q8.24",
            "Q12.20",
            "Q16.16",
            "Q20.12",
            "Q24.8",
            "Q25.24",
            "Q16.32",
            "Q24.32",
            "Q24.48",
        ],
    )

    parser.add_argument(
        "--entry",
        type=float,
        default=1.5,
    )

    parser.add_argument(
        "--exit",
        type=float,
        default=0.0,
    )

    args = parser.parse_args()

    args.outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Loading golden vectors from "
        f"{args.vectors} ..."
    )

    data = np.load(
        args.vectors
    )

    basis = data["basis"]
    prediction = data["prediction"]
    residual = data["residual"]
    variance = data["variance"]
    std = data["std"]
    rsqrt = data["rsqrt"]
    z_raw = data["z_raw"]
    z = data["z"]
    signal = data["signal"]

    stages = {
        "basis": basis,
        "prediction": prediction,
        "residual": residual,
        "variance": variance,
        "std": std,
        "rsqrt": rsqrt,
        "z_raw": z_raw,
        "z": z,
    }

    formats = []

    for fmt in args.formats:
        formats.append(
            parse_format(fmt)
        )

    all_results = []

    print()
    print(
        "=" * 120
    )
    print(
        "PRECISION / REPRESENTATION ANALYSIS"
    )
    print(
        "=" * 120
    )

    for int_bits, frac_bits in formats:
        print()
        print(
            f"FORMAT Q{int_bits}.{frac_bits}"
        )

        print(
            "-" * 120
        )

        print(
            f"{'Stage':<14}"
            f"{'Max Abs Err':>18}"
            f"{'Mean Abs Err':>18}"
            f"{'Max Rel Err':>18}"
            f"{'Sat %':>12}"
            f"{'Zero %':>12}"
        )

        print(
            "-" * 120
        )

        format_results = []

        reconstructed_z = None

        for stage_name, values in stages.items():
            result, reconstructed = analyze_stage(
                stage_name,
                values,
                int_bits,
                frac_bits,
            )

            format_results.append(
                result
            )

            all_results.append(
                result
            )

            if stage_name == "z":
                reconstructed_z = reconstructed

            print(
                f"{stage_name:<14}"
                f"{result['max_abs_error']:>18.8e}"
                f"{result['mean_abs_error']:>18.8e}"
                f"{result['max_relative_error']:>18.8e}"
                f"{result['saturation_percent']:>11.4f}%"
                f"{result['zero_percent']:>11.4f}%"
            )

        if reconstructed_z is not None:
            reconstructed_z = np.clip(
                reconstructed_z,
                -8.0,
                8.0,
            )

            candidate_signal = (
                calculate_signal_from_z(
                    reconstructed_z,
                    args.entry,
                    args.exit,
                )
            )

            n = min(
                len(signal),
                len(candidate_signal),
            )

            signal_mismatch = (
                candidate_signal[:n]
                != signal[:n]
            )

            reference_pnl = calculate_pnl(
                basis,
                signal,
            )

            candidate_pnl = calculate_pnl(
                basis,
                candidate_signal,
            )

            pnl_difference = (
                np.sum(candidate_pnl)
                - np.sum(reference_pnl)
            )

            print()
            print(
                "SIGNAL / PNL IMPACT"
            )

            print(
                f"Max z error       = "
                f"{np.max(np.abs(reconstructed_z[:n] - z[:n])):.8e}"
            )

            print(
                f"Mean z error      = "
                f"{np.mean(np.abs(reconstructed_z[:n] - z[:n])):.8e}"
            )

            print(
                f"Signal mismatches = "
                f"{np.sum(signal_mismatch):,}"
            )

            print(
                f"Signal mismatch % = "
                f"{100.0 * np.mean(signal_mismatch):.8f}%"
            )

            print(
                f"Reference PnL     = "
                f"{np.sum(reference_pnl):.12f}"
            )

            print(
                f"Candidate PnL     = "
                f"{np.sum(candidate_pnl):.12f}"
            )

            print(
                f"PnL difference    = "
                f"{pnl_difference:.12f}"
            )

    output = {
        "reference": "golden_vectors.npz",
        "entry": args.entry,
        "exit": args.exit,
        "formats": [
            f"Q{i}.{f}"
            for i, f in formats
        ],
        "stage_results": all_results,
    }

    output_path = (
        args.outdir
        / "precision_analysis.json"
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=2,
        )
    )

    print()
    print(
        f"Wrote {output_path}"
    )


if __name__ == "__main__":
    main()