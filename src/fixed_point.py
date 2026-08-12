"""
fixed_point.py — Q(int_bits).(frac_bits) signed fixed-point utilities.

Project-wide hardware format:
    Q8.24 = 32-bit signed two's-complement
    8 integer bits including sign
    24 fractional bits

This module is the software-side conversion layer used to keep the
Python reference model numerically aligned with the FPGA datapath.
"""

import numpy as np

INT_BITS_DEFAULT = 8
FRAC_BITS_DEFAULT = 24
TOTAL_BITS = 32


def q_scale(frac_bits: int = FRAC_BITS_DEFAULT) -> int:
    return 1 << frac_bits


def quantize(
    values,
    int_bits: int = INT_BITS_DEFAULT,
    frac_bits: int = FRAC_BITS_DEFAULT,
):
    """
    Convert float64 values to signed fixed-point integers.

    Uses round-to-nearest and saturates on signed overflow.
    Returns:
        q_values: np.int32 fixed-point representation
        overflow_mask: True where saturation occurred
    """
    if int_bits + frac_bits != TOTAL_BITS:
        raise ValueError(
            f"int_bits ({int_bits}) + frac_bits ({frac_bits}) "
            f"must equal {TOTAL_BITS}."
        )

    values = np.asarray(values, dtype=np.float64)
    scale = q_scale(frac_bits)

    scaled = np.round(values * scale)

    q_min = -(1 << (TOTAL_BITS - 1))
    q_max = (1 << (TOTAL_BITS - 1)) - 1

    overflow_mask = (scaled < q_min) | (scaled > q_max)
    saturated = np.clip(scaled, q_min, q_max)

    return saturated.astype(np.int32), overflow_mask


def dequantize(
    q_values,
    frac_bits: int = FRAC_BITS_DEFAULT,
):
    """
    Convert signed fixed-point integers back to float64.
    """
    q_values = np.asarray(q_values, dtype=np.int64)
    return q_values.astype(np.float64) / q_scale(frac_bits)