"""
fixed_point.py — Q(int_bits).(frac_bits) signed fixed-point quantization.

Default is Q8.24 (8 integer bits, 24 fractional bits, 32-bit signed,
two's complement), per README.md Section 6 / Section 3.

log-price magnitudes for BTC/ETH (ln(60000) ~ 11.0, ln(3000) ~ 8.0) sit
comfortably inside the 8-bit signed integer range (-128 .. +127), leaving
headroom for spread/residual/z-score intermediates that share the same
format elsewhere in the pipeline.
"""

import numpy as np

INT_BITS_DEFAULT = 8
FRAC_BITS_DEFAULT = 24
TOTAL_BITS = 32


def q_scale(frac_bits: int = FRAC_BITS_DEFAULT) -> int:
    """Scale factor 2^frac_bits."""
    return 1 << frac_bits


def quantize(values, int_bits: int = INT_BITS_DEFAULT,
             frac_bits: int = FRAC_BITS_DEFAULT):
    """
    Convert an array of float64 values to signed int32 Q(int_bits).(frac_bits),
    round-to-nearest, saturate on overflow. Returns (q_values int32 array,
    overflow_mask bool array) so callers can report/inspect saturation events.
    """
    if int_bits + frac_bits != TOTAL_BITS:
        raise ValueError(
            f"int_bits ({int_bits}) + frac_bits ({frac_bits}) must equal "
            f"{TOTAL_BITS} (Q8.24: the sign bit is the MSB of the 8 integer bits)."
        )
    values = np.asarray(values, dtype=np.float64)
    scale = q_scale(frac_bits)

    scaled = np.round(values * scale)

    q_min = -(1 << (TOTAL_BITS - 1))
    q_max = (1 << (TOTAL_BITS - 1)) - 1

    overflow_mask = (scaled < q_min) | (scaled > q_max)
    saturated = np.clip(scaled, q_min, q_max)

    return saturated.astype(np.int32), overflow_mask


def dequantize(q_values, frac_bits: int = FRAC_BITS_DEFAULT):
    """Inverse of quantize(), for round-trip verification / error analysis."""
    q_values = np.asarray(q_values, dtype=np.int64)
    return q_values.astype(np.float64) / q_scale(frac_bits)