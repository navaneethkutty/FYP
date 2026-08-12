"""
Tick-level Q8.24 fixed-point reference for the FPGA trading pipeline.

Pipeline:
    tick stream
      -> carry-forward spot/futures basis
      -> OU prediction
      -> residual
      -> clipped EWMA variance
      -> RSQRT
      -> z-score
      -> position FSM
      -> PnL

RSQRT hardware model:
    11-bit LUT + fixed-point linear interpolation
    No Newton-Raphson refinement.

The fixed-point path uses integer arithmetic for:
    basis
    OU prediction
    residual
    EWMA variance
    RSQRT LUT/interpolation
    z-score quantization
    FSM thresholds

The ideal RSQRT mode is a mathematical reference only. The LUT and
interpolation modes are the hardware-oriented models.

For final bit-exact RTL verification, the constants below and the LUT
contents must match the RTL exactly. In particular, use --lut-file with
the actual RTL ROM contents.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit, prange


Q_BITS = 24
Q_SCALE = 1 << Q_BITS
Q_MIN = -(1 << 31)
Q_MAX = (1 << 31) - 1

VAR_SCALE_BITS = 22
VAR_SCALE = 1 << VAR_SCALE_BITS

RSQRT_SCALE_BITS = 16
RSQRT_SCALE = 1 << RSQRT_SCALE_BITS

Z_LIMIT = 8.0

TICK_DTYPE = np.dtype(
    {
        "names": ["symbol_id", "log_q", "ts_rel"],
        "formats": ["u1", "<i4", "<u4"],
        "offsets": [0, 1, 5],
        "itemsize": 9,
    }
)

RSQRT_INDEX_BITS = 10
RSQRT_LUT_SIZE_PER_PARITY = 1 << RSQRT_INDEX_BITS
RSQRT_LUT_ENTRIES = 2 * RSQRT_LUT_SIZE_PER_PARITY
RSQRT_LUT_BITS = 11
RSQRT_FRAC_BITS = 11
RSQRT_MANT_BITS = RSQRT_INDEX_BITS + RSQRT_FRAC_BITS
RSQRT_LUT_WORD_BITS = 56
RSQRT_LUT_FIELD_BITS = 28
RSQRT_LUT_OUT_BITS = 28
RSQRT_LUT_OUT_SCALE = 1 << 27
RSQRT_VARIANCE_IN_BITS = 64
RSQRT_OUTPUT_BITS = 32

RSQRT_BIT_WIDTHS = {
    "lut_address_bits": RSQRT_LUT_BITS,
    "parity_bits": 1,
    "mantissa_index_bits": RSQRT_INDEX_BITS,
    "interpolation_fraction_bits": RSQRT_FRAC_BITS,
    "lut_word_bits": RSQRT_LUT_WORD_BITS,
    "lut_y0_bits": RSQRT_LUT_FIELD_BITS,
    "lut_delta_bits": RSQRT_LUT_FIELD_BITS,
    "lut_output_fraction_bits": 27,
    "variance_input_bits": RSQRT_VARIANCE_IN_BITS,
    "rsqrt_output_bits": RSQRT_OUTPUT_BITS,
    "interpolation_multiplier_bits": RSQRT_LUT_FIELD_BITS + RSQRT_FRAC_BITS,
}

# The LUT already contains the parity-specific 1/sqrt(2*m) values.
# No additional 1/sqrt(2) multiplication is performed in the RSQRT core.


# variance_q represents:
#     variance_q = variance * 2^(VAR_SCALE_BITS + Q_BITS)
#
# rsqrt_q represents:
#     rsqrt_q = rsqrt / RSQRT_SCALE * Q_SCALE
#
# Therefore:
#     rsqrt_q = rsqrt * 2^(Q_BITS - RSQRT_SCALE_BITS)
#
# With VAR_SCALE_BITS=22, Q_BITS=24, RSQRT_SCALE_BITS=16:
#     rsqrt_q = rsqrt * 2^8
#
# The normalized LUT result is Q1.23, so the integer exponent correction
# below is performed entirely with shifts.
RSQRT_OUTPUT_SHIFT_BASE = (
    (RSQRT_LUT_OUT_BITS - 1)
    - (VAR_SCALE_BITS + Q_BITS) // 2
    - (Q_BITS - RSQRT_SCALE_BITS)
)


def signed_shift_right(x, shift):
    if shift <= 0:
        return int(x) << (-shift)
    return int(x) >> shift


def round_shift_signed(x, shift):
    if shift <= 0:
        return int(x) << (-shift)
    half = 1 << (shift - 1)
    if x >= 0:
        return (int(x) + half) >> shift
    return -((-int(x) + half) >> shift)


def quantize_q824(x):
    q = np.rint(np.asarray(x, dtype=np.float64) * Q_SCALE).astype(np.int64)
    return np.clip(q, Q_MIN, Q_MAX)


def dequantize_q824(q):
    return np.asarray(q, dtype=np.float64) / Q_SCALE


def quantize_scalar(x):
    q = int(np.rint(float(x) * Q_SCALE))
    return int(np.clip(q, Q_MIN, Q_MAX))


def dequantize_scaled_variance(v_q):
    return np.asarray(v_q, dtype=np.float64) / (Q_SCALE * VAR_SCALE)


def dequantize_scaled_rsqrt(r_q):
    return np.asarray(r_q, dtype=np.float64) / Q_SCALE * RSQRT_SCALE


def read_ticks(path):
    data = np.fromfile(path, dtype=TICK_DTYPE)
    if data.size == 0:
        raise SystemExit(f"{path} is empty.")
    return data


def discover_tick_files(path):
    path = Path(path)
    if path.is_file():
        return [path]
    files = sorted(path.glob("ticks_*.bin"))
    if not files:
        raise SystemExit(f"No ticks_*.bin files found in {path}")
    return files


def load_tick_stream(path):
    files = discover_tick_files(path)
    print()
    print(f"Found {len(files):,} tick slice(s).")

    all_ticks = []
    previous_last_ts = None
    timestamp_resets = 0

    for i, file in enumerate(files):
        print(f"Loading {i + 1:>4}/{len(files)} {file.name} ...")
        ticks = read_ticks(file)

        if ticks.size:
            first_ts = int(ticks["ts_rel"][0])
            last_ts = int(ticks["ts_rel"][-1])

            if previous_last_ts is not None and first_ts <= previous_last_ts:
                timestamp_resets += 1

            previous_last_ts = last_ts

        all_ticks.append(ticks)

    if len(all_ticks) == 1:
        ticks = all_ticks[0]
    else:
        ticks = np.concatenate(all_ticks)

    return ticks, files, timestamp_resets


@njit(cache=True, inline="always")
def clip_i64(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@njit(cache=True, inline="always")
def mul_shift_signed(a, b, shift, rounding_mode):
    product = np.int64(a) * np.int64(b)

    if shift <= 0:
        return product << (-shift)

    if rounding_mode == 0:
        return product >> shift

    half = np.int64(1) << (shift - 1)

    if product >= 0:
        return (product + half) >> shift

    return -((-product + half) >> shift)


@njit(cache=True)
def build_tick_basis_float_nb(symbol_id, log_q):
    n = symbol_id.shape[0]
    basis = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=np.bool_)

    spot = 0.0
    futures = 0.0
    have_spot = False
    have_futures = False

    inv_scale = 1.0 / Q_SCALE

    for i in range(n):
        symbol = symbol_id[i]
        log_price = log_q[i] * inv_scale

        if symbol == 0:
            spot = log_price
            have_spot = True
        elif symbol == 1:
            futures = log_price
            have_futures = True
        else:
            continue

        if have_spot and have_futures:
            basis[i] = futures - spot
            valid[i] = True

    return basis, valid


@njit(cache=True)
def build_tick_basis_fixed_nb(symbol_id, log_q):
    n = symbol_id.shape[0]
    basis_q = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=np.bool_)
    overflow = np.zeros(n, dtype=np.bool_)

    spot_q = np.int64(0)
    futures_q = np.int64(0)
    have_spot = False
    have_futures = False

    for i in range(n):
        symbol = symbol_id[i]
        price_q = np.int64(log_q[i])

        if symbol == 0:
            spot_q = price_q
            have_spot = True
        elif symbol == 1:
            futures_q = price_q
            have_futures = True
        else:
            continue

        if have_spot and have_futures:
            raw = futures_q - spot_q
            clipped = clip_i64(raw, Q_MIN, Q_MAX)

            if clipped != raw:
                overflow[i] = True

            basis_q[i] = clipped
            valid[i] = True

    return basis_q, valid, overflow


@njit(cache=True)
def ou_prediction_float_nb(basis, a, b):
    n = basis.shape[0]
    prediction = np.zeros(n, dtype=np.float64)

    if n <= 1:
        return prediction

    for t in range(1, n):
        prediction[t] = a * basis[t - 1] + b

    return prediction


@njit(cache=True)
def residual_float_nb(basis, prediction, valid):
    n = basis.shape[0]
    residual = np.zeros(n, dtype=np.float64)

    for t in range(1, n):
        if valid[t - 1] and valid[t]:
            residual[t] = basis[t] - prediction[t]

    return residual


@njit(cache=True)
def ewma_float_nb(residual, k, lam):
    n = residual.shape[0]
    variance = np.zeros(n, dtype=np.float64)

    if n == 0:
        return variance

    variance[0] = residual[0] * residual[0]
    k2 = k * k
    one_minus_lam = 1.0 - lam

    for t in range(1, n):
        r = residual[t]
        r2 = r * r
        limit = k2 * variance[t - 1]
        contribution = r2 if r2 < limit else limit
        variance[t] = one_minus_lam * variance[t - 1] + lam * contribution

    return variance


@njit(cache=True)
def signal_float_nb(z, entry, exit_threshold, valid):
    n = z.shape[0]
    signal = np.zeros(n, dtype=np.int8)
    position = 0

    for i in range(n):
        if not valid[i]:
            signal[i] = position
            continue

        value = z[i]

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


@njit(cache=True)
def ou_prediction_fixed_nb(basis_q, valid, a_q, b_q, rounding_mode):
    n = basis_q.shape[0]
    prediction_q = np.zeros(n, dtype=np.int64)
    overflow = np.zeros(n, dtype=np.bool_)

    for t in range(1, n):
        if not valid[t - 1] or not valid[t]:
            continue

        product_q = mul_shift_signed(
            basis_q[t - 1],
            a_q,
            Q_BITS,
            rounding_mode,
        )

        raw = product_q + b_q
        clipped = clip_i64(raw, Q_MIN, Q_MAX)

        if clipped != raw:
            overflow[t] = True

        prediction_q[t] = clipped

    return prediction_q, overflow


@njit(cache=True)
def residual_fixed_nb(basis_q, prediction_q, valid):
    n = basis_q.shape[0]
    residual_q = np.zeros(n, dtype=np.int64)
    overflow = np.zeros(n, dtype=np.bool_)

    for t in range(1, n):
        if not valid[t - 1] or not valid[t]:
            continue

        raw = basis_q[t] - prediction_q[t]
        clipped = clip_i64(raw, Q_MIN, Q_MAX)

        if clipped != raw:
            overflow[t] = True

        residual_q[t] = clipped

    return residual_q, overflow


@njit(cache=True)
def ewma_fixed_nb(residual_q, k_q, lam_q, rounding_mode):
    n = residual_q.shape[0]
    variance_q = np.zeros(n, dtype=np.int64)
    overflow = np.zeros(n, dtype=np.bool_)

    if n == 0:
        return variance_q, overflow

    # residual_q is Q8.24.
    # residual^2 has scale 2^48.
    # variance_q has scale 2^(22+24)=2^46.
    # Therefore residual_q^2 >> 2 gives variance_q units.
    r0 = residual_q[0]
    r0_sq = np.int64(r0) * np.int64(r0)

    if rounding_mode == 0:
        raw0 = r0_sq >> 2
    else:
        raw0 = (r0_sq + 2) >> 2

    variance_q[0] = clip_i64(raw0, 0, Q_MAX)

    # k_q and lambda_q are Q8.24.
    # k2_q is also Q8.24 after the multiplication.
    k2_q = mul_shift_signed(k_q, k_q, Q_BITS, rounding_mode)
    one_minus_q = Q_SCALE - lam_q

    for t in range(1, n):
        r = residual_q[t]
        r_sq = np.int64(r) * np.int64(r)

        if rounding_mode == 0:
            r2_q = r_sq >> 2
        else:
            r2_q = (r_sq + 2) >> 2

        limit_q = mul_shift_signed(
            k2_q,
            variance_q[t - 1],
            Q_BITS,
            rounding_mode,
        )

        if r2_q < limit_q:
            contribution_q = r2_q
        else:
            contribution_q = limit_q

        decay_q = mul_shift_signed(
            one_minus_q,
            variance_q[t - 1],
            Q_BITS,
            rounding_mode,
        )

        injected_q = mul_shift_signed(
            lam_q,
            contribution_q,
            Q_BITS,
            rounding_mode,
        )

        raw = decay_q + injected_q
        clipped = clip_i64(raw, 0, Q_MAX)

        if clipped != raw:
            overflow[t] = True

        variance_q[t] = clipped

    return variance_q, overflow


@njit(cache=True)
def signal_fixed_nb(z_q, valid, entry_q, exit_q):
    n = z_q.shape[0]
    signal = np.zeros(n, dtype=np.int8)
    position = 0

    for i in range(n):
        if not valid[i]:
            signal[i] = position
            continue

        z = z_q[i]

        if position == 0:
            if z >= entry_q:
                position = -1
            elif z <= -entry_q:
                position = 1
        elif position == 1:
            if z >= -exit_q:
                position = 0
        elif position == -1:
            if z <= exit_q:
                position = 0

        signal[i] = position

    return signal


def generate_ideal_rsqrt_lut():
    """Generate the same packed 56-bit LUT format as the RTL generator."""
    words = np.zeros(RSQRT_LUT_ENTRIES, dtype=np.int64)
    mask28 = (1 << 28) - 1

    for parity in range(2):
        for i in range(RSQRT_LUT_SIZE_PER_PARITY):
            m0 = 1.0 + i / RSQRT_LUT_SIZE_PER_PARITY
            m1 = 1.0 + (i + 1) / RSQRT_LUT_SIZE_PER_PARITY

            if parity == 0:
                y0 = 1.0 / math.sqrt(m0)
                y1 = 1.0 / math.sqrt(m1)
            else:
                y0 = 1.0 / math.sqrt(2.0 * m0)
                y1 = 1.0 / math.sqrt(2.0 * m1)

            y0_i = int(round(y0 * RSQRT_LUT_OUT_SCALE)) & mask28
            delta_i = (int(round(y1 * RSQRT_LUT_OUT_SCALE)) -
                       int(round(y0 * RSQRT_LUT_OUT_SCALE))) & mask28

            words[parity * RSQRT_LUT_SIZE_PER_PARITY + i] = (
                (np.int64(y0_i) << 28) | np.int64(delta_i)
            )

    return words


def load_rsqrt_lut(mem_path):
    if mem_path is None:
        print()
        print("WARNING: no --lut-file supplied; using an ideal-generated packed LUT.")
        return generate_ideal_rsqrt_lut()

    path = Path(mem_path)
    if not path.exists():
        raise SystemExit(f"--lut-file {path} does not exist.")

    values = []
    for line in path.read_text().splitlines():
        line = line.split("//", 1)[0].split("#", 1)[0].strip()
        if line:
            values.append(int(line, 16))

    if len(values) != RSQRT_LUT_ENTRIES:
        raise SystemExit(
            f"{path} contains {len(values)} entries; "
            f"expected {RSQRT_LUT_ENTRIES} entries."
        )

    max_word = (1 << RSQRT_LUT_WORD_BITS) - 1
    if any(v < 0 or v > max_word for v in values):
        raise SystemExit(
            f"{path} contains a value outside the {RSQRT_LUT_WORD_BITS}-bit range."
        )

    print()
    print(f"Loaded RTL LUT: {path}")
    print(f"LUT entries: {len(values):,}")
    print("LUT word format: {y0[27:0], delta[27:0]}")
    print("LUT ordering: parity 0 [0:1023], parity 1 [1024:2047]")

    return np.asarray(values, dtype=np.int64)


@njit(cache=True, inline="always")
def bit_length_u64(x):
    n = 0

    if x >= (1 << 32):
        x >>= 32
        n += 32
    if x >= (1 << 16):
        x >>= 16
        n += 16
    if x >= (1 << 8):
        x >>= 8
        n += 8
    if x >= (1 << 4):
        x >>= 4
        n += 4
    if x >= (1 << 2):
        x >>= 2
        n += 2
    if x >= (1 << 1):
        x >>= 1
        n += 1
    if x >= 1:
        n += 1

    return n


@njit(cache=True, parallel=True)
def rsqrt_lut_kernel(variance_q, lut, interpolate, frac_bits, rounding_mode, out_max):
    """Exact software model of the packed 56-bit 11-bit-address LUT architecture."""
    n = variance_q.shape[0]
    out = np.zeros(n, dtype=np.int64)
    overflow = np.zeros(n, dtype=np.bool_)

    frac_mask = (np.int64(1) << frac_bits) - 1
    field_mask = (np.int64(1) << 28) - 1
    sign_bit = np.int64(1) << 27

    for i in prange(n):
        x = variance_q[i]
        if x <= 0:
            out[i] = 0
            continue

        nb = bit_length_u64(x)
        msb = nb - 1
        k = msb >> 1
        parity = msb & 1

        rem = x - (np.int64(1) << msb)

        if msb >= RSQRT_MANT_BITS:
            f = rem >> (msb - RSQRT_MANT_BITS)
        else:
            f = rem << (RSQRT_MANT_BITS - msb)

        idx = f >> frac_bits
        frac = f & frac_mask

        # The 11-bit ROM address is {parity, idx}.
        address = parity * RSQRT_LUT_SIZE_PER_PARITY + idx
        word = lut[address]

        y0 = (word >> 28) & field_mask
        delta = word & field_mask

        # delta is signed two's-complement Q1.27.
        if delta & sign_bit:
            delta -= np.int64(1) << 28

        if interpolate:
            product = delta * frac
            if rounding_mode == 0:
                interp = product >> frac_bits
            else:
                half = np.int64(1) << (frac_bits - 1)
                if product >= 0:
                    interp = (product + half) >> frac_bits
                else:
                    interp = -((-product + half) >> frac_bits)
            y = y0 + interp
        else:
            y = y0

        # variance_q represents variance * 2^46. Therefore converting
        # rsqrt(x) back to rsqrt(variance) contributes 2^23. The output
        # convention contributes Q_SCALE / RSQRT_SCALE = 2^8.
        # y is Q1.27, so the net scale is: 2^23 * 2^8 / 2^27 = 2^4.
        # Thus result = y * 2^(4-k).
        shift = k - 4

        if shift <= 0:
            result = y << (-shift)
        elif rounding_mode == 0:
            result = y >> shift
        else:
            result = (y + (np.int64(1) << (shift - 1))) >> shift

        if result > out_max:
            result = out_max
            overflow[i] = True
        elif result < 0:
            result = 0
            overflow[i] = True

        out[i] = result

    return out, overflow


def rsqrt_fixed_lut(variance_q, lut, interpolate, rounding_mode):
    variance_q = np.ascontiguousarray(
        np.clip(variance_q, 0, None), dtype=np.int64
    )
    return rsqrt_lut_kernel(
        variance_q,
        lut,
        interpolate,
        RSQRT_FRAC_BITS,
        rounding_mode,
        Q_MAX,
    )


def rsqrt_fixed_ideal(variance_q):
    variance = dequantize_scaled_variance(variance_q)
    variance = np.maximum(variance, 1e-18)
    rsqrt = 1.0 / np.sqrt(variance)
    return quantize_q824(rsqrt * (Q_SCALE / RSQRT_SCALE))


def build_tick_basis_float(ticks):
    return build_tick_basis_float_nb(
        np.ascontiguousarray(ticks["symbol_id"]),
        np.ascontiguousarray(ticks["log_q"]).astype(np.int64),
    )


def build_tick_basis_fixed(ticks):
    return build_tick_basis_fixed_nb(
        np.ascontiguousarray(ticks["symbol_id"]),
        np.ascontiguousarray(ticks["log_q"]).astype(np.int64),
    )


def pnl_from_basis(basis, signal):
    if len(basis) < 2:
        return np.zeros(0, dtype=np.float64)

    position = signal[:-1]
    basis_change = basis[1:] - basis[:-1]

    n = min(len(position), len(basis_change))

    return position[:n] * basis_change[:n]


def generate_float_reference_staged(
    ticks,
    a,
    b,
    k,
    lam,
    entry,
    exit_threshold,
):
    timings = {}
    total_start = time.perf_counter()

    t0 = time.perf_counter()
    basis, valid = build_tick_basis_float(ticks)
    timings["basis"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    prediction = ou_prediction_float_nb(basis, a, b)
    timings["ou_prediction"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    residual = residual_float_nb(basis, prediction, valid)
    timings["residual"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    variance = ewma_float_nb(residual, k, lam)
    timings["ewma_variance"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    variance_safe = np.maximum(variance, 1e-18)
    std = np.sqrt(variance_safe)
    rsqrt = 1.0 / std
    timings["rsqrt"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    z_raw = residual * rsqrt
    z = np.clip(z_raw, -Z_LIMIT, Z_LIMIT)
    timings["z_score"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    signal = signal_float_nb(
        z,
        entry,
        exit_threshold,
        valid,
    )
    timings["fsm"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    pnl = pnl_from_basis(basis, signal)
    timings["pnl"] = time.perf_counter() - t0

    timings["total"] = time.perf_counter() - total_start

    return {
        "basis": basis,
        "prediction": prediction,
        "residual": residual,
        "variance": variance,
        "std": std,
        "rsqrt": rsqrt,
        "z_raw": z_raw,
        "z": z,
        "signal": signal,
        "pnl": pnl,
        "valid": valid,
    }, timings


def generate_fixed_reference_staged(
    ticks,
    a,
    b,
    k,
    lam,
    entry,
    exit_threshold,
    lut,
    mode,
    rounding_mode,
):
    timings = {}
    total_start = time.perf_counter()

    t0 = time.perf_counter()
    basis_q, valid, basis_overflow = build_tick_basis_fixed(ticks)
    timings["basis"] = time.perf_counter() - t0

    a_q = quantize_scalar(a)
    b_q = quantize_scalar(b)
    k_q = quantize_scalar(k)
    lam_q = quantize_scalar(lam)
    entry_q = quantize_scalar(entry)
    exit_q = quantize_scalar(exit_threshold)

    t0 = time.perf_counter()
    prediction_q, prediction_overflow = ou_prediction_fixed_nb(
        basis_q,
        valid,
        a_q,
        b_q,
        rounding_mode,
    )
    timings["ou_prediction"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    residual_q, residual_overflow = residual_fixed_nb(
        basis_q,
        prediction_q,
        valid,
    )
    timings["residual"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    variance_q, variance_overflow = ewma_fixed_nb(
        residual_q,
        k_q,
        lam_q,
        rounding_mode,
    )
    timings["ewma_variance"] = time.perf_counter() - t0

    t0 = time.perf_counter()

    if mode == "ideal":
        rsqrt_q = rsqrt_fixed_ideal(variance_q)
        rsqrt_overflow = np.zeros(
            len(variance_q),
            dtype=np.bool_,
        )
    else:
        rsqrt_q, rsqrt_overflow = rsqrt_fixed_lut(
            variance_q,
            lut,
            mode == "interp",
            rounding_mode,
        )

    timings["rsqrt"] = time.perf_counter() - t0

    t0 = time.perf_counter()

    residual_float = dequantize_q824(residual_q)
    rsqrt_float = dequantize_scaled_rsqrt(rsqrt_q)

    z_raw_float = residual_float * rsqrt_float
    z_raw_q = quantize_q824(z_raw_float)

    z_value = np.clip(
        dequantize_q824(z_raw_q),
        -Z_LIMIT,
        Z_LIMIT,
    )

    z_q = quantize_q824(z_value)

    timings["z_score"] = time.perf_counter() - t0

    t0 = time.perf_counter()

    signal = signal_fixed_nb(
        z_q,
        valid,
        entry_q,
        exit_q,
    )

    timings["fsm"] = time.perf_counter() - t0

    t0 = time.perf_counter()

    basis = dequantize_q824(basis_q)
    pnl = pnl_from_basis(basis, signal)

    timings["pnl"] = time.perf_counter() - t0

    timings["total"] = time.perf_counter() - total_start

    return {
        "basis_q": basis_q,
        "prediction_q": prediction_q,
        "residual_q": residual_q,
        "variance_q": variance_q,
        "rsqrt_q": rsqrt_q,
        "z_raw_q": z_raw_q,
        "z_q": z_q,
        "signal": signal,
        "pnl": pnl,
        "valid": valid,
        "basis_overflow": basis_overflow,
        "prediction_overflow": prediction_overflow,
        "residual_overflow": residual_overflow,
        "variance_overflow": variance_overflow,
        "rsqrt_overflow": rsqrt_overflow,
    }, timings


def warmup_numba(lut, rounding_mode):
    sym = np.array([0, 1, 0, 1], dtype=np.uint8)
    logq = np.array([1000, 1010, 1020, 1030], dtype=np.int64)

    build_tick_basis_float_nb(sym, logq)
    build_tick_basis_fixed_nb(sym, logq)

    basis = np.array([0.0, 0.1, 0.2, 0.15], dtype=np.float64)
    valid = np.array([False, True, True, True], dtype=np.bool_)

    ou_prediction_float_nb(basis, 0.5, 0.01)

    prediction_q = quantize_q824(basis)
    ou_prediction_fixed_nb(
        prediction_q,
        valid,
        quantize_scalar(0.5),
        quantize_scalar(0.01),
        rounding_mode,
    )

    residual = np.array(
        [0.0, 0.01, -0.02, 0.015],
        dtype=np.float64,
    )

    ewma_float_nb(residual, 2.0, 0.9)

    residual_q = quantize_q824(residual)

    variance_q, _ = ewma_fixed_nb(
        residual_q,
        quantize_scalar(2.0),
        quantize_scalar(0.9),
        rounding_mode,
    )

    z = np.array([0.0, 1.6, -1.6, 0.0], dtype=np.float64)
    signal_float_nb(z, 1.5, 0.0, valid)

    signal_fixed_nb(
        quantize_q824(z),
        valid,
        quantize_scalar(1.5),
        quantize_scalar(0.0),
    )
    rsqrt_fixed_lut(variance_q, lut, False, rounding_mode)
    rsqrt_fixed_lut(variance_q, lut, True, rounding_mode)


def repeat_stats(fn, repeats, *args):
    first_result, first_timing = fn(*args)

    warm = []

    for _ in range(repeats):
        _, timing = fn(*args)
        warm.append(timing)

    stages = list(first_timing.keys())

    best = {
        s: float(np.min([r[s] for r in warm]))
        for s in stages
    }

    median = {
        s: float(np.median([r[s] for r in warm]))
        for s in stages
    }

    mean = {
        s: float(np.mean([r[s] for r in warm]))
        for s in stages
    }

    return first_result, {
        "first_execution": first_timing,
        "warm_best": best,
        "warm_median": median,
        "warm_mean": mean,
    }


def percentiles(abs_error):
    if abs_error.size == 0:
        return {
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "p99_9": 0.0,
        }

    p50, p95, p99, p999 = np.percentile(
        abs_error,
        [50, 95, 99, 99.9],
    )

    return {
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "p99_9": float(p999),
    }


def metric_report(name, fixed, reference, decoder):
    n = min(len(fixed), len(reference))

    if n == 0:
        return {}

    fixed_value = decoder(fixed[:n])
    reference_value = np.asarray(
        reference[:n],
        dtype=np.float64,
    )

    error = fixed_value - reference_value
    abs_error = np.abs(error)

    relative_error = abs_error / np.maximum(
        np.abs(reference_value),
        1e-18,
    )

    return {
        "name": name,
        "samples": int(n),
        "max_abs_error": float(np.max(abs_error)),
        "mean_abs_error": float(np.mean(abs_error)),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "max_relative_error": float(np.max(relative_error)),
        "percentile_abs_error": percentiles(abs_error),
    }


def performance_metrics(pnl, signal):
    if len(pnl) == 0:
        return {}

    total_pnl = float(np.sum(pnl))
    mean_pnl = float(np.mean(pnl))
    std_pnl = (
        float(np.std(pnl, ddof=1))
        if len(pnl) > 1
        else 0.0
    )

    equity = np.cumsum(pnl)
    running_max = np.maximum.accumulate(equity)
    drawdown = running_max - equity

    changes = np.diff(
        np.concatenate(
            [np.array([0], dtype=np.int8), signal]
        )
    )

    winning = int(np.sum(pnl > 0))
    losing = int(np.sum(pnl < 0))

    return {
        "total_pnl": total_pnl,
        "mean_pnl_per_tick": mean_pnl,
        "std_pnl_per_tick": std_pnl,
        "max_drawdown": float(np.max(drawdown)),
        "signal_nonzero_ticks": int(np.sum(signal != 0)),
        "signal_long_ticks": int(np.sum(signal == 1)),
        "signal_short_ticks": int(np.sum(signal == -1)),
        "winning_pnl_ticks": winning,
        "losing_pnl_ticks": losing,
        "win_rate_pct": float(
            100.0 * winning / max(winning + losing, 1)
        ),
        "position_changes": int(np.sum(changes != 0)),
    }


def compare_fixed_to_float(fixed, reference):
    reports = [
        metric_report(
            "basis",
            fixed["basis_q"],
            reference["basis"],
            dequantize_q824,
        ),
        metric_report(
            "prediction",
            fixed["prediction_q"],
            reference["prediction"],
            dequantize_q824,
        ),
        metric_report(
            "residual",
            fixed["residual_q"],
            reference["residual"],
            dequantize_q824,
        ),
        metric_report(
            "variance",
            fixed["variance_q"],
            reference["variance"],
            dequantize_scaled_variance,
        ),
        metric_report(
            "rsqrt",
            fixed["rsqrt_q"],
            reference["rsqrt"],
            dequantize_scaled_rsqrt,
        ),
        metric_report(
            "z_raw",
            fixed["z_raw_q"],
            reference["z_raw"],
            dequantize_q824,
        ),
        metric_report(
            "z",
            fixed["z_q"],
            reference["z"],
            dequantize_q824,
        ),
    ]

    n = min(
        len(fixed["signal"]),
        len(reference["signal"]),
    )

    mismatch = fixed["signal"][:n] != reference["signal"][:n]
    mismatch_count = int(np.sum(mismatch))

    pnl_n = min(
        len(fixed["pnl"]),
        len(reference["pnl"]),
    )

    fixed_pnl = float(
        np.sum(fixed["pnl"][:pnl_n])
    )

    reference_pnl = float(
        np.sum(reference["pnl"][:pnl_n])
    )

    return {
        "intermediate_metrics": reports,
        "signal": {
            "samples": int(n),
            "mismatches": mismatch_count,
            "mismatch_rate_pct": (
                100.0 * mismatch_count / max(n, 1)
            ),
        },
        "pnl": {
            "fixed_pnl": fixed_pnl,
            "reference_pnl": reference_pnl,
            "difference": fixed_pnl - reference_pnl,
            "absolute_difference": abs(
                fixed_pnl - reference_pnl
            ),
            "relative_difference_pct": (
                100.0
                * abs(fixed_pnl - reference_pnl)
                / max(abs(reference_pnl), 1e-18)
            ),
        },
    }


def rsqrt_metrics(baseline, candidate):
    error = candidate - baseline
    abs_error = np.abs(error)

    relative_error = abs_error / np.maximum(
        np.abs(baseline),
        1e-18,
    )

    return {
        "max_abs_error": float(np.max(abs_error)),
        "mean_abs_error": float(np.mean(abs_error)),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "max_relative_error": float(np.max(relative_error)),
        "percentile_abs_error": percentiles(abs_error),
    }


def z_metrics(baseline, candidate):
    error = candidate - baseline
    abs_error = np.abs(error)

    return {
        "max_abs_error": float(np.max(abs_error)),
        "mean_abs_error": float(np.mean(abs_error)),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "percentile_abs_error": percentiles(abs_error),
    }


def first_mismatches(
    ticks,
    baseline,
    candidate,
    n,
):
    indices = np.nonzero(
        baseline["signal"] != candidate["signal"]
    )[0]

    rows = []

    for i in indices[:n]:
        rows.append(
            {
                "tick_index": int(i),
                "timestamp_rel_ms": int(
                    ticks["ts_rel"][i]
                ),
                "variance": float(
                    dequantize_scaled_variance(
                        baseline["variance_q"][i]
                    )
                ),
                "rsqrt_baseline": float(
                    dequantize_scaled_rsqrt(
                        baseline["rsqrt_q"][i]
                    )
                ),
                "rsqrt_candidate": float(
                    dequantize_scaled_rsqrt(
                        candidate["rsqrt_q"][i]
                    )
                ),
                "z_baseline": float(
                    dequantize_q824(
                        baseline["z_q"][i]
                    )
                ),
                "z_candidate": float(
                    dequantize_q824(
                        candidate["z_q"][i]
                    )
                ),
                "signal_baseline": int(
                    baseline["signal"][i]
                ),
                "signal_candidate": int(
                    candidate["signal"][i]
                ),
            }
        )

    return rows


def rsqrt_error_cascade(
    ticks,
    fixed_prefix,
    lut,
    entry,
    exit_threshold,
    rounding_mode,
    mismatch_n,
):
    variance_q = fixed_prefix["variance_q"]

    rsqrt_ideal_q = rsqrt_fixed_ideal(
        variance_q
    )

    rsqrt_lut_q, overflow_lut = rsqrt_fixed_lut(
        variance_q,
        lut,
        False,
        rounding_mode,
    )

    rsqrt_interp_q, overflow_interp = rsqrt_fixed_lut(
        variance_q,
        lut,
        True,
        rounding_mode,
    )

    results = {}

    for name, rsqrt_q in (
        ("ideal", rsqrt_ideal_q),
        ("lut", rsqrt_lut_q),
        ("interp", rsqrt_interp_q),
    ):
        residual = dequantize_q824(
            fixed_prefix["residual_q"]
        )

        rsqrt = dequantize_scaled_rsqrt(
            rsqrt_q
        )

        z_raw_q = quantize_q824(
            residual * rsqrt
        )

        z_q = quantize_q824(
            np.clip(
                dequantize_q824(z_raw_q),
                -Z_LIMIT,
                Z_LIMIT,
            )
        )

        signal = signal_fixed_nb(
            z_q,
            fixed_prefix["valid"],
            quantize_scalar(entry),
            quantize_scalar(exit_threshold),
        )

        basis = dequantize_q824(
            fixed_prefix["basis_q"]
        )

        pnl = pnl_from_basis(
            basis,
            signal,
        )

        results[name] = {
            "rsqrt_q": rsqrt_q,
            "z_raw_q": z_raw_q,
            "z_q": z_q,
            "signal": signal,
            "pnl": pnl,
        }

    baseline = results["ideal"]

    rows = []
    localization = {}

    baseline_rsqrt = dequantize_scaled_rsqrt(
        baseline["rsqrt_q"]
    )

    baseline_z = dequantize_q824(
        baseline["z_q"]
    )

    baseline_pnl = float(
        np.sum(baseline["pnl"])
    )

    for name in ("lut", "interp"):
        current = results[name]

        current_rsqrt = dequantize_scaled_rsqrt(
            current["rsqrt_q"]
        )

        current_z = dequantize_q824(
            current["z_q"]
        )

        current_pnl = float(
            np.sum(current["pnl"])
        )

        mismatches = int(
            np.sum(
                current["signal"]
                != baseline["signal"]
            )
        )

        pnl_diff = current_pnl - baseline_pnl

        rows.append(
            {
                "stage": name,
                "rsqrt": rsqrt_metrics(
                    baseline_rsqrt,
                    current_rsqrt,
                ),
                "z_score": z_metrics(
                    baseline_z,
                    current_z,
                ),
                "signal_mismatches": mismatches,
                "signal_mismatch_rate_pct": (
                    100.0
                    * mismatches
                    / max(
                        len(baseline["signal"]),
                        1,
                    )
                ),
                "pnl": current_pnl,
                "pnl_diff_vs_ideal": pnl_diff,
                "pnl_relative_diff_pct": (
                    100.0
                    * abs(pnl_diff)
                    / max(abs(baseline_pnl), 1e-18)
                ),
            }
        )

        localization[name] = first_mismatches(
            ticks,
            baseline,
            current,
            mismatch_n,
        )

    return (
        rows,
        results,
        localization,
        overflow_lut,
        overflow_interp,
    )


PIPELINE_STAGES = [
    "basis",
    "ou_prediction",
    "residual",
    "ewma_variance",
    "rsqrt",
    "z_score",
    "fsm",
    "pnl",
]


def print_accuracy_table(reports):
    print()
    print("=" * 105)
    print("Q8.24 IDEAL RSQRT VS FLOAT64")
    print("=" * 105)

    print(
        f"{'Stage':<16}"
        f"{'Max Abs':>16}"
        f"{'Mean Abs':>16}"
        f"{'RMSE':>16}"
        f"{'P99 Abs':>16}"
    )

    for r in reports:
        print(
            f"{r['name']:<16}"
            f"{r['max_abs_error']:>16.6e}"
            f"{r['mean_abs_error']:>16.6e}"
            f"{r['rmse']:>16.6e}"
            f"{r['percentile_abs_error']['p99']:>16.6e}"
        )


def print_cascade_table(rows):
    print()
    print("=" * 125)
    print("RSQRT ERROR CASCADE")
    print("Ideal vs 11-bit LUT vs 11-bit LUT + interpolation")
    print("=" * 125)

    print(
        f"{'Mode':<10}"
        f"{'Max RSQRT':>15}"
        f"{'MAE RSQRT':>15}"
        f"{'RMSE RSQRT':>15}"
        f"{'Max Z':>15}"
        f"{'Mismatch':>13}"
        f"{'Mismatch %':>13}"
        f"{'PnL diff':>15}"
    )

    for row in rows:
        r = row["rsqrt"]
        z = row["z_score"]

        print(
            f"{row['stage']:<10}"
            f"{r['max_abs_error']:>15.6e}"
            f"{r['mean_abs_error']:>15.6e}"
            f"{r['rmse']:>15.6e}"
            f"{z['max_abs_error']:>15.6e}"
            f"{row['signal_mismatches']:>13,}"
            f"{row['signal_mismatch_rate_pct']:>12.6f}%"
            f"{row['pnl_diff_vs_ideal']:>15.6e}"
        )


def print_stage_table(
    float_timing,
    fixed_timing,
    n_ticks,
):
    print()
    print("=" * 105)
    print(
        f"SOFTWARE STAGE TIMING "
        f"(warm median, {n_ticks:,} ticks)"
    )
    print("=" * 105)

    print(
        f"{'Stage':<18}"
        f"{'Float64 ns/tick':>20}"
        f"{'Q8.24 ideal':>18}"
        f"{'Q8.24 LUT':>18}"
        f"{'Q8.24 interp':>18}"
    )

    for stage in PIPELINE_STAGES:
        values = [
            float_timing[stage] * 1e9 / n_ticks,
            fixed_timing["ideal"][stage] * 1e9 / n_ticks,
            fixed_timing["lut"][stage] * 1e9 / n_ticks,
            fixed_timing["interp"][stage] * 1e9 / n_ticks,
        ]

        print(
            f"{stage:<18}"
            f"{values[0]:>20.3f}"
            f"{values[1]:>18.3f}"
            f"{values[2]:>18.3f}"
            f"{values[3]:>18.3f}"
        )

    print("-" * 105)

    values = [
        float_timing["total"] * 1e9 / n_ticks,
        fixed_timing["ideal"]["total"] * 1e9 / n_ticks,
        fixed_timing["lut"]["total"] * 1e9 / n_ticks,
        fixed_timing["interp"]["total"] * 1e9 / n_ticks,
    ]

    print(
        f"{'E2E software cost':<18}"
        f"{values[0]:>20.3f}"
        f"{values[1]:>18.3f}"
        f"{values[2]:>18.3f}"
        f"{values[3]:>18.3f}"
    )



def generate_fixed_reference_sqrt_staged(
    ticks,
    a,
    b,
    k,
    lam,
    entry,
    exit_threshold,
    rounding_mode,
):
    timings = {}
    total_start = time.perf_counter()

    t0 = time.perf_counter()
    basis_q, valid, basis_overflow = build_tick_basis_fixed(ticks)
    timings["basis"] = time.perf_counter() - t0

    a_q = quantize_scalar(a)
    b_q = quantize_scalar(b)
    k_q = quantize_scalar(k)
    lam_q = quantize_scalar(lam)
    entry_q = quantize_scalar(entry)
    exit_q = quantize_scalar(exit_threshold)

    t0 = time.perf_counter()
    prediction_q, prediction_overflow = ou_prediction_fixed_nb(
        basis_q, valid, a_q, b_q, rounding_mode
    )
    timings["ou_prediction"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    residual_q, residual_overflow = residual_fixed_nb(
        basis_q, prediction_q, valid
    )
    timings["residual"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    variance_q, variance_overflow = ewma_fixed_nb(
        residual_q, k_q, lam_q, rounding_mode
    )
    timings["ewma_variance"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    variance = np.maximum(
        dequantize_scaled_variance(variance_q),
        1e-18,
    )
    std = np.sqrt(variance)
    rsqrt = 1.0 / std
    timings["sqrt_rsqrt"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    residual = dequantize_q824(residual_q)
    z_raw = residual * rsqrt
    z_raw_q = quantize_q824(z_raw)
    z = np.clip(dequantize_q824(z_raw_q), -Z_LIMIT, Z_LIMIT)
    z_q = quantize_q824(z)
    timings["z_score"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    signal = signal_fixed_nb(
        z_q, valid, entry_q, exit_q
    )
    timings["fsm"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    basis = dequantize_q824(basis_q)
    pnl = pnl_from_basis(basis, signal)
    timings["pnl"] = time.perf_counter() - t0

    timings["total"] = time.perf_counter() - total_start

    return {
        "basis_q": basis_q,
        "prediction_q": prediction_q,
        "residual_q": residual_q,
        "variance_q": variance_q,
        "std": std,
        "rsqrt": rsqrt,
        "z_raw_q": z_raw_q,
        "z_q": z_q,
        "signal": signal,
        "pnl": pnl,
        "valid": valid,
        "basis_overflow": basis_overflow,
        "prediction_overflow": prediction_overflow,
        "residual_overflow": residual_overflow,
        "variance_overflow": variance_overflow,
    }, timings


def fixed_vs_float_report(fixed, reference):
    reports = []
    pairs = [
        ("basis", fixed["basis_q"], reference["basis"], dequantize_q824),
        ("prediction", fixed["prediction_q"], reference["prediction"], dequantize_q824),
        ("residual", fixed["residual_q"], reference["residual"], dequantize_q824),
        ("variance", fixed["variance_q"], reference["variance"], dequantize_scaled_variance),
        ("rsqrt", fixed["rsqrt"], reference["rsqrt"], lambda x: np.asarray(x, dtype=np.float64)),
        ("z_raw", fixed["z_raw_q"], reference["z_raw"], dequantize_q824),
        ("z", fixed["z_q"], reference["z"], dequantize_q824),
    ]

    for name, candidate, ref, decoder in pairs:
        n = min(len(candidate), len(ref))
        if n == 0:
            continue
        candidate_v = decoder(candidate[:n])
        ref_v = np.asarray(ref[:n], dtype=np.float64)
        error = candidate_v - ref_v
        abs_error = np.abs(error)
        reports.append({
            "name": name,
            "samples": int(n),
            "max_abs_error": float(np.max(abs_error)),
            "mean_abs_error": float(np.mean(abs_error)),
            "rmse": float(np.sqrt(np.mean(error * error))),
            "p99_abs_error": float(np.percentile(abs_error, 99)),
        })

    n = min(len(fixed["signal"]), len(reference["signal"]))
    mismatches = int(np.sum(fixed["signal"][:n] != reference["signal"][:n]))

    pnl_n = min(len(fixed["pnl"]), len(reference["pnl"]))
    fixed_pnl = float(np.sum(fixed["pnl"][:pnl_n]))
    reference_pnl = float(np.sum(reference["pnl"][:pnl_n]))
    diff = fixed_pnl - reference_pnl

    return {
        "intermediate_metrics": reports,
        "signal_mismatches": mismatches,
        "signal_mismatch_rate_pct": 100.0 * mismatches / max(n, 1),
        "signal_agreement_pct": 100.0 * (1.0 - mismatches / max(n, 1)),
        "fixed_pnl": fixed_pnl,
        "reference_pnl": reference_pnl,
        "pnl_difference": diff,
        "pnl_relative_difference_pct": 100.0 * abs(diff) / max(abs(reference_pnl), 1e-18),
    }


def print_reference_metrics(report):
    print()
    print("=" * 100)
    print("Q8.24 FIXED-POINT REFERENCE VS FLOAT64 — INTERNAL SQRT")
    print("=" * 100)
    print(f"{'Stage':<14} {'Max Abs':>16} {'Mean Abs':>16} {'RMSE':>16} {'P99 Abs':>16}")
    for r in report["intermediate_metrics"]:
        print(
            f"{r['name']:<14} "
            f"{r['max_abs_error']:>16.6e} "
            f"{r['mean_abs_error']:>16.6e} "
            f"{r['rmse']:>16.6e} "
            f"{r['p99_abs_error']:>16.6e}"
        )

    print()
    print("SIGNAL ACCURACY")
    print(f"Mismatches     = {report['signal_mismatches']:,}")
    print(f"Mismatch rate  = {report['signal_mismatch_rate_pct']:.8f}%")
    print(f"Agreement      = {report['signal_agreement_pct']:.8f}%")

    print()
    print("PNL ACCURACY")
    print(f"Float64 PnL    = {report['reference_pnl']:.12e}")
    print(f"Q8.24 PnL      = {report['fixed_pnl']:.12e}")
    print(f"Difference     = {report['pnl_difference']:.12e}")
    print(f"Relative       = {report['pnl_relative_difference_pct']:.8f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--training-ou", required=True, type=Path)
    parser.add_argument("--lambda", dest="lambda_value", type=float, default=0.90)
    parser.add_argument("--k", type=float, default=2.0)
    parser.add_argument("--entry", type=float, default=1.5)
    parser.add_argument("--exit", dest="exit_threshold", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-slices", type=int, default=None)
    parser.add_argument("--rounding", choices=("trunc", "nearest"), default="trunc")
    parser.add_argument("--fpga-clock-mhz", type=float, default=None)
    parser.add_argument("--fpga-cycles", type=int, default=None)
    parser.add_argument("--lut-file", type=Path, default=None,
                        help="Accepted for command compatibility; NOT used by this mathematical reference.")
    parser.add_argument("--outdir", type=Path, default=Path("../data/fpga/processed"))
    args = parser.parse_args()

    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")
    if args.max_slices is not None and args.max_slices < 1:
        raise SystemExit("--max-slices must be >= 1")

    args.outdir.mkdir(parents=True, exist_ok=True)
    rounding_mode = 0 if args.rounding == "trunc" else 1

    print("=" * 100)
    print("TICK-LEVEL Q8.24 REFERENCE — INTERNAL SQRT, NO LUT")
    print("=" * 100)
    print()
    print("REFERENCE CONFIGURATION")
    print("Q format              = Q8.24")
    print(f"Q scale               = 2^{Q_BITS}")
    print(f"Variance scale        = 2^{VAR_SCALE_BITS}")
    print("RSQRT/LUT             = NOT USED")
    print("sqrt                   = numpy.sqrt(float64) internally")
    print(f"Z clamp               = +/-{Z_LIMIT}")
    print(f"Fixed-point rounding  = {args.rounding}")
    if args.lut_file:
        print(f"LUT argument          = {args.lut_file} (ignored by this reference)")

    with open(args.training_ou, "r") as f:
        ou_data = json.load(f)
    a = float(ou_data["ou_parameters"]["a"])
    b = float(ou_data["ou_parameters"]["b"])

    files = discover_tick_files(args.bin)
    if args.max_slices is not None:
        files = files[:args.max_slices]
    if not files:
        raise SystemExit("No tick slices selected.")

    print(f"Found {len(files):,} tick slice(s) to process.")
    print(f"a={a:.12f} b={b:.12f} k={args.k:.6f} lambda={args.lambda_value:.6f}")
    print(f"entry={args.entry:.6f} exit={args.exit_threshold:.6f}")

    # The current reference preserves cross-tick state by concatenating the selected slices.
    # Use --max-slices 1 for a memory-safe validation run.
    load_start = time.perf_counter()
    ticks_list = []
    timestamp_resets = 0
    previous_last_ts = None
    for i, file in enumerate(files):
        print(f"Loading {i + 1:>4}/{len(files)} {file.name} ...")
        t = read_ticks(file)
        if t.size:
            first_ts = int(t["ts_rel"][0])
            last_ts = int(t["ts_rel"][-1])
            if previous_last_ts is not None and first_ts <= previous_last_ts:
                timestamp_resets += 1
            previous_last_ts = last_ts
        ticks_list.append(t)
    ticks = ticks_list[0] if len(ticks_list) == 1 else np.concatenate(ticks_list)
    load_time = time.perf_counter() - load_start
    n_ticks = len(ticks)

    print()
    print(f"Total ticks              = {n_ticks:,}")
    print(f"Input bytes              = {n_ticks * TICK_DTYPE.itemsize:,}")
    print(f"Tick record size         = {TICK_DTYPE.itemsize} bytes")
    print(f"Slice timestamp resets   = {timestamp_resets:,}")

    print()
    print("Warming Numba kernels...")
    warm_start = time.perf_counter()
    warmup_numba(np.zeros(RSQRT_LUT_ENTRIES, dtype=np.uint64), rounding_mode)
    compile_time = time.perf_counter() - warm_start
    print(f"Numba warm-up / compilation = {compile_time:.6f} s")

    print()
    print("Generating float64 reference...")
    float_reference, float_stats = repeat_stats(
        generate_float_reference_staged,
        args.repeats,
        ticks, a, b, args.k, args.lambda_value,
        args.entry, args.exit_threshold,
    )

    print("Generating Q8.24 fixed-point reference with internal sqrt...")
    fixed_reference, fixed_stats = repeat_stats(
        generate_fixed_reference_sqrt_staged,
        args.repeats,
        ticks, a, b, args.k, args.lambda_value,
        args.entry, args.exit_threshold, rounding_mode,
    )

    comparison = fixed_vs_float_report(fixed_reference, float_reference)
    print_reference_metrics(comparison)

    float_perf = performance_metrics(float_reference["pnl"], float_reference["signal"])
    fixed_perf = performance_metrics(fixed_reference["pnl"], fixed_reference["signal"])

    float_total = float_stats["warm_median"]["total"]
    fixed_total = fixed_stats["warm_median"]["total"]

    print()
    print("=" * 100)
    print("SOFTWARE PERFORMANCE")
    print("=" * 100)
    print(f"Float64 warm median       = {float_total:.6f} s")
    print(f"Q8.24 sqrt warm median   = {fixed_total:.6f} s")
    print(f"Float64 throughput        = {n_ticks / float_total:,.0f} ticks/s")
    print(f"Q8.24 sqrt throughput    = {n_ticks / fixed_total:,.0f} ticks/s")
    print(f"Float64 amortized cost    = {float_total * 1e9 / n_ticks:.3f} ns/tick")
    print(f"Q8.24 sqrt amortized      = {fixed_total * 1e9 / n_ticks:.3f} ns/tick")
    print("NOTE: software ns/tick is NOT FPGA pipeline latency.")

    if args.fpga_clock_mhz is not None and args.fpga_cycles is not None:
        period = 1000.0 / args.fpga_clock_mhz
        latency = args.fpga_cycles * period
        print()
        print("FPGA PIPELINE METRICS")
        print(f"Clock frequency           = {args.fpga_clock_mhz:.3f} MHz")
        print(f"Pipeline cycles           = {args.fpga_cycles}")
        print(f"Pipeline latency          = {latency:.3f} ns")
        print("II assumption             = 1 tick/cycle")
        print(f"Maximum throughput        = {args.fpga_clock_mhz * 1e6:,.0f} ticks/s")

    print()
    print("=" * 100)
    print("STRATEGY METRICS")
    print("=" * 100)
    print(f"Float64 total PnL         = {float_perf['total_pnl']:.12e}")
    print(f"Q8.24 sqrt total PnL      = {fixed_perf['total_pnl']:.12e}")
    print(f"Float64 max drawdown      = {float_perf['max_drawdown']:.12e}")
    print(f"Q8.24 sqrt max drawdown   = {fixed_perf['max_drawdown']:.12e}")
    print(f"Float64 position changes  = {float_perf['position_changes']:,}")
    print(f"Q8.24 position changes    = {fixed_perf['position_changes']:,}")
    print(f"Q8.24 long ticks          = {fixed_perf['signal_long_ticks']:,}")
    print(f"Q8.24 short ticks         = {fixed_perf['signal_short_ticks']:,}")
    print(f"Q8.24 win rate             = {fixed_perf['win_rate_pct']:.4f}%")

    overflow_stats = {
        "basis_overflow": int(np.sum(fixed_reference["basis_overflow"])),
        "prediction_overflow": int(np.sum(fixed_reference["prediction_overflow"])),
        "residual_overflow": int(np.sum(fixed_reference["residual_overflow"])),
        "variance_overflow": int(np.sum(fixed_reference["variance_overflow"])),
    }

    print()
    print("OVERFLOW / SATURATION")
    for key, value in overflow_stats.items():
        print(f"{key:<24} = {value:,}")

    output_npz = args.outdir / "fixed_point_tick_reference.npz"
    np.savez_compressed(
        output_npz,
        basis=dequantize_q824(fixed_reference["basis_q"]),
        prediction=dequantize_q824(fixed_reference["prediction_q"]),
        residual=dequantize_q824(fixed_reference["residual_q"]),
        variance=dequantize_scaled_variance(fixed_reference["variance_q"]),
        std=fixed_reference["std"],
        rsqrt=fixed_reference["rsqrt"],
        z_raw=dequantize_q824(fixed_reference["z_raw_q"]),
        z=dequantize_q824(fixed_reference["z_q"]),
        signal=fixed_reference["signal"],
        pnl=fixed_reference["pnl"],
        valid=fixed_reference["valid"],
        float_z=float_reference["z"],
        float_signal=float_reference["signal"],
        float_pnl=float_reference["pnl"],
    )

    metadata = {
        "format": "tick_9_byte_Q8.24",
        "reference_type": "Q8.24 fixed-point with internal float64 sqrt",
        "q_frac_bits": Q_BITS,
        "variance_scale_bits": VAR_SCALE_BITS,
        "rounding": args.rounding,
        "rsqrt_lut_used": False,
        "newton_raphson": False,
        "tick_files": [str(x) for x in files],
        "total_ticks": int(n_ticks),
        "valid_basis_ticks": int(np.sum(fixed_reference["valid"])),
        "timestamp_reset_count": int(timestamp_resets),
        "load_seconds": load_time,
        "parameters": {
            "a": a,
            "b": b,
            "k": args.k,
            "lambda": args.lambda_value,
            "entry": args.entry,
            "exit": args.exit_threshold,
        },
        "accuracy_vs_float64": comparison,
        "overflow_stats": overflow_stats,
        "float_performance": float_perf,
        "fixed_performance": fixed_perf,
        "timing": {
            "numba_compile_seconds": compile_time,
            "float64": float_stats,
            "q8_24_sqrt": fixed_stats,
            "software_throughput_ticks_per_second": {
                "float64": n_ticks / float_total,
                "q8_24_sqrt": n_ticks / fixed_total,
            },
            "software_amortized_ns_per_tick": {
                "float64": float_total * 1e9 / n_ticks,
                "q8_24_sqrt": fixed_total * 1e9 / n_ticks,
            },
        },
        "fpga_metrics": (
            {
                "clock_mhz": args.fpga_clock_mhz,
                "pipeline_cycles": args.fpga_cycles,
                "clock_period_ns": 1000.0 / args.fpga_clock_mhz,
                "pipeline_latency_ns": args.fpga_cycles * 1000.0 / args.fpga_clock_mhz,
                "maximum_throughput_ticks_per_second": args.fpga_clock_mhz * 1e6,
                "initiation_interval_cycles": 1,
            }
            if args.fpga_clock_mhz is not None and args.fpga_cycles is not None
            else None
        ),
    }

    output_json = args.outdir / "fixed_point_tick_reference.json"
    output_json.write_text(json.dumps(metadata, indent=2))

    print()
    print("=" * 100)
    print("OUTPUT")
    print("=" * 100)
    print(f"Wrote {output_npz}")
    print(f"Wrote {output_json}")
    print("")
    print("This reference uses sqrt() internally for the RSQRT mathematical operation.")
    print("The LUT is intentionally NOT used in this reference.")
    print("The LUT+interpolation implementation should be validated separately against this reference.")


if __name__ == "__main__":
    main()