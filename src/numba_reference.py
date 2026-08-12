import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

from calibrate_ou import load_log_prices
from fixed_point import FRAC_BITS_DEFAULT


Q_BITS = 24
Q_SCALE = 1 << Q_BITS

VAR_SCALE_BITS = 22
VAR_SCALE = 1 << VAR_SCALE_BITS

RSQRT_SCALE_BITS = 16
RSQRT_SCALE = 1 << RSQRT_SCALE_BITS

Z_LIMIT = 8.0
VARIANCE_FLOOR = 1e-18

# ---------------------------------------------------------------------------
# Performance notes (read this before touching the kernel below)
#
# The original implementation ran three separate full-array passes:
#   1) prediction/residual loop
#   2) clipped_ewma_numba (variance recurrence, re-reads residual)
#   3) std/rsqrt/z/signal loop (re-reads variance and residual)
#
# Each pass streams every element through cache/DRAM again. For a kernel
# this arithmetically light (a handful of FLOPs per bar), that traffic -
# not the math - is the bottleneck. This version fuses everything into a
# single pass: each output array is written exactly once, and the two
# pieces of recurrence state (`v_prev` for the EWMA, `position` for the
# signal FSM) live in scalar registers instead of being re-read from
# memory each iteration.
#
# What was NOT changed:
#   - The recurrence itself (variance -> std -> rsqrt -> z -> signal) is
#     inherently sequential (each step depends on the previous variance
#     and the previous FSM state), so it cannot be vectorized or run
#     with `parallel=True`/`prange` without a parallel-prefix-scan
#     reformulation. For typical dataset sizes here (single-digit
#     millions of bars) a log-depth scan is not worth the added
#     complexity - the fused single-pass version is already
#     memory-bandwidth-bound, and scan-based parallelism would add
#     synchronization overhead that dominates at this size. If your bar
#     counts grow into the hundreds of millions and this becomes a
#     bottleneck, that's the next lever to pull - flag it and we can
#     build it.
#   - Precision: this stays in float64 with no fastmath-driven
#     approximations to sqrt/reciprocal, since this script's job is to
#     be the accuracy reference the fixed-point RTL is checked against.
#     Trading precision for speed here would undermine the thing the
#     script exists to validate.
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True, fastmath=False)
def generate_float_numba(
    basis,
    a,
    b,
    k,
    lam,
    entry,
    exit_threshold,
):
    """Fused, single-pass replacement for the original 3-pass pipeline.

    Same signature and same return order as the original
    `generate_float_numba`, so callers don't need to change.
    """
    n = len(basis)
    m = n - 1

    prediction = np.empty(m, dtype=np.float64)
    residual = np.empty(m, dtype=np.float64)
    variance = np.empty(m, dtype=np.float64)
    std = np.empty(m, dtype=np.float64)
    rsqrt = np.empty(m, dtype=np.float64)
    z_raw = np.empty(m, dtype=np.float64)
    z = np.empty(m, dtype=np.float64)
    signal = np.empty(m, dtype=np.int8)

    if m == 0:
        return prediction, residual, variance, std, rsqrt, z_raw, z, signal

    k2 = k * k
    one_minus_lam = 1.0 - lam

    # ---- t = 0 (seeds the variance recurrence, no clipping applied) ----
    p = a * basis[0] + b
    r = basis[1] - p
    prediction[0] = p
    residual[0] = r

    v = r * r
    variance[0] = v
    v_prev = v

    vv = v if v > VARIANCE_FLOOR else VARIANCE_FLOOR
    sd = math.sqrt(vv)
    rs = 1.0 / sd
    std[0] = sd
    rsqrt[0] = rs

    zr = r * rs
    z_raw[0] = zr

    zc = zr
    if zc > Z_LIMIT:
        zc = Z_LIMIT
    elif zc < -Z_LIMIT:
        zc = -Z_LIMIT
    z[0] = zc

    position = 0
    if zc >= entry:
        position = -1
    elif zc <= -entry:
        position = 1
    signal[0] = position

    # ---- t = 1 .. m-1 (steady-state fused loop) ----
    for t in range(1, m):
        bt = basis[t]
        p = a * bt + b
        r = basis[t + 1] - p
        prediction[t] = p
        residual[t] = r

        r2 = r * r
        limit = k2 * v_prev
        contribution = r2 if r2 < limit else limit
        v = one_minus_lam * v_prev + lam * contribution
        variance[t] = v
        v_prev = v

        vv = v if v > VARIANCE_FLOOR else VARIANCE_FLOOR
        sd = math.sqrt(vv)
        rs = 1.0 / sd
        std[t] = sd
        rsqrt[t] = rs

        zr = r * rs
        z_raw[t] = zr

        zc = zr
        if zc > Z_LIMIT:
            zc = Z_LIMIT
        elif zc < -Z_LIMIT:
            zc = -Z_LIMIT
        z[t] = zc

        if position == 0:
            if zc >= entry:
                position = -1
            elif zc <= -entry:
                position = 1
        elif position == 1:
            if zc >= -exit_threshold:
                position = 0
        elif position == -1:
            if zc <= exit_threshold:
                position = 0

        signal[t] = position

    return prediction, residual, variance, std, rsqrt, z_raw, z, signal


@njit(cache=True, nogil=True)
def clipped_ewma_numba(residual, k, lam):
    """Kept standalone for unit-testing the recurrence in isolation.

    Not called by generate_float_numba anymore (it's inlined there to
    avoid a second pass over `residual`/`variance`); use this only when
    you specifically need the EWMA in isolation, e.g. in a test that
    checks the recurrence against a hand-derived sequence.
    """
    n = len(residual)
    variance = np.empty(n, dtype=np.float64)

    if n == 0:
        return variance

    variance[0] = residual[0] * residual[0]
    k2 = k * k

    v_prev = variance[0]
    for t in range(1, n):
        r2 = residual[t] * residual[t]
        limit = k2 * v_prev
        contribution = r2 if r2 < limit else limit
        v = (1.0 - lam) * v_prev + lam * contribution
        variance[t] = v
        v_prev = v

    return variance


def generate_float_python(
    basis,
    a,
    b,
    k,
    lam,
    entry,
    exit_threshold,
):
    """Unchanged pure-Python reference (deliberately not optimized -
    it exists as an independent cross-check of the Numba kernel, so it
    should stay as close to "obviously correct, elementwise" as
    possible rather than being fast)."""
    n = len(basis)

    prediction = np.empty(n - 1, dtype=np.float64)
    residual = np.empty(n - 1, dtype=np.float64)

    for t in range(n - 1):
        prediction[t] = a * basis[t] + b
        residual[t] = basis[t + 1] - prediction[t]

    variance = np.zeros(n - 1, dtype=np.float64)
    variance[0] = residual[0] ** 2
    k2 = k * k

    for t in range(1, n - 1):
        r2 = residual[t] ** 2
        limit = k2 * variance[t - 1]
        contribution = min(r2, limit)
        variance[t] = (1.0 - lam) * variance[t - 1] + lam * contribution

    std = np.sqrt(np.maximum(variance, 1e-18))
    rsqrt = 1.0 / std
    z_raw = residual * rsqrt
    z = np.clip(z_raw, -Z_LIMIT, Z_LIMIT)

    signal = np.zeros(n - 1, dtype=np.int8)
    position = 0

    for t in range(n - 1):
        value = z[t]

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

        signal[t] = position

    return prediction, residual, variance, std, rsqrt, z_raw, z, signal


@njit(cache=True, nogil=True, fastmath=True)
def pnl_from_signal_numba(basis, signal):
    """Numba version of pnl_from_signal - avoids the numpy temporaries
    (position slice, basis_change slice, elementwise product array)
    that the original allocates on every call."""
    n = min(len(signal) - 1, len(basis) - 2)
    pnl = np.empty(n, dtype=np.float64)
    for i in range(n):
        pnl[i] = signal[i] * (basis[i + 2] - basis[i + 1])
    return pnl


def pnl_from_signal(basis, signal):
    """Thin wrapper kept so main() doesn't need to change."""
    return pnl_from_signal_numba(np.asarray(basis, dtype=np.float64), signal)


def compare_arrays(name, reference, candidate):
    n = min(len(reference), len(candidate))
    reference = np.asarray(reference[:n], dtype=np.float64)
    candidate = np.asarray(candidate[:n], dtype=np.float64)

    error = candidate - reference
    max_abs = float(np.max(np.abs(error)))
    mean_abs = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))

    return {"max_abs": max_abs, "mean_abs": mean_abs, "rmse": rmse}


def compare_signals(reference, candidate):
    n = min(len(reference), len(candidate))
    mismatch = reference[:n] != candidate[:n]
    count = int(np.sum(mismatch))
    rate = 100.0 * count / n
    return {"count": count, "rate_percent": rate}


def benchmark(fn, args, warmup=True, repeats=7):
    """Higher-resolution, lower-noise benchmarking:
    - perf_counter_ns for resolution
    - GC disabled during timed calls so a collection can't land mid-run
    - more repeats, report min/median/mean (min is the number that
      matters for a JIT-compiled, allocation-light kernel; median
      guards against one-off scheduler noise)
    """
    compile_time_ns = 0

    if warmup:
        start = time.perf_counter_ns()
        fn(*args)
        compile_time_ns = time.perf_counter_ns() - start

    times_ns = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            start = time.perf_counter_ns()
            fn(*args)
            times_ns.append(time.perf_counter_ns() - start)
    finally:
        if gc_was_enabled:
            gc.enable()

    times = np.asarray(times_ns, dtype=np.float64) / 1e9

    return {
        "compile_or_warmup_seconds": compile_time_ns / 1e9,
        "best_seconds": float(np.min(times)),
        "median_seconds": float(np.median(times)),
        "mean_seconds": float(np.mean(times)),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--training-ou", required=True, type=Path)
    parser.add_argument("--golden", required=True, type=Path)
    parser.add_argument("--lambda", dest="lambda_value", type=float, default=0.90)
    parser.add_argument("--k", type=float, default=2.0)
    parser.add_argument("--entry", type=float, default=1.5)
    parser.add_argument("--exit", dest="exit_threshold", type=float, default=0.0)
    parser.add_argument("--frac-bits", type=int, default=FRAC_BITS_DEFAULT)
    parser.add_argument("--outdir", type=Path, default=Path("../data/training/processed"))
    parser.add_argument(
        "--skip-python-reference",
        action="store_true",
        help="Skip the O(n) pure-Python loop reference run - it's only "
        "useful as a correctness cross-check, not for throughput numbers, "
        "and on large datasets it dominates wall-clock time for no benefit.",
    )

    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.bin} ...")
    spot, futures, n = load_log_prices(args.bin, args.frac_bits)

    spot = np.ascontiguousarray(spot, dtype=np.float64)
    futures = np.ascontiguousarray(futures, dtype=np.float64)
    basis = futures - spot

    print(f"Loaded {n:,} valid BTC Spot/Futures bars.")

    with open(args.training_ou, "r") as f:
        ou_data = json.load(f)

    a = float(ou_data["ou_parameters"]["a"])
    b = float(ou_data["ou_parameters"]["b"])

    print()
    print("PARAMETERS")
    print(f"a      = {a:.12f}")
    print(f"b      = {b:.12f}")
    print(f"k      = {args.k:.6f}")
    print(f"lambda = {args.lambda_value:.6f}")
    print(f"entry  = {args.entry:.6f}")
    print(f"exit   = {args.exit_threshold:.6f}")

    golden_data = np.load(args.golden)
    golden = {key: golden_data[key] for key in golden_data.files}

    python_result = None
    python_time = None

    if not args.skip_python_reference:
        print()
        print("Running Python float64 reference...")
        start = time.perf_counter()
        python_result = generate_float_python(
            basis, a, b, args.k, args.lambda_value, args.entry, args.exit_threshold
        )
        python_time = time.perf_counter() - start
        print(f"Python execution = {python_time:.6f} s")

    print()
    print("Running fused Numba kernel...")

    numba_args = (basis, a, b, args.k, args.lambda_value, args.entry, args.exit_threshold)

    start = time.perf_counter()
    numba_result = generate_float_numba(*numba_args)
    numba_first = time.perf_counter() - start

    bench = benchmark(generate_float_numba, numba_args, warmup=False)
    numba_best = bench["best_seconds"]
    numba_mean = bench["mean_seconds"]

    print()
    print("=" * 80)
    print("PYTHON / NUMBA PERFORMANCE")
    print("=" * 80)

    if python_time is not None:
        print(f"Python time             = {python_time:.6f} s")
        print(f"Python throughput       = {n / python_time:,.0f} bars/s")

    print(f"Numba first execution   = {numba_first:.6f} s")
    print(f"Numba best warm time    = {numba_best:.6f} s")
    print(f"Numba median warm time  = {bench['median_seconds']:.6f} s")
    print(f"Numba mean warm time    = {numba_mean:.6f} s")
    print(f"Numba throughput        = {n / numba_best:,.0f} bars/s")

    if python_time is not None:
        print(f"Numba speedup           = {python_time / numba_best:.2f}x")

    print(f"Numba time/bar          = {numba_best / n * 1e9:.1f} ns")

    comparison = {}

    if python_result is not None:
        print()
        print("=" * 80)
        print("NUMBA VS FLOAT64 PYTHON")
        print("=" * 80)

        names = ["prediction", "residual", "variance", "std", "rsqrt", "z_raw", "z"]

        for i, name in enumerate(names):
            result = compare_arrays(name, python_result[i], numba_result[i])
            comparison[f"numba_vs_python_{name}"] = result
            print()
            print(name)
            print(f"  max abs = {result['max_abs']:.12e}")
            print(f"  mean abs = {result['mean_abs']:.12e}")
            print(f"  RMSE = {result['rmse']:.12e}")

        signal_compare = compare_signals(python_result[7], numba_result[7])
        comparison["numba_vs_python_signal"] = signal_compare

        print()
        print("signal")
        print(f"  mismatches = {signal_compare['count']:,}")
        print(f"  mismatch rate = {signal_compare['rate_percent']:.8f}%")

    print()
    print("=" * 80)
    print("NUMBA VS GOLDEN REFERENCE")
    print("=" * 80)

    golden_names = ["prediction", "residual", "variance", "std", "rsqrt", "z_raw", "z"]

    for i, name in enumerate(golden_names):
        result = compare_arrays(name, golden[name], numba_result[i])
        comparison[f"numba_vs_golden_{name}"] = result
        print()
        print(name)
        print(f"  max abs = {result['max_abs']:.12e}")
        print(f"  mean abs = {result['mean_abs']:.12e}")
        print(f"  RMSE = {result['rmse']:.12e}")

    golden_signal = golden["signal"]
    signal_compare = compare_signals(golden_signal, numba_result[7])
    comparison["numba_vs_golden_signal"] = signal_compare

    print()
    print("signal")
    print(f"  mismatches = {signal_compare['count']:,}")
    print(f"  mismatch rate = {signal_compare['rate_percent']:.8f}%")

    numba_pnl = pnl_from_signal(basis, numba_result[7])

    print()
    print("=" * 80)
    print("PNL")
    print("=" * 80)

    if python_result is not None:
        python_pnl = pnl_from_signal(basis, python_result[7])
        pnl_difference = np.sum(numba_pnl) - np.sum(python_pnl)
        print(f"Python PnL = {np.sum(python_pnl):.12e}")
        print(f"Numba PnL  = {np.sum(numba_pnl):.12e}")
        print(f"Difference  = {pnl_difference:.12e}")
    else:
        pnl_difference = None
        print(f"Numba PnL  = {np.sum(numba_pnl):.12e}")

    output = {
        "dataset": {"bars": int(n)},
        "parameters": {
            "a": a,
            "b": b,
            "k": args.k,
            "lambda": args.lambda_value,
            "entry": args.entry,
            "exit": args.exit_threshold,
        },
        "performance": {
            "python_seconds": python_time,
            "python_bars_per_second": (n / python_time) if python_time else None,
            "numba_first_seconds": numba_first,
            "numba_best_seconds": numba_best,
            "numba_median_seconds": bench["median_seconds"],
            "numba_mean_seconds": numba_mean,
            "numba_bars_per_second": n / numba_best,
            "numba_nanoseconds_per_bar": numba_best / n * 1e9,
            "numba_speedup": (python_time / numba_best) if python_time else None,
        },
        "accuracy": comparison,
        "pnl": {
            "python": float(np.sum(python_pnl)) if python_result is not None else None,
            "numba": float(np.sum(numba_pnl)),
            "difference": float(pnl_difference) if pnl_difference is not None else None,
        },
    }

    output_path = args.outdir / "numba_reference_results.json"
    output_path.write_text(json.dumps(output, indent=2))

    np.savez(
        args.outdir / "numba_reference_vectors.npz",
        prediction=numba_result[0],
        residual=numba_result[1],
        variance=numba_result[2],
        std=numba_result[3],
        rsqrt=numba_result[4],
        z_raw=numba_result[5],
        z=numba_result[6],
        signal=numba_result[7],
        pnl=numba_pnl,
    )

    print()
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()