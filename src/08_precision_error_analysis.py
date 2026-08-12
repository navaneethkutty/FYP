import argparse
import json
import math
import numpy as np

FORMATS = [
    (6, 26),
    (7, 25),
    (8, 24),
    (9, 23),
    (10, 22),
    (11, 21),
]

def quantize(x, int_bits, frac_bits):
    scale = float(1 << frac_bits)
    lo = -(1 << (int_bits + frac_bits - 1))
    hi = (1 << (int_bits + frac_bits - 1)) - 1
    q = np.trunc(x * scale).astype(np.int64)
    q = np.clip(q, lo, hi)
    return q.astype(np.float64) / scale

def errors(ref, q):
    e = np.abs(q - ref)
    return float(np.max(e)), float(np.mean(e)), float(np.sqrt(np.mean(e * e)))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vectors", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--entry", type=float, default=1.5)
    p.add_argument("--exit", type=float, default=0.0)
    args = p.parse_args()

    data = np.load(args.vectors)
    required = ["basis", "prediction", "residual", "variance", "z"]
    missing = [x for x in required if x not in data]
    if missing:
        raise RuntimeError(f"Missing vectors: {missing}")

    ref = {x: np.asarray(data[x], dtype=np.float64) for x in required}
    rows = []

    for ib, fb in FORMATS:
        q = {}
        for name in ["basis", "prediction", "residual", "variance"]:
            q[name] = quantize(ref[name], ib, fb)

        variance = np.maximum(q["variance"], 1e-18)
        std = np.sqrt(variance)
        z_raw = q["residual"] / std
        z = np.clip(z_raw, -8.0, 8.0)

        z_ref = ref["z"]
        mismatch = np.count_nonzero(
            ((z_ref >= args.entry) != (z >= args.entry)) |
            ((z_ref <= -args.entry) != (z <= -args.entry))
        )

        row = {
            "format": f"Q{ib}.{fb}",
            "basis_max_abs": errors(ref["basis"], q["basis"])[0],
            "prediction_max_abs": errors(ref["prediction"], q["prediction"])[0],
            "residual_max_abs": errors(ref["residual"], q["residual"])[0],
            "variance_max_abs": errors(ref["variance"], q["variance"])[0],
            "z_max_abs": float(np.max(np.abs(z - z_ref))),
            "z_mean_abs": float(np.mean(np.abs(z - z_ref))),
            "z_rmse": float(np.sqrt(np.mean((z - z_ref) ** 2))),
            "signal_mismatches": int(mismatch),
            "signal_mismatch_rate_percent": float(100.0 * mismatch / z_ref.size),
        }
        rows.append(row)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print(json.dumps(rows, indent=2))

if __name__ == "__main__":
    main()
