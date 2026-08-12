import argparse
import json
import numpy as np

def ci_mean(x, rng, iterations):
    n = x.size
    samples = rng.choice(x, size=(iterations, n), replace=True)
    means = samples.mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def ci_sum(x, rng, iterations):
    n = x.size
    samples = rng.choice(x, size=(iterations, n), replace=True)
    sums = samples.sum(axis=1)
    return float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--returns", required=True)
    p.add_argument("--iterations", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20260812)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    data = np.load(args.returns)
    if "trade_returns" in data:
        x = np.asarray(data["trade_returns"], dtype=np.float64)
    elif "returns" in data:
        x = np.asarray(data["returns"], dtype=np.float64)
    else:
        raise RuntimeError("NPZ must contain 'trade_returns' or 'returns'.")

    x = x[np.isfinite(x)]
    if x.size == 0:
        raise RuntimeError("No valid returns found.")

    rng = np.random.default_rng(args.seed)
    mean_lo, mean_hi = ci_mean(x, rng, args.iterations)
    pnl_lo, pnl_hi = ci_sum(x, rng, args.iterations)

    result = {
        "n_trades": int(x.size),
        "iterations": args.iterations,
        "seed": args.seed,
        "mean_return": float(x.mean()),
        "mean_return_ci95": [mean_lo, mean_hi],
        "total_pnl": float(x.sum()),
        "total_pnl_ci95": [pnl_lo, pnl_hi],
        "std_return": float(x.std(ddof=1)),
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
