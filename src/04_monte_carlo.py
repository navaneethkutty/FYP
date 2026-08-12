import argparse
import json
import numpy as np

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--returns", required=True)
    p.add_argument("--iterations", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20260812)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    data = np.load(args.returns)
    if "trade_returns" in data:
        returns = np.asarray(data["trade_returns"], dtype=np.float64)
    elif "returns" in data:
        returns = np.asarray(data["returns"], dtype=np.float64)
    else:
        raise RuntimeError("NPZ must contain 'trade_returns' or 'returns'.")

    returns = returns[np.isfinite(returns)]
    if returns.size == 0:
        raise RuntimeError("No valid returns found.")

    rng = np.random.default_rng(args.seed)
    samples = rng.choice(returns, size=(args.iterations, returns.size), replace=True)
    pnl = samples.sum(axis=1)
    equity = np.cumsum(samples, axis=1)
    peaks = np.maximum.accumulate(equity, axis=1)
    drawdown = equity - peaks
    max_dd = drawdown.min(axis=1)

    result = {
        "n_trades": int(returns.size),
        "iterations": args.iterations,
        "seed": args.seed,
        "original_pnl": float(returns.sum()),
        "pnl_mean": float(pnl.mean()),
        "pnl_median": float(np.median(pnl)),
        "pnl_p05": float(np.percentile(pnl, 5)),
        "pnl_p95": float(np.percentile(pnl, 95)),
        "max_drawdown_mean": float(max_dd.mean()),
        "max_drawdown_p05": float(np.percentile(max_dd, 5)),
        "max_drawdown_p95": float(np.percentile(max_dd, 95)),
        "probability_positive_pnl": float(np.mean(pnl > 0)),
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
