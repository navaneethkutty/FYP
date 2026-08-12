import argparse
import csv
import itertools
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--metric", default="pnl")
    args = p.parse_args()

    with open(args.sweep, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    metric = args.metric
    values = []
    for row in rows:
        try:
            values.append(float(row[metric]))
        except (KeyError, TypeError, ValueError):
            pass

    if not values:
        raise RuntimeError(f"No numeric values found for metric '{metric}'")

    best = max(values)
    worst = min(values)
    mean = sum(values) / len(values)
    spread = best - worst

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "best", "worst", "spread", "relative_spread"])
        w.writerow([metric, mean, best, worst, spread, spread / abs(mean) if mean else float("inf")])

    print(f"Metric: {metric}")
    print(f"Mean: {mean:.12g}")
    print(f"Best: {best:.12g}")
    print(f"Worst: {worst:.12g}")
    print(f"Spread: {spread:.12g}")
    print(f"Wrote {args.out}")

if __name__ == "__main__":
    main()
