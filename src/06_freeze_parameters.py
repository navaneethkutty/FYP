import argparse
import csv
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--metric", default="pnl")
    p.add_argument("--maximize", action="store_true")
    args = p.parse_args()

    with open(args.sweep, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    candidates = []
    for row in rows:
        try:
            row["_metric"] = float(row[args.metric])
        except (KeyError, ValueError):
            continue
        candidates.append(row)

    if not candidates:
        raise RuntimeError("No valid parameter rows found.")

    selected = max(candidates, key=lambda r: r["_metric"]) if args.maximize else min(candidates, key=lambda r: r["_metric"])

    frozen = {
        "lambda": float(selected["lambda"]),
        "k": float(selected["k"]),
        "entry": float(selected["entry"]),
        "exit": float(selected["exit"]),
        "max_forward_fill_bars": int(selected.get("max_forward_fill_bars", 0)),
        "selection_metric": args.metric,
        "selection_value": selected["_metric"],
        "source_sweep": str(Path(args.sweep).resolve()),
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)

    print(json.dumps(frozen, indent=2))
    print("Parameters frozen. Do not optimize them using held-out data.")

if __name__ == "__main__":
    main()
