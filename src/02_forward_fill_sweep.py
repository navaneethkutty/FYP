import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", default="fixed_point_tick_reference.py")
    p.add_argument("--bin", required=True)
    p.add_argument("--training-ou", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--lambda", dest="lam", type=float, default=0.90)
    p.add_argument("--k", type=float, default=2.0)
    p.add_argument("--entry", type=float, default=1.5)
    p.add_argument("--exit", dest="exit_value", type=float, default=0.0)
    p.add_argument("--max-slices", type=int, default=1)
    p.add_argument("--values", nargs="+", type=int, default=[0, 1, 2, 5, 10, 20, 50])
    args = p.parse_args()

    outdir = Path(args.outdir) / "forward_fill_sweep"
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for n, value in enumerate(args.values, 1):
        run_dir = outdir / f"ff_{value}"
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, args.reference,
            "--bin", args.bin,
            "--training-ou", args.training_ou,
            "--lambda", str(args.lam),
            "--k", str(args.k),
            "--entry", str(args.entry),
            "--exit", str(args.exit_value),
            "--max-slices", str(args.max_slices),
            "--max-forward-fill-bars", str(value),
            "--outdir", str(run_dir),
        ]
        print(f"[{n}/{len(args.values)}] max_forward_fill_bars={value}", flush=True)
        subprocess.run(cmd, check=True)
        results = list(run_dir.glob("*.json"))
        if not results:
            raise RuntimeError(f"No JSON result found for {value}")
        result_file = max(results, key=lambda x: x.stat().st_mtime)
        data = json.loads(result_file.read_text(encoding="utf-8"))
        rows.append({"max_forward_fill_bars": value, "result_file": str(result_file), "result": json.dumps(data)})

    output = outdir / "forward_fill_sweep.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["max_forward_fill_bars", "result_file", "result"])
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {output}")

if __name__ == "__main__":
    main()
