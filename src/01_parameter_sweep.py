import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

def run_case(args, lam, k, entry, exit_value):
    outdir = Path(args.outdir) / "parameter_sweep_runs"
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"lam_{lam:g}_k_{k:g}_entry_{entry:g}_exit_{exit_value:g}".replace(".", "p")
    run_dir = outdir / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, args.reference,
        "--bin", args.bin,
        "--training-ou", args.training_ou,
        "--lambda", str(lam),
        "--k", str(k),
        "--entry", str(entry),
        "--exit", str(exit_value),
        "--max-slices", str(args.max_slices),
        "--outdir", str(run_dir),
    ]

    if args.lut_file:
        cmd += ["--lut-file", args.lut_file]

    subprocess.run(cmd, check=True)

    candidates = list(run_dir.glob("*.json"))
    if not candidates:
        raise RuntimeError(f"No JSON result found in {run_dir}")

    result_file = max(candidates, key=lambda p: p.stat().st_mtime)
    data = json.loads(result_file.read_text(encoding="utf-8"))

    def find(obj, names):
        if isinstance(obj, dict):
            for name in names:
                if name in obj and isinstance(obj[name], (int, float)):
                    return obj[name]
            for value in obj.values():
                found = find(value, names)
                if found is not None:
                    return found
        elif isinstance(obj, list):
            for value in obj:
                found = find(value, names)
                if found is not None:
                    return found
        return None

    return {
        "lambda": lam,
        "k": k,
        "entry": entry,
        "exit": exit_value,
        "pnl": find(data, ["pnl", "total_pnl", "q8_24_pnl", "fixed_pnl"]),
        "max_drawdown": find(data, ["max_drawdown", "drawdown"]),
        "signal_mismatch_rate": find(data, ["mismatch_rate", "signal_mismatch_rate"]),
        "position_changes": find(data, ["position_changes"]),
        "result_file": str(result_file),
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", default="fixed_point_tick_reference.py")
    p.add_argument("--bin", required=True)
    p.add_argument("--training-ou", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--lut-file")
    p.add_argument("--max-slices", type=int, default=1)
    p.add_argument("--lambdas", nargs="+", type=float, default=[0.85, 0.90, 0.95])
    p.add_argument("--ks", nargs="+", type=float, default=[1.5, 2.0, 2.5])
    p.add_argument("--entries", nargs="+", type=float, default=[1.25, 1.5, 1.75, 2.0])
    p.add_argument("--exits", nargs="+", type=float, default=[0.0])
    args = p.parse_args()

    rows = []
    cases = itertools.product(args.lambdas, args.ks, args.entries, args.exits)
    total = len(args.lambdas) * len(args.ks) * len(args.entries) * len(args.exits)

    for n, (lam, k, entry, exit_value) in enumerate(cases, 1):
        print(f"[{n}/{total}] lambda={lam} k={k} entry={entry} exit={exit_value}", flush=True)
        rows.append(run_case(args, lam, k, entry, exit_value))

    output = Path(args.outdir) / "parameter_sweep.csv"
    fields = ["lambda", "k", "entry", "exit", "pnl", "max_drawdown", "signal_mismatch_rate", "position_changes", "result_file"]
    with output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {output}")

if __name__ == "__main__":
    main()
