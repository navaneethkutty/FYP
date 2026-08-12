import argparse
import json
import subprocess
import sys
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", default="fixed_point_tick_reference.py")
    p.add_argument("--bin", required=True)
    p.add_argument("--frozen", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--max-slices", type=int, default=0)
    p.add_argument("--lut-file")
    args = p.parse_args()

    frozen = json.loads(Path(args.frozen).read_text(encoding="utf-8"))
    outdir = Path(args.outdir) / "heldout_test"
    outdir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, args.reference,
        "--bin", args.bin,
        "--training-ou", frozen.get("training_ou", ""),
        "--lambda", str(frozen["lambda"]),
        "--k", str(frozen["k"]),
        "--entry", str(frozen["entry"]),
        "--exit", str(frozen["exit"]),
        "--outdir", str(outdir),
    ]

    if args.max_slices:
        cmd += ["--max-slices", str(args.max_slices)]
    if args.lut_file:
        cmd += ["--lut-file", args.lut_file]

    if not frozen.get("training_ou"):
        raise RuntimeError("The frozen JSON must contain 'training_ou' for this script.")

    print("RUNNING FINAL HELD-OUT TEST")
    print("Frozen parameters:")
    print(json.dumps(frozen, indent=2))
    print("No parameter optimization is performed.")
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
