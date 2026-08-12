"""
Phase 0 prep — deep-dive inspector, round 2.

Targets exactly the two files that got truncated last time:
ou_calibration.json and rolling_hedge_spread.json. Shows every key
(no truncation) and, for any large array, a summary (length, dtype
guess, min/max/mean) instead of dumping raw values.

Usage:
    python inspect_data_2.py --root C:\\path\\to\\fpga_project
"""

import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\knith\OneDrive\Desktop\FYP\data")


def load_root():
    if "--root" in sys.argv:
        idx = sys.argv.index("--root")
        return Path(sys.argv[idx + 1])
    return ROOT


def summarize_value(v):
    if isinstance(v, list):
        n = len(v)
        if n == 0:
            return "[] (empty list)"
        sample = v[0]
        if isinstance(sample, (int, float)) and n > 20:
            nums = [x for x in v if isinstance(x, (int, float))]
            if nums:
                return (f"[list, len={n}, numeric] "
                        f"min={min(nums):.6g} max={max(nums):.6g} "
                        f"mean={sum(nums)/len(nums):.6g} "
                        f"first3={nums[:3]}")
        if n > 20:
            return f"[list, len={n}, first item type={type(sample).__name__}] first={sample!r}"
        return v  # short list, just show it
    if isinstance(v, dict):
        return {k: summarize_value(val) for k, val in v.items()}
    return v


def show_full(path: Path):
    print(f"\n{'='*70}")
    print(f"{path}")
    print("=" * 70)
    if not path.exists():
        print("  [missing]")
        return
    try:
        data = json.loads(path.read_text())
    except Exception as e:
        print(f"  [failed to parse: {e}]")
        return

    for k, v in data.items():
        summarized = summarize_value(v)
        if isinstance(summarized, dict):
            print(f"  {k}:")
            for kk, vv in summarized.items():
                print(f"    {kk}: {vv}")
        else:
            print(f"  {k}: {summarized}")


def main():
    root = load_root()
    show_full(root / "training" / "processed" / "ou_calibration.json")
    show_full(root / "training" / "processed" / "rolling_hedge_spread.json")
    print("\nDone. Paste this full output back.")


if __name__ == "__main__":
    main()