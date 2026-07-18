from pathlib import Path
import shutil
import re

ROOT = Path("data")

TRAIN_END = (2025, 8)
VAL_END = (2025, 10)

PATTERN = re.compile(
    r"(BTC|ETH)USDT-1m-(\d{4})-(\d{2})\.zip",
    re.IGNORECASE
)

for split in ["training", "validation", "testing"]:
    base = ROOT / split

    for file in base.rglob("*.zip"):
        match = PATTERN.match(file.name)

        if not match:
            continue

        asset = match.group(1).upper()
        year = int(match.group(2))
        month = int(match.group(3))

        date_key = (year, month)

        if date_key <= TRAIN_END:
            target_split = "training"
        elif date_key <= VAL_END:
            target_split = "validation"
        else:
            target_split = "testing"

        target_asset = "btc" if asset == "BTC" else "eth"

        target_dir = ROOT / target_split / target_asset
        target_dir.mkdir(parents=True, exist_ok=True)

        destination = target_dir / file.name

        if file.resolve() != destination.resolve():
            shutil.move(str(file), str(destination))

for split in ["training", "validation", "testing"]:
    base = ROOT / split

    for folder in sorted(base.rglob("*"), reverse=True):
        if folder.is_dir():
            try:
                folder.rmdir()
            except OSError:
                pass

for split in ["training", "validation", "testing"]:
    (ROOT / split / "btc").mkdir(parents=True, exist_ok=True)
    (ROOT / split / "eth").mkdir(parents=True, exist_ok=True)

print("Dataset reorganized successfully.")