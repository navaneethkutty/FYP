from pathlib import Path
import shutil

root = Path("data")

for split in ["split1", "split2"]:
    for section in ["training", "validation", "testing"]:
        (root / section / split / "btc_zips").mkdir(parents=True, exist_ok=True)
        (root / section / split / "eth_zips").mkdir(parents=True, exist_ok=True)

split1_months = {
    "2024-01","2024-02","2024-03","2024-04","2024-05","2024-06",
    "2024-07","2024-08","2024-09","2024-10","2024-11","2024-12",
    "2025-01","2025-02","2025-03","2025-04","2025-05","2025-06",
    "2025-07","2025-08","2025-09","2025-10"
}

split2_months = {
    "2025-11",
    "2025-12",
    "2026-01"
}

for section in ["training", "validation", "testing"]:
    for coin in ["btc_zips", "eth_zips"]:

        src = root / section / coin

        for f in src.glob("*.zip"):

            month = "-".join(f.stem.split("-")[-2:])

            if month in split1_months:
                dst = root / section / "split1" / coin / f.name
            elif month in split2_months:
                dst = root / section / "split2" / coin / f.name
            else:
                continue

            shutil.move(str(f), str(dst))

print("Done")