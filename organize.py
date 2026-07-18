from pathlib import Path
import shutil

ROOT = Path("data")

for folder in ["training", "validation", "testing", "fpga"]:
    shutil.rmtree(ROOT / folder, ignore_errors=True)

TRAIN_BTC = ROOT / "training" / "btc_zips"
TRAIN_ETH = ROOT / "training" / "eth_zips"

VAL_BTC = ROOT / "validation" / "btc_zips"
VAL_ETH = ROOT / "validation" / "eth_zips"

TEST_BTC = ROOT / "testing" / "btc_zips"
TEST_ETH = ROOT / "testing" / "eth_zips"

FPGA_BTC = ROOT / "fpga" / "btc_ticks"
FPGA_ETH = ROOT / "fpga" / "eth_ticks"

for p in [
    TRAIN_BTC, TRAIN_ETH,
    VAL_BTC, VAL_ETH,
    TEST_BTC, TEST_ETH,
    FPGA_BTC, FPGA_ETH
]:
    p.mkdir(parents=True, exist_ok=True)

TRAIN_MONTHS = {
    "2024-01","2024-02","2024-03","2024-04","2024-05","2024-06",
    "2024-07","2024-08","2024-09","2024-10","2024-11","2024-12",
    "2025-01","2025-02","2025-03","2025-04","2025-05","2025-06",
    "2025-11"
}

VAL_MONTHS = {
    "2025-07","2025-08",
    "2025-12"
}

TEST_MONTHS = {
    "2025-09","2025-10",
    "2026-01"
}

SOURCE = Path("binance_data")

for symbol in ["BTCUSDT", "ETHUSDT"]:

    src = SOURCE / symbol

    for zip_file in src.glob("*.zip"):

        name = zip_file.name

        if "trades" in name:

            if symbol == "BTCUSDT":
                shutil.copy2(zip_file, FPGA_BTC / name)
            else:
                shutil.copy2(zip_file, FPGA_ETH / name)

            continue

        month = "-".join(name.replace(".zip", "").split("-")[-2:])

        if month in TRAIN_MONTHS:

            if symbol == "BTCUSDT":
                shutil.copy2(zip_file, TRAIN_BTC / name)
            else:
                shutil.copy2(zip_file, TRAIN_ETH / name)

        elif month in VAL_MONTHS:

            if symbol == "BTCUSDT":
                shutil.copy2(zip_file, VAL_BTC / name)
            else:
                shutil.copy2(zip_file, VAL_ETH / name)

        elif month in TEST_MONTHS:

            if symbol == "BTCUSDT":
                shutil.copy2(zip_file, TEST_BTC / name)
            else:
                shutil.copy2(zip_file, TEST_ETH / name)

print("Organization complete.")