from pathlib import Path
import requests

BASE_URL = "https://data.binance.vision/data/spot/monthly"

SYMBOLS = ["BTCUSDT", "ETHUSDT"]

KLINE_MONTHS = [
    "2024-01","2024-02","2024-03","2024-04","2024-05","2024-06",
    "2024-07","2024-08","2024-09","2024-10","2024-11","2024-12",
    "2025-01","2025-02","2025-03","2025-04","2025-05","2025-06",
    "2025-07","2025-08","2025-09","2025-10",
    "2025-11","2025-12",
    "2026-01"
]

TRADE_MONTHS = [
    "2026-02",
    "2026-03"
]

ROOT = Path("binance_data")
ROOT.mkdir(exist_ok=True)

def download_file(url, filepath):
    if filepath.exists():
        print(f"[SKIP] {filepath.name}")
        return

    print(f"[DOWNLOAD] {filepath.name}")

    response = requests.get(url, stream=True, timeout=300)

    if response.status_code != 200:
        print(f"[FAILED] {url}")
        return

    with open(filepath, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

for symbol in SYMBOLS:

    symbol_dir = ROOT / symbol
    symbol_dir.mkdir(exist_ok=True)

    for month in KLINE_MONTHS:
        filename = f"{symbol}-1m-{month}.zip"

        url = (
            f"{BASE_URL}/klines/"
            f"{symbol}/1m/"
            f"{filename}"
        )

        download_file(
            url,
            symbol_dir / filename
        )

    for month in TRADE_MONTHS:
        filename = f"{symbol}-trades-{month}.zip"

        url = (
            f"{BASE_URL}/trades/"
            f"{symbol}/"
            f"{filename}"
        )

        download_file(
            url,
            symbol_dir / filename
        )

print("All downloads completed.")