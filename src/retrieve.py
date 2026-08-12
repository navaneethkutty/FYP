from pathlib import Path
import zipfile

import requests


SPOT_BASE_URL = "https://data.binance.vision/data/spot/monthly"
FUTURES_BASE_URL = "https://data.binance.vision/data/futures/um/monthly"

SYMBOL = "BTCUSDT"

KLINE_MONTHS = [
    "2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06",
    "2024-07", "2024-08", "2024-09", "2024-10", "2024-11", "2024-12",
    "2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06",
    "2025-07", "2025-08", "2025-09", "2025-10",
    "2025-11", "2025-12",
    "2026-01",
]

TRADE_MONTHS = [
    "2026-02",
    "2026-03",
]

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data"
ZIPS_ROOT = DATA_ROOT / "zips"

SPLITS = {
    "training": [
        "2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06",
        "2024-07", "2024-08", "2024-09", "2024-10", "2024-11", "2024-12",
        "2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06",
        "2025-07", "2025-08",
    ],
    "validation": [
        "2025-09",
        "2025-10",
    ],
    "testing": [
        "2025-11",
        "2025-12",
        "2026-01",
    ],
}


def create_directories():
    for split in ["training", "validation", "testing"]:
        for market in ["spot", "futures"]:
            (
                DATA_ROOT
                / split
                / "extracted"
                / market
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

        (
            DATA_ROOT
            / split
            / "processed"
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    for market in ["spot", "futures"]:
        (
            ZIPS_ROOT
            / market
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    for market in ["spot", "futures"]:
        (
            DATA_ROOT
            / "fpga"
            / "extracted"
            / market
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    (
        DATA_ROOT
        / "fpga"
        / "processed"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )


def download_file(url, filepath):
    if filepath.exists():
        print(f"[SKIP] {filepath}")
        return True

    print(f"[DOWNLOAD] {filepath}")

    try:
        response = requests.get(
            url,
            stream=True,
            timeout=300,
        )

        response.raise_for_status()

        with open(filepath, "wb") as f:
            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):
                if chunk:
                    f.write(chunk)

        return True

    except requests.RequestException as e:
        print(f"[FAILED] {url}")
        print(f"         {e}")
        return False


def extract_zip(zip_path, extract_dir):
    extract_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"[EXTRACT] {zip_path.name} -> {extract_dir}"
    )

    with zipfile.ZipFile(
        zip_path,
        "r",
    ) as z:
        z.extractall(extract_dir)


def get_split(month):
    for split, months in SPLITS.items():
        if month in months:
            return split

    return None


def download_spot_klines():
    zip_dir = ZIPS_ROOT / "spot"

    for month in KLINE_MONTHS:
        split = get_split(month)

        if split is None:
            continue

        filename = f"{SYMBOL}-1m-{month}.zip"

        url = (
            f"{SPOT_BASE_URL}/klines/"
            f"{SYMBOL}/1m/"
            f"{filename}"
        )

        zip_path = zip_dir / filename

        if not download_file(
            url,
            zip_path,
        ):
            continue

        extract_dir = (
            DATA_ROOT
            / split
            / "extracted"
            / "spot"
        )

        extract_zip(
            zip_path,
            extract_dir,
        )


def download_futures_klines():
    zip_dir = ZIPS_ROOT / "futures"

    for month in KLINE_MONTHS:
        split = get_split(month)

        if split is None:
            continue

        filename = f"{SYMBOL}-1m-{month}.zip"

        url = (
            f"{FUTURES_BASE_URL}/klines/"
            f"{SYMBOL}/1m/"
            f"{filename}"
        )

        zip_path = zip_dir / filename

        if not download_file(
            url,
            zip_path,
        ):
            continue

        extract_dir = (
            DATA_ROOT
            / split
            / "extracted"
            / "futures"
        )

        extract_zip(
            zip_path,
            extract_dir,
        )


def download_spot_trades():
    zip_dir = ZIPS_ROOT / "spot"

    for month in TRADE_MONTHS:
        filename = f"{SYMBOL}-trades-{month}.zip"

        url = (
            f"{SPOT_BASE_URL}/trades/"
            f"{SYMBOL}/"
            f"{filename}"
        )

        zip_path = zip_dir / filename

        if not download_file(
            url,
            zip_path,
        ):
            continue

        extract_dir = (
            DATA_ROOT
            / "fpga"
            / "extracted"
            / "spot"
        )

        extract_zip(
            zip_path,
            extract_dir,
        )


def download_futures_trades():
    zip_dir = ZIPS_ROOT / "futures"

    for month in TRADE_MONTHS:
        filename = f"{SYMBOL}-trades-{month}.zip"

        url = (
            f"{FUTURES_BASE_URL}/trades/"
            f"{SYMBOL}/"
            f"{filename}"
        )

        zip_path = zip_dir / filename

        if not download_file(
            url,
            zip_path,
        ):
            continue

        extract_dir = (
            DATA_ROOT
            / "fpga"
            / "extracted"
            / "futures"
        )

        extract_zip(
            zip_path,
            extract_dir,
        )


def main():
    print(f"Project root: {ROOT}")
    print(f"Data root:    {DATA_ROOT}")
    print()

    create_directories()

    print("=" * 70)
    print("BTCUSDT SPOT KLINES")
    print("=" * 70)

    download_spot_klines()

    print()
    print("=" * 70)
    print("BTCUSDT FUTURES KLINES")
    print("=" * 70)

    download_futures_klines()

    print()
    print("=" * 70)
    print("BTCUSDT SPOT TRADES")
    print("=" * 70)

    download_spot_trades()

    print()
    print("=" * 70)
    print("BTCUSDT FUTURES TRADES")
    print("=" * 70)

    download_futures_trades()

    print()
    print("=" * 70)
    print("ALL DOWNLOADS AND EXTRACTIONS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()