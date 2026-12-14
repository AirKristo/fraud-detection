"""Download the BAF Base dataset from Kaggle into data/raw/.

The dataset is licensed CC BY-NC-SA 4.0, so it is never committed to this repo.
Run this once after cloning:

    python scripts/download_data.py

If the file is already there, the download is skipped (pass --force to re-download).
Either way, the script prints a short summary so you can sanity-check the data.
"""

import argparse
import shutil
from pathlib import Path

import kagglehub
import pandas as pd

KAGGLE_DATASET = "sgpjesus/bank-account-fraud-dataset-neurips-2022"
# The Kaggle release also has five "Variant" files with injected biases; we only use Base.
BASE_FILE_NAME = "Base.csv"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
BASE_FILE_PATH = RAW_DATA_DIR / BASE_FILE_NAME

TARGET_COLUMN = "fraud_bool"
MONTH_COLUMN = "month"
BYTES_PER_MB = 1_000_000


def download_base_file(force: bool = False) -> Path:
    """Download Base.csv into data/raw/ unless it is already there.

    kagglehub downloads into its own cache (~/.cache/kagglehub/), then we copy the
    file into data/raw/ so every other script reads from one predictable place.

    Args:
        force: Re-download even if data/raw/Base.csv already exists.

    Returns:
        Path to data/raw/Base.csv.
    """
    if BASE_FILE_PATH.exists() and not force:
        print(f"Already downloaded: {BASE_FILE_PATH} (pass --force to re-download)")
        return BASE_FILE_PATH

    print(f"Downloading {BASE_FILE_NAME} from Kaggle ({KAGGLE_DATASET})...")
    cached_path = Path(
        kagglehub.dataset_download(KAGGLE_DATASET, path=BASE_FILE_NAME, force_download=force)
    )
    # Depending on the kagglehub version, the return value is the file or its folder.
    source_file = cached_path if cached_path.is_file() else cached_path / BASE_FILE_NAME

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_file, BASE_FILE_PATH)
    print(f"Saved to {BASE_FILE_PATH}")
    return BASE_FILE_PATH


def print_summary(csv_path: Path) -> None:
    """Print size, shape, fraud rate, and month range as a quick sanity check.

    Args:
        csv_path: Path to the downloaded CSV.
    """
    df = pd.read_csv(csv_path)
    size_mb = csv_path.stat().st_size / BYTES_PER_MB

    print(f"File size:  {size_mb:,.0f} MB")
    print(f"Rows:       {len(df):,}")
    print(f"Columns:    {df.shape[1]}")
    print(f"Fraud rate: {df[TARGET_COLUMN].mean():.2%}")
    print(f"Months:     {df[MONTH_COLUMN].min()} to {df[MONTH_COLUMN].max()}")


def main() -> None:
    """Parse command-line arguments, download the data if needed, and summarize it."""
    parser = argparse.ArgumentParser(description="Download the BAF Base dataset.")
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if the file already exists."
    )
    args = parser.parse_args()

    csv_path = download_base_file(force=args.force)
    print_summary(csv_path)


if __name__ == "__main__":
    main()
