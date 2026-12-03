"""Step 1: Download the Kaggle dataset 'Air Quality Data in India' and copy
the needed raw files into data/raw/.

Usage:  python scripts/01_download_data.py
Requires internet. No Kaggle account/API key needed (public dataset).
"""
from pathlib import Path
import shutil
import kagglehub

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

NEEDED = ["station_hour.csv", "stations.csv"]


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    cache = Path(kagglehub.dataset_download("rohanrao/air-quality-data-in-india"))
    print(f"Dataset cached at: {cache}")
    for name in NEEDED:
        src = cache / name
        dst = RAW / name
        if dst.exists():
            print(f"  {name}: already present, skipping copy")
            continue
        shutil.copy2(src, dst)
        print(f"  {name}: copied to {dst}")
    print("Done. Raw data ready in", RAW)


if __name__ == "__main__":
    main()
