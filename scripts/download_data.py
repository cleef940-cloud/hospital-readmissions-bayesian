#!/usr/bin/env python3
"""Download the current CMS HRRP hospital file into data/."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import DATASET_PAGE, download_hrrp_csv, resolve_download_url


def main() -> None:
    dest = ROOT / "data" / "hrrp_hospital.csv"
    url = resolve_download_url()
    print(f"Dataset page: {DATASET_PAGE}")
    print(f"Download URL: {url}")
    path = download_hrrp_csv(dest)
    print(f"Wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
