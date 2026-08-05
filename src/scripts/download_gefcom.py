"""
Download GEFCom2014-Wind dataset for ST-Chronos framework.

GEFCom2014: Global Energy Forecasting Competition 2014 (Hong et al., IJF 2016)
  - Track: Wind Power Forecasting
  - 10 wind farms (zones) with geographic coordinates
  - Hourly intervals, ~1 year (2012-2013)
  - Features: WSPD (wind speed), WDIR (wind direction), target: TARGETVAR (normalized power)

Source: GitHub mirrors of the competition data (public domain after competition)
  Primary: https://github.com/jonathanwilton/GEFCom2014

Output (data/GEFCom2014/):
  gefcom_wind_raw.csv      — stacked raw CSV (zone, datetime, features)
  gefcom_locations.csv     — zone IDs (coordinates not in original data — see notes)

Notes on spatial graph:
  GEFCom2014 does NOT release exact turbine GPS coordinates (confidentiality).
  We use wind speed/direction correlation between zones to build adjacency,
  following the approach of papers that use this dataset (e.g., Liu et al. 2023).

Usage:
  python scripts/download_gefcom.py
"""

import os
import sys
import zipfile
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "GEFCom2014")

ZIP_NAME = "gefcom2014_wind.zip"

# Multiple mirrors: GitHub archive of competition data
SOURCES = [
    "https://github.com/jonathanwilton/GEFCom2014/archive/refs/heads/main.zip",
    "https://github.com/cozek/gef_com_2014/archive/refs/heads/master.zip",
]

# If repo-based download fails, individual task CSV files from known mirrors
TASK_CSV_BASE = [
    "https://raw.githubusercontent.com/jonathanwilton/GEFCom2014/main/wind/",
    "https://raw.githubusercontent.com/cozek/gef_com_2014/master/wind/",
]
TASK_FILES = [f"Task {i}.csv" for i in range(1, 16)]


def download_file(url, dest, min_size=500, timeout=180):
    try:
        r = requests.get(url, stream=True, timeout=timeout,
                         allow_redirects=True, verify=False)
        if r.status_code != 200:
            print(f"    HTTP {r.status_code}")
            return False
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
                downloaded += len(chunk)
        if downloaded < min_size:
            os.remove(dest)
            return False
        print(f"    ✓ {os.path.basename(dest)} ({downloaded/1024:.0f} KB)")
        return True
    except Exception as e:
        print(f"    Error: {e}")
        return False


def try_repo_download():
    """Download full repo ZIP and extract wind task CSVs."""
    zip_path = os.path.join(DATA_DIR, ZIP_NAME)

    for url in SOURCES:
        print(f"  Trying repo: {url}")
        if download_file(url, zip_path, min_size=10_000, timeout=300):
            # Extract wind task files from the archive
            with zipfile.ZipFile(zip_path, "r") as z:
                all_names = z.namelist()
                wind_files = [n for n in all_names
                              if "wind" in n.lower() and n.lower().endswith(".csv")
                              and "task" in n.lower()]
                print(f"  Found {len(wind_files)} wind task files in archive")
                for member in wind_files:
                    basename = os.path.basename(member)
                    target = os.path.join(DATA_DIR, basename)
                    with z.open(member) as src, open(target, "wb") as dst:
                        dst.write(src.read())
            os.remove(zip_path)
            return len(wind_files) > 0
    return False


def try_individual_download():
    """Download individual Task CSV files directly."""
    downloaded = 0
    for base_url in TASK_CSV_BASE:
        print(f"\n  Trying individual files from: {base_url}")
        count = 0
        for fname in TASK_FILES:
            dest = os.path.join(DATA_DIR, fname)
            if os.path.exists(dest) and os.path.getsize(dest) > 500:
                count += 1
                continue
            url = base_url + fname.replace(" ", "%20")
            if download_file(url, dest, min_size=500):
                count += 1
        if count >= 10:  # Need at least 10 task files
            downloaded = count
            break
    return downloaded


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 60)
    print("GEFCom2014-Wind Download")
    print("10 wind zones · hourly · ~1 year (2012–2013)")
    print("=" * 60)

    # Check if already downloaded
    existing = [f for f in os.listdir(DATA_DIR)
                if f.lower().startswith("task") and f.endswith(".csv")]
    if len(existing) >= 10:
        print(f"\n  Task files already present: {len(existing)}")
        print("  Delete data/GEFCom2014/Task*.csv to re-download.")
        return

    # Try repo download first (gets all task files at once)
    print("\n[1] Attempting full repo download...")
    success = try_repo_download()

    if not success:
        # Try individual file download
        print("\n[2] Attempting individual file download...")
        n = try_individual_download()
        success = n >= 10
        if success:
            print(f"  ✓ Downloaded {n} task files individually")

    if not success:
        print("\n  ✗ Automated download failed.")
        print("\n  Manual download instructions:")
        print("  1. Go to: https://github.com/jonathanwilton/GEFCom2014")
        print("  2. Navigate to the 'wind/' folder")
        print("  3. Download all 'Task X.csv' files (Task 1.csv … Task 15.csv)")
        print(f"  4. Place them in: {DATA_DIR}/")
        print("\n  OR use wget:")
        print("    BASE=https://raw.githubusercontent.com/jonathanwilton/GEFCom2014/main/wind")
        for i in range(1, 16):
            print(f"    wget -q \"$BASE/Task%20{i}.csv\" -O "
                  f"\"data/GEFCom2014/Task {i}.csv\"")
        sys.exit(1)

    existing = [f for f in os.listdir(DATA_DIR)
                if f.lower().startswith("task") and f.endswith(".csv")]
    print(f"\n  ✓ {len(existing)} task files ready in {DATA_DIR}/")
    print("  Next: python scripts/preprocess_gefcom.py")

    print("=" * 60)


if __name__ == "__main__":
    main()
