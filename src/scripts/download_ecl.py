"""
Download Electricity Load Diagrams (ECL/LD2011_2014) dataset.

Source: UCI Machine Learning Repository (public, no auth required)
  Dataset: ElectricityLoadDiagrams20112014
  URL: https://archive.ics.uci.edu/ml/machine-learning-databases/00321/

Specs:
  - 321 electricity clients (MT_001 … MT_321), Portugal
  - 15-minute intervals, Jan 2011 – Dec 2014 (~4 years)
  - Target: electricity consumption (kWh per 15-min slot)
  - ~140,256 timesteps total

Output (data/ECL/):
  LD2011_2014.txt.zip   — raw download (large: ~52 MB compressed)
  LD2011_2014.txt       — unpacked semicolon-delimited text

Usage:
  python scripts/download_ecl.py
"""

import os
import sys
import zipfile
import requests

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, "data", "ECL")

ZIP_NAME  = "LD2011_2014.txt.zip"
TXT_NAME  = "LD2011_2014.txt"

# Try multiple mirrors in order
SOURCES = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip",
    "https://storage.googleapis.com/ihepc-datasets/LD2011_2014.txt.zip",  # community mirror
]


def download_file(url, dest, chunk=65536):
    print(f"  → {url}")
    try:
        r = requests.get(url, stream=True, timeout=300, allow_redirects=True, verify=False)
        if r.status_code != 200:
            print(f"  HTTP {r.status_code}")
            return False
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            for block in r.iter_content(chunk):
                f.write(block)
                downloaded += len(block)
                if total:
                    pct = downloaded / total * 100
                    print(f"  {pct:5.1f}%  ({downloaded/(1<<20):.1f} MB)", end="\r")
        print()
        size_mb = os.path.getsize(dest) / (1 << 20)
        if size_mb < 1:
            print(f"  ✗ File too small ({size_mb:.2f} MB) — likely an error page")
            os.remove(dest)
            return False
        print(f"  ✓ Downloaded {size_mb:.1f} MB → {dest}")
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    zip_path = os.path.join(DATA_DIR, ZIP_NAME)
    txt_path = os.path.join(DATA_DIR, TXT_NAME)

    print("=" * 60)
    print("ECL (Electricity Load Diagrams) Download")
    print("321 clients · 15-min · Jan 2011 – Dec 2014")
    print("=" * 60)

    # Skip if already extracted
    if os.path.exists(txt_path) and os.path.getsize(txt_path) > 10_000_000:
        size_mb = os.path.getsize(txt_path) / (1 << 20)
        print(f"\n  Already exists: {txt_path} ({size_mb:.0f} MB)")
        print("  Delete it to re-download.")
        return

    # Download ZIP
    if not (os.path.exists(zip_path) and os.path.getsize(zip_path) > 1_000_000):
        success = False
        for url in SOURCES:
            if download_file(url, zip_path):
                success = True
                break
        if not success:
            print("\n  ✗ All sources failed.")
            print("  Manual instructions:")
            print("    wget -O data/ECL/LD2011_2014.txt.zip \\")
            print("      'https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip'")
            sys.exit(1)
    else:
        print(f"  ZIP already present: {zip_path}")

    # Unzip
    print("\n  Extracting ZIP...")
    with zipfile.ZipFile(zip_path, "r") as z:
        members = z.namelist()
        print(f"  Contents: {members}")
        z.extractall(DATA_DIR)
    print(f"  ✓ Extracted to: {DATA_DIR}")

    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETE")
    print(f"  Raw file: {txt_path}")
    print("  Next: python scripts/preprocess_ecl.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
