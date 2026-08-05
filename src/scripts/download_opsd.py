"""
Download Open Power System Data (OPSD) European Time Series.

Source: Open Power System Data (https://open-power-system-data.org)
        Funded by EU/German research programs; widely cited in IEEE energy papers.

Target variables (per country):
  wind_generation_actual  — hourly actual wind power output (MW)
  solar_generation_actual — hourly actual solar PV output (MW)

Countries used as spatial nodes (10):
  DE (Germany), FR (France), GB (Great Britain), NL (Netherlands),
  BE (Belgium), AT (Austria), CH (Switzerland), DK (Denmark),
  SE (Sweden), NO (Norway)

Download:
  Primary  — GitHub mirror (Open-Power-System-Data org)
  Fallback — data.open-power-system-data.org direct

Output (data/OPSD/):
  opsd_raw.csv  — raw stacked/singleindex time series

Usage:
  python scripts/download_opsd.py
  python scripts/download_opsd.py --variable wind   # wind only (default)
  python scripts/download_opsd.py --variable solar
"""

import os, sys, argparse, requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "OPSD")

# Multiple mirrors: same dataset, different hosts
# singleindex = wide format (one row per timestamp, columns = country_variable)
SOURCES = [
    "https://raw.githubusercontent.com/Open-Power-System-Data/time_series/2020-10-06/time_series_60min_singleindex.csv",
    "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv",
    "https://zenodo.org/record/3955242/files/time_series_60min_singleindex.csv",
]

OUT_FILE = "opsd_raw.csv"


def download_file(url, dest, min_mb=5):
    print(f"  → {url[:80]}...")
    try:
        r = requests.get(url, stream=True, timeout=600,
                         allow_redirects=True, verify=False)
        if r.status_code != 200:
            print(f"    HTTP {r.status_code}")
            return False
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(65536):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(f"    {downloaded/(1<<20):6.1f} / {total/(1<<20):.1f} MB", end="\r")
        print()
        size_mb = os.path.getsize(dest) / (1 << 20)
        if size_mb < min_mb:
            print(f"    ✗ Too small ({size_mb:.1f} MB)")
            os.remove(dest)
            return False
        print(f"    ✓ {size_mb:.1f} MB saved → {os.path.basename(dest)}")
        return True
    except Exception as e:
        print(f"    Error: {e}")
        if os.path.exists(dest):
            os.remove(dest)
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variable", default="wind",
                        choices=["wind", "solar", "both"],
                        help="Which energy variable to download (default: wind)")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    dest = os.path.join(DATA_DIR, OUT_FILE)

    print("=" * 60)
    print("OPSD European Energy Time Series Download")
    print("10 countries · hourly · wind + solar generation")
    print("=" * 60)

    if os.path.exists(dest) and os.path.getsize(dest) > 5 * (1 << 20):
        size_mb = os.path.getsize(dest) / (1 << 20)
        print(f"\n  Already exists: {dest} ({size_mb:.0f} MB)")
        print("  Delete it to re-download.")
        return

    print(f"\n  Target variable: {args.variable}")
    print(f"  Note: Full file is ~150-200 MB (contains all European countries).")
    print(f"  preprocess_opsd.py will filter to 10 countries × wind/solar.\n")

    success = False
    for url in SOURCES:
        if download_file(url, dest, min_mb=5):
            success = True
            break

    if not success:
        print("\n  ✗ All automatic sources failed.")
        print("  Manual download:")
        print("    wget -O data/OPSD/opsd_raw.csv \\")
        print("      'https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv'")
        print("  OR: visit https://open-power-system-data.org/data-packages/time_series")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("DOWNLOAD COMPLETE")
    print(f"  File: {dest}")
    print("  Next: python scripts/preprocess_opsd.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
