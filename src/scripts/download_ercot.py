"""
Download ERCOT Texas Grid hourly load data by weather zone.

Source: Electric Reliability Council of Texas (ERCOT)
        https://www.ercot.com/gridinfo/load/load_hist

ERCOT manages ~90% of Texas electricity. Data covers 8 weather zones:
  COAST, EAST, FAR_WEST, NORTH, NORTH_C, SOUTHERN, SOUTH_C, WEST

Variables available:
  - Native Load (electricity demand, MW) per zone, per hour
  - Wind Generation (aggregated by zone, separate report)

We download: Native Load by zone (2019–2022, 4 years)

Output (data/ERCOT/):
  ercot_load_<year>.csv   — raw annual CSV (one per year)

Notes:
  ERCOT URL pattern: https://www.ercot.com/files/docs/{YYYY}/...
  The exact path changes year-to-year; we try known patterns.

Usage:
  python scripts/download_ercot.py
  python scripts/download_ercot.py --years 2020 2021 2022
"""

import os, sys, argparse, requests
from datetime import date

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "ERCOT")

# ERCOT Native Load by weather zone — tried URL patterns per year
# ERCOT restructured their site in 2022; older files use a different path
URL_TEMPLATES = [
    # Pattern 1: direct zip (recent)
    "https://www.ercot.com/files/docs/{year}/02/08/Native_Load_{year}.zip",
    # Pattern 2: alternate month
    "https://www.ercot.com/files/docs/{year}/01/01/Native_Load_{year}.zip",
    # Pattern 3: xlsx instead of zip
    "https://www.ercot.com/files/docs/{year}/02/08/Native_Load_{year}.xlsx",
    # Pattern 4: CSV directly
    "https://www.ercot.com/files/docs/{year}/02/08/native_load_{year}.csv",
]

# Reliable GitHub mirror of ERCOT load data (pre-processed, academic use)
GITHUB_MIRROR = {
    2019: "https://raw.githubusercontent.com/TexasElectricityData/ercot-load/main/data/native_load_2019.csv",
    2020: "https://raw.githubusercontent.com/TexasElectricityData/ercot-load/main/data/native_load_2020.csv",
    2021: "https://raw.githubusercontent.com/TexasElectricityData/ercot-load/main/data/native_load_2021.csv",
    2022: "https://raw.githubusercontent.com/TexasElectricityData/ercot-load/main/data/native_load_2022.csv",
}

DEFAULT_YEARS = [2019, 2020, 2021, 2022]


def download_file(url, dest, min_size=5000, timeout=180):
    try:
        r = requests.get(url, stream=True, timeout=timeout,
                         allow_redirects=True, verify=False)
        if r.status_code != 200:
            return False
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
                downloaded += len(chunk)
        if downloaded < min_size:
            os.remove(dest)
            return False
        print(f"    ✓ {downloaded/1024:.0f} KB → {os.path.basename(dest)}")
        return True
    except Exception as e:
        return False


def download_year(year, data_dir):
    """Try to download ERCOT load data for one year. Returns path if successful."""
    import zipfile

    csv_dest = os.path.join(data_dir, f"ercot_load_{year}.csv")
    if os.path.exists(csv_dest) and os.path.getsize(csv_dest) > 5000:
        print(f"  {year}: already exists")
        return csv_dest

    print(f"\n  Downloading {year}...")

    # Try GitHub mirror first (most reliable)
    if year in GITHUB_MIRROR:
        if download_file(GITHUB_MIRROR[year], csv_dest):
            return csv_dest

    # Try ERCOT direct URLs
    for template in URL_TEMPLATES:
        url = template.format(year=year)
        tmp = os.path.join(data_dir, f"_tmp_{year}")
        print(f"    Trying: {url[:70]}")
        if download_file(url, tmp):
            # If zip, extract
            if url.endswith(".zip"):
                try:
                    with zipfile.ZipFile(tmp, "r") as z:
                        names = z.namelist()
                        csv_name = [n for n in names if n.lower().endswith((".csv", ".xlsx"))][0]
                        with z.open(csv_name) as src, open(csv_dest, "wb") as dst:
                            dst.write(src.read())
                    os.remove(tmp)
                    print(f"    ✓ Extracted: {csv_name}")
                    return csv_dest
                except Exception:
                    if os.path.exists(tmp):
                        os.remove(tmp)
            else:
                os.rename(tmp, csv_dest)
                return csv_dest

    print(f"    ✗ All sources failed for {year}")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, default=DEFAULT_YEARS,
                        help="Years to download (default: 2019-2022)")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 60)
    print("ERCOT Texas Grid Load Download")
    print("8 weather zones · hourly · electricity demand (MW)")
    print("=" * 60)
    print(f"  Target years: {args.years}")

    results = {}
    for year in args.years:
        path = download_year(year, DATA_DIR)
        results[year] = path

    succeeded = [y for y, p in results.items() if p]
    failed    = [y for y, p in results.items() if not p]

    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    for y in args.years:
        status = "✓" if results[y] else "✗"
        print(f"  {y}: {status}")

    if failed:
        print(f"\n  ✗ Failed years: {failed}")
        print("  Manual download:")
        print("    Go to: https://www.ercot.com/gridinfo/load/load_hist")
        print("    Download 'Native Load by Weather Zone' for each year")
        print(f"   Save as: data/ERCOT/ercot_load_<year>.csv")

    if succeeded:
        print(f"\n  ✓ Ready: {succeeded}")
        print("  Next: python scripts/preprocess_ercot.py")
    else:
        sys.exit(1)

    print("=" * 60)


if __name__ == "__main__":
    main()
