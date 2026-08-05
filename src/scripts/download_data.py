"""
Download traffic datasets (METR-LA, PEMS-BAY).

Usage:
  python download_data.py --dataset metr-la
  python download_data.py --dataset pems-bay
  python download_data.py --dataset all
"""

import os
import sys
import argparse
import requests
import zipfile

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root: STC-code/

DATASET_URLS = {
    "metr-la": {
        "data_dir": os.path.join(BASE_DIR, "data", "MetrLA"),
        "sources": [
            {
                "url": "https://graphmining.ai/temporal_datasets/METR-LA.zip",
                "is_zip": True,
                "target": "metr-la.h5",
            },
            {
                "url": "https://github.com/liyaguang/DCRNN/raw/master/data/metr-la.h5",
                "is_zip": False,
                "target": "metr-la.h5",
            },
        ],
        "adj_url": "https://github.com/liyaguang/DCRNN/raw/master/data/sensor_graph/adj_mx.pkl",
        "adj_file": "adj_mx.pkl",
    },
    "pems-bay": {
        "data_dir": os.path.join(BASE_DIR, "data", "PEMS-BAY"),
        "sources": [
            {
                "url": "https://graphmining.ai/temporal_datasets/PEMS-BAY.zip",
                "is_zip": True,
                "target": "pems-bay.h5",
            },
            {
                "url": "https://github.com/liyaguang/DCRNN/raw/master/data/pems-bay.h5",
                "is_zip": False,
                "target": "pems-bay.h5",
            },
        ],
        "adj_url": "https://github.com/liyaguang/DCRNN/raw/master/data/sensor_graph/adj_mx_bay.pkl",
        "adj_file": "adj_mx_bay.pkl",
    },
}


def download_file(url, dest_path):
    """Download a file from URL."""
    print(f"  Downloading from {url}...")
    try:
        r = requests.get(url, stream=True, allow_redirects=True, timeout=120, verify=False)
        if r.status_code == 200:
            total_size = int(r.headers.get('content-length', 0))
            if 0 < total_size < 2000:
                print(f"  File too small ({total_size} bytes), likely an error page.")
                return False

            with open(dest_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            size_mb = os.path.getsize(dest_path) / (1024 * 1024)
            print(f"  ✓ Downloaded: {dest_path} ({size_mb:.1f} MB)")
            return True
        else:
            print(f"  ✗ HTTP {r.status_code}")
            return False
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def download_dataset(name):
    """Download a single dataset (data + adjacency)."""
    info = DATASET_URLS[name]
    data_dir = info["data_dir"]
    os.makedirs(data_dir, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"Downloading: {name.upper()}")
    print(f"Directory:   {data_dir}")
    print(f"{'='*50}")

    # 1. Download data file
    target_path = os.path.join(data_dir, info["sources"][0]["target"])
    if os.path.exists(target_path) and os.path.getsize(target_path) > 1000:
        print(f"  Data file already exists: {target_path}")
    else:
        success = False
        for source in info["sources"]:
            if source["is_zip"]:
                zip_path = os.path.join(data_dir, f"{name}.zip")
                if download_file(source["url"], zip_path):
                    try:
                        with zipfile.ZipFile(zip_path, 'r') as z:
                            print(f"  ZIP contents: {z.namelist()}")
                            z.extractall(data_dir)
                        os.remove(zip_path)
                        success = True
                        break
                    except zipfile.BadZipFile:
                        print("  Not a valid ZIP file.")
            else:
                dest = os.path.join(data_dir, source["target"])
                if download_file(source["url"], dest):
                    success = True
                    break

        if not success:
            print(f"  ✗ Failed to download {name} data!")
            return False

    # 2. Download adjacency matrix
    adj_path = os.path.join(data_dir, info["adj_file"])
    if os.path.exists(adj_path) and os.path.getsize(adj_path) > 1000:
        print(f"  Adjacency file already exists: {adj_path}")
    else:
        if not download_file(info["adj_url"], adj_path):
            print(f"  ✗ Failed to download adjacency matrix!")
            return False

    print(f"  ✓ {name.upper()} dataset ready!")
    return True


def main():
    parser = argparse.ArgumentParser(description="Download traffic datasets")
    parser.add_argument("--dataset", type=str, default="all",
                        choices=["metr-la", "pems-bay", "all"],
                        help="Dataset to download")
    args = parser.parse_args()

    if args.dataset == "all":
        datasets = list(DATASET_URLS.keys())
    else:
        datasets = [args.dataset]

    for ds in datasets:
        download_dataset(ds)

    print("\nDone!")


if __name__ == "__main__":
    main()
