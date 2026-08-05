"""
Download PEMS traffic datasets (PEMS03, PEMS04) for ST-Chronos framework.

Source: PeMS (Performance Measurement System), California DOT.
Pre-processed versions widely mirrored in ST literature repos
(STAEformer, ASTGNN, PDFormer, etc.)

Format in repos:
  PEMS04.npz  — shape (T, N, C): 16992 × 307 × 3 (flow, occupancy, speed)
  PEMS04.csv  — adjacency list: from_id, to_id, cost

Output (data/PEMS04/ and data/PEMS03/):
  pems04.npz / pems03.npz   — raw array file
  pems04_adj.csv / ...      — adjacency CSV

Usage:
  python scripts/download_pems.py --dataset pems04
  python scripts/download_pems.py --dataset pems03
  python scripts/download_pems.py --dataset all
"""

import os
import sys
import argparse
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Multiple mirror sources per dataset — tries in order until one succeeds.
# All are public GitHub raw links or academic hosting.
PEMS_SOURCES = {
    "pems04": {
        "data_dir":   os.path.join(BASE_DIR, "data", "PEMS04"),
        "npz_file":   "pems04.npz",
        "adj_file":   "pems04_adj.csv",
        "npz_urls": [
            "https://github.com/XDZhelheim/STAEformer/raw/main/data/PEMS04/PEMS04.npz",
            "https://github.com/guoshnBJTU/ASTGNN/raw/main/data/PEMS04/PEMS04.npz",
            "https://github.com/liangzhehan/PDFORMER/raw/main/data/PEMS04/PEMS04.npz",
        ],
        "adj_urls": [
            "https://github.com/XDZhelheim/STAEformer/raw/main/data/PEMS04/PEMS04.csv",
            "https://github.com/guoshnBJTU/ASTGNN/raw/main/data/PEMS04/PEMS04.csv",
            "https://github.com/liangzhehan/PDFORMER/raw/main/data/PEMS04/PEMS04.csv",
        ],
        "nodes": 307,
        "timesteps": 16992,
        "interval": "5 min",
        "desc": "PeMS District 4 — 307 sensors, 59 days (Jan–Feb 2018)",
    },
    "pems03": {
        "data_dir":   os.path.join(BASE_DIR, "data", "PEMS03"),
        "npz_file":   "pems03.npz",
        "adj_file":   "pems03_adj.csv",
        "npz_urls": [
            "https://github.com/XDZhelheim/STAEformer/raw/main/data/PEMS03/PEMS03.npz",
            "https://github.com/guoshnBJTU/ASTGNN/raw/main/data/PEMS03/PEMS03.npz",
            "https://github.com/liangzhehan/PDFORMER/raw/main/data/PEMS03/PEMS03.npz",
        ],
        "adj_urls": [
            "https://github.com/XDZhelheim/STAEformer/raw/main/data/PEMS03/PEMS03.csv",
            "https://github.com/guoshnBJTU/ASTGNN/raw/main/data/PEMS03/PEMS03.csv",
            "https://github.com/liangzhehan/PDFORMER/raw/main/data/PEMS03/PEMS03.csv",
        ],
        "nodes": 358,
        "timesteps": 26208,
        "interval": "5 min",
        "desc": "PeMS District 3 — 358 sensors, 91 days (Sept–Nov 2018)",
    },
}


def download_file(url, dest_path, min_size=10_000):
    """Try downloading a file. Returns True on success."""
    try:
        r = requests.get(url, stream=True, timeout=120, verify=False,
                         allow_redirects=True)
        if r.status_code != 200:
            print(f"    HTTP {r.status_code}")
            return False
        total = int(r.headers.get("content-length", 0))
        if 0 < total < min_size:
            print(f"    Too small ({total} bytes), likely error page")
            return False
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
        size_kb = os.path.getsize(dest_path) / 1024
        print(f"    ✓ {os.path.basename(dest_path)} ({size_kb:.0f} KB)")
        return True
    except Exception as e:
        print(f"    Error: {e}")
        return False


def download_pems(name):
    info = PEMS_SOURCES[name]
    os.makedirs(info["data_dir"], exist_ok=True)
    print(f"\n{'='*60}")
    print(f"Downloading {name.upper()}: {info['desc']}")
    print(f"{'='*60}")

    npz_path = os.path.join(info["data_dir"], info["npz_file"])
    adj_path = os.path.join(info["data_dir"], info["adj_file"])

    # Data file
    if os.path.exists(npz_path) and os.path.getsize(npz_path) > 100_000:
        print(f"  Data already exists: {npz_path}")
    else:
        success = False
        for url in info["npz_urls"]:
            print(f"  Trying: {url}")
            if download_file(url, npz_path, min_size=100_000):
                success = True
                break
        if not success:
            print(f"\n  ✗ All mirrors failed for {name} data.")
            print("  Manual download instructions:")
            print("    1. Go to: https://github.com/XDZhelheim/STAEformer/tree/main/data")
            print(f"   2. Download {name.upper()}/{name.upper()}.npz")
            print(f"   3. Save as: {npz_path}")
            return False

    # Adjacency file
    if os.path.exists(adj_path) and os.path.getsize(adj_path) > 100:
        print(f"  Adjacency already exists: {adj_path}")
    else:
        success = False
        for url in info["adj_urls"]:
            print(f"  Trying adj: {url}")
            if download_file(url, adj_path, min_size=100):
                success = True
                break
        if not success:
            print(f"  ✗ Failed to download adjacency for {name}.")
            return False

    print(f"  ✓ {name.upper()} ready — {info['nodes']} nodes, "
          f"{info['timesteps']} timesteps, interval={info['interval']}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all",
                        choices=["pems03", "pems04", "all"])
    args = parser.parse_args()

    targets = list(PEMS_SOURCES.keys()) if args.dataset == "all" else [args.dataset]
    ok = [download_pems(d) for d in targets]

    print("\n" + "=" * 60)
    for d, success in zip(targets, ok):
        status = "✓ OK" if success else "✗ FAILED"
        print(f"  {d.upper():10s}: {status}")
    print("=" * 60)
    if all(ok):
        print("  Next: python scripts/preprocess_pems.py --dataset pems04")


if __name__ == "__main__":
    main()
