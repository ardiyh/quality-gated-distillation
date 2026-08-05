"""
Download and Extract SDWPF (Spatial Dynamic Wind Power Forecasting) dataset.

Source: Baidu KDD Cup 2022 — 134 wind turbines, 245 days, 10-min intervals.
Available via Hugging Face: AI4Climate/WindFarm_raw (sdwpf_kddcup.tar.gz)

Usage:
  python download_sdwpf.py
"""

import os
import sys
import argparse
import tarfile

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # STC-code/
DATA_DIR = os.path.join(BASE_DIR, "data", "SDWPF")


def download_and_extract():
    """Download SDWPF dataset from Hugging Face and extract it."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Installing huggingface_hub...")
        os.system(f"{sys.executable} -m pip install huggingface_hub")
        from huggingface_hub import hf_hub_download

    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 60)
    print("Downloading SDWPF Dataset (tar.gz) from Hugging Face")
    print("=" * 60)

    repo_id = "AI4Climate/WindFarm_raw"
    archive_name = "sdwpf_kddcup.tar.gz"
    local_archive_path = os.path.join(DATA_DIR, archive_name)

    # 1. Download archive
    if not os.path.exists(local_archive_path):
        print(f"  Downloading {archive_name}...")
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename=archive_name,
                repo_type="dataset",
                local_dir=DATA_DIR,
                local_dir_use_symlinks=False,
            )
            print(f"  ✓ Downloaded: {local_archive_path}")
        except Exception as e:
            print(f"  ✗ Failed to download {archive_name}: {e}")
            return False
    else:
        print(f"  Already exists: {local_archive_path}")

    # 2. Extract archive
    print("\n  Extracting archive...")
    try:
        with tarfile.open(local_archive_path, "r:gz") as tar:
            tar.extractall(path=DATA_DIR)
        print(f"  ✓ Extracted to {DATA_DIR}")
    except Exception as e:
        print(f"  ✗ Failed to extract: {e}")
        return False

    # 3. Flatten or Verify files
    # The archive usually contains a 'sdwpf_kddcup/' subfolder
    extracted_parent = os.path.join(DATA_DIR, "sdwpf_kddcup")
    if os.path.isdir(extracted_parent):
        import shutil
        print(f"  Moving files from {extracted_parent} to {DATA_DIR}...")
        for item in os.listdir(extracted_parent):
            s = os.path.join(extracted_parent, item)
            d = os.path.join(DATA_DIR, item)
            if os.path.exists(d):
                if os.path.isdir(d):
                    shutil.rmtree(d)
                else:
                    os.remove(d)
            shutil.move(s, d)
        os.rmdir(extracted_parent)

    return True


def main():
    global DATA_DIR
    parser = argparse.ArgumentParser(description="Download & Extract SDWPF dataset")
    parser.add_argument("--data-dir", type=str, default=DATA_DIR,
                        help="Target directory for data files")
    args = parser.parse_args()

    DATA_DIR = args.data_dir

    success = download_and_extract()
    if not success:
        print("\nFallback: Please download manually from:")
        print("  https://huggingface.co/datasets/AI4Climate/WindFarm_raw")
        print(f"  and place sdwpf_kddcup.tar.gz in: {DATA_DIR}")
        sys.exit(1)

    # Verify key files
    print("\n--- File Check ---")
    expected_files = ["sdwpf_245days_v1.csv", "sdwpf_baidukddcup2022_turb_location.csv"]
    for f in expected_files:
        path = os.path.join(DATA_DIR, f)
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  ✓ {f} ({size_mb:.1f} MB)")
        else:
            print(f"  ✗ {f} NOT FOUND")


if __name__ == "__main__":
    main()
