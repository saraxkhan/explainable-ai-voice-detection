"""Download or verify ASVspoof 2019 Logical Access (LA) dataset.

License: Open Data Commons Attribution License (ODC-By v1.0)
Source: University of Edinburgh DataShare
URL: https://datashare.ed.ac.uk/handle/10283/3336
DOI: 10.7488/ds/2555
"""
import argparse
import os
import sys
import urllib.request
import zipfile

DATASET_NAME = "ASVspoof 2019 LA"
LICENSE = "Open Data Commons Attribution License (ODC-By v1.0)"
OFFICIAL_PAGE = "https://datashare.ed.ac.uk/handle/10283/3336"
DIRECT_URL = "https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip"
TARGET_DIR = os.path.join("datasets", "asvspoof2019_la")


def print_info():
    """Display dataset license, source URL, and download size."""
    print("=" * 70)
    print(f"Dataset: {DATASET_NAME}")
    print(f"License: {LICENSE}")
    print(f"Terms: Free for academic and research use. No registration required.")
    print(f"Official Source: {OFFICIAL_PAGE}")
    print(f"Direct Download URL: {DIRECT_URL}")
    print(f"Destination Folder: {TARGET_DIR}")
    print(f"Estimated Size: ~7.2 GB (Compressed ZIP)")
    print("=" * 70)


def download_progress(count, block_size, total_size):
    """Report download progress percentage and megabytes transferred."""
    if total_size > 0:
        percent = int(count * block_size * 100 / total_size)
        mb = count * block_size / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        sys.stdout.write(f"\rDownloading {DATASET_NAME}: {percent}% [{mb:.1f} MB / {total_mb:.1f} MB]")
        sys.stdout.write("\033[K")
        sys.stdout.flush()


def download_and_extract(confirm=False):
    """Download and extract ASVspoof 2019 LA archive when `confirm=True`."""
    print_info()
    if not confirm:
        print("\n[NOTE] Downloading ~7.2 GB requires significant bandwidth and storage.")
        print(f"To download automatically, re-run with: python {sys.argv[0]} --download")
        print(f"Alternatively, manually download {DIRECT_URL} and unzip to {TARGET_DIR}")
        return

    os.makedirs(TARGET_DIR, exist_ok=True)
    zip_path = os.path.join(TARGET_DIR, "LA.zip")

    if not os.path.exists(zip_path):
        print(f"\nStarting download from {DIRECT_URL}...")
        try:
            urllib.request.urlretrieve(DIRECT_URL, zip_path, reporthook=download_progress)
            print(f"\nDownload complete: {zip_path}")
        except Exception as e:
            print(f"\nDownload failed: {e}")
            print(f"Please manually download from {DIRECT_URL} and place into {zip_path}")
            return
    else:
        print(f"\nArchive already present at {zip_path}")

    print(f"Extracting {zip_path} into {TARGET_DIR}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(TARGET_DIR)
        print("Extraction complete!")
    except Exception as e:
        print(f"Extraction failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Manage {DATASET_NAME} dataset.")
    parser.add_argument("--info", action="store_true", help="Print license, access and manual steps without downloading.")
    parser.add_argument("--download", action="store_true", help="Download and extract LA.zip.")
    args = parser.parse_args()

    if args.download:
        download_and_extract(confirm=True)
    else:
        print_info()
