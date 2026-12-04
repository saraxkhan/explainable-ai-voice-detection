"""Download or verify WaveFake dataset.

License: Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA 4.0)
Authors: Joel Frank, Lea Schönherr (Ruhr-University Bochum)
Source: Zenodo Record 5642694
URL: https://zenodo.org/records/5642694
DOI: 10.5281/zenodo.5642694
"""
import argparse
import os
import sys
import urllib.request
import zipfile

DATASET_NAME = "WaveFake"
LICENSE = "Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA 4.0)"
OFFICIAL_PAGE = "https://zenodo.org/records/5642694"
TARGET_DIR = os.path.join("datasets", "wavefake")

FILES = [
    {"name": "common_voice_prompts.zip", "url": "https://zenodo.org/records/5642694/files/common_voice_prompts.zip"},
    {"name": "generated_audio.zip", "url": "https://zenodo.org/records/5642694/files/generated_audio.zip"},
]


def print_info():
    """Display WaveFake license, Zenodo source, and archive links."""
    print("=" * 70)
    print(f"Dataset: {DATASET_NAME}")
    print(f"License: {LICENSE}")
    print(f"Terms: Free for non-commercial and commercial research with attribution (CC-BY-SA 4.0).")
    print(f"Official Source: {OFFICIAL_PAGE}")
    print(f"Destination Folder: {TARGET_DIR}")
    print(f"Estimated Size: ~1.5 GB")
    print("Available Archives on Zenodo:")
    for f in FILES:
        print(f" - {f['name']} ({f['url']})")
    print("=" * 70)


def download_progress(count, block_size, total_size):
    """Report download progress percentage and megabytes transferred."""
    if total_size > 0:
        percent = int(count * block_size * 100 / total_size)
        mb = count * block_size / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        sys.stdout.write(f"\rDownloading: {percent}% [{mb:.1f} MB / {total_mb:.1f} MB]")
        sys.stdout.write("\033[K")
        sys.stdout.flush()


def download_and_extract(confirm=False):
    """Download and extract WaveFake zip archives when `confirm=True`."""
    print_info()
    if not confirm:
        print("\n[NOTE] Zenodo files may require downloading via browser if bot rate-limits apply.")
        print(f"To attempt automatic download, re-run with: python {sys.argv[0]} --download")
        print(f"Manual step: Open {OFFICIAL_PAGE}, download the zip files, and extract to {TARGET_DIR}")
        return

    os.makedirs(TARGET_DIR, exist_ok=True)
    for f in FILES:
        dest = os.path.join(TARGET_DIR, f["name"])
        if not os.path.exists(dest):
            print(f"\nDownloading {f['name']}...")
            try:
                headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
                req = urllib.request.Request(f["url"], headers=headers)
                with urllib.request.urlopen(req) as resp, open(dest, 'wb') as out_file:
                    total_size = int(resp.info().get('Content-Length', -1))
                    downloaded = 0
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        out_file.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            pct = int(downloaded * 100 / total_size)
                            sys.stdout.write(f"\r{f['name']}: {pct}% [{downloaded/(1024*1024):.1f}/{total_size/(1024*1024):.1f} MB]")
                            sys.stdout.flush()
                print(f"\nSaved {dest}")
            except Exception as e:
                print(f"\nFailed to download {f['name']}: {e}")
                print(f"Please download {f['url']} directly and place in {TARGET_DIR}")
                continue

        if dest.endswith(".zip") and os.path.exists(dest):
            print(f"Extracting {dest}...")
            try:
                with zipfile.ZipFile(dest, 'r') as zip_ref:
                    zip_ref.extractall(TARGET_DIR)
                print("Extracted successfully.")
            except Exception as e:
                print(f"Extraction error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Manage {DATASET_NAME} dataset.")
    parser.add_argument("--info", action="store_true", help="Print license, access and manual steps without downloading.")
    parser.add_argument("--download", action="store_true", help="Download and extract WaveFake.")
    args = parser.parse_args()

    if args.download:
        download_and_extract(confirm=True)
    else:
        print_info()
