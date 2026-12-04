"""Download or verify In-the-Wild Audio Deepfake Dataset.

Paper: "Does audio deepfake detection generalize?" (Müller et al., Interspeech 2022)
License: Creative Commons Attribution 4.0 International (CC-BY 4.0)
Hugging Face: mueller91/In-The-Wild
URL: https://huggingface.co/datasets/mueller91/In-The-Wild
Portal: https://deepfake-total.com/in_the_wild
"""
import argparse
import os

DATASET_NAME = "In-the-Wild (ITW) Audio Deepfake Dataset"
LICENSE = "Creative Commons Attribution 4.0 International (CC-BY 4.0)"
OFFICIAL_PAGE = "https://huggingface.co/datasets/mueller91/In-The-Wild"
TARGET_DIR = os.path.join("datasets", "in_the_wild")


def print_info():
    """Display dataset license, source repository, and composition details."""
    print("=" * 70)
    print(f"Dataset: {DATASET_NAME}")
    print(f"Authors: Nicolas M. Müller et al. (Fraunhofer AISEC)")
    print(f"License: {LICENSE}")
    print(f"Terms: Free for research and commercial use with attribution (CC-BY 4.0).")
    print(f"Official Source: {OFFICIAL_PAGE}")
    print(f"Destination Folder: {TARGET_DIR}")
    print(f"Composition: 58 politicians/celebrities, ~20.8h real, ~17.2h fake audio.")
    print("=" * 70)


def download(subset_only=True):
    """Download In-the-Wild metadata or full dataset via huggingface_hub."""
    print_info()
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Please install huggingface_hub: pip install huggingface-hub")
        return

    os.makedirs(TARGET_DIR, exist_ok=True)
    print(f"\nAccessing Hugging Face repository 'mueller91/In-The-Wild'...")
    try:
        patterns = ["*.csv", "*.json", "README.md"] if subset_only else None
        print(f"Downloading files into {TARGET_DIR}...")
        snapshot_download(
            repo_id="mueller91/In-The-Wild",
            repo_type="dataset",
            local_dir=TARGET_DIR,
            allow_patterns=patterns
        )
        print("Download complete!")
    except Exception as e:
        print(f"Error accessing dataset: {e}")
        print(f"Manual step: clone or download from {OFFICIAL_PAGE} directly into {TARGET_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Manage {DATASET_NAME}.")
    parser.add_argument("--info", action="store_true", help="Print license, access and manual steps without downloading.")
    parser.add_argument("--download-all", action="store_true", help="Download complete dataset via huggingface_hub (~30 GB).")
    parser.add_argument("--download-meta", action="store_true", help="Download dataset metadata and protocols only.")
    args = parser.parse_args()

    if args.download_all:
        download(subset_only=False)
    elif args.download_meta:
        download(subset_only=True)
    else:
        print_info()
