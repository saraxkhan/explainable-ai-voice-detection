"""download_wavefake_subset.py - Extracts stratified WaveFake subset from Zenodo via HTTP range requests.
Out-of-Domain Dataset Pipeline

Features:
- Connects to Zenodo Record 5642694 without downloading the full 28.9 GB archive.
- Uses remotezip to read the central directory and extract only selected audio files.
- Extracts 150-300 English LJSpeech-based clips per vocoder + 100 TTS pipeline clips.
- Excludes Japanese JSUT clips.
- Compiles the exact list of LJSpeech sentence IDs (e.g. LJ013-0060) so matching real audio
  can be paired 1-to-1.
"""
import argparse
import json
import os
import re
import sys

# Ensure root directory is in sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import requests
from remotezip import RemoteZip
import config

config.seed_everything(config.RANDOM_SEED)

ZENODO_WAVEFAKE_URL = "https://zenodo.org/api/records/5642694/files/generated_audio.zip/content"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"

ENGLISH_VOCODERS = [
    "ljspeech_full_band_melgan",
    "ljspeech_hifiGAN",
    "ljspeech_melgan",
    "ljspeech_melgan_large",
    "ljspeech_multi_band_melgan",
    "ljspeech_parallel_wavegan",
    "ljspeech_waveglow"
]

TTS_PIPELINE = "common_voices_prompts_from_conformer_fastspeech2_pwg_ljspeech"


def extract_ljspeech_id(filename):
    """Extract standard LJSpeech sentence identifier like 'LJ013-0060'."""
    m = re.search(r"(LJ\d{3}-\d{4})", filename)
    return m.group(1) if m else None


def download_wavefake_subset(output_dir="datasets/wavefake",
                             clips_per_vocoder=150,
                             clips_tts=100,
                             seed=config.RANDOM_SEED):
    """Extract a stratified English WaveFake subset from Zenodo via HTTP range requests."""
    print("=" * 80)
    print("REMOTE WAVEFAKE SUBSET EXTRACTION (HTTP Range Requests on Zenodo)")
    print(f"Target: {clips_per_vocoder} clips per English vocoder ({len(ENGLISH_VOCODERS)} vocoders)")
    print(f"Target: {clips_tts} clips from TTS pipeline")
    print(f"Destination: {output_dir} | Seed: {seed}")
    print("=" * 80)

    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
        "Accept-Encoding": "identity"
    }
    session = requests.Session()
    session.headers.update(headers)

    print(f"\n[1/3] Connecting to Zenodo archive: {ZENODO_WAVEFAKE_URL} ...")
    print("Fetching ZIP central directory index (approx. 50 seconds) ...")

    with RemoteZip(ZENODO_WAVEFAKE_URL, session=session, support_suffix_range=False) as rz:
        infolist = rz.infolist()
        print(f"Catalog loaded: {len(infolist)} total items in remote archive.")

        # Group by category
        by_category = {voc: [] for voc in ENGLISH_VOCODERS}
        by_category[TTS_PIPELINE] = []

        for info in infolist:
            if info.filename.endswith("/"):
                continue
            parts = info.filename.split("/")
            if len(parts) >= 2:
                cat = parts[1]
                if cat in by_category:
                    by_category[cat].append(info)

        print("\nAvailable clips per category:")
        for cat, items in by_category.items():
            print(f"  • {cat:65s}: {len(items):5d} clips available")

        # Select stratified subset
        selected_files = []
        for voc in ENGLISH_VOCODERS:
            pool = by_category[voc]
            n_take = min(len(pool), clips_per_vocoder)
            if n_take > 0:
                indices = rng.choice(len(pool), size=n_take, replace=False)
                for idx in indices:
                    selected_files.append((voc, pool[idx]))

        # Select TTS pipeline clips
        pool_tts = by_category[TTS_PIPELINE]
        n_take_tts = min(len(pool_tts), clips_tts)
        if n_take_tts > 0:
            indices = rng.choice(len(pool_tts), size=n_take_tts, replace=False)
            for idx in indices:
                selected_files.append((TTS_PIPELINE, pool_tts[idx]))

        print(f"\n[2/3] Selected {len(selected_files)} clips for extraction.")
        total_bytes = sum(info.file_size for _, info in selected_files)
        print(f"Total download size: {total_bytes / (1024 * 1024):.2f} MB (vs 28,900 MB full archive)")

        # Download selected clips
        print("\n[3/3] Extracting clips via HTTP range requests...")
        extracted_records = []
        matched_sentence_ids = set()

        for idx, (cat, info) in enumerate(selected_files):
            fname = os.path.basename(info.filename)
            dest_folder = os.path.join(output_dir, cat)
            os.makedirs(dest_folder, exist_ok=True)
            dest_path = os.path.join(dest_folder, fname)

            # Check if already extracted
            if not os.path.exists(dest_path) or os.path.getsize(dest_path) != info.file_size:
                data = rz.read(info.filename)
                with open(dest_path, "wb") as f:
                    f.write(data)

            # Extract sentence ID
            sent_id = extract_ljspeech_id(fname)
            if sent_id:
                matched_sentence_ids.add(sent_id)

            extracted_records.append({
                "path": dest_path.replace("\\", "/"),
                "category": cat,
                "filename": fname,
                "sentence_id": sent_id,
                "file_size": info.file_size
            })

            if (idx + 1) % 100 == 0 or (idx + 1) == len(selected_files):
                print(f"  --> Extracted {idx + 1:4d} / {len(selected_files)} clips ({fname})")

    # Save metadata and matched sentence IDs
    summary_path = os.path.join(output_dir, "extracted_fake_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "total_extracted": len(extracted_records),
            "total_bytes": total_bytes,
            "clips_per_vocoder": clips_per_vocoder,
            "clips_tts": clips_tts,
            "seed": seed,
            "categories": {cat: sum(1 for r in extracted_records if r["category"] == cat) for cat in by_category}
        }, f, indent=2)

    matched_ids_path = os.path.join(output_dir, "matched_sentence_ids.json")
    with open(matched_ids_path, "w") as f:
        json.dump(sorted(list(matched_sentence_ids)), f, indent=2)

    print("\n" + "=" * 80)
    print("EXTRACTION COMPLETE!")
    print(f"Total clips saved: {len(extracted_records)}")
    print(f"Total download: {total_bytes / (1024 * 1024):.2f} MB")
    print(f"Matched LJSpeech sentence IDs collected: {len(matched_sentence_ids)}")
    print(f"Saved metadata: {summary_path}")
    print(f"Saved matched sentence IDs: {matched_ids_path}")
    print("=" * 80)
    return extracted_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download WaveFake Stratified Subset from Zenodo")
    parser.add_argument("--output-dir", type=str, default="datasets/wavefake", help="Output directory")
    parser.add_argument("--clips-per-vocoder", type=int, default=150, help="Clips per English vocoder")
    parser.add_argument("--clips-tts", type=int, default=100, help="Clips from conformer FastSpeech2 pipeline")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="Random seed")
    args = parser.parse_args()

    download_wavefake_subset(
        output_dir=args.output_dir,
        clips_per_vocoder=args.clips_per_vocoder,
        clips_tts=args.clips_tts,
        seed=args.seed
    )
