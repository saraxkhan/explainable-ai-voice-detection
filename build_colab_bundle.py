"""build_colab_bundle.py - Creates a compact audio + manifest bundle for Google Colab training.
Stage 2

Creates:
- colab_bundle.zip containing:
  - Stratified training subset (~8,000 clips, balanced real/fake, stratified across A01-A06)
  - Full validation split (571 clips)
  - Stratified generalization test split (2,000 clips, stratified across A07-A19)
  - Selection seen clips (8 clips)
  - colab_manifest.csv with relative paths
  - All essential Stage 2 scripts: train.py, augmentations.py, vcd.py, evaluate.py, config.py
"""
import argparse
import os
import zipfile
import pandas as pd

import config
import evaluate

config.seed_everything(config.RANDOM_SEED)

DEFAULT_MAX_TRAIN_CLIPS = 8000
DEFAULT_MAX_TEST_CLIPS = 2000


def build_bundle(manifest_path="manifest.csv", output_zip="colab_bundle.zip",
                 max_train=DEFAULT_MAX_TRAIN_CLIPS, max_test=DEFAULT_MAX_TEST_CLIPS):
    """Package stratified train/val/test audio clips and Stage 2 scripts into a zip bundle."""
    print("=" * 75)
    print("BUILDING COMPACT GOOGLE COLAB TRAINING BUNDLE")
    print(f"Max train clips: {max_train} | Max test clips: {max_test} | Seed: {config.RANDOM_SEED}")
    print("=" * 75)

    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest '{manifest_path}' not found.")

    df = pd.read_csv(manifest_path)
    print(f"Loaded master manifest: {len(df)} total entries")

    # 1. Stratify Train split
    df_train = df[df["split"].str.lower() == "train"]
    if len(df_train) > max_train:
        df_train_sub = evaluate.stratified_sample(df_train, max_clips=max_train, seed=config.RANDOM_SEED)
    else:
        df_train_sub = df_train

    # 2. Validation split (keep all 571 clips)
    df_val = df[df["split"].str.lower() == "val"]

    # 3. Stratify Test split (2,000 clips)
    df_test = df[df["split"].str.lower() == "test"]
    if len(df_test) > max_test:
        df_test_sub = evaluate.stratified_sample(df_test, max_clips=max_test, seed=config.RANDOM_SEED)
    else:
        df_test_sub = df_test

    # 4. Selection seen
    df_seen = df[df["split"].str.lower() == "selection_seen"]

    # Combine into colab manifest
    colab_df = pd.concat([df_train_sub, df_val, df_test_sub, df_seen]).reset_index(drop=True)

    print(f"\nBundle clip counts:")
    print(f"  • Train: {len(df_train_sub)} clips ({sum(df_train_sub['label']=='real')} real, {sum(df_train_sub['label']=='fake')} fake)")
    print(f"  • Val:   {len(df_val)} clips ({sum(df_val['label']=='real')} real, {sum(df_val['label']=='fake')} fake)")
    print(f"  • Test:  {len(df_test_sub)} clips ({sum(df_test_sub['label']=='real')} real, {sum(df_test_sub['label']=='fake')} fake)")
    print(f"  • Seen:  {len(df_seen)} clips")
    print(f"  --> Total bundle clips: {len(colab_df)} audio files")

    # Normalize paths for Colab environment (Linux style relative paths)
    normalized_paths = []
    for p in colab_df["path"]:
        norm_p = p.replace("\\", "/")
        normalized_paths.append(norm_p)
    colab_df["path"] = normalized_paths

    manifest_temp_path = "colab_manifest.csv"
    colab_df.to_csv(manifest_temp_path, index=False)
    print(f"Saved {manifest_temp_path}")

    # Build ZIP archive
    print(f"\nCreating ZIP archive: {output_zip} ...")
    essential_scripts = [
        "train.py",
        "eval_ood.py",
        "build_ood_bundle.py",
        "augmentations.py",
        "vcd.py",
        "evaluate.py",
        "config.py",
        "silence_trivial_classifier.py"
    ]

    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        # Add manifest
        zf.write(manifest_temp_path, arcname="colab_manifest.csv")

        # Add essential scripts
        for script in essential_scripts:
            if os.path.exists(script):
                zf.write(script, arcname=script)
                print(f"  [+] Included script: {script}")

        # Add audio files
        missing_count = 0
        added_count = 0
        print("  [+] Packing audio files: ", end="", flush=True)
        for idx, row in colab_df.iterrows():
            local_path = row["path"].replace("/", os.sep)
            if os.path.exists(local_path):
                # Archive name matches relative path
                zf.write(local_path, arcname=row["path"])
                added_count += 1
            else:
                missing_count += 1

            if (idx + 1) % 1000 == 0:
                print(f"[{idx + 1}/{len(colab_df)}]", end="", flush=True)
            elif (idx + 1) % 100 == 0:
                print(".", end="", flush=True)

        print(" Done!")

    if os.path.exists(manifest_temp_path):
        os.remove(manifest_temp_path)

    zip_size_mb = os.path.getsize(output_zip) / (1024 * 1024)
    print(f"\nSuccessfully built {output_zip}!")
    print(f"  • Files packed: {added_count} audio clips (Missing: {missing_count})")
    print(f"  • Total archive size: {zip_size_mb:.2f} MB")
    print("=" * 75)
    return output_zip


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="manifest.csv")
    parser.add_argument("--output", default="colab_bundle.zip")
    parser.add_argument("--max-train", type=int, default=DEFAULT_MAX_TRAIN_CLIPS)
    parser.add_argument("--max-test", type=int, default=DEFAULT_MAX_TEST_CLIPS)
    args = parser.parse_args()

    build_bundle(args.manifest, args.output, args.max_train, args.max_test)
