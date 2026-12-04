"""build_ood_bundle.py - Creates out-of-domain audio bundle (ood_bundle.zip).
Stage 2 Out-of-Domain Evaluation

Packages:
1. WaveFake subset (balanced real/fake, stratified across vocoders, up to 2,000 clips)
2. Local Edge-TTS clips (data/fake/edge_tts/)
3. Local ElevenLabs clips (data/fake/elevenlabs/)
4. Local real human speech clips (data/real/)
5. ood_manifest.csv with relative paths
6. Essential evaluation scripts: eval_ood.py, train.py, augmentations.py, evaluate.py, config.py

Kept strictly out of git via .gitignore (*.zip, *manifest*.csv).
"""
import argparse
import glob
import json
import os
import shutil
import zipfile
import numpy as np
import pandas as pd
import soundfile as sf
import librosa

import config

config.seed_everything(config.RANDOM_SEED)

DEFAULT_MAX_WAVEFAKE_CLIPS = 2000

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a")
VOCODER_NAMES = [
    "conformer_fastspeech2_pwg",
    "common_voices_prompts_from_conformer",
    "multi_band_melgan",
    "full_band_melgan",
    "melgan_large",
    "melgan",
    "hifigan",
    "waveglow",
    "parallel_wavegan",
    "pwg",
    "wavegrad",
    "diffwave"
]


def identify_wavefake_meta(file_path):
    """Determine label and generator for a WaveFake or LJSpeech file."""
    norm = file_path.replace("\\", "/").lower()
    fname = os.path.basename(file_path)
    base, _ = os.path.splitext(fname)

    # Check for TTS pipeline fakes first
    if "conformer" in norm or "fastspeech" in norm:
        return {
            "label": "fake",
            "generator": "conformer_fastspeech2_pwg",
            "speaker": "ljspeech",
            "source_dataset": "wavefake"
        }

    # Check if real LJSpeech reference audio
    is_real = ("ljspeech" in norm and not any(v in norm for v in ["melgan", "hifigan", "waveglow", "pwg", "parallel_wavegan", "gen"])) or \
              any(k in norm for k in ["ljspeech_original", "datasets/ljspeech", "bonafide_ljspeech", "data/real"])
    if is_real:
        return {
            "label": "real",
            "generator": "human",
            "speaker": "ljspeech",
            "source_dataset": "ljspeech"
        }

    # Identify vocoder fakes
    gen = "wavefake_vocoder"
    for voc in VOCODER_NAMES:
        if voc in norm:
            gen = voc.replace("common_voices_prompts_from_conformer", "conformer_fastspeech2_pwg")
            break

    return {
        "label": "fake",
        "generator": gen,
        "speaker": "ljspeech",
        "source_dataset": "wavefake"
    }


def find_audio_files(directory):
    """Recursively collect audio files from a directory."""
    files = []
    if not os.path.isdir(directory):
        return files
    for root, _, fnames in os.walk(directory):
        for fname in fnames:
            if fname.lower().endswith(AUDIO_EXTS):
                files.append(os.path.join(root, fname))
    return sorted(files)


def build_ood_bundle(wavefake_dir="datasets/wavefake",
                     ljspeech_dir="datasets/ljspeech",
                     output_zip="ood_bundle.zip",
                     output_manifest="ood_manifest.csv",
                     max_wavefake_clips=DEFAULT_MAX_WAVEFAKE_CLIPS,
                     seed=config.RANDOM_SEED):
    """Build a zipped out-of-domain evaluation dataset and manifest from local sources."""
    print("=" * 75)
    print("BUILDING OUT-OF-DOMAIN EVALUATION BUNDLE (ood_bundle.zip)")
    print(f"WaveFake dir: {wavefake_dir} | LJSpeech dir: {ljspeech_dir}")
    print(f"Max WaveFake clips: {max_wavefake_clips} | Seed: {seed}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    records = []

    # 1. Scan WaveFake fakes
    wf_files = find_audio_files(wavefake_dir)
    df_wf_fake = pd.DataFrame()
    matched_ids = set()

    matched_ids_file = os.path.join(wavefake_dir, "matched_sentence_ids.json")
    if os.path.exists(matched_ids_file):
        try:
            with open(matched_ids_file, "r") as f:
                matched_ids = set(json.load(f))
        except Exception:
            pass

    if wf_files:
        print(f"Found {len(wf_files)} audio files in '{wavefake_dir}'")
        wf_meta_list = []
        for p in wf_files:
            meta = identify_wavefake_meta(p)
            meta["raw_path"] = p
            wf_meta_list.append(meta)

        df_wf = pd.DataFrame(wf_meta_list)
        df_wf_fake = df_wf[df_wf["label"] == "fake"]

        target_fake = min(len(df_wf_fake), max_wavefake_clips // 2 if max_wavefake_clips else len(df_wf_fake))
        print(f"WaveFake fake pool: {len(df_wf_fake)} clips across {df_wf_fake['generator'].nunique()} generators")
        print(f"Targeting: {target_fake} fake clips (stratified across vocoders)")

        # Stratified sample fake by vocoder
        if target_fake > 0 and len(df_wf_fake) > 0:
            vocoders = sorted(df_wf_fake["generator"].unique())
            per_voc = max(1, target_fake // len(vocoders))
            sampled_fakes = []
            remaining = target_fake

            for v in vocoders:
                sub = df_wf_fake[df_wf_fake["generator"] == v]
                take = min(len(sub), per_voc)
                if take > 0:
                    sampled_fakes.append(sub.sample(n=take, random_state=seed))
                    remaining -= take

            if remaining > 0 and len(df_wf_fake) > 0:
                used_indices = set().union(*(x.index for x in sampled_fakes if len(x)))
                remaining_df = df_wf_fake.loc[~df_wf_fake.index.isin(used_indices)]
                if len(remaining_df) > 0:
                    take_extra = min(len(remaining_df), remaining)
                    sampled_fakes.append(remaining_df.sample(n=take_extra, random_state=seed))

            df_sampled_fakes = pd.concat(sampled_fakes).reset_index(drop=True)
            records.extend(df_sampled_fakes.to_dict("records"))

    # 2. Scan Real LJSpeech reference audio
    lj_files = find_audio_files(ljspeech_dir)
    # Also check if any real speech was placed in wavefake_dir (e.g. wavefake/real)
    wf_real_files = [p for p in wf_files if "real" in p.lower() or "ljspeech_original" in p.lower()]
    all_real_candidates = list(set(lj_files + wf_real_files))

    if all_real_candidates:
        print(f"Found {len(all_real_candidates)} real LJSpeech reference clips.")
        real_records = []
        for p in all_real_candidates:
            fname = os.path.basename(p)
            base, _ = os.path.splitext(fname)
            sent_id = base.split("_")[0]  # e.g. LJ013-0060
            real_records.append({
                "raw_path": p,
                "label": "real",
                "generator": "human",
                "speaker": "ljspeech",
                "source_dataset": "ljspeech",
                "sentence_id": sent_id
            })
        df_real_pool = pd.DataFrame(real_records)

        # Prioritize matching sentences to fake subset if matched_ids is available
        target_real = min(len(df_real_pool), len(records)) if records else min(len(df_real_pool), 1000)
        matched_real = df_real_pool[df_real_pool["sentence_id"].isin(matched_ids)]
        unmatched_real = df_real_pool[~df_real_pool["sentence_id"].isin(matched_ids)]

        sampled_real = []
        if len(matched_real) > 0:
            take_m = min(len(matched_real), target_real)
            sampled_real.append(matched_real.sample(n=take_m, random_state=seed) if len(matched_real) > take_m else matched_real)
            target_real -= take_m

        if target_real > 0 and len(unmatched_real) > 0:
            take_u = min(len(unmatched_real), target_real)
            sampled_real.append(unmatched_real.sample(n=take_u, random_state=seed) if len(unmatched_real) > take_u else unmatched_real)

        if sampled_real:
            df_sampled_real = pd.concat(sampled_real).reset_index(drop=True)
            print(f"Sampled {len(df_sampled_real)} real clips ({sum(df_sampled_real['sentence_id'].isin(matched_ids))} sentence-matched to fakes)")
            records.extend(df_sampled_real.to_dict("records"))
    else:
        print(f"[NOTE] No real LJSpeech files found in '{ljspeech_dir}' yet.")

    # 2. Local Edge-TTS clips
    edge_files = find_audio_files("data/fake/edge_tts")
    print(f"Found {len(edge_files)} local Edge-TTS clips")
    for p in edge_files:
        records.append({
            "raw_path": p,
            "label": "fake",
            "generator": "edge_tts",
            "speaker": "edge_local",
            "source_dataset": "local_edge_tts"
        })

    # 3. Local ElevenLabs clips
    el_files = find_audio_files("data/fake/elevenlabs")
    print(f"Found {len(el_files)} local ElevenLabs clips")
    for p in el_files:
        records.append({
            "raw_path": p,
            "label": "fake",
            "generator": "elevenlabs",
            "speaker": "el_0001",
            "source_dataset": "elevenlabs"
        })

    # 4. Local Real human clips
    real_files = find_audio_files("data/real")
    print(f"Found {len(real_files)} local human speech clips")
    for p in real_files:
        records.append({
            "raw_path": p,
            "label": "real",
            "generator": "human",
            "speaker": "yt_0000",
            "source_dataset": "local_real"
        })

    if not records:
        raise ValueError("No audio clips found to package into ood_bundle.zip!")

    # 5. Build bundle manifest
    manifest_rows = []
    temp_audio_dir = "ood_audio_staging"
    os.makedirs(temp_audio_dir, exist_ok=True)

    print(f"\nProcessing and packaging {len(records)} total out-of-domain clips...")
    for idx, r in enumerate(records):
        src_path = r["raw_path"]
        fname = os.path.basename(src_path)
        base, ext = os.path.splitext(fname)
        # Create safe, unique filename in staging
        staged_fname = f"ood_{idx:05d}_{r['generator']}_{base}.wav"
        staged_path = os.path.join(temp_audio_dir, staged_fname)

        # Standardize to 16 kHz mono WAV
        y, sr = librosa.load(src_path, sr=config.DEFAULT_SR, mono=True)
        sf.write(staged_path, y, config.DEFAULT_SR)

        rel_archive_path = f"ood_audio/{staged_fname}"
        manifest_rows.append({
            "path": rel_archive_path,
            "label": r["label"],
            "speaker": r["speaker"],
            "generator": r["generator"],
            "source_dataset": r["source_dataset"],
            "split": "out_of_domain",
            "condition": "clean"
        })

    df_manifest = pd.DataFrame(manifest_rows)
    df_manifest.to_csv(output_manifest, index=False)
    print(f"Saved {output_manifest} ({len(df_manifest)} entries)")

    # 6. Create ZIP Archive
    print(f"\nCompressing into {output_zip} ...")
    essential_scripts = [
        "eval_ood.py",
        "train.py",
        "augmentations.py",
        "evaluate.py",
        "config.py",
        "silence_trivial_classifier.py"
    ]

    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        # Add manifest
        zf.write(output_manifest, arcname="ood_manifest.csv")

        # Add essential scripts
        for script in essential_scripts:
            if os.path.exists(script):
                zf.write(script, arcname=script)
                print(f"  [+] Included script: {script}")

        # Add staged audio files
        staged_files = glob.glob(os.path.join(temp_audio_dir, "*.wav"))
        for i, fpath in enumerate(staged_files):
            arcname = f"ood_audio/{os.path.basename(fpath)}"
            zf.write(fpath, arcname=arcname)
            if (i + 1) % 500 == 0 or (i + 1) == len(staged_files):
                print(f"  [+] Compressed {i + 1}/{len(staged_files)} audio files...")

    # Cleanup staging directory
    shutil.rmtree(temp_audio_dir, ignore_errors=True)

    zip_size_mb = os.path.getsize(output_zip) / (1024 * 1024)
    print("\n" + "=" * 75)
    print(f"SUCCESS: {output_zip} created successfully ({zip_size_mb:.2f} MB)")
    print(f"Total clips: {len(df_manifest)}")
    print(f"  • Real clips: {sum(df_manifest['label'] == 'real')}")
    print(f"  • Fake clips: {sum(df_manifest['label'] == 'fake')}")
    print("Generator breakdown:")
    for gen, count in df_manifest["generator"].value_counts().items():
        print(f"  • {gen}: {count} clips")
    print("=" * 75)
    return output_zip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Out-of-Domain Audio Bundle for Colab")
    parser.add_argument("--wavefake-dir", type=str, default="datasets/wavefake", help="Directory where WaveFake is placed")
    parser.add_argument("--ljspeech-dir", type=str, default="datasets/ljspeech", help="Directory where LJSpeech reference audio is placed")
    parser.add_argument("--output-zip", type=str, default="ood_bundle.zip", help="Output ZIP file name")
    parser.add_argument("--output-manifest", type=str, default="ood_manifest.csv", help="Output manifest CSV name")
    parser.add_argument("--max-wavefake", type=int, default=DEFAULT_MAX_WAVEFAKE_CLIPS, help="Max clips to sample from WaveFake")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="Random seed")
    args = parser.parse_args()

    build_ood_bundle(
        wavefake_dir=args.wavefake_dir,
        ljspeech_dir=args.ljspeech_dir,
        output_zip=args.output_zip,
        output_manifest=args.output_manifest,
        max_wavefake_clips=args.max_wavefake,
        seed=args.seed
    )
