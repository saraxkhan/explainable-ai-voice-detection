"""build_manifest.py - Builds master dataset manifest (manifest.csv).

Phase A Specifications:
1. ASVspoof 2019 LA: Uses official protocol files from LA.zip for train/dev/eval.
   Maps dev -> val and eval -> test.
2. In-the-Wild: Marked strictly as test-only (never in train or val).
3. Model Selection Clips: The 4 real clips (yt_0000_part_001-004) and 4 ElevenLabs
   clips (el_0001_c_part_002-005) are tagged split=selection_seen (excluded from train/test).
4. Custom Disjoint Split: Applied by speaker and generator on remaining sources with fixed seed.
5. Manual test slot: Rows with split=manual_test are strictly preserved.
6. Prints a comprehensive breakdown table of clip counts per split, label, generator, and source.
"""
import argparse
import glob
import os
import random
import pandas as pd

DEFAULT_SEED = 42
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a")

# The 8 clips used in Task 2 to verify and select the model
SELECTION_SEEN_BASES = {
    "yt_0000_part_001",
    "yt_0000_part_002",
    "yt_0000_part_003",
    "yt_0000_part_004",
    "el_0001_c_part_002",
    "el_0001_c_part_003",
    "el_0001_c_part_004",
    "el_0001_c_part_005"
}


def load_asvspoof_protocols(protocols_dir):
    """Parse official ASVspoof 2019 LA protocol text files if present."""
    mapping = {}
    if not os.path.isdir(protocols_dir):
        return mapping

    protocol_files = {
        "train": "ASVspoof2019.LA.cm.train.trn.txt",
        "val": "ASVspoof2019.LA.cm.dev.trl.txt",      # official dev mapped to val
        "test": "ASVspoof2019.LA.cm.eval.trl.txt"     # official eval mapped to test
    }

    for target_split, fname in protocol_files.items():
        p_path = os.path.join(protocols_dir, fname)
        if os.path.exists(p_path):
            with open(p_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        # Format: SPEAKER_ID AUDIO_FILE_NAME - SYSTEM_ID KEY
                        spk_id, file_id, _, sys_id, key = parts[0], parts[1], parts[2], parts[3], parts[4]
                        is_fake = (key.lower() == "spoof")
                        mapping[file_id] = {
                            "speaker": spk_id,
                            "generator": sys_id if is_fake else "human",
                            "label": "fake" if is_fake else "real",
                            "split": target_split,
                            "source_dataset": "asvspoof2019_la"
                        }
    return mapping


def extract_metadata_from_path(p, asv_mapping=None):
    """Infer label, speaker, generator, source dataset, and split constraints."""
    norm = p.replace("\\", "/")
    parts = norm.split("/")
    fname = parts[-1]
    base, _ = os.path.splitext(fname)

    condition = "phone" if "phone" in norm.lower() else "clean"

    # 1. Check if this is one of the Task 2 model selection clips
    if any(seen in base for seen in SELECTION_SEEN_BASES):
        is_fake = "el_" in base
        speaker = "yt_0000" if not is_fake else "el_0001"
        generator = "elevenlabs" if is_fake else "human"
        return {
            "path": p,
            "label": "fake" if is_fake else "real",
            "speaker": speaker,
            "generator": generator,
            "source_dataset": "selection_seen_elevenlabs" if is_fake else "selection_seen_real",
            "split": "selection_seen",
            "condition": condition
        }

    # 2. Check for manual_test
    if "manual_test" in norm:
        label = "fake" if any(k in norm.lower() for k in ["fake", "spoof"]) else "real"
        return {
            "path": p,
            "label": label,
            "speaker": f"manual_{base}",
            "generator": "manual_gen" if label == "fake" else "human",
            "source_dataset": "manual",
            "split": "manual_test",
            "condition": condition
        }

    # 3. In-the-Wild (Strictly TEST-ONLY)
    if "in_the_wild" in norm.lower() or "itw" in norm.lower():
        is_real = "bonafide" in norm.lower() or "real" in norm.lower()
        speaker = f"itw_{base.split('_')[0]}"
        return {
            "path": p,
            "label": "real" if is_real else "fake",
            "speaker": speaker,
            "generator": "human" if is_real else "itw_wild",
            "source_dataset": "in_the_wild",
            "split": "test",  # Never in train or val
            "condition": condition
        }

    # 4. ASVspoof 2019 LA (Official Protocol Mapping)
    if asv_mapping and base in asv_mapping:
        meta = dict(asv_mapping[base])
        meta["path"] = p
        meta["condition"] = condition
        return meta

    if "asvspoof" in norm.lower():
        is_fake = "spoof" in norm.lower() or "fake" in norm.lower()
        target_split = "train"
        if "dev" in norm.lower():
            target_split = "val"
        elif "eval" in norm.lower():
            target_split = "test"
        return {
            "path": p,
            "label": "fake" if is_fake else "real",
            "speaker": f"asv_spk_{base[:8]}",
            "generator": "asv_gen" if is_fake else "human",
            "source_dataset": "asvspoof2019_la",
            "split": target_split,
            "condition": condition
        }

    # 5. WaveFake & LJSpeech (Strictly OUT-OF-DOMAIN / TEST-ONLY)
    if "wavefake" in norm.lower() or "ljspeech" in norm.lower():
        is_conformer = "conformer" in norm.lower() or "fastspeech" in norm.lower()
        is_real = not is_conformer and (
            ("ljspeech" in norm.lower() and not any(v in norm.lower() for v in ["melgan", "hifigan", "waveglow", "pwg", "parallel_wavegan", "gen"])) or
            any(k in norm.lower() for k in ["ljspeech_original", "datasets/ljspeech", "bonafide_ljspeech"])
        )
        if is_conformer:
            gen = "conformer_fastspeech2_pwg"
        elif is_real:
            gen = "human"
        else:
            gen = "wavefake_vocoder"
            for voc in ["conformer_fastspeech2_pwg", "multi_band_melgan", "full_band_melgan", "melgan_large", "melgan",
                        "hifigan", "waveglow", "parallel_wavegan", "pwg", "wavegrad", "diffwave"]:
                if voc in norm.lower():
                    gen = voc
                    break

        return {
            "path": p,
            "label": "real" if is_real else "fake",
            "speaker": "ljspeech",
            "generator": gen,
            "source_dataset": "ljspeech" if is_real else "wavefake",
            "split": "out_of_domain",  # Strictly out-of-domain evaluation, never in train or val
            "condition": condition
        }

    # 6. Local data folder
    if "data/real" in norm or "data\\real" in p:
        tokens = base.split("_")
        speaker = f"{tokens[0]}_{tokens[1]}" if len(tokens) >= 2 else base
        return {
            "path": p,
            "label": "real",
            "speaker": speaker,
            "generator": "human",
            "source_dataset": "local_real",
            "condition": condition
        }

    if "data/fake" in norm or "data\\fake" in p:
        gen_name = "unknown_fake"
        for i, part in enumerate(parts):
            if part == "fake" and i + 1 < len(parts):
                gen_name = parts[i + 1]
                break
        if "edge_" in base:
            tokens = base.split("_")
            speaker = f"edge_voice_{tokens[1]}_{tokens[2]}" if len(tokens) >= 3 else f"edge_{base}"
        else:
            speaker = f"fake_{base}"
        return {
            "path": p,
            "label": "fake",
            "speaker": speaker,
            "generator": gen_name,
            "source_dataset": f"local_{gen_name}",
            "condition": condition
        }

    # Generic fallback
    is_fake = any(k in norm.lower() for k in ["fake", "spoof", "synth", "clone"])
    return {
        "path": p,
        "label": "fake" if is_fake else "real",
        "speaker": f"spk_{base[:10]}",
        "generator": "synth" if is_fake else "human",
        "source_dataset": "generic",
        "condition": condition
    }


def find_audio_files(search_dirs):
    """Recursively discover supported audio files under `search_dirs`."""
    found = []
    for d in search_dirs:
        if os.path.exists(d):
            for ext in AUDIO_EXTS:
                found.extend(glob.glob(os.path.join(d, f"**/*{ext}"), recursive=True))
    return sorted(list(set(found)))


def split_custom_records(records, seed=42, max_per_split=None):
    """Disjoint speaker and generator splitting for non-protocol records, with optional stratified subsampling."""
    rng = random.Random(seed)

    # Separate fixed vs auto records
    fixed_records = [r for r in records if "split" in r]
    auto_records = [r for r in records if "split" not in r]

    assigned = []
    if auto_records:
        # Split unique speakers disjointly
        speakers = sorted(list({r["speaker"] for r in auto_records}))
        rng.shuffle(speakers)
        n_spk = len(speakers)

        if n_spk >= 3:
            n_test = max(1, int(round(n_spk * 0.3)))
            n_val = max(1, int(round(n_spk * 0.2)))
            test_spks = set(speakers[:n_test])
            val_spks = set(speakers[n_test:n_test + n_val])
            train_spks = set(speakers[n_test + n_val:])
        elif n_spk == 2:
            test_spks = {speakers[0]}
            val_spks = {speakers[1]}
            train_spks = {speakers[1]}
        else:
            test_spks = set(speakers)
            val_spks = set(speakers)
            train_spks = set(speakers)

        for r in auto_records:
            rec = dict(r)
            spk = rec["speaker"]
            if spk in test_spks and spk not in train_spks and spk not in val_spks:
                rec["split"] = "test"
            elif spk in val_spks and spk not in train_spks:
                rec["split"] = "val"
            else:
                rec["split"] = "train"
            assigned.append(rec)

    combined = fixed_records + assigned

    # Apply stratified max_per_split if specified
    if max_per_split:
        df_combined = pd.DataFrame(combined)
        subset_parts = []
        for s in ["train", "val", "test"]:
            sub = df_combined[df_combined["split"] == s]
            if len(sub) > max_per_split:
                # Stratify by generator and label
                sub_real = sub[sub["label"] == "real"]
                sub_fake = sub[sub["label"] == "fake"]
                target_real = min(len(sub_real), max_per_split // 2)
                target_fake = min(len(sub_fake), max_per_split - target_real)

                s_real = sub_real.sample(n=target_real, random_state=seed) if len(sub_real) > target_real else sub_real
                gens = sorted(sub_fake["generator"].unique())
                per_gen = max(1, target_fake // max(len(gens), 1))
                s_fakes = []
                rem = target_fake
                for g in gens:
                    g_sub = sub_fake[sub_fake["generator"] == g]
                    take = min(len(g_sub), per_gen)
                    if take > 0:
                        s_fakes.append(g_sub.sample(n=take, random_state=seed))
                        rem -= take
                if rem > 0 and len(sub_fake) > 0:
                    used = set().union(*(x.index for x in s_fakes if len(x)))
                    leftover = sub_fake[~sub_fake.index.isin(used)]
                    if len(leftover) > 0:
                        s_fakes.append(leftover.sample(n=min(len(leftover), rem), random_state=seed))
                stratified_split = pd.concat([s_real] + s_fakes).sample(frac=1.0, random_state=seed)
                subset_parts.append(stratified_split)
            else:
                subset_parts.append(sub)

        # Preserve special splits unchanged
        special = df_combined[df_combined["split"].isin(["selection_seen", "manual_test", "out_of_domain"])]
        if len(special) > 0:
            subset_parts.append(special)

        return pd.concat(subset_parts).to_dict("records")

    return combined


def build_manifest(search_dirs, output_csv="manifest.csv", seed=DEFAULT_SEED, max_per_split=None, existing_csv=None):
    """Scan audio directories, assign protocol/disjoint splits, and write `manifest.csv`."""
    print("=" * 75)
    print("BUILDING DATASET MANIFEST (Phase A)")
    print(f"Random seed: {seed}")
    print(f"Max clips per split: {max_per_split or 'Unlimited'}")
    print("=" * 75)

    # 1. Retain existing manual_test rows if present
    existing_manual = []
    if existing_csv and os.path.exists(existing_csv):
        try:
            prev = pd.read_csv(existing_csv)
            if "split" in prev.columns:
                man_rows = prev[prev["split"] == "manual_test"].to_dict("records")
                existing_manual.extend(man_rows)
                if man_rows:
                    print(f"Retained {len(man_rows)} existing 'manual_test' row(s) from {existing_csv}.")
        except Exception as e:
            print(f"Could not read existing manifest: {e}")

    # 2. Check for ASVspoof 2019 protocols
    asv_protocols_dir = os.path.join("datasets", "asvspoof2019_la", "ASVspoof2019_LA_cm_protocols")
    asv_mapping = load_asvspoof_protocols(asv_protocols_dir)
    if asv_mapping:
        print(f"Loaded {len(asv_mapping)} official ASVspoof 2019 protocol entries.")

    # 3. Discover audio files
    files = find_audio_files(search_dirs)
    print(f"Discovered {len(files)} audio files across directories: {search_dirs}")

    records = [extract_metadata_from_path(f, asv_mapping=asv_mapping) for f in files]

    # Merge preserved manual rows
    existing_paths = {r["path"] for r in records}
    for m in existing_manual:
        if m["path"] not in existing_paths:
            records.append(m)

    # 4. Split records
    processed = split_custom_records(records, seed=seed, max_per_split=max_per_split)

    columns = ["path", "label", "speaker", "generator", "source_dataset", "split", "condition"]
    df = pd.DataFrame(processed)
    for col in columns:
        if col not in df.columns:
            df[col] = "unknown"
    df = df[columns]

    df.to_csv(output_csv, index=False)
    print(f"\nManifest successfully written to: {output_csv}")
    print(f"Total entries: {len(df)}")

    # 5. Comprehensive Summary Tables
    print("\n" + "=" * 75)
    print("MANIFEST SUMMARY TABLES")
    print("=" * 75)

    print("\n[TABLE 1: Breakdown by Split & Label]")
    split_summary = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    split_summary["Total"] = split_summary.sum(axis=1)
    print(split_summary.to_string())

    print("\n[TABLE 2: Breakdown by Split & Generator]")
    gen_summary = df.groupby(["split", "generator"]).size().unstack(fill_value=0)
    gen_summary["Total"] = gen_summary.sum(axis=1)
    print(gen_summary.to_string())

    print("\n[TABLE 3: Breakdown by Split & Source Dataset]")
    src_summary = df.groupby(["split", "source_dataset"]).size().unstack(fill_value=0)
    src_summary["Total"] = src_summary.sum(axis=1)
    print(src_summary.to_string())

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate master audio dataset manifest.csv.")
    parser.add_argument("--dirs", nargs="+", default=["data", "datasets"], help="Directories to scan for audio files.")
    parser.add_argument("--output", default="manifest.csv", help="Output CSV path (default: manifest.csv).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for splitting (default: 42).")
    parser.add_argument("--max-per-split", type=int, default=None, help="Subset limit per split (e.g. 500 clips).")
    args = parser.parse_args()

    build_manifest(search_dirs=args.dirs, output_csv=args.output, seed=args.seed, max_per_split=args.max_per_split, existing_csv=args.output)
