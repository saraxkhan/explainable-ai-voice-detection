"""check_silence_shortcut.py - Silence-shortcut forensic evaluation.

Investigates whether the voice clone detector relies on leading/trailing silence artifacts
or on genuine acoustic/vocoder characteristics.

Specifications:
1. Trims leading and trailing silence with librosa.effects.trim(y, top_db=25).
2. Measures leading silence duration, trailing silence duration, and total duration for real vs fake.
3. Evaluates baseline model on UNTRIMMED vs TRIMMED audio under CLEAN and PHONE conditions.
4. Reports Equal Error Rate (EER) before vs after trimming.
5. Saves structured results to results/silence_analysis.json and results/silence_analysis.csv.
"""
import argparse
import csv
import json
import os
import numpy as np
import pandas as pd
import librosa
import torch

import config
import vcd
import evaluate

config.seed_everything(config.RANDOM_SEED)
DEFAULT_NUM_THREADS = 6
DEFAULT_MAX_CLIPS = 300
DEFAULT_TOP_DB = 25.0
MIN_TRIMMED_SECONDS = 0.5
SCORE_THRESHOLD = 0.5
torch.set_num_threads(DEFAULT_NUM_THREADS)


def analyze_silence_and_trim(audio_path, max_seconds=config.MAX_AUDIO_SECONDS, top_db=DEFAULT_TOP_DB):
    """Load audio, compute silence durations, and return trimmed audio."""
    y = vcd.load_audio(audio_path, max_seconds)
    sr = config.DEFAULT_SR
    orig_dur = len(y) / sr

    # Trim leading and trailing silence
    y_trimmed, index = librosa.effects.trim(y, top_db=top_db)
    lead_silence = index[0] / sr
    trail_silence = (len(y) - index[1]) / sr
    trim_dur = len(y_trimmed) / sr

    # Safety: if entire clip was silence or very short (<0.5s), keep min 0.5s
    min_samples = int(MIN_TRIMMED_SECONDS * sr)
    if len(y_trimmed) < min_samples:
        y_trimmed = y[:min_samples] if len(y) >= min_samples else y

    return {
        "y_orig": y,
        "y_trimmed": y_trimmed,
        "orig_duration": float(orig_dur),
        "lead_silence": float(lead_silence),
        "trail_silence": float(trail_silence),
        "trim_duration": float(trim_dur)
    }


def run_silence_check(
    manifest_path="manifest.csv",
    baseline_csv="results/results.csv",
    splits=("val", "test"),
    max_clips=DEFAULT_MAX_CLIPS,
    top_db=DEFAULT_TOP_DB,
):
    """Evaluate baseline performance before vs. after silence trimming and save analysis."""
    print("=" * 75)
    print("SILENCE-SHORTCUT FORENSIC ANALYSIS")
    print(f"Top dB threshold for silence: {top_db} dB")
    print(f"Subsample per split: {max_clips} clips (same subsets as baseline)")
    print("=" * 75)

    # Load existing baseline results if available to avoid re-evaluating untrimmed audio
    untrimmed_cache = {}
    if os.path.exists(baseline_csv):
        df_base = pd.read_csv(baseline_csv)
        for _, row in df_base.iterrows():
            key = (str(row["file"]), str(row["cond"]))
            untrimmed_cache[key] = float(row["score"])
        print(f"Loaded {len(untrimmed_cache)} cached untrimmed scores from {baseline_csv}")

    det = vcd.Detector(config.BASELINE_MODEL_ID, config.BASELINE_FAKE_LABEL)
    print(f"Loaded detector: {config.BASELINE_MODEL_ID}")

    all_rows = []
    summary_data = {
        "top_db": top_db,
        "splits": {}
    }

    for sp in splits:
        print(f"\n--- Loading items for split '{sp.upper()}' ---")
        # Load items: prefer exact files from results.csv if present
        if os.path.exists(baseline_csv):
            df_base = pd.read_csv(baseline_csv)
            sub_sp = df_base[df_base["split"].str.lower() == sp.lower()]
            unique_files = sub_sp.drop_duplicates(subset=["file"])
            if len(unique_files) > 0:
                items = []
                for _, row in unique_files.iterrows():
                    label_int = 1 if str(row["label"]).lower() in ["fake", "1", "spoof"] else 0
                    items.append({
                        "path": str(row["file"]),
                        "label": label_int,
                        "speaker": str(row.get("speaker", "unknown")),
                        "generator": str(row.get("generator", "human" if label_int == 0 else "unknown_fake")),
                        "source_dataset": str(row.get("source_dataset", "unknown")),
                        "split": sp
                    })
                if max_clips and len(items) > max_clips:
                    items = items[:max_clips]
            else:
                items = evaluate.load_items_from_manifest(manifest_path, split=sp, max_clips=max_clips)
        else:
            items = evaluate.load_items_from_manifest(manifest_path, split=sp, max_clips=max_clips)

        print(f"Loaded {len(items)} items ({sum(1 for i in items if i['label']==0)} real, {sum(1 for i in items if i['label']==1)} fake)")

        silence_records = []
        eval_rows = []

        print("Analyzing silence and evaluating trimmed clips: ", end="", flush=True)
        for idx, item in enumerate(items):
            try:
                res = analyze_silence_and_trim(item["path"], max_seconds=config.MAX_AUDIO_SECONDS, top_db=top_db)
            except Exception as e:
                print(f"\n[SKIP] {item['path']}: {e}")
                continue

            silence_records.append({
                "path": item["path"],
                "label": item["label"],
                "label_name": "fake" if item["label"] == 1 else "real",
                "generator": item["generator"],
                "split": sp,
                "orig_duration": res["orig_duration"],
                "lead_silence": res["lead_silence"],
                "trail_silence": res["trail_silence"],
                "trim_duration": res["trim_duration"]
            })

            # 1. Untrimmed clean score
            untrimmed_clean_key = (item["path"], "clean")
            if untrimmed_clean_key in untrimmed_cache:
                score_untrimmed_clean = untrimmed_cache[untrimmed_clean_key]
            else:
                score_untrimmed_clean = float(vcd.analyze(res["y_orig"], det)["agg"])

            # 2. Untrimmed phone score
            untrimmed_phone_key = (item["path"], "phone")
            if untrimmed_phone_key in untrimmed_cache:
                score_untrimmed_phone = untrimmed_cache[untrimmed_phone_key]
            else:
                score_untrimmed_phone = float(vcd.analyze(vcd.simulate_phone(res["y_orig"]), det)["agg"])

            # 3. Trimmed clean score
            score_trimmed_clean = float(vcd.analyze(res["y_trimmed"], det)["agg"])

            # 4. Trimmed phone score
            score_trimmed_phone = float(vcd.analyze(vcd.simulate_phone(res["y_trimmed"]), det)["agg"])

            # Record all 4 conditions
            eval_modes = [
                ("untrimmed", "clean", score_untrimmed_clean),
                ("trimmed", "clean", score_trimmed_clean),
                ("untrimmed", "phone", score_untrimmed_phone),
                ("trimmed", "phone", score_trimmed_phone),
            ]

            for trim_mode, cond, score in eval_modes:
                eval_rows.append({
                    "path": item["path"],
                    "label": item["label"],
                    "generator": item["generator"],
                    "split": sp,
                    "trim_mode": trim_mode,
                    "cond": cond,
                    "score": score,
                    "lead_silence": res["lead_silence"],
                    "trail_silence": res["trail_silence"],
                    "orig_duration": res["orig_duration"],
                    "trim_duration": res["trim_duration"]
                })

            if (idx + 1) % 25 == 0:
                print(f"[{idx + 1}/{len(items)}]", end="", flush=True)
            else:
                print(".", end="", flush=True)

        print(" Done!")
        all_rows.extend(eval_rows)

        # Compute Duration & Silence Stats
        df_sil = pd.DataFrame(silence_records)
        real_sil = df_sil[df_sil["label"] == 0]
        fake_sil = df_sil[df_sil["label"] == 1]

        stats_silence = {
            "real": {
                "count": int(len(real_sil)),
                "mean_duration_s": float(real_sil["orig_duration"].mean()),
                "std_duration_s": float(real_sil["orig_duration"].std()),
                "mean_lead_silence_s": float(real_sil["lead_silence"].mean()),
                "std_lead_silence_s": float(real_sil["lead_silence"].std()),
                "mean_trail_silence_s": float(real_sil["trail_silence"].mean()),
                "std_trail_silence_s": float(real_sil["trail_silence"].std()),
                "mean_trimmed_duration_s": float(real_sil["trim_duration"].mean())
            },
            "fake": {
                "count": int(len(fake_sil)),
                "mean_duration_s": float(fake_sil["orig_duration"].mean()),
                "std_duration_s": float(fake_sil["orig_duration"].std()),
                "mean_lead_silence_s": float(fake_sil["lead_silence"].mean()),
                "std_lead_silence_s": float(fake_sil["lead_silence"].std()),
                "mean_trail_silence_s": float(fake_sil["trail_silence"].mean()),
                "std_trail_silence_s": float(fake_sil["trail_silence"].std()),
                "mean_trimmed_duration_s": float(fake_sil["trim_duration"].mean())
            }
        }

        # Compute Metrics Before vs After Trim
        df_eval = pd.DataFrame(eval_rows)
        metrics_by_mode = {}

        for cond in ["clean", "phone"]:
            for trim_mode in ["untrimmed", "trimmed"]:
                sub = df_eval[(df_eval["cond"] == cond) & (df_eval["trim_mode"] == trim_mode)]
                y_true = sub["label"].values
                scores = sub["score"].values
                e = evaluate.eer(y_true, scores)
                m = evaluate.metrics(y_true, scores)
                fa_count = int(np.sum((scores >= SCORE_THRESHOLD) & (y_true == 0)))
                real_count = int(np.sum(y_true == 0))
                far = float(fa_count / real_count) if real_count > 0 else 0.0

                key = f"{cond}_{trim_mode}"
                metrics_by_mode[key] = {
                    "eer": float(e),
                    "acc": float(m["acc"]),
                    "f1": float(m["f1"]),
                    "far": far,
                    "false_alarms": fa_count,
                    "total_real": real_count,
                    "total_clips": len(sub)
                }

        summary_data["splits"][sp] = {
            "silence_stats": stats_silence,
            "metrics": metrics_by_mode
        }

        # Print Split Summary
        print("\n" + "=" * 70)
        print(f"SILENCE ANALYSIS SUMMARY: Split '{sp.upper()}'")
        print("=" * 70)
        print("1. DURATION & SILENCE MEASUREMENTS:")
        print(f"   * Real Clips (N={stats_silence['real']['count']}):")
        print(f"     - Mean Duration:        {stats_silence['real']['mean_duration_s']:.3f}s +/- {stats_silence['real']['std_duration_s']:.3f}s")
        print(f"     - Mean Leading Silence: {stats_silence['real']['mean_lead_silence_s']:.3f}s +/- {stats_silence['real']['std_lead_silence_s']:.3f}s")
        print(f"     - Mean Trailing Silence:{stats_silence['real']['mean_trail_silence_s']:.3f}s +/- {stats_silence['real']['std_trail_silence_s']:.3f}s")
        print(f"     - Mean Trimmed Duration:{stats_silence['real']['mean_trimmed_duration_s']:.3f}s")
        print(f"   * Fake Clips (N={stats_silence['fake']['count']}):")
        print(f"     - Mean Duration:        {stats_silence['fake']['mean_duration_s']:.3f}s +/- {stats_silence['fake']['std_duration_s']:.3f}s")
        print(f"     - Mean Leading Silence: {stats_silence['fake']['mean_lead_silence_s']:.3f}s +/- {stats_silence['fake']['std_lead_silence_s']:.3f}s")
        print(f"     - Mean Trailing Silence:{stats_silence['fake']['mean_trail_silence_s']:.3f}s +/- {stats_silence['fake']['std_trail_silence_s']:.3f}s")
        print(f"     - Mean Trimmed Duration:{stats_silence['fake']['mean_trimmed_duration_s']:.3f}s")

        print("\n2. PERFORMANCE: BEFORE (Untrimmed) vs AFTER (Trimmed):")
        for cond in ["clean", "phone"]:
            untrimmed = metrics_by_mode[f"{cond}_untrimmed"]
            trimmed = metrics_by_mode[f"{cond}_trimmed"]
            delta_eer = (trimmed["eer"] - untrimmed["eer"]) * 100.0
            print(f"   [{cond.upper()} AUDIO]")
            print(f"     * EER Before: {untrimmed['eer']*100:.2f}%  -->  EER After: {trimmed['eer']*100:.2f}%  (Delta = {delta_eer:+.2f}%)")
            print(f"     * Accuracy:   {untrimmed['acc']*100:.2f}%  -->  Accuracy:   {trimmed['acc']*100:.2f}%")
            print(f"     * False Alarm:{untrimmed['far']*100:.2f}%  -->  False Alarm:{trimmed['far']*100:.2f}%")

    # Save to results
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(config.RESULTS_DIR, "silence_analysis.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"\nSaved structured silence analysis to: {json_path}")

    csv_path = os.path.join(config.RESULTS_DIR, "silence_analysis.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        w.writeheader()
        w.writerows(all_rows)
    print(f"Saved row-level silence evaluation to: {csv_path}")

    return summary_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate silence shortcut effect on baseline detector.")
    parser.add_argument("--manifest", default="manifest.csv", help="Path to manifest.csv")
    parser.add_argument("--baseline-csv", default="results/results.csv", help="Path to existing baseline results.csv")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], help="Splits to evaluate")
    parser.add_argument("--max-clips", type=int, default=DEFAULT_MAX_CLIPS, help="Max clips per split")
    parser.add_argument("--top-db", type=float, default=DEFAULT_TOP_DB, help="Decibel threshold for silence trimming")
    args = parser.parse_args()

    run_silence_check(manifest_path=args.manifest, baseline_csv=args.baseline_csv, splits=args.splits, max_clips=args.max_clips, top_db=args.top_db)
