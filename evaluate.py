"""Batch evaluation on manifest.csv or data folder.

Run with manifest:
  python evaluate.py --manifest manifest.csv --split test
  python evaluate.py --manifest manifest.csv --split val
  python evaluate.py --manifest manifest.csv --split val,test --json-output results/baseline.json

Reports:
  - Equal Error Rate (EER) for CLEAN and PHONE-simulated audio with 95% Bootstrap CI (1000 resamples)
  - Detection rate per generator with exact clip counts (detected / total)
  - False-alarm rate on real clips with 95% Bootstrap CI and exact clip counts (flagged / total)
  - Accuracy and F1 with explicit real/fake class counts
  - Saves results.csv with sample-level scores and metadata
  - Saves results/*.json with machine-readable metrics for reporting and UI
"""
import argparse
import csv
import datetime
import json
import os
import sys
import numpy as np
import pandas as pd
import torch

import config
import vcd

config.seed_everything(config.RANDOM_SEED)
DEFAULT_NUM_THREADS = 6
DEFAULT_SCORE_THRESHOLD = 0.5
DEFAULT_N_BOOTSTRAPS = 1000
torch.set_num_threads(DEFAULT_NUM_THREADS)


def eer(y_true, scores):
    """Compute Equal Error Rate (EER) from binary labels and predicted fake scores."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    best = (9.0, DEFAULT_SCORE_THRESHOLD)
    for t in np.concatenate([[0.0], np.unique(scores), [1.01]]):
        pred = scores >= t
        far = np.mean(pred[y_true == 0])      # real flagged as fake
        frr = np.mean(~pred[y_true == 1])     # fake missed
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2.0)
    return float(best[1])


def metrics(y_true, scores, thr=DEFAULT_SCORE_THRESHOLD):
    """Compute accuracy, F1, and EER at decision threshold `thr`."""
    y_true, pred = np.asarray(y_true), np.asarray(scores) >= thr
    tp = np.sum(pred & (y_true == 1))
    fp = np.sum(pred & (y_true == 0))
    fn = np.sum(~pred & (y_true == 1))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    acc = float(np.mean(pred == y_true))
    f1 = float(2.0 * prec * rec / max(prec + rec, 1e-9))
    e = eer(y_true, scores)
    return {"acc": acc, "f1": f1, "eer": e}


def bootstrap_ci(y_true, scores, n_bootstraps=DEFAULT_N_BOOTSTRAPS, seed=config.RANDOM_SEED, alpha=0.05):
    """Compute 95% confidence intervals for EER and False Alarm Rate using empirical bootstrap."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    n = len(y_true)
    rng = np.random.RandomState(seed)

    base_metrics = metrics(y_true, scores)
    base_eer = base_metrics["eer"]
    sub_real = scores[y_true == 0]
    base_far = float(np.mean(sub_real >= DEFAULT_SCORE_THRESHOLD)) if len(sub_real) > 0 else 0.0

    boot_eers = []
    boot_fars = []

    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, size=n)
        b_y = y_true[idx]
        b_s = scores[idx]

        if len(np.unique(b_y)) >= 2:
            e = eer(b_y, b_s)
            if not np.isnan(e):
                boot_eers.append(e)

        b_real = b_s[b_y == 0]
        if len(b_real) > 0:
            boot_fars.append(float(np.mean(b_real >= DEFAULT_SCORE_THRESHOLD)))

    lower_p = (alpha / 2.0) * 100
    upper_p = (1.0 - alpha / 2.0) * 100

    eer_ci = (
        float(np.percentile(boot_eers, lower_p)) if boot_eers else base_eer,
        float(np.percentile(boot_eers, upper_p)) if boot_eers else base_eer
    )
    far_ci = (
        float(np.percentile(boot_fars, lower_p)) if boot_fars else base_far,
        float(np.percentile(boot_fars, upper_p)) if boot_fars else base_far
    )

    return {
        "eer": base_eer,
        "eer_ci_lower": float(eer_ci[0]),
        "eer_ci_upper": float(eer_ci[1]),
        "far": base_far,
        "far_ci_lower": float(far_ci[0]),
        "far_ci_upper": float(far_ci[1])
    }


def stratified_sample(df, max_clips, seed=config.RANDOM_SEED):
    """Balanced real/fake and generator-stratified subsampling."""
    if len(df) <= max_clips:
        return df

    df_real = df[df["label"].astype(str).str.lower().isin(["real", "0", "bonafide"])]
    df_fake = df[df["label"].astype(str).str.lower().isin(["fake", "1", "spoof"])]

    target_real = min(len(df_real), max_clips // 2)
    target_fake = min(len(df_fake), max_clips - target_real)

    sampled_real = df_real.sample(n=target_real, random_state=seed) if len(df_real) > target_real else df_real

    generators = sorted(df_fake["generator"].unique())
    if not generators:
        return sampled_real

    per_gen = max(1, target_fake // len(generators))
    sampled_fakes = []
    remaining = target_fake

    for g in generators:
        sub = df_fake[df_fake["generator"] == g]
        take = min(len(sub), per_gen)
        if take > 0:
            sampled_fakes.append(sub.sample(n=take, random_state=seed))
            remaining -= take

    if remaining > 0 and len(df_fake) > 0:
        used = set().union(*(x.index for x in sampled_fakes if len(x)))
        leftover = df_fake[~df_fake.index.isin(used)]
        if len(leftover) > 0:
            take = min(len(leftover), remaining)
            sampled_fakes.append(leftover.sample(n=take, random_state=seed))

    combined = pd.concat([sampled_real] + sampled_fakes).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return combined


def load_items_from_manifest(manifest_path, split="test", max_clips=None):
    """Load and optionally stratified-sample items for a given manifest split."""
    df = pd.read_csv(manifest_path)
    if split and split.lower() != "all":
        df = df[df["split"].str.lower() == split.lower()]

    if len(df) == 0:
        raise ValueError(f"No records found in {manifest_path} for split '{split}'")

    if max_clips and len(df) > max_clips:
        df = stratified_sample(df, max_clips=max_clips, seed=config.RANDOM_SEED)

    items = []
    for _, row in df.iterrows():
        label_int = 1 if str(row["label"]).lower() in ["fake", "1", "spoof"] else 0
        items.append({
            "path": str(row["path"]),
            "label": label_int,
            "speaker": str(row.get("speaker", "unknown")),
            "generator": str(row.get("generator", "human" if label_int == 0 else "unknown_fake")),
            "source_dataset": str(row.get("source_dataset", "unknown")),
            "split": str(row.get("split", split))
        })
    return items


def evaluate_split(det, items, split_name, max_seconds=config.MAX_AUDIO_SECONDS, n_bootstraps=DEFAULT_N_BOOTSTRAPS):
    """Run clean and simulated-phone inference on `items` and summarize split metrics."""
    n_real = sum(1 for i in items if i["label"] == 0)
    n_fake = sum(1 for i in items if i["label"] == 1)
    print(f"\nEvaluating split '{split_name.upper()}': {n_real} real, {n_fake} fake (Total: {len(items)} clips)")

    rows = []
    print("Running inference: ", end="", flush=True)
    for idx, item in enumerate(items):
        try:
            y = vcd.load_audio(item["path"], max_seconds)
        except Exception as e:
            print(f"\n[SKIP] Could not read {item['path']}: {e}")
            continue

        for cond, yy in (("clean", y), ("phone", vcd.simulate_phone(y))):
            r = vcd.analyze(yy, det)
            rows.append({
                "file": item["path"],
                "label": item["label"],
                "speaker": item["speaker"],
                "generator": item["generator"],
                "source_dataset": item["source_dataset"],
                "split": item["split"],
                "cond": cond,
                "score": float(r["agg"])
            })
        if (idx + 1) % 25 == 0:
            print(f"[{idx + 1}/{len(items)}]", end="", flush=True)
        else:
            print(".", end="", flush=True)
    print(" Done!")

    # Calculate metrics with bootstrap CIs
    results_summary = {
        "split": split_name,
        "total_clips": len(items),
        "n_real": n_real,
        "n_fake": n_fake,
        "n_bootstraps": n_bootstraps,
        "conditions": {}
    }

    for cond in ("clean", "phone"):
        sub = [r for r in rows if r["cond"] == cond]
        y_true = np.array([r["label"] for r in sub])
        scores = np.array([r["score"] for r in sub])
        sub_real = [r for r in sub if r["label"] == 0]
        sub_fake = [r for r in sub if r["label"] == 1]

        m = metrics(y_true, scores)
        b_ci = bootstrap_ci(y_true, scores, n_bootstraps=n_bootstraps, seed=config.RANDOM_SEED)

        # Per-generator detection rates
        gen_stats = {}
        for g in sorted({r["generator"] for r in sub_fake}):
            sc = [r["score"] for r in sub_fake if r["generator"] == g]
            det_count = sum(1 for s in sc if s >= DEFAULT_SCORE_THRESHOLD)
            rate = float(det_count / len(sc)) if sc else 0.0
            gen_stats[g] = {
                "detected": det_count,
                "total": len(sc),
                "rate": rate
            }

        # False alarms on real clips
        fa_count = sum(1 for s in [r["score"] for r in sub_real] if s >= DEFAULT_SCORE_THRESHOLD) if sub_real else 0
        fa_rate = float(fa_count / len(sub_real)) if sub_real else 0.0

        results_summary["conditions"][cond] = {
            "eer": b_ci["eer"],
            "eer_ci_95": [b_ci["eer_ci_lower"], b_ci["eer_ci_upper"]],
            "acc": float(m["acc"]),
            "f1": float(m["f1"]),
            "false_alarm_count": fa_count,
            "false_alarm_total_real": len(sub_real),
            "false_alarm_rate": fa_rate,
            "false_alarm_ci_95": [b_ci["far_ci_lower"], b_ci["far_ci_upper"]],
            "generators": gen_stats
        }

    return rows, results_summary


def print_split_summary(summary):
    """Pretty-print EER, accuracy, F1, false alarms, and per-generator stats for a split."""
    print("=" * 75)
    print(f"BENCHMARK RESULTS: Split '{summary['split'].upper()}'")
    print(f"Total clips: {summary['total_clips']} ({summary['n_real']} real, {summary['n_fake']} fake)")
    print(f"Bootstrap Resamples: {summary.get('n_bootstraps', 1000)} (Fixed Seed: {config.RANDOM_SEED})")
    print("=" * 75)

    for cond, data in summary["conditions"].items():
        eer_str = f"{data['eer']*100:.2f}%" if data['eer'] is not None else "N/A"
        eer_ci_str = f"[{data['eer_ci_95'][0]*100:.2f}% – {data['eer_ci_95'][1]*100:.2f}%]" if "eer_ci_95" in data else ""
        far_str = f"{data['false_alarm_rate']*100:.2f}%"
        far_ci_str = f"[{data['false_alarm_ci_95'][0]*100:.2f}% – {data['false_alarm_ci_95'][1]*100:.2f}%]" if "false_alarm_ci_95" in data else ""

        print(f"\n[{cond.upper()} AUDIO]")
        print(f"  • Equal Error Rate (EER): {eer_str} {eer_ci_str}")
        print(f"  • Accuracy: {data['acc']*100:.2f}% | F1: {data['f1']*100:.2f}%")
        print(f"    (Evaluated on {data['false_alarm_total_real']} real, {summary['n_fake']} fake clips)")
        print(f"  • Real clips wrongly flagged (False Alarms): {far_str} {far_ci_str} "
              f"({data['false_alarm_count']} / {data['false_alarm_total_real']} clips)")
        print(f"  • Detection Rate per Generator (score >= 0.5):")
        for g, ginfo in data["generators"].items():
            print(f"     - {g:14s}: {ginfo['rate']*100:5.1f}% ({ginfo['detected']} / {ginfo['total']} clips detected)")
    print("=" * 75)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate Voice Clone Detector on dataset splits.")
    ap.add_argument("--manifest", default="manifest.csv" if os.path.exists("manifest.csv") else None,
                    help="Path to manifest.csv.")
    ap.add_argument("--split", default="test", help="Split(s) to evaluate: 'test', 'val', 'val,test', or 'all'.")
    ap.add_argument("--model", default=config.BASELINE_MODEL_ID, help="Hugging Face model ID.")
    ap.add_argument("--fake-label", default=config.BASELINE_FAKE_LABEL, help="Output label corresponding to fake.")
    ap.add_argument("--max-seconds", type=int, default=config.MAX_AUDIO_SECONDS, help="Max audio duration in seconds.")
    ap.add_argument("--max-clips", type=int, default=None, help="Optional max clips per split (stratified subsample).")
    ap.add_argument("--bootstraps", type=int, default=DEFAULT_N_BOOTSTRAPS, help="Number of bootstrap resamples for 95% CI.")
    ap.add_argument("--output", default="results/results.csv", help="CSV path to save row-level predictions.")
    ap.add_argument("--json-output", default=None, help="JSON path to save structured metrics (e.g. results/baseline.json).")
    a = ap.parse_args()

    if not a.manifest or not os.path.exists(a.manifest):
        print(f"Error: Manifest '{a.manifest}' could not be found.")
        sys.exit(1)

    splits_to_eval = [s.strip().lower() for s in a.split.split(",") if s.strip()]
    det = vcd.Detector(a.model, a.fake_label)
    print(f"Loaded model: {a.model} | Using FAKE label: {det.fake_label}")

    all_rows = []
    overall_json = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": a.model,
        "seed": config.RANDOM_SEED,
        "max_clips_setting": a.max_clips,
        "n_bootstraps": a.bootstraps,
        "splits": {}
    }

    for sp in splits_to_eval:
        items = load_items_from_manifest(a.manifest, split=sp, max_clips=a.max_clips)
        rows, summary = evaluate_split(det, items, split_name=sp, max_seconds=a.max_seconds, n_bootstraps=a.bootstraps)
        all_rows.extend(rows)
        overall_json["splits"][sp] = summary
        print_split_summary(summary)

    # Save CSV output
    if all_rows:
        os.makedirs(os.path.dirname(a.output) if os.path.dirname(a.output) else ".", exist_ok=True)
        with open(a.output, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nSaved row predictions to: {a.output}")

    # Save JSON output
    if a.json_output:
        os.makedirs(os.path.dirname(a.json_output) if os.path.dirname(a.json_output) else ".", exist_ok=True)
        with open(a.json_output, "w", encoding="utf-8") as f:
            json.dump(overall_json, f, indent=2)
        print(f"Saved benchmark metrics JSON to: {a.json_output}")
