"""eval_ood.py - Out-of-domain evaluation on WaveFake, Edge-TTS, and ElevenLabs.
Stage 2 Out-of-Domain Benchmark

Evaluates fine-tuned checkpoints (V1-V5, plus baseline V0) on out-of-domain audio:
- WaveFake neural vocoders (melgan, hifigan, parallel_wavegan, waveglow, etc.)
- Edge-TTS synthesized speech
- ElevenLabs voice clones
- Real human speech reference

Crucial Protocols:
1. NO THRESHOLD TUNING OR SELECTION ON THIS DATA: Decision thresholds are strictly
   loaded from validation results (results/ablation_summary.json) or fixed at 0.5.
2. Full multi-condition evaluation:
   - normal_clean (untrimmed, clean)
   - trimmed_clean (trimmed boundary silence, clean)
   - normal_phone (untrimmed, simulated phone line)
   - trimmed_phone (trimmed boundary silence, simulated phone line)
3. Reports EER with 1,000 bootstrap 95% CIs, per-generator detection rates,
   and false-alarm rate on real clips, with exact sample counts (k / n).
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForAudioClassification
import librosa

import config
import evaluate
import augmentations
import train

config.seed_everything(config.RANDOM_SEED)

LABEL2ID = {"real": 0, "fake": 1}
ID2LABEL = {0: "real", 1: "fake"}
DEFAULT_PHONE_SNR_DB = augmentations.DEFAULT_PHONE_SNR_DB
DEFAULT_TOP_DB = augmentations.DEFAULT_TOP_DB
DEFAULT_THRESHOLD = 0.5
DEFAULT_BATCH_SIZE = 16
DEFAULT_N_BOOTSTRAPS = 1000


class OODAudioDataset(Dataset):
    """Loads and preprocesses audio clips for out-of-domain evaluation."""
    def __init__(self, items, eval_mode="trimmed", condition="clean", sr=config.DEFAULT_SR):
        self.items = items
        self.eval_mode = eval_mode  # "normal" or "trimmed"
        self.condition = condition  # "clean" or "phone"
        self.sr = sr

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        path = item["path"]
        label = 1 if str(item["label"]).lower() in ["fake", "1", "spoof"] else 0

        # Load audio waveform
        if not os.path.exists(path):
            raise FileNotFoundError(f"Audio file not found: {path}")

        y, sr = librosa.load(path, sr=self.sr, mono=True)

        # 1. Apply phone line simulation if condition == "phone"
        if self.condition == "phone":
            y = augmentations.simulate_phone_channel(y, sr=self.sr, snr_db=DEFAULT_PHONE_SNR_DB)

        # 2. Apply trimming if eval_mode == "trimmed"
        if self.eval_mode == "trimmed":
            y = augmentations.trim_silence(y, top_db=DEFAULT_TOP_DB)

        # 3. Fixed-length center-crop or pad to 4.0s (64,000 samples)
        y_proc = augmentations.crop_or_pad(y, augmentations.TARGET_SAMPLES, random_crop=False)

        return {
            "input_values": torch.from_numpy(y_proc).float(),
            "label": torch.tensor(label, dtype=torch.long),
            "path": path,
            "generator": item.get("generator", "unknown"),
            "speaker": item.get("speaker", "unknown"),
            "source_dataset": item.get("source_dataset", "unknown")
        }


def load_ood_items(manifest_path):
    """Load items from OOD manifest or master manifest."""
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    # If manifest contains split column, filter for out_of_domain if present
    if "split" in df.columns and "out_of_domain" in df["split"].values:
        df_sub = df[df["split"] == "out_of_domain"].copy()
    else:
        df_sub = df.copy()

    items = []
    for _, row in df_sub.iterrows():
        items.append({
            "path": str(row["path"]).replace("\\", "/"),
            "label": str(row["label"]).lower(),
            "generator": str(row.get("generator", "unknown")),
            "speaker": str(row.get("speaker", "unknown")),
            "source_dataset": str(row.get("source_dataset", "unknown"))
        })
    return items


def load_thresholds(threshold_file, default_thr=DEFAULT_THRESHOLD):
    """Load validation-selected thresholds strictly from val results.
    
    Ensures ZERO threshold selection or tuning on out-of-domain data.
    """
    thresholds = {}
    if threshold_file and os.path.exists(threshold_file):
        try:
            with open(threshold_file, "r") as f:
                data = json.load(f)
            # Check if ablation summary format
            if "val_thresholds" in data:
                thresholds = data["val_thresholds"]
            elif "variants" in data:
                for v, vdata in data["variants"].items():
                    if "val_threshold" in vdata:
                        thresholds[v] = float(vdata["val_threshold"])
            print(f"[INFO] Loaded validation thresholds from {threshold_file}: {thresholds}")
        except Exception as e:
            print(f"[WARN] Could not parse threshold file {threshold_file}: {e}. Using default {default_thr}")
    else:
        if threshold_file:
            print(f"[WARN] Threshold file '{threshold_file}' not found. Using fixed default {default_thr}")
    return thresholds


@torch.no_grad()
def predict_probabilities(model, items, eval_mode="trimmed", condition="clean", batch_size=DEFAULT_BATCH_SIZE, device="cpu"):
    """Run model inference and return probability array for fake class (1)."""
    model.eval()
    dataset = OODAudioDataset(items, eval_mode=eval_mode, condition=condition)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_probs = []
    all_labels = []

    for batch in loader:
        inputs = batch["input_values"].to(device)
        labels = batch["label"].to(device)

        outputs = model(inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        probs = torch.softmax(logits, dim=-1)[:, 1]

        all_probs.extend(probs.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    return np.array(all_probs), np.array(all_labels)


def compute_ood_metrics(y_true, scores, items, threshold=DEFAULT_THRESHOLD, n_bootstraps=DEFAULT_N_BOOTSTRAPS, seed=config.RANDOM_SEED):
    """Compute comprehensive out-of-domain metrics without selecting any threshold."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    n_total = len(y_true)
    n_real = int(np.sum(y_true == 0))
    n_fake = int(np.sum(y_true == 1))

    # 1. EER and Bootstrap CI
    eer_val = evaluate.eer(y_true, scores)
    b_ci = evaluate.bootstrap_ci(y_true, scores, n_bootstraps=n_bootstraps, seed=seed)

    # 2. Predictions using the FIXED validation threshold
    preds = scores >= threshold
    acc = float(np.mean(preds == y_true))

    tp = int(np.sum(preds & (y_true == 1)))
    fp = int(np.sum(preds & (y_true == 0)))
    fn = int(np.sum(~preds & (y_true == 1)))
    tn = int(np.sum(~preds & (y_true == 0)))

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = float(2.0 * prec * rec / max(prec + rec, 1e-9))

    # 3. False Alarm Rate on real clips
    far = float(fp / max(n_real, 1))

    # 4. Per-generator detection rates
    gen_metrics = {}
    for idx, item in enumerate(items):
        g = item.get("generator", "unknown")
        if g not in gen_metrics:
            gen_metrics[g] = {"total": 0, "detected": 0, "is_fake": (y_true[idx] == 1)}
        gen_metrics[g]["total"] += 1
        if preds[idx]:
            gen_metrics[g]["detected"] += 1

    per_generator = {}
    for g, gdata in sorted(gen_metrics.items()):
        rate = float(gdata["detected"] / max(gdata["total"], 1))
        per_generator[g] = {
            "detection_rate": rate,
            "detected_count": gdata["detected"],
            "total_clips": gdata["total"],
            "is_fake": gdata["is_fake"]
        }

    return {
        "total_clips": n_total,
        "n_real": n_real,
        "n_fake": n_fake,
        "eer": float(eer_val),
        "eer_ci_95": [float(b_ci["eer_ci_lower"]), float(b_ci["eer_ci_upper"])],
        "applied_val_threshold": float(threshold),
        "accuracy": acc,
        "f1": f1,
        "real_false_alarm_rate": far,
        "real_false_alarm_count": fp,
        "real_false_alarm_ci_95": [float(b_ci["far_ci_lower"]), float(b_ci["far_ci_upper"])],
        "per_generator": per_generator
    }


def run_ood_evaluation(manifest_path="ood_manifest.csv",
                       checkpoint_dir="checkpoints",
                       threshold_file="results/ablation_summary.json",
                       output_json="results/ood_evaluation.json",
                       output_csv="results/ood_evaluation.csv",
                       variants=None,
                       device=None,
                       n_bootstraps=DEFAULT_N_BOOTSTRAPS):
    """Evaluate checkpoints across clean/phone and normal/trimmed OOD conditions."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if variants is None:
        variants = ["V1", "V2", "V3", "V4", "V5"]

    print("=" * 80)
    print("OUT-OF-DOMAIN EVALUATION BENCHMARK")
    print(f"Manifest: {manifest_path} | Device: {device} | Variants: {variants}")
    print(f"Threshold policy: Strictly loaded from validation (val_threshold)")
    print("=" * 80)

    # 1. Load items
    items = load_ood_items(manifest_path)
    print(f"Loaded {len(items)} out-of-domain evaluation items:")
    df_items = pd.DataFrame(items)
    print(f"  • Real human clips: {sum(df_items['label'] == 'real')}")
    print(f"  • Fake audio clips: {sum(df_items['label'] == 'fake')}")
    print("Generator distribution:")
    for gen, count in df_items["generator"].value_counts().items():
        print(f"  • {gen:20s}: {count:4d} clips")

    # 2. Load validation thresholds
    val_thresholds = load_thresholds(threshold_file, default_thr=DEFAULT_THRESHOLD)

    # 3. Load models
    loaded_models = {}
    for var in variants:
        if var == "V0":
            print(f"Loading baseline community model ({config.BASELINE_MODEL_ID})...")
            m = AutoModelForAudioClassification.from_pretrained(
                config.BASELINE_MODEL_ID, num_labels=2, label2id=LABEL2ID, id2label=ID2LABEL
            ).to(device)
            m.eval()
            loaded_models["V0"] = m
        elif var.startswith("V") and var != "V5":
            ckpt_options = [
                os.path.join(checkpoint_dir, var, "best.pt"),
                os.path.join(checkpoint_dir, var, "best_model.pt"),
                os.path.join(checkpoint_dir, f"{var}_best.pt")
            ]
            ckpt_path = None
            for opt in ckpt_options:
                if os.path.exists(opt):
                    ckpt_path = opt
                    break

            if ckpt_path:
                print(f"Loading checkpoint for {var} from {ckpt_path}...")
                m = train.build_model().to(device)
                m.load_state_dict(torch.load(ckpt_path, map_location=device))
                m.eval()
                loaded_models[var] = m
            else:
                print(f"[WARN] Checkpoint for {var} not found in {checkpoint_dir}. Skipping.")

    # Top 2 models for V5 ensemble
    top_2_names = []
    if "V5" in variants:
        # Determine ensemble components from summary file if available, or take best fine-tuned
        if threshold_file and os.path.exists(threshold_file):
            try:
                with open(threshold_file, "r") as f:
                    sdata = json.load(f)
                if "top_2_variants" in sdata:
                    top_2_names = sdata["top_2_variants"]
            except Exception:
                pass
        if not top_2_names:
            candidates = [k for k in ["V4", "V3", "V2", "V1"] if k in loaded_models]
            top_2_names = candidates[:2]
        print(f"V5 ensemble components: {top_2_names}")

    # 4. Run Evaluation Matrix: 4 Conditions x Variants
    conditions = [
        ("normal_clean", "normal", "clean"),
        ("trimmed_clean", "trimmed", "clean"),
        ("normal_phone", "normal", "phone"),
        ("trimmed_phone", "trimmed", "phone")
    ]

    all_results = {}
    csv_rows = []

    eval_variant_list = [v for v in variants if v in loaded_models]
    if "V5" in variants and len(top_2_names) == 2 and all(v in loaded_models for v in top_2_names):
        eval_variant_list.append("V5")

    for var in eval_variant_list:
        print(f"\n" + "-" * 70)
        print(f"EVALUATING VARIANT: {var}")
        thr = val_thresholds.get(var, DEFAULT_THRESHOLD)
        print(f"Using fixed validation threshold: {thr:.4f}")
        print("-" * 70)
        all_results[var] = {}

        for cond_label, eval_mode, cond in conditions:
            print(f"  --> Condition: {cond_label:15s} (eval_mode={eval_mode}, audio={cond})")

            if var == "V5":
                # Soft ensemble of top 2
                m1 = loaded_models[top_2_names[0]]
                m2 = loaded_models[top_2_names[1]]
                p1, y_true = predict_probabilities(m1, items, eval_mode=eval_mode, condition=cond, device=device)
                p2, _ = predict_probabilities(m2, items, eval_mode=eval_mode, condition=cond, device=device)
                scores = 0.5 * (p1 + p2)
            else:
                m = loaded_models[var]
                scores, y_true = predict_probabilities(m, items, eval_mode=eval_mode, condition=cond, device=device)

            # Compute metrics
            met = compute_ood_metrics(
                y_true, scores, items, threshold=thr, n_bootstraps=n_bootstraps, seed=config.RANDOM_SEED
            )
            all_results[var][cond_label] = met

            print(f"      EER: {met['eer']*100:5.2f}% [95% CI: {met['eer_ci_95'][0]*100:5.2f}% – {met['eer_ci_95'][1]*100:5.2f}%]")
            print(f"      Real False Alarm: {met['real_false_alarm_rate']*100:5.2f}% ({met['real_false_alarm_count']}/{met['n_real']})")

            # Flat row for CSV
            row = {
                "variant": var,
                "condition": cond_label,
                "eval_mode": eval_mode,
                "acoustic_condition": cond,
                "total_clips": met["total_clips"],
                "n_real": met["n_real"],
                "n_fake": met["n_fake"],
                "eer": met["eer"],
                "eer_ci_lower": met["eer_ci_95"][0],
                "eer_ci_upper": met["eer_ci_95"][1],
                "val_threshold": met["applied_val_threshold"],
                "accuracy": met["accuracy"],
                "f1": met["f1"],
                "real_far": met["real_false_alarm_rate"],
                "real_fa_count": met["real_false_alarm_count"],
                "real_far_ci_lower": met["real_false_alarm_ci_95"][0],
                "real_far_ci_upper": met["real_false_alarm_ci_95"][1]
            }
            # Add per-generator detection rates to CSV row
            for g, gdata in met["per_generator"].items():
                if gdata["is_fake"]:
                    row[f"det_{g}"] = gdata["detection_rate"]
                    row[f"det_count_{g}"] = f"{gdata['detected_count']}/{gdata['total_clips']}"
            csv_rows.append(row)

    # 5. Save Results
    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[DONE] Saved JSON results to {output_json}")

    df_out = pd.DataFrame(csv_rows)
    df_out.to_csv(output_csv, index=False)
    print(f"[DONE] Saved CSV results to {output_csv}")

    # 6. Print Summary Table
    print("\n" + "=" * 90)
    print("OUT-OF-DOMAIN BENCHMARK SUMMARY TABLE")
    print("=" * 90)
    print(f"{'Variant':<8} {'Condition':<15} {'EER (%)':<10} {'95% CI':<18} {'Real FAR (%)':<15} {'Acc (%)':<10}")
    print("-" * 90)
    for row in csv_rows:
        ci_str = f"[{row['eer_ci_lower']*100:.1f}% - {row['eer_ci_upper']*100:.1f}%]"
        far_str = f"{row['real_far']*100:.2f}% ({row['real_fa_count']}/{row['n_real']})"
        print(f"{row['variant']:<8} {row['condition']:<15} {row['eer']*100:<10.2f} {ci_str:<18} {far_str:<15} {row['accuracy']*100:<10.2f}")
    print("=" * 90)

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Voice Clone Detectors on Out-of-Domain Audio")
    parser.add_argument("--manifest", type=str, default="ood_manifest.csv", help="Path to OOD manifest")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory with checkpoints")
    parser.add_argument("--threshold-file", type=str, default="results/ablation_summary.json", help="Path to val thresholds")
    parser.add_argument("--output-json", type=str, default="results/ood_evaluation.json", help="Output JSON path")
    parser.add_argument("--output-csv", type=str, default="results/ood_evaluation.csv", help="Output CSV path")
    parser.add_argument("--variants", type=str, default="V1,V2,V3,V4,V5", help="Comma-separated variants to test")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu or cuda)")
    parser.add_argument("--n-bootstraps", type=int, default=DEFAULT_N_BOOTSTRAPS, help="Bootstrap resamples for 95% CI")
    args = parser.parse_args()

    variant_list = [v.strip() for v in args.variants.split(",") if v.strip()]
    run_ood_evaluation(
        manifest_path=args.manifest,
        checkpoint_dir=args.checkpoint_dir,
        threshold_file=args.threshold_file,
        output_json=args.output_json,
        output_csv=args.output_csv,
        variants=variant_list,
        device=args.device,
        n_bootstraps=args.n_bootstraps
    )
