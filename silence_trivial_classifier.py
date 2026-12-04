"""silence_trivial_classifier.py - Shortcut Control Analysis.

Evaluates how much of ASVspoof can be solved by leading-silence duration alone,
without analyzing acoustic frequencies or vocoder artifacts.
"""
import argparse
import json
import os
import numpy as np
import pandas as pd

import config
import evaluate

config.seed_everything(config.RANDOM_SEED)

DEFAULT_N_BOOTSTRAPS = 1000
DEFAULT_INIT_THRESHOLD_S = 0.5


def evaluate_trivial_classifier(csv_path="results/silence_analysis.csv", n_bootstraps=DEFAULT_N_BOOTSTRAPS):
    """Evaluate how accurately leading-silence duration alone separates real and fake clips."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Silence analysis CSV '{csv_path}' not found.")

    df = pd.read_csv(csv_path)
    # Deduplicate unique audio paths
    df_unique = df.drop_duplicates(subset=["path"])

    results = {
        "description": "Trivial classifier predicting P(fake) inversely from leading-silence duration",
        "n_bootstraps": n_bootstraps,
        "seed": config.RANDOM_SEED,
        "splits": {}
    }

    # 1. Determine optimal leading-silence threshold on VAL only
    val_sub = df_unique[df_unique["split"] == "val"]
    val_y = val_sub["label"].values
    val_lead = val_sub["lead_silence"].values

    # Search threshold on val
    best_diff = 1.0
    val_thr_silence = DEFAULT_INIT_THRESHOLD_S  # in seconds
    for t_cand in np.unique(val_lead):
        # Predict fake if lead_silence < t_cand
        pred_fake = val_lead < t_cand
        far = np.mean(pred_fake[val_y == 0])
        frr = np.mean(~pred_fake[val_y == 1])
        if abs(far - frr) < best_diff:
            best_diff = abs(far - frr)
            val_thr_silence = float(t_cand)

    results["selected_val_threshold_seconds"] = val_thr_silence

    print("=" * 75)
    print("SHORTCUT CONTROL: TRIVIAL LEADING-SILENCE CLASSIFIER")
    print(f"Optimal decision threshold selected on VAL: < {val_thr_silence:.3f} s leading silence -> FAKE")
    print("=" * 75)

    for sp in ["val", "test"]:
        sub = df_unique[df_unique["split"] == sp]
        y = sub["label"].values
        lead = sub["lead_silence"].values
        scores = -lead

        # EER and bootstrap CI
        eer_val = evaluate.eer(y, scores)
        b_ci = evaluate.bootstrap_ci(y, scores, n_bootstraps=n_bootstraps, seed=config.RANDOM_SEED)

        # Apply threshold selected on VAL
        pred_fake = lead < val_thr_silence
        acc = float(np.mean(pred_fake == y))
        real_mask = (y == 0)
        fake_mask = (y == 1)

        fa_count = int(np.sum(pred_fake[real_mask]))
        total_real = int(np.sum(real_mask))
        far = float(fa_count / total_real) if total_real > 0 else 0.0

        det_count = int(np.sum(pred_fake[fake_mask]))
        total_fake = int(np.sum(fake_mask))
        det_rate = float(det_count / total_fake) if total_fake > 0 else 0.0

        results["splits"][sp] = {
            "total_clips": len(sub),
            "n_real": total_real,
            "n_fake": total_fake,
            "eer": float(eer_val),
            "eer_ci_95": [float(b_ci["eer_ci_lower"]), float(b_ci["eer_ci_upper"])],
            "threshold_acc": acc,
            "threshold_far": far,
            "threshold_fa_count": fa_count,
            "threshold_det_rate": det_rate,
            "threshold_det_count": det_count
        }

        print(f"\n[{sp.upper()} SPLIT - N={len(sub)} ({total_real} real, {total_fake} fake)]")
        print(f"  • Equal Error Rate (EER): {eer_val*100:.2f}% [{b_ci['eer_ci_lower']*100:.2f}% – {b_ci['eer_ci_upper']*100:.2f}%]")
        print(f"  • Accuracy (at val threshold): {acc*100:.2f}%")
        print(f"  • Real speech false alarms:    {far*100:.2f}% ({fa_count} / {total_real} clips)")
        print(f"  • Fake speech detection rate:  {det_rate*100:.2f}% ({det_count} / {total_fake} clips)")

    # Save to results
    out_path = os.path.join(config.RESULTS_DIR, "silence_trivial_classifier.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved trivial classifier results to: {out_path}")
    print("=" * 75)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/silence_analysis.csv", help="Path to silence_analysis.csv")
    parser.add_argument("--bootstraps", type=int, default=DEFAULT_N_BOOTSTRAPS, help="Number of bootstrap resamples")
    args = parser.parse_args()

    evaluate_trivial_classifier(csv_path=args.csv, n_bootstraps=args.bootstraps)
