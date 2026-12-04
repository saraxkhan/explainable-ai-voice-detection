"""train.py - Fine-tuning and ablation pipeline for Voice Clone Detection.
Stage 2

Ablation Variants (all from facebook/wav2vec2-base with fixed seed 42):
- V0: Pretrained baseline (motheecreator/Deepfake-audio-detection, no fine-tuning)
- V1: Fine-tuned WITHOUT silence handling (demonstrates silence shortcut being relearned)
- V2: Fine-tuned WITH silence handling (trimmed + symmetric random silence + crops)
- V3: V2 + noise and reverb augmentation
- V4: V3 + phone-line augmentation (8 kHz, bandpass, mu-law, noise)
- V5: Soft-voting ensemble of the two best models by val EER (average of probabilities)

Features:
- Freezes CNN feature encoder
- 4.0s (64,000 samples) fixed length
- Mixed precision (fp16) on GPU
- Early stopping on Validation EER (trimmed condition)
- Drive-safe: Saves checkpoint after every epoch
- Evaluates normal vs. trimmed, clean vs. phone audio
"""
import argparse
import csv
import datetime
import glob
import json
import os
import time
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForAudioClassification, get_linear_schedule_with_warmup

import config
import evaluate
import augmentations

config.seed_everything(config.RANDOM_SEED)

BASE_MODEL_NAME = "facebook/wav2vec2-base"
LABEL2ID = {"real": 0, "fake": 1}
ID2LABEL = {0: "real", 1: "fake"}
DEFAULT_EPOCHS = 5
DEFAULT_BATCH_SIZE = 16
DEFAULT_LR = 3e-5
DEFAULT_MAX_TRAIN_CLIPS = 8000
DEFAULT_N_BOOTSTRAPS = 1000


class AudioDataset(Dataset):
    """Loads and preprocesses audio for training or evaluation."""
    def __init__(self, items, variant="V2", is_training=True, eval_mode="trimmed", condition="clean", seed=config.RANDOM_SEED):
        self.items = items
        self.variant = variant
        self.is_training = is_training
        self.eval_mode = eval_mode  # 'trimmed' or 'normal' (untrimmed)
        self.condition = condition  # 'clean' or 'phone'
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        path = item["path"]
        label = int(item["label"])

        try:
            y, sr = sf.read(path, dtype="float32")
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            if sr != config.DEFAULT_SR:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=config.DEFAULT_SR)
        except Exception:
            # Fallback to silence if corrupt
            y = np.zeros(augmentations.TARGET_SAMPLES, dtype=np.float32)

        if self.is_training:
            y_proc = augmentations.apply_pipeline(y, variant=self.variant, is_training=True, rng=self.rng)
        else:
            # 1. Trimming if eval_mode == 'trimmed'
            if self.eval_mode == "trimmed":
                y = augmentations.trim_silence(y, top_db=25.0)

            # 2. Phone simulation if condition == 'phone'
            if self.condition == "phone":
                clip_rng = np.random.default_rng(self.seed + idx)
                y = augmentations.simulate_phone_channel(y, sr=config.DEFAULT_SR, snr_db=18.0, rng=clip_rng)

            # 3. Fixed-length center crop or pad to 64,000 samples (4.0s)
            y_proc = augmentations.crop_or_pad(y, augmentations.TARGET_SAMPLES, random_crop=False, rng=self.rng)

        return {
            "input_values": torch.from_numpy(y_proc).float(),
            "label": torch.tensor(label, dtype=torch.long),
            "path": path,
            "generator": item.get("generator", "unknown"),
            "speaker": item.get("speaker", "unknown")
        }


def build_model(pretrained_name=BASE_MODEL_NAME):
    """Instantiate Wav2Vec2 with frozen feature extractor for sequence classification."""
    model = AutoModelForAudioClassification.from_pretrained(
        pretrained_name,
        num_labels=2,
        label2id=LABEL2ID,
        id2label=ID2LABEL
    )
    # Freeze CNN feature encoder
    model.freeze_feature_encoder()
    return model


def get_fake_class_idx(model):
    """Determine the output index corresponding to the fake/spoofed class by inspecting label names."""
    id2label = getattr(model.config, "id2label", {})
    id2label = {int(k): str(v).lower() for k, v in id2label.items()}

    fake_keywords = ["fake", "spoof", "synthetic", "deepfake", "cloned", "clone", "generated"]
    real_keywords = ["real", "bonafide", "genuine", "human", "authentic"]

    for idx, name in id2label.items():
        if any(kw in name for kw in fake_keywords) and not any(kw in name for kw in real_keywords):
            return int(idx)

    if len(id2label) == 2:
        for idx, name in id2label.items():
            if any(kw in name for kw in real_keywords):
                other = [i for i in id2label if i != idx][0]
                return int(other)
    return 1


def find_eer_threshold(y_true, scores):
    """Find the decision threshold on validation set that minimizes |FAR - FRR| (operational EER threshold)."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    if len(np.unique(y_true)) < 2:
        return 0.5
    best_diff = float("inf")
    best_thr = 0.5
    for t in np.concatenate([[0.0], np.unique(scores), [1.0]]):
        pred = scores >= t
        far = np.mean(pred[y_true == 0])      # real flagged as fake
        frr = np.mean(~pred[y_true == 1])     # fake missed
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best_thr = float(t)
    return float(best_thr)


def compute_rate_ci(scores, thr, n_boot=1000, seed=config.RANDOM_SEED):
    """Compute empirical detection/error rate and 95% bootstrap confidence interval."""
    scores = np.asarray(scores)
    n = len(scores)
    if n == 0:
        return 0.0, [0.0, 0.0]
    rng = np.random.RandomState(seed)
    base_rate = float(np.mean(scores >= thr))
    boot_rates = []
    for _ in range(n_boot):
        b = scores[rng.randint(0, n, size=n)]
        boot_rates.append(float(np.mean(b >= thr)))
    ci_low = float(np.percentile(boot_rates, 2.5))
    ci_high = float(np.percentile(boot_rates, 97.5))
    return base_rate, [ci_low, ci_high]


def to_serializable(val):
    """Recursively convert numpy types and dicts/lists to native JSON-serializable Python types."""
    if isinstance(val, (np.floating, float)):
        return float(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, np.ndarray):
        return [to_serializable(x) for x in val.tolist()]
    if isinstance(val, dict):
        return {str(k): to_serializable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [to_serializable(v) for v in val]
    return val


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, epoch=1, total_epochs=DEFAULT_EPOCHS, log_interval=25):
    """Run one training epoch with optional fp16 AMP scaling and periodic logging."""
    model.train()
    total_loss = 0.0
    epoch_start = time.time()
    num_batches = len(loader)

    for batch_idx, batch in enumerate(loader):
        optimizer.zero_grad()
        inputs = batch["input_values"].to(device)
        labels = batch["label"].to(device)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(inputs, labels=labels)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

        scheduler.step()
        total_loss += float(loss.item())

        # Progress reporting with timestamp every log_interval batches
        if (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == num_batches:
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            avg_loss = total_loss / (batch_idx + 1)
            elapsed = time.time() - epoch_start
            speed = ((batch_idx + 1) * loader.batch_size) / max(elapsed, 1e-4)
            pct = 100.0 * (batch_idx + 1) / max(num_batches, 1)
            print(f"  [{now_str}] Epoch {epoch}/{total_epochs} | Batch {batch_idx+1:3d}/{num_batches:3d} ({pct:5.1f}%) | Loss: {avg_loss:.4f} | Speed: {speed:.1f} clips/s", flush=True)

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate_model_on_items(model, items, eval_mode="trimmed", condition="clean", batch_size=16, device="cpu"):
    """Evaluate model and return probabilities of fake mapped dynamically by label name."""
    model.eval()
    fake_idx = get_fake_class_idx(model)
    dataset = AudioDataset(items, is_training=False, eval_mode=eval_mode, condition=condition)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_probs = []
    all_labels = []

    for batch in loader:
        inputs = batch["input_values"].to(device)
        labels = batch["label"].cpu().numpy()
        logits = model(inputs).logits
        probs = torch.softmax(logits, dim=-1)[:, fake_idx].cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.tolist())

    y_true = np.array(all_labels)
    scores = np.array(all_probs)
    eer_val = evaluate.eer(y_true, scores)
    m = evaluate.metrics(y_true, scores)
    b_ci = evaluate.bootstrap_ci(y_true, scores, n_bootstraps=500, seed=config.RANDOM_SEED)

    return {
        "eer": float(eer_val),
        "eer_ci_95": [float(b_ci["eer_ci_lower"]), float(b_ci["eer_ci_upper"])],
        "acc": float(m["acc"]),
        "f1": float(m["f1"]),
        "far": float(b_ci["far"]),
        "far_ci_95": [float(b_ci["far_ci_lower"]), float(b_ci["far_ci_upper"])],
        "scores": scores,
        "y_true": y_true
    }


def train_variant(variant="V2", manifest_path="manifest.csv", checkpoint_dir="checkpoints",
                  epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE, lr=DEFAULT_LR,
                  max_train_clips=DEFAULT_MAX_TRAIN_CLIPS, device=None):
    """Train one ablation variant (V1-V4) with early stopping on validation EER."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("\n" + "=" * 75, flush=True)
    print(f"[{now_str}] TRAINING ABLATION VARIANT: {variant}", flush=True)
    print(f"Device: {device} | Max train clips: {max_train_clips} | Epochs: {epochs}", flush=True)
    print("=" * 75, flush=True)

    os.makedirs(checkpoint_dir, exist_ok=True)
    var_ckpt_dir = os.path.join(checkpoint_dir, variant)
    os.makedirs(var_ckpt_dir, exist_ok=True)

    done_file = os.path.join(var_ckpt_dir, "done.json")
    state_file = os.path.join(var_ckpt_dir, "train_state.json")

    # 1. Skip if done.json marker already exists
    if os.path.exists(done_file):
        try:
            with open(done_file, "r") as f:
                done_info = json.load(f)
            best_ep = done_info.get("best_epoch", "unknown")
            best_eer_pct = done_info.get("best_val_eer", 0.0) * 100
            print(f"[SKIP] {variant} already finished (Best Epoch: {best_ep}, Val EER: {best_eer_pct:.2f}%), skipping.", flush=True)
            return done_info
        except Exception as e:
            print(f"[WARN] Error reading {done_file}: {e}. Checking state file...", flush=True)

    # 2. Skip if train_state.json indicates all epochs were already completed
    if os.path.exists(state_file):
        try:
            with open(state_file, "r") as f:
                state = json.load(f)
            last_ep = state.get("last_epoch", 0)
            if last_ep >= epochs:
                best_ep = state.get("best_epoch", last_ep)
                best_eer = state.get("best_val_eer", 1.0)
                best_ckpt = os.path.join(var_ckpt_dir, "best.pt")
                done_info = {
                    "variant": variant,
                    "status": "completed",
                    "best_epoch": int(best_ep),
                    "best_val_eer": float(best_eer),
                    "total_epochs": int(epochs),
                    "seed": int(config.RANDOM_SEED),
                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "best_checkpoint": best_ckpt
                }
                with open(done_file, "w") as f:
                    json.dump(done_info, f, indent=2)
                print(f"[SKIP] {variant} already finished (found state with {last_ep}/{epochs} epochs, Best Val EER: {best_eer*100:.2f}%), skipping.", flush=True)
                return done_info
        except Exception:
            pass

    # 3. Load splits from manifest
    train_items = evaluate.load_items_from_manifest(manifest_path, split="train", max_clips=max_train_clips)
    val_items = evaluate.load_items_from_manifest(manifest_path, split="val", max_clips=None)

    print(f"Loaded {len(train_items)} train items ({sum(1 for i in train_items if i['label']==0)} real, {sum(1 for i in train_items if i['label']==1)} fake)", flush=True)
    print(f"Loaded {len(val_items)} val items ({sum(1 for i in val_items if i['label']==0)} real, {sum(1 for i in val_items if i['label']==1)} fake)", flush=True)

    # 4. Build Dataset & Loaders
    train_ds = AudioDataset(train_items, variant=variant, is_training=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    # 5. Model, Optimizer, Scheduler, Scaler
    model = build_model(BASE_MODEL_NAME).to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    best_val_eer = 1.0
    best_epoch = 0
    history = []

    # 6. Check for existing partial checkpoint to resume
    start_epoch = 1
    if os.path.exists(state_file):
        try:
            with open(state_file, "r") as f:
                state = json.load(f)
            last_ep = state.get("last_epoch", 0)
            if 0 < last_ep < epochs:
                candidate_ckpts = [
                    os.path.join(var_ckpt_dir, "latest.pt"),
                    os.path.join(var_ckpt_dir, f"epoch_{last_ep}.pt")
                ]
                ckpt_to_load = next((c for c in candidate_ckpts if os.path.exists(c)), None)
                if ckpt_to_load:
                    model.load_state_dict(torch.load(ckpt_to_load, map_location=device))
                    start_epoch = last_ep + 1
                    best_val_eer = state.get("best_val_eer", 1.0)
                    best_epoch = state.get("best_epoch", 0)
                    history = state.get("history", [])
                    resumed_steps = last_ep * len(train_loader)
                    for _ in range(resumed_steps):
                        scheduler.step()
                    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    print(f"[{now_str}] [RESUME] Found partial checkpoint from epoch {last_ep} ({ckpt_to_load}). Resuming at epoch {start_epoch}/{epochs} (Current Best Val EER: {best_val_eer*100:.2f}%)", flush=True)
        except Exception as e:
            print(f"[WARN] Error resuming from state file: {e}. Starting from epoch 1.", flush=True)

    # 7. Training loop
    for epoch in range(start_epoch, epochs + 1):
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[{now_str}] Starting Epoch {epoch:02d}/{epochs:02d} ...", flush=True)
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, device, epoch=epoch, total_epochs=epochs, log_interval=25)
        elapsed = time.time() - t0

        # Evaluate on validation (trimmed clean condition per Rule 2 & Rule 4)
        val_res = evaluate_model_on_items(model, val_items, eval_mode="trimmed", batch_size=batch_size, device=device)
        val_eer = val_res["eer"]

        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{now_str}] Epoch {epoch:02d}/{epochs:02d} Complete | Train Loss: {train_loss:.4f} | Val EER (trimmed): {val_eer*100:.2f}% (CI: [{val_res['eer_ci_95'][0]*100:.2f}%-{val_res['eer_ci_95'][1]*100:.2f}%]) | Time: {elapsed:.1f}s", flush=True)

        # Save weights only to latest.pt (overwriting previous epoch to save Drive space)
        latest_ckpt = os.path.join(var_ckpt_dir, "latest.pt")
        torch.save(model.state_dict(), latest_ckpt)

        is_best = val_eer < best_val_eer
        if is_best:
            best_val_eer = val_eer
            best_epoch = epoch
            best_ckpt = os.path.join(var_ckpt_dir, "best.pt")
            torch.save(model.state_dict(), best_ckpt)
            print(f"  --> Saved new best weights to {best_ckpt} (Val EER: {best_val_eer*100:.2f}%)", flush=True)

        # Prune older per-epoch files (epoch_*.pt) to keep Drive storage minimal
        for old_pt in glob.glob(os.path.join(var_ckpt_dir, "epoch_*.pt")):
            try:
                os.remove(old_pt)
            except OSError:
                pass

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_eer": val_eer,
            "val_acc": val_res["acc"],
            "val_far": val_res["far"],
            "time_seconds": elapsed,
            "is_best": is_best
        }
        history.append(epoch_record)

        # Save state file
        with open(state_file, "w") as f:
            json.dump({
                "last_epoch": epoch,
                "best_epoch": best_epoch,
                "best_val_eer": best_val_eer,
                "history": history
            }, f, indent=2)

    # 8. Save done.json finished marker
    done_info = {
        "variant": variant,
        "status": "completed",
        "best_epoch": int(best_epoch),
        "best_val_eer": float(best_val_eer),
        "total_epochs": int(epochs),
        "seed": int(config.RANDOM_SEED),
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_checkpoint": os.path.join(var_ckpt_dir, "best.pt")
    }
    with open(done_file, "w") as f:
        json.dump(done_info, f, indent=2)

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{now_str}] [DONE] Variant {variant} finished! Best epoch: {best_epoch} with Val EER: {best_val_eer*100:.2f}%", flush=True)
    print(f"[DONE] Saved finished marker: {done_file}", flush=True)
    return done_info


def full_evaluation(variants, manifest_path="manifest.csv", checkpoint_dir="checkpoints", results_dir=config.RESULTS_DIR, device=None):
    """Run comprehensive ablation evaluation across all conditions and splits."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(results_dir, exist_ok=True)
    summary_results = {}
    rows_for_csv = []
    per_clip_rows = []
    per_attack_rows = []

    # Load splits
    val_items = evaluate.load_items_from_manifest(manifest_path, split="val")
    test_items = evaluate.load_items_from_manifest(manifest_path, split="test", max_clips=2000)

    print("\n" + "=" * 75)
    print("RUNNING COMPREHENSIVE ABLATION BENCHMARK")
    print(f"Device: {device}")
    print(f"Evaluating variants on Val (N={len(val_items)}) and Test (N={len(test_items)})")
    print("Conditions: Normal vs Trimmed | Clean vs Phone-Line Simulation")
    print("=" * 75)

    loaded_models = {}
    for var in variants:
        if var == "V0":
            # Baseline community model loaded with its native label mapping (0: fake, 1: real)
            det = AutoModelForAudioClassification.from_pretrained(config.BASELINE_MODEL_ID).to(device)
            det.eval()
            fake_idx = get_fake_class_idx(det)
            print(f"[LOAD] Loaded baseline V0 ({config.BASELINE_MODEL_ID}) -> detected fake_idx={fake_idx}")
            loaded_models["V0"] = det
        elif var.startswith("V") and var != "V5":
            ckpt_path = os.path.join(checkpoint_dir, var, "best.pt")
            if os.path.exists(ckpt_path):
                m = build_model().to(device)
                m.load_state_dict(torch.load(ckpt_path, map_location=device))
                m.eval()
                fake_idx = get_fake_class_idx(m)
                print(f"[LOAD] Loaded checkpoint for {var} from {ckpt_path} -> fake_idx={fake_idx}")
                loaded_models[var] = m
            else:
                print(f"[WARN] Checkpoint for {var} not found at {ckpt_path}. Skipping.")

    # 1. Determine top 2 fine-tuned models for V5 ensemble on Val (trimmed clean)
    val_eers_for_ensemble = {}
    for var, model in loaded_models.items():
        if var != "V0":
            res = evaluate_model_on_items(model, val_items, eval_mode="trimmed", condition="clean", device=device)
            val_eers_for_ensemble[var] = res["eer"]

    sorted_candidates = sorted(val_eers_for_ensemble.items(), key=lambda x: x[1])
    print("\n" + "=" * 75)
    print("V5 ENSEMBLE SELECTION (Validation Trimmed Clean EER):")
    for var_name, eer_score in sorted_candidates:
        print(f"  • {var_name}: Val EER = {eer_score*100:.4f}% ({eer_score:.6f})")

    top_2_names = [x[0] for x in sorted_candidates[:2]]
    if len(sorted_candidates) >= 2:
        top_eer = sorted_candidates[0][1]
        second_eer = sorted_candidates[1][1]
        tied_top = [v for v, e in sorted_candidates if abs(e - top_eer) < 1e-5]
        tied_second = [v for v, e in sorted_candidates if abs(e - second_eer) < 1e-5]
        if len(tied_top) > 2 or (len(tied_second) > 1 and len(sorted_candidates) > 2 and abs(sorted_candidates[2][1] - second_eer) < 1e-5):
            all_tied = sorted(list(set(tied_top + tied_second)))
            print(f"[NOTE] Val EER ties detected among variants {all_tied}. The selection of {top_2_names} for the V5 ensemble was effectively arbitrary due to identical validation performance.", flush=True)
        else:
            print(f"Selected top 2 models: {top_2_names}", flush=True)
    print("=" * 75 + "\n")

    eval_targets = list(loaded_models.keys())
    if len(top_2_names) == 2:
        eval_targets.append("V5")

    # Storage for raw prediction arrays across (variant, split, eval_mode, cond)
    raw_scores = {}
    chosen_thresholds = {}

    # 2. Compute inference scores across all conditions
    for var in eval_targets:
        print(f"\n--- Running Inference for Variant {var} ---", flush=True)
        raw_scores[var] = {}

        for sp_name, items in [("val", val_items), ("test", test_items)]:
            raw_scores[var][sp_name] = {}
            for eval_mode in ["normal", "trimmed"]:
                raw_scores[var][sp_name][eval_mode] = {}
                for cond in ["clean", "phone"]:
                    cond_name = f"{eval_mode}_{cond}"
                    if var == "V5":
                        s1 = raw_scores[top_2_names[0]][sp_name][eval_mode][cond]["scores"]
                        s2 = raw_scores[top_2_names[1]][sp_name][eval_mode][cond]["scores"]
                        scores = 0.5 * (s1 + s2)
                        y_true = np.array([int(it["label"]) for it in items])
                    else:
                        eval_out = evaluate_model_on_items(loaded_models[var], items, eval_mode=eval_mode, condition=cond, device=device)
                        scores = eval_out["scores"]
                        y_true = eval_out["y_true"]

                    raw_scores[var][sp_name][eval_mode][cond] = {
                        "scores": scores,
                        "y_true": y_true,
                        "items": items
                    }

                    # Append per-clip score rows
                    for it, sc in zip(items, scores):
                        per_clip_rows.append({
                            "variant": var,
                            "split": sp_name,
                            "condition": cond_name,
                            "clip": it["path"],
                            "label": int(it["label"]),
                            "attack": it.get("generator", "unknown"),
                            "score": float(sc)
                        })

    # 3. WRITE PER-CLIP SCORES TO CSV BEFORE COMPUTING METRICS
    scores_csv_path = os.path.join(results_dir, "per_clip_scores.csv")
    with open(scores_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "split", "condition", "clip", "label", "attack", "score"])
        writer.writeheader()
        writer.writerows(per_clip_rows)
    print(f"\n[SAVED] Wrote {len(per_clip_rows)} raw per-clip predictions to: {scores_csv_path}")

    # Also save as ablation_scores.csv for compatibility
    ablation_scores_path = os.path.join(results_dir, "ablation_scores.csv")
    with open(ablation_scores_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "split", "condition", "clip", "label", "attack", "score"])
        writer.writeheader()
        writer.writerows(per_clip_rows)

    # 4. CHECK CLEAN VS. PHONE SCORE DIFFERENCE (MAD) PER VARIANT
    print("\n" + "=" * 75)
    print("VERIFYING CLEAN VS. PHONE ACOUSTIC SEPARATION (TEST SPLIT):")
    for var in eval_targets:
        sc_norm_clean = raw_scores[var]["test"]["normal"]["clean"]["scores"]
        sc_norm_phone = raw_scores[var]["test"]["normal"]["phone"]["scores"]
        sc_trim_clean = raw_scores[var]["test"]["trimmed"]["clean"]["scores"]
        sc_trim_phone = raw_scores[var]["test"]["trimmed"]["phone"]["scores"]

        mad_normal = float(np.mean(np.abs(sc_norm_clean - sc_norm_phone)))
        mad_trimmed = float(np.mean(np.abs(sc_trim_clean - sc_trim_phone)))
        print(f"[{var}] Clean vs. Phone Score Difference (Mean Absolute Difference):")
        print(f"  • Normal  audio MAD: {mad_normal:.6f}")
        print(f"  • Trimmed audio MAD: {mad_trimmed:.6f}")
        assert mad_normal > 0.0 and mad_trimmed > 0.0, (
            f"FATAL: Mean absolute difference between clean and phone scores is ZERO for {var}! "
            "Phone simulation was not applied during evaluation."
        )
    print("All variants verified: Clean and phone audio produce non-zero score divergence!")
    print("=" * 75 + "\n")

    # 5. SELECT THRESHOLDS ON VALIDATION SPLIT (TRIMMED CLEAN) & COMPUTE METRICS
    print("=" * 75)
    print("EVALUATION METRICS (Thresholds selected on Val Trimmed Clean):")
    print("=" * 75)

    for var in eval_targets:
        summary_results[var] = {}
        # Select threshold on validation split under trimmed clean condition
        val_trim_y = raw_scores[var]["val"]["trimmed"]["clean"]["y_true"]
        val_trim_s = raw_scores[var]["val"]["trimmed"]["clean"]["scores"]
        chosen_thr = find_eer_threshold(val_trim_y, val_trim_s)
        chosen_thresholds[var] = chosen_thr
        summary_results[var]["val_threshold"] = chosen_thr
        print(f"\n>>> Variant {var} (Chosen Val Threshold: {chosen_thr:.4f}) <<<")

        for sp_name in ["val", "test"]:
            summary_results[var][sp_name] = {}
            for eval_mode in ["normal", "trimmed"]:
                summary_results[var][sp_name][eval_mode] = {}
                for cond in ["clean", "phone"]:
                    cond_name = f"{eval_mode}_{cond}"
                    entry = raw_scores[var][sp_name][eval_mode][cond]
                    scores = entry["scores"]
                    y_true = entry["y_true"]
                    items = entry["items"]

                    # EER and general metrics
                    eer_val = evaluate.eer(y_true, scores)
                    b_ci = evaluate.bootstrap_ci(y_true, scores, n_bootstraps=DEFAULT_N_BOOTSTRAPS, seed=config.RANDOM_SEED)
                    met = evaluate.metrics(y_true, scores, thr=chosen_thr)

                    # False alarm rate on real clips at chosen val threshold
                    real_scores = scores[y_true == 0]
                    total_real = len(real_scores)
                    fa_count = int(np.sum(real_scores >= chosen_thr))
                    fa_rate, fa_ci = compute_rate_ci(real_scores, chosen_thr, n_boot=DEFAULT_N_BOOTSTRAPS, seed=config.RANDOM_SEED)

                    # Detection rate on fake clips at chosen val threshold
                    fake_scores = scores[y_true == 1]
                    total_fake = len(fake_scores)
                    det_count = int(np.sum(fake_scores >= chosen_thr))
                    det_rate, det_ci = compute_rate_ci(fake_scores, chosen_thr, n_boot=DEFAULT_N_BOOTSTRAPS, seed=config.RANDOM_SEED)

                    # Per-attack detection on test split
                    attacks_stat = {}
                    if sp_name == "test":
                        attacks_array = np.array([it.get("generator", "unknown") for it in items])
                        unique_attacks = sorted(list(set(attacks_array[y_true == 1])))
                        for att in unique_attacks:
                            att_mask = (y_true == 1) & (attacks_array == att)
                            att_sc = scores[att_mask]
                            att_total = len(att_sc)
                            att_det = int(np.sum(att_sc >= chosen_thr))
                            att_rate, att_ci = compute_rate_ci(att_sc, chosen_thr, n_boot=1000, seed=config.RANDOM_SEED)
                            attacks_stat[att] = {
                                "detected": att_det,
                                "total": att_total,
                                "rate": float(att_rate),
                                "ci_95": att_ci
                            }
                            per_attack_rows.append({
                                "variant": var,
                                "condition": cond_name,
                                "attack": att,
                                "detected": att_det,
                                "total": att_total,
                                "rate": float(att_rate),
                                "ci_lower": att_ci[0],
                                "ci_upper": att_ci[1]
                            })

                    res_dict = {
                        "eer": float(eer_val),
                        "eer_ci_95": [float(b_ci["eer_ci_lower"]), float(b_ci["eer_ci_upper"])],
                        "chosen_threshold": float(chosen_thr),
                        "accuracy": float(met["acc"]),
                        "f1": float(met["f1"]),
                        "false_alarm_count": fa_count,
                        "total_real": total_real,
                        "false_alarm_rate": float(fa_rate),
                        "false_alarm_ci_95": fa_ci,
                        "detection_count": det_count,
                        "total_fake": total_fake,
                        "detection_rate": float(det_rate),
                        "detection_ci_95": det_ci,
                        "attacks": attacks_stat
                    }

                    summary_results[var][sp_name][eval_mode][cond] = res_dict
                    rows_for_csv.append({
                        "variant": var,
                        "split": sp_name,
                        "eval_mode": eval_mode,
                        "condition": cond,
                        "eer": float(eer_val),
                        "eer_ci_lower": float(b_ci["eer_ci_lower"]),
                        "eer_ci_upper": float(b_ci["eer_ci_upper"]),
                        "chosen_threshold": float(chosen_thr),
                        "detection_rate": float(det_rate),
                        "detection_ci_lower": float(det_ci[0]),
                        "detection_ci_upper": float(det_ci[1]),
                        "detection_count": f"{det_count}/{total_fake}",
                        "false_alarm_rate": float(fa_rate),
                        "false_alarm_ci_lower": float(fa_ci[0]),
                        "false_alarm_ci_upper": float(fa_ci[1]),
                        "false_alarm_count": f"{fa_count}/{total_real}",
                        "accuracy": float(met["acc"]),
                        "f1": float(met["f1"]),
                        "total_clips": len(items)
                    })

                    print(
                        f"  [{var} | {sp_name.upper()} | {eval_mode} | {cond}] "
                        f"EER: {eer_val*100:.2f}% [{b_ci['eer_ci_lower']*100:.2f}%–{b_ci['eer_ci_upper']*100:.2f}%] | "
                        f"Det Rate: {det_rate*100:.2f}% ({det_count}/{total_fake}) | "
                        f"FAR: {fa_rate*100:.2f}% ({fa_count}/{total_real})"
                    )

    # 6. Save per-attack breakdown CSV
    if per_attack_rows:
        per_att_path = os.path.join(results_dir, "per_attack_test.csv")
        with open(per_att_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=per_attack_rows[0].keys())
            writer.writeheader()
            writer.writerows(per_attack_rows)
        print(f"\n[SAVED] Saved per-attack test breakdown to: {per_att_path}")

    # 7. Save ablation table CSV
    csv_path = os.path.join(results_dir, "ablation.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows_for_csv[0].keys())
        writer.writeheader()
        writer.writerows(rows_for_csv)
    print(f"[SAVED] Saved ablation table to: {csv_path}")

    # 8. Save clean ablation summary JSON (converted via to_serializable to avoid TypeError)
    json_path = os.path.join(results_dir, "ablation_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(to_serializable(summary_results), f, indent=2)
    print(f"[SAVED] Saved clean ablation summary JSON to: {json_path}")

    return summary_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2 Training and Ablation Pipeline")
    parser.add_argument("--variant", choices=["V1", "V2", "V3", "V4", "all", "eval"], default="V2")
    parser.add_argument("--manifest", default="manifest.csv", help="Path to manifest.csv")
    parser.add_argument("--checkpoints", default="checkpoints", help="Path to save checkpoints")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Learning rate")
    parser.add_argument("--max-train-clips", type=int, default=DEFAULT_MAX_TRAIN_CLIPS, help="Max train clips for stratified subset")
    args = parser.parse_args()

    if args.variant == "all":
        for v in ["V1", "V2", "V3", "V4"]:
            train_variant(variant=v, manifest_path=args.manifest, checkpoint_dir=args.checkpoints,
                          epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_train_clips=args.max_train_clips)
        full_evaluation(["V0", "V1", "V2", "V3", "V4"], manifest_path=args.manifest, checkpoint_dir=args.checkpoints)
    elif args.variant == "eval":
        full_evaluation(["V0", "V1", "V2", "V3", "V4"], manifest_path=args.manifest, checkpoint_dir=args.checkpoints)
    else:
        train_variant(variant=args.variant, manifest_path=args.manifest, checkpoint_dir=args.checkpoints,
                      epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_train_clips=args.max_train_clips)
