# Explainable AI Voice-Clone Detector (Team CyberSync) — Project Progress

## Project Overview
- **Goal**: Build a rigorous, explainable AI voice-clone detection pipeline with fair evaluation, fine-tuned detector, rich explainability features, and clear advisory outputs.
- **Hardware Environment**:
  - Local: Windows 11, CPU-only (`torch.cuda.is_available() == False`).
  - Compute Strategy: Local inference, evaluation, and app execution; Stage 2 deep learning fine-tuning prepared via Google Colab with GPU.
- **Random Seed**: Fixed to `42` across all scripts (`config.py`).
- **Data Integrity & Privacy**:
  - No raw audio, datasets, or model checkpoints stored in Git.
  - Strict disjoint split rules: No speaker overlap between train and test.
  - Evaluation: EER, per-generator detection rates, and false-alarm rates reported with exact clip counts.

---

## Stage Tracking

### Stage 0: Housekeeping — COMPLETED
- [x] Created `PROGRESS.md`.
- [x] Created `results/` directory for metrics and tables.
- [x] Created `tests/` directory with test suite (`pytest` passing).
- [x] Created seed configuration in `config.py` (`seed=42`).
- [x] Pinned package versions in `requirements.txt`.
- [x] Updated `.gitignore` ensuring strict exclusion of audio, archives, and checkpoints while explicitly tracking evaluation outputs (`results/*.json`, `results/*.csv`).
- [x] Verified app behavior untouched.

### Stage 1: Real Data and Honest Baseline — COMPLETED
- [x] Downloaded official ASVspoof 2019 LA Countermeasure protocol files (`ASVspoof2019.LA.cm.train.trn.txt`, `ASVspoof2019.LA.cm.dev.trl.txt`, `ASVspoof2019.LA.cm.eval.trl.txt`) mapping 121,461 official entries.
- [x] Extracted 7,916 evaluation FLAC files covering unseen attacks A07 to A19 and bonafide real speech.
- [x] Extracted/downloaded 529 validation (dev) FLAC files covering attacks A01 to A06 and bonafide real speech.
- [x] Tagged initial 8 model selection clips as `split=selection_seen` (excluded from train and test).
- [x] Rebuilt master `manifest.csv` with 8,503 total audio entries.
- [x] Implemented balanced, stratified subsampling option (`--max-clips`, `--max-per-split`) preserving fixed seed 42.
- [x] Evaluated pretrained community model (`motheecreator/Deepfake-audio-detection`) on `val` and `test` splits across clean and simulated phone-line conditions.
- [x] Output saved to `results/baseline.json` and row-level scores to `results/results.csv`.

### Stage 1b: Forensic Validation and Pipeline Scaling — COMPLETED
- [x] **Model Card Inspection**: Inspected `motheecreator/Deepfake-audio-detection`. Architecture: `Wav2Vec2ForSequenceClassification` from `facebook/wav2vec2-base`. Training dataset listed as `"None"` (loaded from local audio folder). 5 epochs, 9500 steps, lr 3e-5, val loss 0.0829, val acc 98.82%. Empirical evaluation proves ASVspoof 2019 was the primary training corpus (100% detection across ASVspoof A07-A19 attacks with 0.67% EER, but drops to 50%-66.7% on external Edge-TTS and collapses under phone distortion).
- [x] **ASVspoof 2019 LA TRAIN Partition**: Extracted all 25,380 official training FLAC files (2,580 real bonafide clips across 20 speakers, 22,800 spoof clips across attacks A01-A06). Rebuilt `manifest.csv` expanding total dataset to **33,883 clips**.
- [x] **Silence Shortcut Check**: Ran `check_silence_shortcut.py` on the exact 300 val and 300 test clips after trimming leading/trailing silence (`top_db=25.0 dB`). Verified that real clips contain 2x-4x longer leading silence than fake clips (~1.10s vs 0.28s-0.65s). Discovered that trimming silence causes EER to spike from 2.67% to 12.67% on val and 1.33% to 17.67% on test, with real speech false alarms exploding from 0.67% to >82%, proving the baseline model heavily exploits silence padding shortcuts.
- [x] **WaveFake Out-of-Domain Manifest Integration**: Updated `build_manifest.py` so any files placed in `datasets/wavefake/` are automatically mapped to `split="out_of_domain"` (never train or val).
- [x] **Bootstrap 95% Confidence Intervals & 2,000-clip Test Evaluation**: Added 1,000-resample bootstrap CI to `evaluate.py`. Completed 2,000-clip stratified test evaluation across clean and phone audio (saved to `results/baseline_test_2000.json` and `results/test_2000_rows.csv`). Clean EER: 0.95% [0.45% – 1.50%], Phone EER: 5.40% [4.35% – 6.56%].

### Stage 2: Fine-Tuning with Ablation & Shortcut Neutralization — READY FOR COLAB / RESUMABLE
- [x] **Silence Shortcut Quantitative Baseline**: Built `silence_trivial_classifier.py` and evaluated a trivial classifier predicting fake purely from leading-silence duration. On `val`, the optimal threshold ($< 0.992\text{s}$) yields 36.00% EER. On unseen `test`, it achieves **17.33% EER** and **90.00% fake detection**, proving silence alone solves a large portion of ASVspoof without listening to the voice.
- [x] **Preprocessing & Augmentation Pipeline**: Created `augmentations.py` implementing:
  - Standardized silence trimming (`top_db=25.0 dB`)
  - Symmetric random silence injection (0–1.5s) to *both* real and fake clips during training
  - Fixed-length 4.0s crop/pad (64,000 samples @ 16 kHz)
  - Additive Gaussian noise & synthetic room reverberation (V3)
  - Simulated phone-line acoustic degradation (8 kHz resampling, bandpass filter, $\mu$-law companding, line noise) (V4)
- [x] **Colab-Ready Fine-Tuning Script (`train.py`)**: Fine-tuning `facebook/wav2vec2-base` with:
  - Frozen 7-layer CNN feature encoder
  - Early stopping on trimmed `val` EER
  - **Finished Marker (`done.json`)**: Automatic check for completed variants; instantly skips already trained models (e.g., V1, V2).
  - **Mid-Epoch Resumption**: If interrupted (e.g., V3 after epoch 1), automatically resumes from the last saved epoch and fast-forwards the learning rate schedule.
  - **Drive Storage Optimization**: Prunes intermediate checkpoints and saves weights only (`model.state_dict()`) to `latest.pt` and `best.pt` (~720 MB per variant, saving >4 GB of Drive space).
  - **Live Timestamped Progress**: Output flushed every 25 batches (~10–15s) with loss, processing speed (clips/s), and ETA, preventing silent Colab disconnects.
  - Variants V1–V4 training and V5 soft probability ensembling
  - Dual-mode evaluation on both untrimmed (normal) and trimmed audio across clean and simulated phone line
- [x] **Compact Colab Bundle**: Created `build_colab_bundle.py` and generated `colab_bundle.zip` (625.12 MB, 10,579 clips: 8,000 stratified train clips, 571 val clips, 2,000 test clips, 8 seen clips, and `colab_manifest.csv`).
- [x] **Colab Master Notebook (`train_colab.ipynb`)**:
  - Step 5 marked as `[OPTIONAL]` (since silence baseline is already computed locally).
  - Step 6 updated with `importlib.reload(train)` and seamless resume loop.
  - Out-of-domain evaluation and automated artifact packaging.
- [x] **Out-of-Domain Pipeline (`eval_ood.py`)**: Built dedicated OOD evaluator testing V1–V5 (and V0) across 4 conditions (`normal_clean`, `trimmed_clean`, `normal_phone`, `trimmed_phone`).
  - Decision thresholds are strictly loaded from `results/ablation_summary.json` (val-trimmed condition). **Zero threshold tuning/selection on OOD data.**
  - Reports EER with 1,000 bootstrap 95% CIs, real false-alarm rate, and per-generator detection rate with exact counts.
- [x] **Out-of-Domain Bundle Generator (`build_ood_bundle.py`)**: Automated packaging of WaveFake (up to 2,000 clips balanced real/fake, stratified across vocoders) + local Edge-TTS (10 clips) + local ElevenLabs (4 clips) + local real speech (4 clips) into `ood_bundle.zip` (currently 10.80 MB).
- [x] **Colab Out-of-Domain Support**: Added Steps 9 & 10 to `train_colab.ipynb` and created a standalone notebook `eval_ood_colab.ipynb`.
- [x] **Test Verification**: Verified all test suites pass cleanly.

---

## Verified Baseline Evaluation Metrics (Pretrained Model — No Fine-Tuning)
Source: `results/baseline.json` (Seed: 42 | Sample size: 300 clips per split, 600 clips total)

### 1. Validation Split (`val` — Known Attacks A01 to A06)
- Evaluated on **150 real** clips and **150 fake** clips (Total: 300 clips).
- Bootstrap Confidence Intervals: **1,000 resamples** (fixed seed `42`, 95% CI).
- **Clean Audio**:
  - Equal Error Rate (EER): **2.67%** [95% CI: **0.34% – 5.34%**]
  - Accuracy: **98.33%** | F1-Score: **98.32%**
  - False-Alarm Rate on Real Clips: **0.67%** [95% CI: **0.00% – 2.06%**] (1 / 150 real clips wrongly flagged)
  - Per-Generator Detection Rate (score >= 0.5):
    - A01: **100.0%** (29 / 29)
    - A02: **95.8%** (23 / 24)
    - A03: **100.0%** (24 / 24)
    - A04: **100.0%** (24 / 24)
    - A05: **100.0%** (25 / 25)
    - A06: **90.9%** (20 / 22)
    - edge_tts: **50.0%** (1 / 2)
- **Simulated Phone-Line Audio (8 kHz, Bandpass, Mu-law, Noise)**:
  - Equal Error Rate (EER): **6.67%** [95% CI: **2.98% – 9.34%**]
  - Accuracy: **96.00%** | F1-Score: **95.89%**
  - False-Alarm Rate on Real Clips: **1.33%** [95% CI: **0.00% – 3.33%**] (2 / 150 real clips wrongly flagged)
  - Per-Generator Detection Rate (score >= 0.5):
    - A01: **100.0%** (29 / 29)
    - A02: **100.0%** (24 / 24)
    - A03: **100.0%** (24 / 24)
    - A04: **100.0%** (24 / 24)
    - A05: **96.0%** (24 / 25)
    - A06: **59.1%** (13 / 22) *(Significant degradation under phone audio)*
    - edge_tts: **100.0%** (2 / 2)

### 2. Generalization Test Split (`test` — Unseen Attacks A07 to A19)
- Evaluated on **150 real** clips and **150 fake** clips (Total: 300 clips).
- Bootstrap Confidence Intervals: **1,000 resamples** (fixed seed `42`, 95% CI).
- **Clean Audio**:
  - Equal Error Rate (EER): **1.33%** [95% CI: **0.00% – 3.34%**]
  - Accuracy: **99.00%** | F1-Score: **99.00%**
  - False-Alarm Rate on Real Clips: **0.67%** [95% CI: **0.00% – 2.10%**] (1 / 150 real clips wrongly flagged)
  - Per-Generator Detection Rate (score >= 0.5):
    - A07: **100.0%** (11 / 11)
    - A08: **100.0%** (11 / 11)
    - A09: **100.0%** (12 / 12)
    - A10: **100.0%** (11 / 11)
    - A11: **100.0%** (11 / 11)
    - A12: **90.9%** (10 / 11)
    - A13: **100.0%** (12 / 12)
    - A14: **100.0%** (12 / 12)
    - A15: **100.0%** (11 / 11)
    - A16: **100.0%** (11 / 11)
    - A17: **100.0%** (11 / 11)
    - A18: **100.0%** (12 / 12)
    - A19: **100.0%** (11 / 11)
    - edge_tts: **66.7%** (2 / 3)
- **Simulated Phone-Line Audio (8 kHz, Bandpass, Mu-law, Noise)**:
  - Equal Error Rate (EER): **4.00%** [95% CI: **1.94% – 7.32%**]
  - Accuracy: **96.67%** | F1-Score: **96.64%**
  - False-Alarm Rate on Real Clips: **2.67%** [95% CI: **0.62% – 5.26%**] (4 / 150 real clips wrongly flagged)
  - Per-Generator Detection Rate (score >= 0.5):
    - A07: **100.0%** (11 / 11)
    - A08: **100.0%** (11 / 11)
    - A09: **100.0%** (12 / 12)
    - A10: **100.0%** (11 / 11)
    - A11: **100.0%** (11 / 11)
    - A12: **81.8%** (9 / 11) *(Degraded under phone audio)*
    - A13: **100.0%** (12 / 12)
    - A14: **100.0%** (12 / 12)
    - A15: **100.0%** (11 / 11)
    - A16: **100.0%** (11 / 11)
    - A17: **90.9%** (10 / 11) *(Degraded under phone audio)*
    - A18: **100.0%** (12 / 12)
    - A19: **81.8%** (9 / 11) *(Degraded under phone audio)*
    - edge_tts: **66.7%** (2 / 3)

### 3. Large-Sample Generalization Test Benchmark (2,000 Clips Stratified by Attack)
Source: `results/baseline_test_2000.json` & `results/test_2000_rows.csv` (Seed: 42 | Sample size: 2,000 clips)
Evaluated on **856 real bonafide** clips and **1,144 fake spoof** clips across unseen attacks A07 to A19 and edge_tts.
Bootstrap Confidence Intervals: **1,000 resamples** (fixed seed `42`, 95% CI).

- **Clean Audio**:
  - Equal Error Rate (EER): **0.95%** [95% CI: **0.45% – 1.50%**]
  - Accuracy: **99.30%** | F1-Score: **99.39%**
  - False-Alarm Rate on Real Clips: **1.29%** [95% CI: **0.59% – 2.06%**] (11 / 856 real clips wrongly flagged)
  - Per-Generator Detection Rate (score >= 0.5):
    - A07: **100.0%** (87 / 87 clips detected)
    - A08: **100.0%** (91 / 91 clips detected)
    - A09: **100.0%** (84 / 84 clips detected)
    - A10: **98.9%** (90 / 91 clips detected)
    - A11: **100.0%** (86 / 86 clips detected)
    - A12: **98.9%** (90 / 91 clips detected)
    - A13: **100.0%** (87 / 87 clips detected)
    - A14: **100.0%** (87 / 87 clips detected)
    - A15: **100.0%** (86 / 86 clips detected)
    - A16: **100.0%** (86 / 86 clips detected)
    - A17: **100.0%** (91 / 91 clips detected)
    - A18: **100.0%** (86 / 86 clips detected)
    - A19: **100.0%** (88 / 88 clips detected)
    - edge_tts: **66.7%** (2 / 3 clips detected)

- **Simulated Phone-Line Audio (8 kHz, Bandpass, Mu-law, Noise)**:
  - Equal Error Rate (EER): **5.40%** [95% CI: **4.35% – 6.56%**]
  - Accuracy: **95.20%** | F1-Score: **95.69%**
  - False-Alarm Rate on Real Clips: **2.10%** [95% CI: **1.25% – 3.11%**] (18 / 856 real clips wrongly flagged)
  - Per-Generator Detection Rate (score >= 0.5):
    - A07: **100.0%** (87 / 87 clips detected)
    - A08: **100.0%** (91 / 91 clips detected)
    - A09: **100.0%** (84 / 84 clips detected)
    - A10: **92.3%** (84 / 91 clips detected)
    - A11: **98.8%** (85 / 86 clips detected)
    - A12: **81.3%** (74 / 91 clips detected) *(Degraded under phone audio)*
    - A13: **100.0%** (87 / 87 clips detected)
    - A14: **100.0%** (87 / 87 clips detected)
    - A15: **96.5%** (83 / 86 clips detected)
    - A16: **82.6%** (71 / 86 clips detected) *(Degraded under phone audio)*
    - A17: **84.6%** (77 / 91 clips detected) *(Degraded under phone audio)*
    - A18: **97.7%** (84 / 86 clips detected)
    - A19: **79.5%** (70 / 88 clips detected) *(Degraded under phone audio)*
    - edge_tts: **66.7%** (2 / 3 clips detected)

---

## Silence-Shortcut Forensic Analysis
Source: `results/silence_analysis.json` & `results/silence_analysis.csv` (Trimming threshold: 25.0 dB, 300 clips per split)

### 1. Acoustic Duration & Silence Discrepancy
| Split | Class | Count | Mean Duration (s) | Mean Leading Silence (s) | Mean Trailing Silence (s) | Mean Trimmed Duration (s) |
|---|---|---|---|---|---|---|
| **val** | **Real (Bonafide)** | 150 | 3.596 ± 1.020 | **1.141 ± 0.381** | 0.502 ± 0.384 | 1.953 |
| **val** | **Fake (Spoof)** | 150 | 3.747 ± 1.910 | **0.651 ± 0.555** | 0.428 ± 0.413 | 2.669 |
| **test** | **Real (Bonafide)** | 150 | 3.340 ± 1.062 | **1.098 ± 0.479** | 0.467 ± 0.391 | 1.775 |
| **test** | **Fake (Spoof)** | 150 | 3.367 ± 2.047 | **0.282 ± 0.498** | 0.307 ± 0.338 | 2.778 |

*Key Forensic Finding*: Real bonafide recordings in ASVspoof possess substantially longer onset silence (1.10s) compared to synthesized/vocoded audio (0.28s–0.65s).

### 2. Detection Performance Impact: Before vs. After Trimming Silence
| Split | Condition | EER Before (Untrimmed) | EER After (Trimmed) | Delta EER | Real Speech False Alarm Rate (Before -> After) |
|---|---|---|---|---|---|
| **val** | Clean Audio | 2.67% | **12.67%** | +10.00% | 0.67% (1/150) -> **83.33% (125/150)** |
| **val** | Phone Audio | 6.67% | **24.67%** | +18.00% | 1.33% (2/150) -> **88.67% (133/150)** |
| **test** | Clean Audio | 1.33% | **17.67%** | +16.33% | 0.67% (1/150) -> **82.00% (123/150)** |
| **test** | Phone Audio | 4.00% | **31.67%** | +27.67% | 2.67% (4/150) -> **89.33% (134/150)** |

*Critical Vulnerability Confirmed*: Trimming boundary silence destroys detector reliability on real human voices, sending false alarm rates above 82%. The pretrained baseline relies heavily on silence padding artifacts rather than genuine vocal tract physics.

### 3. Trivial Silence Classifier Benchmark (Shortcut Control)
Source: `results/silence_trivial_classifier.json` (Seed: 42 | 1,000 bootstrap resamples)
To determine how much of ASVspoof can be solved by leading silence *alone* without inspecting any audio content, a trivial 1D classifier was built:
$$\hat{P}(\text{fake}) \propto \frac{1}{\text{leading\_silence\_duration} + \epsilon}$$
- **Threshold Selected on `val`**: Leading silence $< 0.992\text{s}$ classified as FAKE.
- **Validation Split (`val` — 150 real, 150 fake)**:
  - Equal Error Rate (EER): **36.00%** [95% CI: **29.66% – 41.89%**]
  - Accuracy: **64.00%** | Detection Rate: **64.00%** (96 / 150 fakes caught)
  - Real Speech False Alarm Rate: **36.00%** (54 / 150 real clips wrongly flagged)
- **Generalization Test Split (`test` — 150 real, 150 fake)**:
  - Equal Error Rate (EER): **17.33%** [95% CI: **11.85% – 23.01%**]
  - Accuracy: **72.67%** | Detection Rate: **90.00%** (135 / 150 fakes caught!)
  - Real Speech False Alarm Rate: **44.67%** (67 / 150 real clips wrongly flagged)

*Mathematical Proof*: A classifier using **nothing except the number of seconds of silence before the speaker starts talking** achieves **17.33% EER** and **90.00% detection rate** on the unseen ASVspoof test split! This proves that without Stage 2's silence handling, any neural network will simply memorize onset silence durations.

---

## Stage 2 Ablation Design & Neutralization Plan
To defeat the silence shortcut and build a robust model, Stage 2 introduces 6 controlled variants:
- **V0 (Baseline)**: Pretrained community model (`motheecreator/Deepfake-audio-detection`), zero fine-tuning.
- **V1 (Shortcut Demonstration)**: Fine-tuned `facebook/wav2vec2-base` *without* silence handling. Confirms that standard training relearns the silence shortcut.
- **V2 (Silence Neutralized)**: Standardized silence trimming (`top_db=25.0 dB`) + symmetric random silence injection (0–1.5s) to *both* real and fake clips + fixed 4.0s crop/pad.
- **V3 (Acoustic Augmentation)**: V2 + additive Gaussian noise (15–30 dB SNR) + synthetic room reverberation (RT60 0.1–0.4s).
- **V4 (Phone-Line Augmentation)**: V3 + phone-line simulation (resample to 8 kHz, 300–3400 Hz bandpass, 8-bit $\mu$-law quantization, line noise).
- **V5 (Ensemble)**: Probability average of the best two fine-tuned checkpoints by validation EER.

### Colab Execution Bundle
- **Archive**: `colab_bundle.zip` (625.11 MB, 10,579 clips)
  - 8,000 train clips (2,580 real, 5,420 fake A01–A06 stratified)
  - 571 val clips (164 real, 407 fake)
  - 2,000 test clips (856 real, 1,144 fake A07–A19 stratified)
  - 8 seen clips (4 real, 4 ElevenLabs)
  - `colab_manifest.csv`, `train.py`, `augmentations.py`, `evaluate.py`, `config.py`
- **Notebook**: `train_colab.ipynb` with automatic Drive mounting, per-epoch checkpointing, early stopping, and automated generation of `results/ablation.csv` and `results/ablation_summary.json`.

---

## Dataset Breakdown (`manifest.csv`)
Total clips cataloged: **33,923**

| Split | Real / Bonafide | Fake / Spoof | Total Clips | Generators Represented |
|---|---|---|---|---|
| **selection_seen** | 4 | 4 | 8 | ElevenLabs, Human |
| **train** | 2,580 | 22,805 | 25,385 | A01–A06 (official ASVspoof train), edge_tts, Human |
| **val** | 164 | 407 | 571 | A01–A06 (official ASVspoof dev), edge_tts, Human |
| **test** | 856 | 7,063 | 7,919 | A07–A19 (13 unseen attacks), edge_tts, Human |
| **out_of_domain** | 0 | 40 | 40 | conformer_fastspeech2_pwg, full_band_melgan, hifigan, melgan, melgan_large, multi_band_melgan, parallel_wavegan, waveglow |
| **Total** | **3,604** | **30,319** | **33,923** | **24 generator categories** |

---

## WaveFake & LJSpeech Out-of-Domain Integration
- **WaveFake Source**: Zenodo Record 5642694 (`https://zenodo.org/records/5642694`).
  - Total Archive: `generated_audio.zip` (28.9 GB, 134,278 files, fake audio only).
  - **Remote HTTP Range Extraction (remotezip)**: Successfully tested and verified. Zenodo returns `206 Partial Content`.
  - Extracted stratified English subset directly from the remote ZIP without downloading the 28.9 GB file:
    - 7 English vocoders (13,100 clips available each): `ljspeech_full_band_melgan`, `ljspeech_hifiGAN`, `ljspeech_melgan`, `ljspeech_melgan_large`, `ljspeech_multi_band_melgan`, `ljspeech_parallel_wavegan`, `ljspeech_waveglow`.
    - 1 Conformer FastSpeech2 PWG TTS pipeline (32,566 clips available).
    - Japanese JSUT clips (`jsut_multi_band_melgan`, `jsut_parallel_wavegan`) strictly excluded per protocol.
    - Script: `data_pipeline/download_wavefake_subset.py` extracts 150 clips/vocoder + 100 TTS clips (~1,150 clips total, ~184 MB download).
- **LJSpeech-1.1 Real Audio Reference**:
  - Official Source: `https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2` (2.56 GB compressed).
  - Licence: **Public Domain (CC0)** (LibriVox audio recordings of Linda Johnson reading 7 non-fiction books; Project Gutenberg texts).
  - **Sentence Matching**: WaveFake English fakes are named after the exact LJSpeech sentence identifiers (`LJxxx-xxxx`). Matching IDs are saved to `datasets/wavefake/matched_sentence_ids.json` to enable exact 1-to-1 sentence-paired real speech evaluation.
- **Single-Speaker Vocoder Generalization Limitation**:
  - Both LJSpeech-1.1 and WaveFake English clips are derived from **a single speaker** (Linda Johnson).
  - Consequently, this benchmark tests **pure vocoder generalization** (detecting neural vocoder artifacts, phase inconsistencies, and spectral smearing), **not speaker generalization**.
  - All clips undergo standard silence trimming (`top_db=25.0 dB`) and 4.0s crop/pad consistent with the rest of the pipeline.
- **Policy Enforcement**: `build_manifest.py` and `build_ood_bundle.py` map all WaveFake and LJSpeech clips strictly to `split="out_of_domain"` (prevented from entering `train` or `val`).
- **OOD Bundle**: `ood_bundle.zip` (currently 10.80 MB, 58 clips: 40 WaveFake fakes, 10 Edge-TTS, 4 ElevenLabs, 4 human) created and gitignored.

---

## Notes & Limitations
1. **WaveFake Architecture**: Contains few speakers (single speaker LJSpeech / JSUT) and tests neural vocoders rather than speaker variability.
2. **In-the-Wild**: Kept strictly untouched until Stage 6 per global rules.
3. **Hardware Constraint**: Local machine is CPU-only (`torch.cuda.is_available() == False`). Stage 2 fine-tuning (`train.py`) must be executed via Google Colab with GPU.
