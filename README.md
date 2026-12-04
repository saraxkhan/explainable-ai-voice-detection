---
title: Voice Clone Detector
emoji: 🛡️
colorFrom: indigo
colorTo: pink
sdk: streamlit
app_file: app.py
pinned: false
---

# Explainable AI Voice-Clone Detection

Yaman Afzal, Sara Khan, Shreya Gupta. B.Tech CSE-AIML, BIET Lucknow.

A Streamlit app that checks whether a voice clip may be a cloned voice. It scores 3-second sliding windows with a `wav2vec 2.0` classifier, highlights flagged windows on a mel spectrogram, verifies the explanation with a window-deletion test, scans Whisper transcripts for scam phrases, and provides safe next steps.

## Install & Run

```bash
python -m venv .venv
pip install -r requirements.txt
streamlit run app.py
```

Run tests:

```bash
pytest tests/
```

(Optional for `.m4a` decoding: ensure `ffmpeg` is installed; see `packages.txt`.)

## Models & Datasets Used

- **Baseline / UI models**: [`motheecreator/Deepfake-audio-detection`](https://huggingface.co/motheecreator/Deepfake-audio-detection) (default `V0`), optional candidate checkpoints `MelodyMachine/Deepfake-audio-detection` and `Zeyadd-Mostaffa/Deepfake-Audio-Detection-v1` in `app.py`, plus `faster-whisper` (`tiny`) for optional scam-phrase transcription.
- **Stage 2 fine-tuned backbone**: [`facebook/wav2vec2-base`](https://huggingface.co/facebook/wav2vec2-base) trained/evaluated across variants `V1`–`V4` and soft-voting ensemble `V5`.
- **Primary dataset & evaluation protocol**: **ASVspoof 2019 LA** (`train`, `dev -> val`, `eval -> test`), Stage 1 sampled at `150 real + 150 fake` (`300` clips per split, seed `42`, `1,000` bootstrap resamples in `evaluate.py` / `silence_trivial_classifier.py`), and Stage 2 evaluated on `8,000` train / `571` val (`164 real, 407 fake`) / `2,000` test (`856 real, 1,144 fake`) clips with `1,000` bootstrap resamples. Auxiliary/OOD pipeline scripts cover `WaveFake` (Zenodo 5642694), `In-the-Wild`, and local `edge-tts` clips.

## Folder Structure

```text
explainable-ai-voice-detection/
├── app.py                        # Streamlit interface (Upload, Record, Demo, Evaluation, Presentation mode)
├── vcd.py                        # Core detector wrapper, phone simulation, sliding windows, deletion test, cues
├── config.py                     # Shared seed, audio, threshold, and path constants
├── augmentations.py              # Silence trimming, symmetric silence injection, noise/reverb/phone augmentations
├── build_manifest.py             # Builds manifest.csv with official ASVspoof 2019 LA and disjoint custom splits
├── evaluate.py                   # Batch evaluation with EER, FAR, per-generator rates, and 95% bootstrap CIs
├── check_silence_shortcut.py     # Leading/trailing silence forensic analysis
├── silence_trivial_classifier.py # Trivial leading-silence baseline classifier
├── train.py                      # Stage 2 wav2vec2-base fine-tuning and V0-V5 ablation evaluation
├── eval_ood.py                   # Out-of-domain evaluation across clean/phone and normal/trimmed conditions
├── build_colab_bundle.py         # Packs stratified ASVspoof training/eval bundle for Colab
├── build_ood_bundle.py           # Packs WaveFake/Edge-TTS/ElevenLabs out-of-domain bundle for Colab
├── gen_fakes.py                  # Generates bilingual English/Hindi Edge-TTS test clips
├── setup_data.py                 # Downloads initial 8 model-selection clips
├── remotezip.py                  # HTTP range-request ZIP reader used for WaveFake subset downloads
├── data_pipeline/                # Dataset download scripts and guides (ASVspoof 2019 LA, WaveFake, In-the-Wild)
├── results/                      # Saved JSON/CSV metrics and per-attack tables
├── tests/                        # Unit tests (config, manifest, Stage 2 augmentations, OOD helpers)
├── train_colab.ipynb             # Colab training and ablation notebook
├── eval_ood_colab.ipynb          # Colab out-of-domain evaluation notebook
├── Dockerfile / packages.txt     # Container deployment config (preloads baseline + Whisper tiny + ffmpeg)
└── requirements.txt              # Pinned Python dependencies
```

## Key findings (ASVspoof 2019 LA, test subset: 856 real, 1,144 fake)

1. **Silence-padding shortcut**: A trivial classifier using *only* leading-silence duration achieved **17.33% EER** and **90.00% fake detection** on a 300-clip test subset (`results/silence_trivial_classifier.json`).
2. **Shortcut neutralization (V1 vs. V2)**: Fine-tuning `facebook/wav2vec2-base` *without* silence handling (`V1`) scored **0.60% EER** on untrimmed clean audio but degraded to **13.20% EER** when boundary silence was trimmed. With silence trimming + symmetric random silence (`V2`), trimmed-clean EER improved to **7.10%** (`87.41%` detection, `0.58%` real false alarms).
3. **Telephone robustness (V4)**: Adding noise, reverb, and simulated 8 kHz phone-line augmentation (`V4`) reduced trimmed-phone false alarms on real speech from **37.62%** (`V2`) down to **5.02%** (and untrimmed phone false alarms from **51.99%** down to **1.52%**), achieving **16.10% EER** under trimmed phone distortion.

| Variant | Test Condition | EER | Fake Detection (val thr) | Real False Alarms (val thr) |
|---|---|---:|---:|---:|
| **V0** (pretrained baseline) | Normal / Trimmed (Clean) | 0.70% / 12.05% | 90.91% / 85.84% | 0.12% / 9.23% |
| **V0** (pretrained baseline) | Normal / Trimmed (Phone) | 8.90% / 18.10% | 72.81% / 78.23% | 2.10% / 12.62% |
| **V1** (no silence handling) | Normal / Trimmed (Clean) | 0.60% / 13.20% | 74.74% / 77.97% | 0.00% / 3.27% |
| **V1** (no silence handling) | Normal / Trimmed (Phone) | 13.20% / 27.90% | 6.73% / 16.26% | 0.00% / 0.70% |
| **V2** (+ silence handling) | Normal / Trimmed (Clean) | 8.75% / **7.10%** | 88.02% / 87.41% | 0.23% / 0.58% |
| **V2** (+ silence handling) | Normal / Trimmed (Phone) | 19.50% / 18.45% | 90.03% / 90.73% | 51.99% / 37.62% |
| **V3** (+ noise & reverb) | Normal / Trimmed (Clean) | 13.10% / 13.55% | 73.43% / 75.17% | 0.47% / 0.70% |
| **V3** (+ noise & reverb) | Normal / Trimmed (Phone) | 18.55% / 18.45% | 76.05% / 76.49% | 12.62% / 12.38% |
| **V4** (+ phone-line aug) | Normal / Trimmed (Clean) | 9.35% / 11.35% | 75.00% / 75.35% | 0.23% / 0.58% |
| **V4** (+ phone-line aug) | Normal / Trimmed (Phone) | **12.15%** / **16.10%** | 71.77% / 72.55% | **1.52%** / **5.02%** |
| **V5** (top-2 val ensemble) | Normal / Trimmed (Clean) | 8.75% / 8.90% | 79.98% / 79.81% | 0.00% / 0.00% |
| **V5** (top-2 val ensemble) | Normal / Trimmed (Phone) | 17.50% / 17.40% | 70.54% / 72.03% | 6.54% / 7.48% |

*(Full counts, 1,000-resample bootstrap 95% CIs, and per-attack A07–A19 breakdowns are in `results/ablation.csv`, `results/per_attack_test.csv`, and `results/ablation_summary.json`.)*

## Status & limitations

- Stage 2 ablation results above use ASVspoof 2019 LA (`2,000`-clip test subset) and simulated PSTN phone distortion, not real cellular calls.
- Full WaveFake + LJSpeech out-of-domain evaluation, In-the-Wild testing, and live call testing are still to be completed.
- Detection on neural TTS attack `A10` remains weak across all variants (`6.6%–31.9%` trimmed clean).
- `.m4a` decoding requires an `audioread`/`ffmpeg` backend when analyzed (`.wav`, `.flac`, and `.mp3` decode via `soundfile`).
- The verdict is advisory decision support, not forensic proof.

## Not in this repository

Audio files, datasets, model checkpoints (`*.pt`, `*.bin`, `*.safetensors`), `.env`/tokens, local `report_assets/`, and personal recordings. Download public datasets from their official sources and check their licences.
