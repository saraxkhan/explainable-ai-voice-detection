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

Team CyberSync: Yaman Afzal, Sara Khan, Shreya Gupta. B.Tech CSE-AIML, BIET Lucknow.

A Streamlit app that checks whether a voice clip may be a cloned voice. It scores 3-second windows with a wav2vec 2.0 classifier, shows which windows caused the verdict, checks the explanation with a deletion test, looks for scam phrases in the transcript, and gives safe next steps.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

## Main files

| File | Purpose |
|---|---|
| `vcd.py` | Core logic (audio, windows, detector, verdict, scam check) |
| `app.py` | Streamlit interface |
| `build_manifest.py` | Builds `manifest.csv` with disjoint splits |
| `evaluate.py` | EER, false alarms, bootstrap confidence intervals |
| `augmentations.py`, `train.py` | Silence handling and fine-tuning (V1-V5) |
| `train_colab.ipynb` | Colab GPU run |
| `results/` | Result JSON/CSV files only |

## Key finding

A pretrained detector scored 1.33% EER on unseen ASVspoof 2019 attacks, but 17.67% after leading/trailing silence was trimmed. Real clips have much longer leading silence than fakes. See the report for details and limits.

## Status

Preliminary. Results are on ASVspoof 2019 LA subsets with a simulated phone line. Phone-line results for fine-tuned models, WaveFake / In-the-Wild tests and tests on real calls are still to be done. The verdict is advice, not proof.

## Not in this repository

Audio, datasets, model checkpoints, tokens and personal recordings. Download datasets from their official pages and check their licences.
