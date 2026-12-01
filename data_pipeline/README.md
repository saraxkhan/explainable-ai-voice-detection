# Voice Clone Detection - Dataset Pipeline

This directory contains automated scripts and instructions to acquire and structure standard voice spoofing and deepfake audio datasets.

---

## 1. Datasets Overview, Licenses & Registration

| Dataset | Official Source / Host | License | Registration / Terms | Size |
|---|---|---|---|---|
| **ASVspoof 2019 LA** (Logical Access) | University of Edinburgh DataShare (`https://datashare.ed.ac.uk/handle/10283/3336`) | Open Data Commons Attribution License (**ODC-By v1.0**) | **No registration required**. Free direct download for academic/research purposes. | ~7.2 GB (`LA.zip`) |
| **WaveFake** | Zenodo Record 5642694 (`https://zenodo.org/records/5642694`) | Creative Commons Attribution-ShareAlike 4.0 International (**CC-BY-SA 4.0**) | **No registration required**. Open direct access via Zenodo API. | ~1.5 GB |
| **In-the-Wild** | Hugging Face (`mueller91/In-The-Wild`) / Fraunhofer AISEC / Deepfake-Total | Creative Commons Attribution 4.0 International (**CC-BY 4.0**) | **Open access**. Hugging Face account optional; public download via API/git lfs. | ~37.9 hrs (~30 GB uncompressed) |

---

## 2. Automated Download Scripts

Run any of the following scripts from the project root:

```bash
# 1. ASVspoof 2019 LA
python data_pipeline/download_asvspoof.py --help
# Dry-run check:
python data_pipeline/download_asvspoof.py --info

# 2. WaveFake
python data_pipeline/download_wavefake.py --help
# Dry-run check:
python data_pipeline/download_wavefake.py --info

# 3. In-the-Wild
python data_pipeline/download_inthewild.py --help
# Dry-run check:
python data_pipeline/download_inthewild.py --info
```

---

## 3. Manual Download Instructions (If you prefer to download in browser)

If your network is faster via browser or download manager:

### A. ASVspoof 2019 Logical Access (LA)
1. Navigate to: `https://datashare.ed.ac.uk/handle/10283/3336`
2. Download `LA.zip` (Direct link: `https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip`).
3. Extract `LA.zip` into `datasets/asvspoof2019_la/` so that the folder contains:
   ```
   datasets/asvspoof2019_la/
   ├── ASVspoof2019_LA_train/flac/
   ├── ASVspoof2019_LA_dev/flac/
   ├── ASVspoof2019_LA_eval/flac/
   └── ASVspoof2019_LA_cm_protocols/
   ```

### B. WaveFake
1. Navigate to Zenodo: `https://zenodo.org/records/5642694`
2. Download `generated_audio.zip` or the specific generator zips (`ljspeech_melgan.zip`, `ljspeech_hifigan.zip`, etc.).
3. Extract them into `datasets/wavefake/` so the folders look like:
   ```
   datasets/wavefake/
   ├── common_voice/
   ├── ljspeech_melgan/
   ├── ljspeech_hifigan/
   └── ljspeech_waveglow/
   ```

### C. In-the-Wild
1. Navigate to Hugging Face: `https://huggingface.co/datasets/mueller91/In-The-Wild`
2. Download or clone into:
   ```
   datasets/in_the_wild/
   ```

---

## 4. Building the Master Manifest (`manifest.csv`)

Once datasets or local clips are placed, run `build_manifest.py`:

```bash
# Full dataset scan & split:
python build_manifest.py

# Small subset for fast development (e.g. 500 clips per split):
python build_manifest.py --max-per-split 500 --seed 42
```

This generates `manifest.csv` with strict disjoint speaker and generator splitting.
