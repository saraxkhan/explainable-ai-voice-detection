"""tests/test_ood.py - Unit tests for Out-of-Domain evaluation pipeline.
Team CyberSync - Stage 2
"""
import os
import json
import pytest
import numpy as np
import pandas as pd
import torch

import config
import build_ood_bundle
import eval_ood
import augmentations


def test_identify_wavefake_meta():
    # Test real LJSpeech reference speech paths
    meta_real_lj = build_ood_bundle.identify_wavefake_meta("datasets/ljspeech/wavs/LJ001-0001.wav")
    assert meta_real_lj["label"] == "real"
    assert meta_real_lj["generator"] == "human"

    meta_real_orig = build_ood_bundle.identify_wavefake_meta("datasets/wavefake/ljspeech_original/lj001.flac")
    assert meta_real_orig["label"] == "real"
    assert meta_real_orig["generator"] == "human"

    # Test conformer fastspeech2 TTS pipeline fake
    meta_tts = build_ood_bundle.identify_wavefake_meta("datasets/wavefake/common_voices_prompts_from_conformer_fastspeech2_pwg_ljspeech/gen_01.wav")
    assert meta_tts["label"] == "fake"
    assert meta_tts["generator"] == "conformer_fastspeech2_pwg"

    # Test vocoder fake paths
    meta_melgan = build_ood_bundle.identify_wavefake_meta("datasets/wavefake/ljspeech_melgan/sample_01.wav")
    assert meta_melgan["label"] == "fake"
    assert meta_melgan["generator"] == "melgan"

    meta_hifi = build_ood_bundle.identify_wavefake_meta("datasets/wavefake/ljspeech_hifiGAN/sample_02.wav")
    assert meta_hifi["label"] == "fake"
    assert meta_hifi["generator"] == "hifigan"

    meta_pwg = build_ood_bundle.identify_wavefake_meta("datasets/wavefake/ljspeech_parallel_wavegan/sample_03.wav")
    assert meta_pwg["label"] == "fake"
    assert meta_pwg["generator"] == "parallel_wavegan"


def test_ood_manifest_structure():
    assert os.path.exists("ood_manifest.csv"), "ood_manifest.csv should exist after running build_ood_bundle.py"
    df = pd.read_csv("ood_manifest.csv")
    expected_cols = {"path", "label", "speaker", "generator", "source_dataset", "split", "condition"}
    assert expected_cols.issubset(set(df.columns)), f"Missing columns in ood_manifest.csv: {expected_cols - set(df.columns)}"
    assert all(df["split"] == "out_of_domain"), "All rows in ood_manifest.csv must be split=out_of_domain"
    assert len(df) > 0, "ood_manifest.csv should contain entries"


def test_compute_ood_metrics_fixed_threshold():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.8, 0.3, 0.7, 0.85, 0.95])
    items = [
        {"generator": "human"}, {"generator": "human"}, {"generator": "human"}, {"generator": "human"},
        {"generator": "melgan"}, {"generator": "melgan"}, {"generator": "edge_tts"}, {"generator": "edge_tts"}
    ]
    # Fixed threshold 0.5 (from validation)
    thr = 0.5
    res = eval_ood.compute_ood_metrics(y_true, scores, items, threshold=thr, n_bootstraps=50)

    assert res["applied_val_threshold"] == thr
    assert res["n_real"] == 4
    assert res["n_fake"] == 4
    assert 0.0 <= res["eer"] <= 1.0
    assert len(res["eer_ci_95"]) == 2
    # FP count at thr 0.5: sample at 0.8 is flagged fake -> 1 false alarm on real
    assert res["real_false_alarm_count"] == 1
    assert pytest.approx(res["real_false_alarm_rate"], 0.001) == 0.25
    # Generator checks
    assert "melgan" in res["per_generator"]
    assert "edge_tts" in res["per_generator"]
    # melgan scores: 0.3 (missed), 0.7 (detected) -> 1/2 = 50%
    assert pytest.approx(res["per_generator"]["melgan"]["detection_rate"], 0.001) == 0.5
    # edge_tts scores: 0.85 (detected), 0.95 (detected) -> 2/2 = 100%
    assert pytest.approx(res["per_generator"]["edge_tts"]["detection_rate"], 0.001) == 1.0


def test_load_thresholds_parser():
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        f.write(json.dumps({
            "val_thresholds": {
                "V1": 0.45,
                "V2": 0.52,
                "V3": 0.48
            }
        }))
        temp_name = f.name

    try:
        loaded = eval_ood.load_thresholds(temp_name)
        assert loaded["V1"] == 0.45
        assert loaded["V2"] == 0.52
        assert loaded["V3"] == 0.48
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)

    # Default fallback test
    fallback = eval_ood.load_thresholds("non_existent_file.json", default_thr=0.5)
    assert fallback == {}
