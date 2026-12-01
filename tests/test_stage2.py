"""test_stage2.py - Test suite for Stage 2 silence handling and ablation pipelines.
Team CyberSync
"""
import numpy as np
import torch
import pytest

import augmentations
import train
import config

def test_silence_trimming():
    sr = config.DEFAULT_SR
    # Construct 1.0s silence + 1.0s tone + 1.0s silence
    silence = np.zeros(sr, dtype=np.float32)
    tone = np.sin(2 * np.pi * 440 * np.linspace(0, 1, sr)).astype(np.float32)
    audio = np.concatenate([silence, tone, silence])
    
    trimmed = augmentations.trim_silence(audio, top_db=25.0)
    assert len(trimmed) < len(audio), "Trimmed audio should be shorter than original padded audio"
    assert len(trimmed) >= int(0.5 * sr), "Trimmed audio should be at least minimum floor (0.5s)"

def test_random_silence_injection():
    sr = config.DEFAULT_SR
    audio = np.ones(sr, dtype=np.float32)
    rng = np.random.default_rng(config.RANDOM_SEED)
    injected = augmentations.inject_random_silence(audio, min_s=0.5, max_s=1.0, sr=sr, rng=rng)
    assert len(injected) >= int(2.0 * sr), "Injected audio must include leading and trailing silence pads"

def test_fixed_length_cropping():
    # Test longer audio
    long_audio = np.random.randn(int(10.0 * config.DEFAULT_SR)).astype(np.float32)
    cropped = augmentations.crop_or_pad(long_audio, target_len=augmentations.TARGET_SAMPLES)
    assert len(cropped) == augmentations.TARGET_SAMPLES, f"Expected {augmentations.TARGET_SAMPLES}, got {len(cropped)}"

    # Test shorter audio
    short_audio = np.random.randn(int(1.0 * config.DEFAULT_SR)).astype(np.float32)
    padded = augmentations.crop_or_pad(short_audio, target_len=augmentations.TARGET_SAMPLES)
    assert len(padded) == augmentations.TARGET_SAMPLES, f"Expected {augmentations.TARGET_SAMPLES}, got {len(padded)}"

def test_variant_pipelines():
    sr = config.DEFAULT_SR
    y = np.random.randn(int(3.0 * sr)).astype(np.float32)
    for v in ["V1", "V2", "V3", "V4"]:
        out_train = augmentations.apply_pipeline(y, variant=v, is_training=True)
        out_eval = augmentations.apply_pipeline(y, variant=v, is_training=False)
        assert len(out_train) == augmentations.TARGET_SAMPLES, f"Variant {v} train output mismatch"
        assert len(out_eval) == augmentations.TARGET_SAMPLES, f"Variant {v} eval output mismatch"
        assert not np.isnan(out_train).any(), f"Variant {v} produced NaNs in training output"
        assert not np.isnan(out_eval).any(), f"Variant {v} produced NaNs in eval output"

def test_wav2vec2_encoder_freezing():
    from transformers import Wav2Vec2Config, Wav2Vec2ForSequenceClassification
    cfg = Wav2Vec2Config(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=64,
        num_labels=2
    )
    model = Wav2Vec2ForSequenceClassification(cfg)
    model.freeze_feature_encoder()
    # Check that feature encoder weights have requires_grad == False
    for param in model.wav2vec2.feature_extractor.parameters():
        assert not param.requires_grad, "CNN feature extractor parameters should be frozen"
    # Check that classifier head parameters have requires_grad == True
    for param in model.classifier.parameters():
        assert param.requires_grad, "Classifier head parameters should be trainable"

def test_get_fake_class_idx():
    class DummyConfig:
        def __init__(self, id2label):
            self.id2label = id2label

    class DummyModel:
        def __init__(self, id2label):
            self.config = DummyConfig(id2label)

    # V0: Community model label mapping
    v0_model = DummyModel({0: "fake", 1: "real"})
    assert train.get_fake_class_idx(v0_model) == 0, "V0 fake index must map to 0"

    # V1-V4: Custom fine-tuned label mapping
    v1_model = DummyModel({0: "real", 1: "fake"})
    assert train.get_fake_class_idx(v1_model) == 1, "V1-V4 fake index must map to 1"

    # Inverted string labels
    v_spoof = DummyModel({"0": "bonafide", "1": "spoof"})
    assert train.get_fake_class_idx(v_spoof) == 1, "Spoof label must map to 1"

def test_to_serializable():
    import json
    data = {
        "float_val": np.float32(0.1234),
        "int_val": np.int64(42),
        "bool_val": np.bool_(True),
        "array_val": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "nested": {
            "matrix": np.zeros((2, 2), dtype=np.int32)
        }
    }
    # Must not raise TypeError
    serialized = json.dumps(train.to_serializable(data), indent=2)
    assert "float_val" in serialized
    assert "0.1234" in serialized

def test_clean_vs_phone_separation():
    # Verify that AudioDataset produces different output for clean vs phone
    sr = config.DEFAULT_SR
    import soundfile as sf
    import tempfile, os

    # Create dummy wav
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_wav = f.name
    try:
        y = np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, sr)).astype(np.float32)
        sf.write(tmp_wav, y, sr)

        items = [{"path": tmp_wav, "label": 1, "generator": "dummy", "speaker": "spk1"}]
        ds_clean = train.AudioDataset(items, is_training=False, eval_mode="normal", condition="clean")
        ds_phone = train.AudioDataset(items, is_training=False, eval_mode="normal", condition="phone")

        val_clean = ds_clean[0]["input_values"].numpy()
        val_phone = ds_phone[0]["input_values"].numpy()

        diff = float(np.mean(np.abs(val_clean - val_phone)))
        assert diff > 0.05, f"Clean and phone representations should diverge (got diff={diff})"
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)

def test_find_eer_threshold_and_rates():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    thr = train.find_eer_threshold(y_true, scores)
    assert 0.4 <= thr <= 0.6, f"Expected threshold around 0.5, got {thr}"

    rate, ci = train.compute_rate_ci(scores[y_true == 1], thr, n_boot=200, seed=42)
    assert rate == 1.0, f"Expected 100% detection rate at thr={thr}"
    assert ci[0] <= 1.0 and ci[1] <= 1.0
