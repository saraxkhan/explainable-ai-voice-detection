"""augmentations.py - Audio preprocessing and augmentation pipelines for Voice Clone Detection.
Stage 2

Supports:
1. Silence trimming (librosa.effects.trim)
2. Symmetric random leading/trailing silence injection (anti-shortcut regularization)
3. Fixed-length cropping and padding (4.0s / 64,000 samples)
4. Additive environmental noise (SNR 10-30 dB)
5. Synthetic room impulse response (reverb)
6. Telephone channel simulation (8 kHz, bandpass, mu-law, noise)
"""
import numpy as np
import librosa
from scipy.signal import butter, sosfilt

import config

SR = config.DEFAULT_SR
TARGET_DURATION_SECONDS = 4.0
TARGET_SAMPLES = int(TARGET_DURATION_SECONDS * SR)  # 64,000 samples (4.0 seconds)
DEFAULT_TOP_DB = 25.0
MIN_TRIMMED_SECONDS = 0.5
DEFAULT_SILENCE_MIN_S = 0.0
DEFAULT_SILENCE_MAX_S = 1.5
DEFAULT_PHONE_SR = 8000
DEFAULT_PHONE_SNR_DB = 18.0
DEFAULT_PHONE_LOW_HZ = 300
DEFAULT_PHONE_HIGH_HZ = 3400
PHONE_MU = 255.0


def trim_silence(y, top_db=DEFAULT_TOP_DB):
    """Trim leading and trailing silence with a minimum safety floor."""
    if len(y) == 0:
        return y
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    # If entire audio was silence or trimmed < 0.5s, keep at least 0.5s
    min_samples = int(MIN_TRIMMED_SECONDS * SR)
    if len(y_trimmed) < min_samples:
        y_trimmed = y[:min_samples] if len(y) >= min_samples else y
    return y_trimmed.astype(np.float32)


def inject_random_silence(y, min_s=DEFAULT_SILENCE_MIN_S, max_s=DEFAULT_SILENCE_MAX_S, sr=SR, rng=None):
    """Inject symmetric random leading and trailing silence.
    
    CRITICAL: Must be applied with identical parameters to BOTH real and fake
    clips during training to neutralize silence-duration shortcuts.
    """
    if rng is None:
        rng = np.random.default_rng()
    lead_n = int(rng.uniform(min_s, max_s) * sr)
    trail_n = int(rng.uniform(min_s, max_s) * sr)
    lead_pad = np.zeros(lead_n, dtype=np.float32)
    trail_pad = np.zeros(trail_n, dtype=np.float32)
    return np.concatenate([lead_pad, y, trail_pad]).astype(np.float32)


def crop_or_pad(y, target_len=TARGET_SAMPLES, random_crop=True, rng=None):
    """Crop or pad 1D audio array to fixed target length."""
    if rng is None:
        rng = np.random.default_rng()
    n = len(y)
    if n == target_len:
        return y.astype(np.float32)
    elif n > target_len:
        if random_crop:
            start = rng.integers(0, n - target_len + 1)
        else:
            start = (n - target_len) // 2
        return y[start : start + target_len].astype(np.float32)
    else:
        # Pad with zeros or reflect
        pad_width = target_len - n
        # Pad symmetrically if possible
        pad_left = pad_width // 2
        pad_right = pad_width - pad_left
        return np.pad(y, (pad_left, pad_right), mode="constant").astype(np.float32)


def add_noise(y, min_snr_db=10.0, max_snr_db=30.0, rng=None):
    """Additive Gaussian noise with random SNR."""
    if rng is None:
        rng = np.random.default_rng()
    snr_db = rng.uniform(min_snr_db, max_snr_db)
    sig_power = np.mean(y ** 2) + 1e-12
    noise_power = sig_power / (10 ** (snr_db / 10.0))
    noise = rng.normal(0, np.sqrt(noise_power), size=y.shape).astype(np.float32)
    return y + noise


def add_reverb(y, sr=SR, room_decay=0.3, num_reflections=8, rng=None):
    """Simulate artificial acoustic room reverberation via early reflections delay line."""
    if rng is None:
        rng = np.random.default_rng()
    out = y.copy()
    # Delays between 10ms and 60ms
    for _ in range(num_reflections):
        delay_ms = rng.uniform(10.0, 60.0)
        delay_samples = int(delay_ms * sr / 1000.0)
        attenuation = rng.uniform(0.1, room_decay)
        if delay_samples < len(y):
            out[delay_samples:] += y[:-delay_samples] * attenuation
    # Normalize peak amplitude to prevent clipping
    peak = np.max(np.abs(out)) + 1e-8
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32)


def simulate_phone_channel(y, sr=SR, snr_db=DEFAULT_PHONE_SNR_DB, rng=None):
    """Simulate PSTN telephone channel: 8 kHz downsample, 300-3400 Hz bandpass, mu-law companding, line noise."""
    if rng is None:
        rng = np.random.default_rng()
    # Resample to 8 kHz telephone band
    y8 = librosa.resample(y, orig_sr=sr, target_sr=DEFAULT_PHONE_SR)
    # 300 - 3400 Hz Butterworth bandpass
    sos = butter(4, [DEFAULT_PHONE_LOW_HZ, DEFAULT_PHONE_HIGH_HZ], btype="band", fs=DEFAULT_PHONE_SR, output="sos")
    y8 = sosfilt(sos, y8)
    # Mu-law 8-bit companding quantization
    mu = PHONE_MU
    x = np.clip(y8, -1.0, 1.0)
    comp = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    quant = np.round((comp + 1.0) / 2.0 * PHONE_MU) / PHONE_MU * 2.0 - 1.0
    y8 = np.sign(quant) * ((1.0 + mu) ** np.abs(quant) - 1.0) / mu
    # Line noise
    sig_power = np.mean(y8 ** 2) + 1e-12
    noise = rng.normal(0, np.sqrt(sig_power / (10 ** (snr_db / 10.0))), size=y8.shape)
    y8 = y8 + noise
    # Resample back to 16 kHz
    out = librosa.resample(y8.astype(np.float32), orig_sr=DEFAULT_PHONE_SR, target_sr=sr)
    n = len(y)
    out = np.pad(out, (0, max(0, n - len(out))))[:n]
    return out.astype(np.float32)


def apply_pipeline(y, variant="V2", is_training=True, rng=None):
    """Apply the specific ablation variant pipeline to an audio waveform."""
    if rng is None:
        rng = np.random.default_rng()

    # V1: Fine-tuned WITHOUT silence handling (raw untrimmed audio, random crops)
    if variant == "V1":
        return crop_or_pad(y, TARGET_SAMPLES, random_crop=is_training, rng=rng)

    # V2, V3, V4: Apply silence trimming first
    y_proc = trim_silence(y, top_db=DEFAULT_TOP_DB)

    # During training: add symmetric random silence to BOTH real and fake
    if is_training:
        y_proc = inject_random_silence(y_proc, min_s=DEFAULT_SILENCE_MIN_S, max_s=DEFAULT_SILENCE_MAX_S, sr=SR, rng=rng)

    # V3 & V4: Add noise and reverb augmentations
    if variant in ["V3", "V4"] and is_training:
        if rng.random() < 0.6:
            y_proc = add_noise(y_proc, min_snr_db=12.0, max_snr_db=28.0, rng=rng)
        if rng.random() < 0.4:
            y_proc = add_reverb(y_proc, sr=SR, room_decay=0.25, rng=rng)

    # V4: Add telephone line simulation randomly during training
    if variant == "V4" and is_training:
        if rng.random() < 0.5:
            y_proc = simulate_phone_channel(y_proc, sr=SR, snr_db=rng.uniform(14.0, 24.0), rng=rng)

    # Crop or pad to 64,000 samples
    y_proc = crop_or_pad(y_proc, TARGET_SAMPLES, random_crop=is_training, rng=rng)
    return y_proc
