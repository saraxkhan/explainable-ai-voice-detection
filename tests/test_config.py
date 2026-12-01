import os
import config

def test_config_constants():
    assert config.RANDOM_SEED == 42
    assert config.DEFAULT_SR == 16000
    assert config.MAX_AUDIO_SECONDS == 20
    assert config.DEFAULT_SAFE_THRESHOLD == 0.35
    assert config.DEFAULT_SUSPICIOUS_THRESHOLD == 0.65
