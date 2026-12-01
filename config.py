"""Central configuration and reproducibility parameters for Voice Clone Detector.
Team CyberSync
"""
import os
import random
import numpy as np
import torch

# Fixed seed for reproducibility across all splits, models, and evaluation
RANDOM_SEED = 42

# Audio processing constants
DEFAULT_SR = 16000
MAX_AUDIO_SECONDS = 20
DEFAULT_WINDOW_LENGTH = 3.0
DEFAULT_WINDOW_HOP = 1.5

# Verdict decision thresholds (selected on val split only)
DEFAULT_SAFE_THRESHOLD = 0.35
DEFAULT_SUSPICIOUS_THRESHOLD = 0.65

# Baseline model
BASELINE_MODEL_ID = "motheecreator/Deepfake-audio-detection"
BASELINE_FAKE_LABEL = "fake"

# Path constants
RESULTS_DIR = "results"
DATASETS_DIR = "datasets"
DATA_DIR = "data"


def seed_everything(seed=RANDOM_SEED):
    """Seed python random, numpy, and pytorch for reproducible execution."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
