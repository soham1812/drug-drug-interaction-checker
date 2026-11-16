"""
Application and Model Configuration
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Paths
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", str(BASE_DIR / "artifacts"))
MODEL_WEIGHTS_NAME = "drug_interaction_model_best.pth"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, MODEL_WEIGHTS_NAME)

# Fallback to root model path if not in artifacts
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = str(BASE_DIR / MODEL_WEIGHTS_NAME)

# Model Hyperparameters
INPUT_FEATURES_COUNT = 14
PREDICTION_THRESHOLD = 0.5

# Server Configuration
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 5000))
DEBUG = os.getenv("FLASK_DEBUG", "True").lower() in ("true", "1", "yes")
