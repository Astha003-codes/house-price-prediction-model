import os
import logging
import joblib

# Global Configurations
TARGET_COL = "Price"
RANDOM_STATE = 42

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")

def setup_logging():
    """Setup project-wide logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(BASE_DIR, "project.log"), mode="a")
        ]
    )
    return logging.getLogger("HousePricePrediction")

logger = setup_logging()

def ensure_dirs():
    """Ensure all required project directories exist."""
    dirs = [DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, NOTEBOOKS_DIR]
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
            logger.info(f"Created directory: {d}")

def save_artifact(obj, filename):
    """Save an object (model, pipeline, etc.) using joblib."""
    ensure_dirs()
    filepath = os.path.join(MODELS_DIR, filename)
    joblib.dump(obj, filepath)
    logger.info(f"Saved artifact to {filepath}")
    return filepath

def load_artifact(filename):
    """Load an object (model, pipeline, etc.) using joblib."""
    filepath = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Artifact not found at {filepath}")
    obj = joblib.load(filepath)
    logger.info(f"Loaded artifact from {filepath}")
    return obj
