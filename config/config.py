"""
Configuration settings for Batch17 MLOps project.
"""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Model parameters
MODEL_PARAMS = {
    "random_forest": {"n_estimators": 100, "max_depth": 10, "random_state": 42},
    "logistic_regression": {"max_iter": 1000, "random_state": 42},
}

# Training parameters
TRAIN_TEST_SPLIT = 0.2
RANDOM_STATE = 42

# MLflow settings
MLFLOW_TRACKING_URI = "file:./mlruns"
EXPERIMENT_NAME = "batch17_experiment"

# Logging
LOG_LEVEL = "INFO"
