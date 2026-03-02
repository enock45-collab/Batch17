"""
Model training module for Batch17 MLOps project.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import pickle
import logging
import mlflow
import mlflow.sklearn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Handles model training operations."""

    def __init__(self, model_type="random_forest"):
        """
        Initialize the model trainer.

        Args:
            model_type: Type of model to train ('random_forest' or 'logistic_regression')
        """
        self.model_type = model_type
        self.model = self._initialize_model()

    def _initialize_model(self):
        """Initialize the model based on model_type."""
        if self.model_type == "random_forest":
            return RandomForestClassifier(n_estimators=100, random_state=42)
        elif self.model_type == "logistic_regression":
            return LogisticRegression(max_iter=1000, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(self, X_train, y_train, experiment_name="batch17_experiment"):
        """
        Train the model.

        Args:
            X_train: Training features
            y_train: Training labels
            experiment_name: MLflow experiment name

        Returns:
            Trained model
        """
        logger.info(f"Training {self.model_type} model...")

        # Set up MLflow
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run():
            # Log parameters
            if self.model_type == "random_forest":
                mlflow.log_param("n_estimators", self.model.n_estimators)
                mlflow.log_param("model_type", "RandomForestClassifier")
            elif self.model_type == "logistic_regression":
                mlflow.log_param("max_iter", self.model.max_iter)
                mlflow.log_param("model_type", "LogisticRegression")

            # Train the model
            self.model.fit(X_train, y_train)

            # Log the model
            mlflow.sklearn.log_model(self.model, "model")

            logger.info("Model training completed")

        return self.model

    def save_model(self, filepath):
        """
        Save the trained model to a file.

        Args:
            filepath: Path to save the model
        """
        logger.info(f"Saving model to {filepath}")
        with open(filepath, "wb") as f:
            pickle.dump(self.model, f)
        logger.info("Model saved successfully")

    def load_model(self, filepath):
        """
        Load a trained model from a file.

        Args:
            filepath: Path to the model file

        Returns:
            Loaded model
        """
        logger.info(f"Loading model from {filepath}")
        with open(filepath, "rb") as f:
            self.model = pickle.load(f)
        logger.info("Model loaded successfully")
        return self.model


if __name__ == "__main__":
    # Example usage
    trainer = ModelTrainer(model_type="random_forest")
    logger.info(f"ModelTrainer initialized with {trainer.model_type}")
