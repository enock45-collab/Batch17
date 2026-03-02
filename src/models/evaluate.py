"""
Model evaluation module for Batch17 MLOps project.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import logging
import mlflow

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Handles model evaluation operations."""

    def __init__(self, model):
        """
        Initialize the model evaluator.

        Args:
            model: Trained model
        """
        self.model = model

    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data.

        Args:
            X_test: Test features
            y_test: Test labels

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Evaluating model...")

        # Make predictions
        y_pred = self.model.predict(X_test)

        # Calculate metrics
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted"),
            "recall": recall_score(y_test, y_pred, average="weighted"),
            "f1_score": f1_score(y_test, y_pred, average="weighted"),
        }

        # Log metrics to MLflow if there's an active run
        try:
            active_run = mlflow.active_run()
            if active_run is not None:
                for metric_name, metric_value in metrics.items():
                    mlflow.log_metric(metric_name, metric_value)
        except Exception as e:
            logger.debug(f"Could not log metrics to MLflow: {e}")

        # Log metrics to console
        for metric_name, metric_value in metrics.items():
            logger.info(f"{metric_name}: {metric_value:.4f}")

        # Print classification report
        logger.info("\nClassification Report:")
        logger.info("\n" + classification_report(y_test, y_pred))

        # Print confusion matrix
        logger.info("\nConfusion Matrix:")
        logger.info("\n" + str(confusion_matrix(y_test, y_pred)))

        return metrics

    def predict(self, X):
        """
        Make predictions on new data.

        Args:
            X: Features for prediction

        Returns:
            Predictions
        """
        logger.info("Making predictions...")
        predictions = self.model.predict(X)
        return predictions


if __name__ == "__main__":
    # Example usage
    logger.info("ModelEvaluator module loaded")
