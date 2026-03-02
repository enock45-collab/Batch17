"""
Example pipeline script for Batch17 MLOps project.

This script demonstrates a complete ML pipeline from data generation to model evaluation.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.data.preprocess import DataPreprocessor
from src.models.train import ModelTrainer
from src.models.evaluate import ModelEvaluator
from src.utils.helpers import setup_logger, get_timestamp

# Setup logging
logger = setup_logger("example_pipeline")


def main():
    """Run the example pipeline."""
    logger.info("Starting Batch17 MLOps example pipeline")

    # 1. Generate sample data
    logger.info("Step 1: Generating sample data")
    X, y = make_classification(
        n_samples=1000, n_features=10, n_informative=5, n_redundant=2, random_state=42
    )

    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    logger.info(f"Generated dataset with shape: {df.shape}")

    # 2. Preprocess data
    logger.info("Step 2: Preprocessing data")
    preprocessor = DataPreprocessor()

    df_clean = preprocessor.clean_data(df)

    X_train, X_test, y_train, y_test = preprocessor.split_data(
        df_clean, "target", test_size=0.2, random_state=42
    )

    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)

    # 3. Train model
    logger.info("Step 3: Training model")
    trainer = ModelTrainer(model_type="random_forest")
    model = trainer.train(
        X_train_scaled, y_train, experiment_name="example_pipeline"
    )

    # 4. Evaluate model
    logger.info("Step 4: Evaluating model")
    evaluator = ModelEvaluator(model)
    metrics = evaluator.evaluate(X_test_scaled, y_test)

    logger.info("\n" + "=" * 50)
    logger.info("Pipeline completed successfully!")
    logger.info("=" * 50)
    logger.info("\nFinal Metrics:")
    for metric, value in metrics.items():
        logger.info(f"  {metric}: {value:.4f}")

    # 5. Save model
    timestamp = get_timestamp()
    model_path = f"models/model_{timestamp}.pkl"
    trainer.save_model(model_path)
    logger.info(f"\nModel saved to: {model_path}")


if __name__ == "__main__":
    main()
