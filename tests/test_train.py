"""
Test suite for model training module.
"""

import pytest
import numpy as np
import mlflow
from src.models.train import ModelTrainer


@pytest.fixture
def sample_train_data():
    """Create sample training data."""
    X_train = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y_train = np.array([0, 1, 0, 1])
    return X_train, y_train


def test_model_trainer_initialization_rf():
    """Test RandomForest model trainer initialization."""
    trainer = ModelTrainer(model_type="random_forest")
    assert trainer is not None
    assert trainer.model_type == "random_forest"
    assert trainer.model is not None


def test_model_trainer_initialization_lr():
    """Test LogisticRegression model trainer initialization."""
    trainer = ModelTrainer(model_type="logistic_regression")
    assert trainer is not None
    assert trainer.model_type == "logistic_regression"
    assert trainer.model is not None


def test_invalid_model_type():
    """Test that invalid model type raises error."""
    with pytest.raises(ValueError):
        ModelTrainer(model_type="invalid_model")


def test_model_training(sample_train_data):
    """Test model training functionality."""
    # Ensure no active run before starting
    mlflow.end_run()
    
    X_train, y_train = sample_train_data
    trainer = ModelTrainer(model_type="random_forest")

    # Train the model
    model = trainer.train(X_train, y_train, experiment_name="test_experiment")

    # Check that model was trained
    assert model is not None

    # Check that model can make predictions
    predictions = model.predict(X_train)
    assert len(predictions) == len(y_train)
    
    # Clean up
    mlflow.end_run()
