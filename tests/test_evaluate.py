"""
Test suite for model evaluation module.
"""

import pytest
import numpy as np
import mlflow
from sklearn.ensemble import RandomForestClassifier
from src.models.evaluate import ModelEvaluator


@pytest.fixture
def trained_model():
    """Create a simple trained model for testing."""
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([0, 1, 0, 1])
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    return model


@pytest.fixture
def test_data():
    """Create test data."""
    X_test = np.array([[2, 3], [6, 7]])
    y_test = np.array([0, 1])
    return X_test, y_test


def test_evaluator_initialization(trained_model):
    """Test ModelEvaluator initialization."""
    evaluator = ModelEvaluator(trained_model)
    assert evaluator is not None
    assert evaluator.model is not None


def test_evaluate(trained_model, test_data):
    """Test model evaluation functionality."""
    # Ensure no active run before starting
    mlflow.end_run()
    
    X_test, y_test = test_data
    evaluator = ModelEvaluator(trained_model)

    # Start a run for evaluation
    with mlflow.start_run():
        metrics = evaluator.evaluate(X_test, y_test)

    # Check that metrics were calculated
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics

    # Check that metrics are in valid range
    for metric_value in metrics.values():
        assert 0 <= metric_value <= 1
    
    # Clean up
    mlflow.end_run()


def test_predict(trained_model):
    """Test prediction functionality."""
    X = np.array([[2, 3], [6, 7]])
    evaluator = ModelEvaluator(trained_model)

    predictions = evaluator.predict(X)

    # Check that predictions were made
    assert predictions is not None
    assert len(predictions) == len(X)
