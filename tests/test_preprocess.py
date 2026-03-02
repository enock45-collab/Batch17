"""
Test suite for data preprocessing module.
"""

import pytest
import pandas as pd
import numpy as np
from src.data.preprocess import DataPreprocessor


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    data = pd.DataFrame(
        {
            "feature1": [1, 2, 3, 4, 5],
            "feature2": [2, 4, 6, 8, 10],
            "target": [0, 1, 0, 1, 0],
        }
    )
    return data


@pytest.fixture
def preprocessor():
    """Create a DataPreprocessor instance."""
    return DataPreprocessor()


def test_preprocessor_initialization(preprocessor):
    """Test that DataPreprocessor initializes correctly."""
    assert preprocessor is not None
    assert preprocessor.scaler is not None


def test_clean_data(preprocessor, sample_data):
    """Test data cleaning functionality."""
    cleaned_data = preprocessor.clean_data(sample_data)
    assert len(cleaned_data) == len(sample_data)
    assert cleaned_data.isnull().sum().sum() == 0


def test_split_data(preprocessor, sample_data):
    """Test data splitting functionality."""
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        sample_data, "target", test_size=0.2, random_state=42
    )

    # Check that splits were created
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(y_train) > 0
    assert len(y_test) > 0

    # Check that total length is preserved
    assert len(X_train) + len(X_test) == len(sample_data)


def test_scale_features(preprocessor):
    """Test feature scaling functionality."""
    X_train = np.array([[1, 2], [3, 4], [5, 6]])
    X_test = np.array([[7, 8]])

    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)

    # Check that scaling was applied
    assert X_train_scaled.shape == X_train.shape
    assert X_test_scaled.shape == X_test.shape

    # Check that scaled data has approximately zero mean and unit variance
    assert np.abs(X_train_scaled.mean()) < 0.1
    assert np.abs(X_train_scaled.std() - 1.0) < 0.1
