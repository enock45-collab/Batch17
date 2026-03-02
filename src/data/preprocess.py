"""
Data preprocessing utilities for Batch17 MLOps project.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles data preprocessing operations."""

    def __init__(self):
        self.scaler = StandardScaler()

    def load_data(self, filepath):
        """
        Load data from a CSV file.

        Args:
            filepath: Path to the CSV file

        Returns:
            pandas DataFrame
        """
        logger.info(f"Loading data from {filepath}")
        try:
            data = pd.read_csv(filepath)
            logger.info(f"Data loaded successfully. Shape: {data.shape}")
            return data
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def clean_data(self, data):
        """
        Clean the data by handling missing values and duplicates.

        Args:
            data: pandas DataFrame

        Returns:
            Cleaned pandas DataFrame
        """
        logger.info("Cleaning data...")
        initial_shape = data.shape

        # Remove duplicates
        data = data.drop_duplicates()

        # Handle missing values
        data = data.dropna()

        logger.info(
            f"Data cleaned. Shape changed from {initial_shape} to {data.shape}"
        )
        return data

    def split_data(self, data, target_column, test_size=0.2, random_state=42):
        """
        Split data into train and test sets.

        Args:
            data: pandas DataFrame
            target_column: Name of the target column
            test_size: Proportion of data for testing
            random_state: Random seed

        Returns:
            X_train, X_test, y_train, y_test
        """
        logger.info("Splitting data into train and test sets...")
        X = data.drop(columns=[target_column])
        y = data[target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        logger.info(f"Train set size: {len(X_train)}, Test set size: {len(X_test)}")
        return X_train, X_test, y_train, y_test

    def scale_features(self, X_train, X_test):
        """
        Scale features using StandardScaler.

        Args:
            X_train: Training features
            X_test: Test features

        Returns:
            Scaled X_train, X_test
        """
        logger.info("Scaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled

    def save_processed_data(self, data, filepath):
        """
        Save processed data to a CSV file.

        Args:
            data: pandas DataFrame
            filepath: Path to save the CSV file
        """
        logger.info(f"Saving processed data to {filepath}")
        data.to_csv(filepath, index=False)
        logger.info("Data saved successfully")


if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor()
    logger.info("DataPreprocessor initialized")
