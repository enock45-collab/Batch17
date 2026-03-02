"""
Utility functions for Batch17 MLOps project.
"""

import logging
import os
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_logger(name, log_file=None, level=logging.INFO):
    """
    Set up a logger with the specified name and configuration.

    Args:
        name: Logger name
        log_file: Optional log file path
        level: Logging level

    Returns:
        Configured logger
    """
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler if log_file is provided
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def create_directory(path):
    """
    Create a directory if it doesn't exist.

    Args:
        path: Directory path
    """
    if not os.path.exists(path):
        os.makedirs(path)
        logger.info(f"Created directory: {path}")
    else:
        logger.info(f"Directory already exists: {path}")


def get_timestamp():
    """
    Get current timestamp as a formatted string.

    Returns:
        Timestamp string
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_config(config, filepath):
    """
    Save configuration to a file.

    Args:
        config: Configuration dictionary
        filepath: Path to save the configuration
    """
    import json

    with open(filepath, "w") as f:
        json.dump(config, f, indent=4)
    logger.info(f"Configuration saved to {filepath}")


def load_config(filepath):
    """
    Load configuration from a file.

    Args:
        filepath: Path to the configuration file

    Returns:
        Configuration dictionary
    """
    import json

    with open(filepath, "r") as f:
        config = json.load(f)
    logger.info(f"Configuration loaded from {filepath}")
    return config


if __name__ == "__main__":
    logger.info("Utilities module loaded")
