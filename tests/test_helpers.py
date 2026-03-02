"""
Test suite for utility functions.
"""

import pytest
import os
import tempfile
from src.utils.helpers import (
    setup_logger,
    create_directory,
    get_timestamp,
    save_config,
    load_config,
)


def test_setup_logger():
    """Test logger setup."""
    logger = setup_logger("test_logger")
    assert logger is not None
    assert logger.name == "test_logger"


def test_create_directory():
    """Test directory creation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_dir = os.path.join(tmpdir, "test_directory")
        create_directory(test_dir)
        assert os.path.exists(test_dir)


def test_get_timestamp():
    """Test timestamp generation."""
    timestamp = get_timestamp()
    assert timestamp is not None
    assert len(timestamp) > 0
    assert "_" in timestamp


def test_save_and_load_config():
    """Test configuration save and load."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = os.path.join(tmpdir, "test_config.json")
        test_config = {"key1": "value1", "key2": 123}

        # Save config
        save_config(test_config, config_path)
        assert os.path.exists(config_path)

        # Load config
        loaded_config = load_config(config_path)
        assert loaded_config == test_config
