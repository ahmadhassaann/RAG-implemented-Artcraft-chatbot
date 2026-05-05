"""
pytest configuration and fixtures.
"""

import os
import json
import pytest
import sys
import logging
from pathlib import Path

# Add parent directory to path so we can import config and utils
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import API_BASE_URL, RESULTS_DIR
from utils.artifact_writer import EvaluationArtifactWriter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


@pytest.fixture(scope="session")
def api_health_check():
    """Check if the API is running before tests start."""
    import requests
    from config import API_BASE_URL
    
    try:
        resp = requests.get(f"{API_BASE_URL}/", timeout=5)
        assert resp.status_code == 200
        return True
    except Exception as e:
        pytest.skip(f"API not available at {API_BASE_URL}: {e}")


@pytest.fixture(scope="session")
def test_data_dir():
    """Return path to test data directory."""
    return Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def results_dir():
    """Return the evaluation results directory."""
    return RESULTS_DIR


@pytest.fixture(scope="session")
def artifact_writer(results_dir):
    """Write per-test evaluation artifacts."""
    return EvaluationArtifactWriter(results_dir)


@pytest.fixture(scope="session")
def api_is_available():
    """Best-effort check that the live backend is reachable."""
    try:
        import requests

        response = requests.get(f"{API_BASE_URL}/", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


@pytest.fixture()
def temp_crm_db(tmp_path):
    """Temporary CRM database path for local memory tests."""
    return tmp_path / "wholesale_orders.sqlite3"


def pytest_configure(config):
    """pytest hook for configuration."""
    logging.info("Evaluation suite initializing...")


def pytest_collection_modifyitems(config, items):
    """Modify test collection."""
    if config.pluginmanager.hasplugin("timeout"):
        for item in items:
            item.add_marker(pytest.mark.timeout(60))
