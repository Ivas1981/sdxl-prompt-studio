"""Shared test setup.

Keeps loguru sinks away from the real logs/app.log: app.py adds a file sink
at import time, and without this every test run wrote its fake-client
failures (e.g. model "m") into the project log, indistinguishable from real
application errors.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def _isolated_loguru_sink(tmp_path):
    from loguru import logger

    logger.remove()
    logger.add(tmp_path / "test.log", level="INFO")
    yield
    logger.remove()
