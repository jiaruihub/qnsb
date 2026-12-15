"""Reference outputs shared by the circuit and stationary sampler tests."""

import json
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def banditbench():
    """Independent banditbench 2.1.0 results. See reference/generate.py for provenance."""
    data = Path(__file__).parent / "reference" / "banditbench-2.1.0.json"
    return json.loads(data.read_text(encoding="utf-8"))
