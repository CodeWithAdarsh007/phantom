"""Shared fixtures. Tests never touch the real data/ directory: PHANTOM_DATA_DIR points at a temp dir."""
import os
import sys
import tempfile
from pathlib import Path

# This module can be imported twice (as pytest's conftest and as tests.conftest from test files):
# create the temp data dir only once so every import agrees on it.
if not os.environ.get("_PHANTOM_TEST_DATA_DIR"):
    os.environ["_PHANTOM_TEST_DATA_DIR"] = tempfile.mkdtemp(prefix="phantom-test-")
_TMP = os.environ["_PHANTOM_TEST_DATA_DIR"]
os.environ["PHANTOM_DATA_DIR"] = _TMP
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return Path(_TMP)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def models_present() -> bool:
    return (ROOT / "models" / "falcon" / "falcon.pt").is_file()


def bench_present(sid: str = "S03_three_speakers") -> bool:
    return (ROOT / "data" / "benchmarks" / sid / "scenario.json").is_file()
