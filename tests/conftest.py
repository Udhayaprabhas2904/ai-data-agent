import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import get_settings  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    """Every test writes to a throwaway storage folder."""
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    get_settings.cache_clear()
    get_settings().ensure_dirs()
    from memory.store import session_store
    session_store._sessions.clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def sample_csv_bytes():
    return (ROOT / "data" / "sample_sales.csv").read_bytes()
