import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    """Every test gets its own empty database, never the real notes.db."""
    path = tmp_path / "notes.db"
    monkeypatch.setenv("NOTES_DB", str(path))
    # Login off for normal tests, even if a developer's .env configures Supabase
    # (empty values win over .env because the loader never overrides).
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "")
    return path


@pytest.fixture
def client(db_path):
    with TestClient(app) as c:  # `with` runs startup: loads the model and opens the database
        yield c
