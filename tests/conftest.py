import threading

import pytest

from agentic_rag.sandbox_blob import Object, StorageConflict


class InMemoryObjects:
    """Shared origin with conditional create/replace, not a fallback for the application."""

    def __init__(self):
        self.items = {}
        self.revision = 0
        self.lock = threading.Lock()

    def read(self, key):
        with self.lock:
            return self.items.get(key)

    def put(self, key, data, previous):
        with self.lock:
            old = self.items.get(key)
            if (old.etag if old else None) != previous:
                raise StorageConflict()
            self.revision += 1
            self.items[key] = Object(data, str(self.revision))


@pytest.fixture
def shared_objects():
    return InMemoryObjects()


@pytest.fixture(autouse=True)
def isolate_model_credentials(monkeypatch):
    """Tests use their own fixture keys, never credentials from a developer's shell."""
    for provider in ("GEMINI", "GROQ", "OPENROUTER"):
        for suffix in ("", "2", "_2", "3", "_3"):
            monkeypatch.delenv(f"{provider}_API_KEY{suffix}", raising=False)
        monkeypatch.delenv(f"RAG_{provider}_KEY_SLOT", raising=False)
        monkeypatch.delenv(f"RAG_{provider}_FALLBACK_SLOTS", raising=False)
    monkeypatch.delenv("RAG_LLM_PROVIDER", raising=False)
