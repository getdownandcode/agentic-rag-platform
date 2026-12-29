"""Tests for agentic_rag.config."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agentic_rag.config import Settings, get_settings, validate_sql_table_name


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "RAG_QDRANT_URL",
        "RAG_QDRANT_API_KEY",
        "RAG_QDRANT_COLLECTION",
        "RAG_RETRIEVAL_MODE",
        "RAG_RERANK",
        "RAG_DEMO_DATA_DIR",
        "RAG_EMBEDDING_MODEL",
        "RAG_SPARSE_MODEL",
        "RAG_RERANK_MODEL",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "RAG_GEMINI_API_KEY",
        "RAG_GROQ_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)
    assert settings.qdrant_url is None
    assert settings.qdrant_api_key is None
    assert settings.qdrant_collection == "annual_reports"
    assert settings.retrieval_mode == "demo"
    assert settings.rerank is False
    assert settings.demo_data_dir == Path("data/public")
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.sparse_model == "Qdrant/bm25"
    assert settings.rerank_model == "BAAI/bge-reranker-base"
    assert settings.gemini_api_key is None
    assert settings.groq_api_key is None


def test_settings_reads_rag_prefix_and_unprefixed_provider_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_QDRANT_URL", "https://qdrant.example:6333")
    monkeypatch.setenv("RAG_QDRANT_API_KEY", "qdrant-secret")
    monkeypatch.setenv("RAG_QDRANT_COLLECTION", "northstar_filings")
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "HYBRID")
    monkeypatch.setenv("RAG_RERANK", "true")
    monkeypatch.setenv("RAG_DEMO_DATA_DIR", "/tmp/demo-dir")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "custom/embed")
    monkeypatch.setenv("RAG_SPARSE_MODEL", "custom/sparse")
    monkeypatch.setenv("RAG_RERANK_MODEL", "custom/rerank")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret")
    monkeypatch.setenv("RAG_GEMINI_API_KEY", "wrong-prefixed-gem")
    monkeypatch.setenv("RAG_GROQ_API_KEY", "wrong-prefixed-groq")

    settings = Settings(_env_file=None)
    assert settings.qdrant_url == "https://qdrant.example:6333"
    assert settings.qdrant_api_key == "qdrant-secret"
    assert settings.qdrant_collection == "northstar_filings"
    assert settings.retrieval_mode == "hybrid"
    assert settings.rerank is True
    assert settings.demo_data_dir == Path("/tmp/demo-dir")
    assert settings.embedding_model == "custom/embed"
    assert settings.sparse_model == "custom/sparse"
    assert settings.rerank_model == "custom/rerank"
    assert settings.gemini_api_key == "gem-secret"
    assert settings.groq_api_key == "groq-secret"
    assert "gem-secret" not in repr(settings)
    assert "groq-secret" not in repr(settings)
    assert "qdrant-secret" not in repr(settings)


def test_settings_ignores_prefixed_gemini_and_groq_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("RAG_GEMINI_API_KEY", "should-be-ignored")
    monkeypatch.setenv("RAG_GROQ_API_KEY", "should-be-ignored")

    settings = Settings(_env_file=None)
    assert settings.gemini_api_key is None
    assert settings.groq_api_key is None


def test_settings_rejects_invalid_retrieval_mode_and_sql_table() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_mode="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Settings(_env_file=None, financials_table="financials; DROP TABLE users;--")

    assert validate_sql_table_name("public.financials") == "public.financials"


def test_settings_converts_blank_secret_strings_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setenv("RAG_QDRANT_URL", "")
    settings = Settings(_env_file=None)
    assert settings.gemini_api_key is None
    assert settings.qdrant_url is None


def test_settings_populate_by_field_name_and_cache() -> None:
    s = Settings(_env_file=None, GEMINI_API_KEY="g", GROQ_API_KEY="q")
    assert s.gemini_api_key == "g"
    assert s.groq_api_key == "q"
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second


@pytest.mark.parametrize("provider", ["GEMINI", "GROQ"])
@pytest.mark.parametrize("slot", [2, 3])
@pytest.mark.parametrize("separator", ["", "_"])
def test_numbered_provider_key_aliases_and_serialization(
    monkeypatch: pytest.MonkeyPatch, provider: str, slot: int, separator: str
) -> None:
    primary = "fixture-primary-secret"
    alternate = "fixture-alternate-secret"
    monkeypatch.setenv(f"{provider}_API_KEY", primary)
    monkeypatch.setenv(f"{provider}_API_KEY{separator}{slot}", "  " + alternate + "  ")
    assert Settings(_env_file=None).selected_provider_key(provider.lower()) == primary
    monkeypatch.setenv(f"RAG_{provider}_KEY_SLOT", str(slot))
    selected = Settings(_env_file=None)
    assert selected.selected_provider_key(provider.lower()) == alternate
    for secret in (primary, alternate):
        assert secret not in repr(selected)
        assert secret not in selected.model_dump_json()


def test_explicit_key_profile_in_dotenv_has_no_implicit_rotation(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "RAG_GEMINI_KEY_SLOT=2\nGEMINI_API_KEY=fixture-first\n"
        "GEMINI_API_KEY2=fixture-second\nGROQ_API_KEY3=fixture-third\n"
        "RAG_GROQ_KEY_SLOT=2\n"
    )
    settings = Settings(_env_file=path)
    assert settings.selected_provider_key("gemini") == "fixture-second"
    assert settings.selected_provider_key("groq") is None


@pytest.mark.parametrize("field", ["gemini_key_slot", "groq_key_slot"])
@pytest.mark.parametrize("slot", [0, 4])
def test_rejects_out_of_range_key_slots(field: str, slot: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: slot})


@pytest.mark.parametrize("raw", ["0", "4", "1,1", "1,,2", "foo"])
def test_invalid_fallback_slot_list_rejected(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("RAG_GROQ_FALLBACK_SLOTS", raw)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
