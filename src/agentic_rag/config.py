"""Application configuration using RAG_-prefixed environment variables.

Gemini, Groq, and OpenRouter API secrets are intentionally read from
GEMINI_API_KEY, GROQ_API_KEY, and OPENROUTER_API_KEY without the RAG_ prefix.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

RetrievalMode = Literal["demo", "dense", "hybrid"]
LLMProviderName = Literal["gemini", "groq", "openrouter", "auto", "none"]
OrchestratorName = Literal["plain", "langgraph"]
PdfParserMode = Literal["auto", "pdftotext", "docling"]

_SQL_TABLE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?$")


def validate_sql_table_name(table_name: str) -> str:
    """Validate an unquoted SQL table or schema.table identifier."""
    candidate = table_name.strip()
    if not _SQL_TABLE_RE.fullmatch(candidate):
        raise ValueError("financials_table must be a valid SQL identifier or schema.table name")
    return candidate


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Core retrieval settings (contract shared with agentic_rag.retrieval)
    qdrant_url: str | None = None
    qdrant_path: Path | None = None
    qdrant_api_key: str | None = Field(default=None, repr=False)
    qdrant_collection: str = "annual_reports"
    retrieval_mode: RetrievalMode = "demo"
    rerank: bool = False
    demo_data_dir: Path = Path("data/public")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "BAAI/bge-reranker-base"

    # Local workspace library & ingestion settings
    sample_data_dir: Path = Path("data/evaluation/harbordesk_pack/files")
    uploads_enabled: bool | None = None
    storage_dir: Path = Path("data/storage")
    workspace_db_path: Path | None = None
    default_workspace_id: str = "default"
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, gt=0)
    pdf_parser: PdfParserMode = "auto"

    # Hosted ephemeral sandbox settings
    sandbox_mode: bool | None = None
    sandbox_secret: str | None = Field(default=None, repr=False)
    sandbox_blob_token: str | None = Field(
        default=None, validation_alias="BLOB_READ_WRITE_TOKEN", repr=False
    )
    sandbox_chats_per_day: int = Field(default=10, ge=1, le=1000)
    sandbox_uploads_per_day: int = Field(default=8, ge=1, le=1000)
    sandbox_model_attempts_per_day: int = Field(default=35, ge=1, le=3000)
    sandbox_ttl_seconds: int = Field(default=900, ge=60, le=86400)
    sandbox_max_docs: int = Field(default=6, ge=1, le=50)
    sandbox_max_upload_bytes: int = Field(default=4 * 1024 * 1024, gt=0)
    sandbox_uploads_per_window: int = Field(default=10, ge=1, le=200)
    sandbox_chats_per_window: int = Field(default=60, ge=1, le=500)

    # Permanent account authentication & workspace ownership settings (default off)
    auth_enabled: bool = False
    allow_registration: bool = True
    auth_session_ttl_seconds: int = Field(default=7 * 86400, ge=300, le=30 * 86400)
    auth_login_rate_per_window: int = Field(default=20, ge=1, le=500)
    auth_register_rate_per_window: int = Field(default=10, ge=1, le=200)

    # LLM provider settings (API secrets do NOT use RAG_ prefix)
    llm_provider: LLMProviderName = "auto"
    allow_extractive_fallback: bool = False
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias="GEMINI_API_KEY",
        repr=False,
        exclude=True,
    )
    gemini_api_key_2: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY_2", "GEMINI_API_KEY2"),
        repr=False,
        exclude=True,
    )
    gemini_api_key_3: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY_3", "GEMINI_API_KEY3"),
        repr=False,
        exclude=True,
    )
    gemini_key_slot: int = Field(default=1, ge=1, le=3)
    gemini_fallback_slots: Annotated[tuple[Literal[1, 2, 3], ...], NoDecode] = ()
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    groq_api_key: str | None = Field(
        default=None,
        validation_alias="GROQ_API_KEY",
        repr=False,
        exclude=True,
    )
    groq_api_key_2: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GROQ_API_KEY_2", "GROQ_API_KEY2"),
        repr=False,
        exclude=True,
    )
    groq_api_key_3: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GROQ_API_KEY_3", "GROQ_API_KEY3"),
        repr=False,
        exclude=True,
    )
    groq_key_slot: int = Field(default=1, ge=1, le=3)
    groq_fallback_slots: Annotated[tuple[Literal[1, 2, 3], ...], NoDecode] = ()
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    openrouter_api_key: str | None = Field(
        default=None,
        validation_alias="OPENROUTER_API_KEY",
        repr=False,
        exclude=True,
    )
    openrouter_model: str = "openrouter/free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    chat_timeout_seconds: float = Field(default=90.0, gt=0.0, le=240.0)

    # Financial store settings
    database_url: str | None = Field(default=None, repr=False)
    financials_table: str = "financials"
    history_database_url: str | None = Field(default=None, repr=False)

    # Bounded agent / orchestration settings
    orchestrator: OrchestratorName = "plain"
    max_steps: int = Field(default=4, ge=1, le=10)
    max_tool_calls: int = Field(default=6, ge=1, le=15)
    max_search_limit: int = Field(default=5, ge=1, le=20)

    # HTTP / CORS settings
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    @field_validator(
        "qdrant_url",
        "qdrant_api_key",
        "sandbox_secret",
        "sandbox_blob_token",
        "gemini_api_key",
        "gemini_api_key_2",
        "gemini_api_key_3",
        "groq_api_key",
        "groq_api_key_2",
        "groq_api_key_3",
        "openrouter_api_key",
        "database_url",
        "history_database_url",
        mode="before",
    )
    @classmethod
    def _empty_to_none(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("retrieval_mode", "llm_provider", "orchestrator", "pdf_parser", mode="before")
    @classmethod
    def _lowercase_enum(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("qdrant_path", "workspace_db_path", mode="before")
    @classmethod
    def _empty_path_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("gemini_fallback_slots", "groq_fallback_slots", mode="before")
    @classmethod
    def _parse_fallback_slots(cls, value: Any) -> Any:
        if isinstance(value, str):
            if not value.strip():
                return ()
            slots = [part.strip() for part in value.split(",")]
            if any(slot not in {"1", "2", "3"} for slot in slots):
                raise ValueError("Fallback slots must be a comma-separated sequence of 1, 2, 3")
            return tuple(int(slot) for slot in slots)
        return value

    @field_validator("gemini_fallback_slots", "groq_fallback_slots")
    @classmethod
    def _distinct_fallback_slots(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if len(set(value)) != len(value):
            raise ValueError("Fallback slots must be distinct")
        return value

    def _provider_credentials(
        self, provider: str
    ) -> tuple[tuple[str | None, ...], int, tuple[int, ...]]:
        if provider == "gemini":
            return (
                (self.gemini_api_key, self.gemini_api_key_2, self.gemini_api_key_3),
                self.gemini_key_slot,
                self.gemini_fallback_slots,
            )
        if provider == "groq":
            return (
                (self.groq_api_key, self.groq_api_key_2, self.groq_api_key_3),
                self.groq_key_slot,
                self.groq_fallback_slots,
            )
        if provider == "openrouter":
            return (self.openrouter_api_key,), 1, ()
        return (None,), 1, ()

    def selected_provider_key(self, provider: str) -> str | None:
        """Return the explicitly selected credential, without trying any backups."""
        keys, selected, _ = self._provider_credentials(provider)
        return keys[selected - 1]

    def configured_provider_profiles(self, provider: str) -> list[tuple[int | None, str]]:
        """Only operator-approved independent account profiles, preserving their order."""
        keys, selected, additional = self._provider_credentials(provider)
        result: list[tuple[int | None, str]] = []
        seen_keys: set[str] = set()  # Also skip accidentally duplicated credentials.
        for slot in (selected, *additional):
            key = keys[slot - 1]
            if key and key not in seen_keys:
                result.append((None if provider == "openrouter" else slot, key))
                seen_keys.add(key)
        return result

    @property
    def effective_uploads_enabled(self) -> bool:
        """Keep local uploads enabled and serverless deployments on the sample by default."""
        if os.environ.get("VERCEL") == "1":
            return False  # Never expose the trusted-local, shared workspace API on Vercel.
        return self.uploads_enabled if self.uploads_enabled is not None else True

    @property
    def effective_sandbox_mode(self) -> bool:
        """Enable ephemeral per-visitor sandbox uploads on Vercel when persistent uploads are off."""
        if self.sandbox_mode is not None:
            return self.sandbox_mode
        return os.environ.get("VERCEL") == "1" and not self.effective_uploads_enabled

    @property
    def sandbox_storage_available(self) -> bool:
        return os.environ.get("VERCEL") != "1" or self.durable_sandbox_configured

    @property
    def durable_sandbox_configured(self) -> bool:
        return bool(self.sandbox_secret and self.sandbox_blob_token)

    @property
    def effective_storage_dir(self) -> Path:
        """Use writable /tmp storage on Vercel when storage_dir is still the default."""
        if os.environ.get("VERCEL") == "1" and self.storage_dir == Path("data/storage"):
            return Path("/tmp/agentic-rag-storage")
        return self.storage_dir

    @property
    def resolved_workspace_db_path(self) -> Path:
        """Return the SQLite workspace database path."""
        return (
            self.workspace_db_path
            if self.workspace_db_path is not None
            else self.effective_storage_dir / "platform.db"
        )

    @field_validator("gemini_base_url", "groq_base_url", "openrouter_base_url", mode="before")
    @classmethod
    def _strip_trailing_slash(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().rstrip("/")
        return value

    @field_validator("financials_table")
    @classmethod
    def _validate_financials_table(cls, value: str) -> str:
        return validate_sql_table_name(value)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from the environment."""
    return Settings()
