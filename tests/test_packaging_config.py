"""Packaging, container build, Compose, and PDF parser parity tests."""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

from agentic_rag import parsers
from agentic_rag.config import Settings
from agentic_rag.workspace_store import StoredChunkInput

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_repo_file(relative_path: str) -> str:
    return (REPO_ROOT / relative_path).read_text(encoding="utf-8")


def test_dockerfile_installs_poppler_optional_ingest_storage_healthcheck_and_nonroot() -> None:
    dockerfile = _read_repo_file("Dockerfile")

    assert "poppler-utils" in dockerfile
    assert "rm -rf /var/lib/apt/lists/*" in dockerfile
    assert re.search(r"^ARG\s+INSTALL_INGEST=false\b", dockerfile, re.MULTILINE)
    # Both uv sync steps (dependency pre-install and project install) must honor INSTALL_INGEST.
    assert dockerfile.count('"$INSTALL_INGEST" = "true"') == 2
    assert "--extra ingest" in dockerfile
    assert "RAG_STORAGE_DIR=/app/data/storage" in dockerfile
    assert re.search(r"--uid\s+10001\s+rag\b", dockerfile)
    assert "mkdir -p /app/data/storage" in dockerfile
    assert "chown -R rag:rag /app/data/storage" in dockerfile
    assert 'VOLUME ["/app/data/storage"]' in dockerfile
    assert dockerfile.index("chown -R rag:rag /app/data/storage") < dockerfile.index(
        'VOLUME ["/app/data/storage"]'
    )
    assert "HEALTHCHECK " in dockerfile
    assert "urllib.request.urlopen" in dockerfile
    assert "http://127.0.0.1:8000/health" in dockerfile
    assert re.search(r"^USER\s+10001\b", dockerfile, re.MULTILINE)


def test_dockerignore_excludes_runtime_data_and_secrets_without_breaking_build() -> None:
    entries = {
        line.strip()
        for line in _read_repo_file(".dockerignore").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    for required_excluded in (
        "data/storage",
        "data/storage/",
        "*.db",
        "**/*.db",
        "*.db-wal",
        "**/*.db-wal",
        "*.db-shm",
        "**/*.db-shm",
        "*.log",
        "**/*.log",
        ".env*",
    ):
        assert required_excluded in entries

    for required_included in (
        "app.py",
        "src",
        "src/",
        "data",
        "data/",
        "frontend",
        "frontend/src",
        "frontend/package.json",
        "frontend/package-lock.json",
    ):
        assert required_included not in entries


def test_compose_yaml_defines_standalone_app_alongside_postgres_and_qdrant() -> None:
    data = yaml.safe_load(_read_repo_file("compose.yaml"))
    assert isinstance(data, dict)

    services = data["services"]
    assert {"app", "postgres", "qdrant"} <= set(services)

    volumes = data["volumes"]
    assert {"app-data", "postgres-data", "qdrant-data"} <= set(volumes)

    app = services["app"]
    assert app["build"]["context"] == "."
    assert app["build"]["args"]["INSTALL_INGEST"] == "${INSTALL_INGEST:-false}"
    assert app["ports"] == ["127.0.0.1:8000:8000"]
    assert app["volumes"] == ["app-data:/app/data/storage"]
    assert "depends_on" not in app

    env = app["environment"]
    assert env["RAG_STORAGE_DIR"] == "/app/data/storage"
    for key in (
        "RAG_PDF_PARSER",
        "RAG_ALLOW_EXTRACTIVE_FALLBACK",
        "RAG_AUTH_ENABLED",
        "RAG_ALLOW_REGISTRATION",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        assert key in env
        assert ":?" not in str(env[key])


def test_pdf_parser_order_prefers_pdftotext_then_pypdf_then_docling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    sample_chunk = StoredChunkInput(id="c1", text="Sample text", page=1, location_label="Page 1")

    def fake_pdftotext(*args, **kwargs):
        calls.append("pdftotext")
        return []

    def fake_pypdf(*args, **kwargs):
        calls.append("pypdf")
        return [sample_chunk]

    def fake_docling(*args, **kwargs):
        calls.append("docling")
        return [sample_chunk]

    monkeypatch.setattr(parsers, "_parse_pdf_pdftotext", fake_pdftotext)
    monkeypatch.setattr(parsers, "_parse_pdf_pypdf", fake_pypdf)
    monkeypatch.setattr(parsers, "_parse_pdf_docling", fake_docling)

    chunks = parsers._parse_pdf(
        pdf_path,
        workspace_id="ws",
        document_id="doc",
        filename="sample.pdf",
        pdf_parser="auto",
    )
    assert chunks == [sample_chunk]
    assert calls == ["pdftotext", "pypdf"]


def test_docs_match_docker_and_pdf_parser_capabilities() -> None:
    readme = _read_repo_file("README.md")
    deployment = _read_repo_file("docs/deployment.md")
    env_example = _read_repo_file(".env.example")

    assert "docker compose up --build app" in readme
    assert "INSTALL_INGEST=true" in readme
    assert "pdftotext" in readme
    assert "pypdf" in readme
    assert "/app/data/storage" in readme
    assert "--proxy-headers" in readme

    assert "docker compose up --build app" in deployment
    assert "poppler-utils" in deployment
    assert "INSTALL_INGEST=true" in deployment
    assert "/app/data/storage" in deployment
    assert "/health" in deployment

    assert "RAG_STORAGE_DIR" in env_example
    assert "INSTALL_INGEST" in env_example


def test_packaging_yaml_parser_is_a_direct_dev_dependency() -> None:
    project = tomllib.loads(_read_repo_file("pyproject.toml"))
    assert any(dep.lower().startswith("pyyaml") for dep in project["dependency-groups"]["dev"])


def test_compose_loads_optional_runtime_env_without_baking_secrets() -> None:
    app = yaml.safe_load(_read_repo_file("compose.yaml"))["services"]["app"]
    assert app["env_file"] == [{"path": ".env", "required": False}]
    env = app["environment"]
    for provider in ("GEMINI", "GROQ"):
        for suffix in ("KEY_SLOT", "FALLBACK_SLOTS", "MODEL", "BASE_URL"):
            key = f"RAG_{provider}_{suffix}"
            assert env[key].startswith("${" + key + ":-")
    for key in (
        "RAG_LLM_PROVIDER",
        "RAG_LLM_TIMEOUT_SECONDS",
        "RAG_CHAT_TIMEOUT_SECONDS",
        "RAG_OPENROUTER_MODEL",
        "RAG_OPENROUTER_BASE_URL",
    ):
        assert env[key].startswith("${" + key + ":-")


@pytest.mark.parametrize("provider", ["GEMINI", "GROQ"])
@pytest.mark.parametrize("slot", [2, 3])
@pytest.mark.parametrize("canonical", [None, "", "canonical-sentinel"])
def test_compose_numbered_credentials_coalesce_aliases(
    provider, slot, canonical, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = yaml.safe_load(_read_repo_file("compose.yaml"))["services"]["app"]["environment"]
    key = f"{provider}_API_KEY_{slot}"
    alias = f"{provider}_API_KEY{slot}"
    expression = env[key]
    assert expression == "${" + key + ":-${" + alias + ":-}}"
    # These documented Compose substitutions share POSIX shell :- semantics.
    # Evaluate only the known, asserted expression with fictional sentinel values.
    variables = {alias: "alternate-sentinel"}
    if canonical is not None:
        variables[key] = canonical
    value = subprocess.check_output(
        ["/bin/sh", "-c", 'printf %s "' + expression + '"'], env=variables, text=True
    )
    assert value == (canonical or "alternate-sentinel")

    monkeypatch.setenv(key, value)
    monkeypatch.setenv(f"RAG_{provider}_KEY_SLOT", str(slot))
    settings = Settings(_env_file=None)
    assert settings.selected_provider_key(provider.lower()) == (canonical or "alternate-sentinel")
