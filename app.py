"""ASGI entry point for hosting the API and built web application together."""

from pathlib import Path

from agentic_rag.api import app

root = Path(__file__).resolve().parent

web = root / "frontend" / "dist"
if web.is_dir():
    app.frontend("/", directory=web, fallback=None)
