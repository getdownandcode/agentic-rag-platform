"""ASGI entry point for hosting the API and built web application together."""

from pathlib import Path

from agentic_rag.api import app

root = Path(__file__).resolve().parent

if not app.state.settings.demo_data_dir.is_absolute():
    app.state.settings = app.state.settings.model_copy(
        update={"demo_data_dir": (root / app.state.settings.demo_data_dir).resolve()}
    )

web = root / "frontend" / "dist"
if web.is_dir():
    app.frontend("/", directory=web, fallback=None)
