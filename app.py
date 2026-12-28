"""ASGI entry point for hosting the API and built web application together."""

from pathlib import Path

from agentic_rag.api import app

root = Path(__file__).resolve().parent

cfg = app.state.settings
updates: dict[str, Path] = {}
if not cfg.demo_data_dir.is_absolute():
    updates["demo_data_dir"] = (root / cfg.demo_data_dir).resolve()
if not cfg.storage_dir.is_absolute():
    updates["storage_dir"] = (root / cfg.storage_dir).resolve()
if cfg.workspace_db_path is not None and not cfg.workspace_db_path.is_absolute():
    updates["workspace_db_path"] = (root / cfg.workspace_db_path).resolve()
if cfg.qdrant_path is not None and not cfg.qdrant_path.is_absolute():
    updates["qdrant_path"] = (root / cfg.qdrant_path).resolve()
if updates:
    app.state.settings = cfg.model_copy(update=updates)

web = root / "frontend" / "dist"
if web.is_dir():
    app.frontend("/", directory=web, fallback=None)
