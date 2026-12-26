"""ASGI entry point for uvicorn: `uvicorn src.api.app_entry:app --reload`."""

from src.api.main import create_app

app = create_app()
