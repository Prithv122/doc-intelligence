"""HTTP API. `build_app` is the factory for `uvicorn docintel.api:build_app --factory`."""

from .app import build_app, create_app

__all__ = ["build_app", "create_app"]
