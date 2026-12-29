"""FastAPI prediction service entrypoint for Find Merkato AI."""

from find_merkato_ai.api.main import app, create_app

__all__ = ["app", "create_app"]
