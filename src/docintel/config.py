"""Settings, read from the environment or `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DOCINTEL_", extra="ignore")

    # No default on purpose: a service that starts with a known signing key is an open door.
    jwt_secret_key: str = Field(min_length=32)
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30

    index_dir: Path = Path("index")
    users_path: Path = Path("data/users.json")
    results_dir: Path = Path("results")
    audit_log: Path = Path("logs/audit.jsonl")

    metrics_token: str | None = None
    """When set, `/metrics` needs it as a bearer token."""
    metrics_anonymous: bool = False
    """Without a token, `/metrics` is refused unless this allows anyone to read it."""

    proxy_secret: str | None = None
    """Shared with the web app. A request carrying it may name the browser's address, which
    the login and registration limits then use."""

    query_in_flight_per_user: int = Field(default=2, ge=1)
    answer_concurrency: int = Field(default=2, ge=1)
    """Written answers in progress at once. Further questions get passages only."""

    answer_provider: str = "none"
    """`none` returns the passages without a written answer; `ollama` writes one locally."""
    answer_model: str = "qwen2.5:7b-instruct-q4_K_M"


@lru_cache
def get_settings() -> Settings:
    return Settings()
