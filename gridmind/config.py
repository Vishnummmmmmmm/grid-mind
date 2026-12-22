"""Runtime settings, read from environment variables prefixed GRIDMIND_ (or a .env file)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GRIDMIND_", env_file=".env", extra="ignore")

    env: str = "development"                       # "production" turns on the strict checks below
    database_url: str = f"sqlite:///{(ROOT / 'gridmind.db').as_posix()}"  # postgresql+psycopg://... in production
    operator_key: SecretStr = SecretStr("")        # may ingest data and trigger dispatch
    viewer_key: SecretStr = SecretStr("")          # read-only, used by the dashboard
    controller: str = "milp"                       # "milp" or "ppo"
    max_staleness_minutes: int = 90                # older telemetry puts a home in safe mode
    docs: bool = True
    contact_email: str = ""                        # shown on the privacy page, required in production

    @model_validator(mode="after")
    def strict_in_production(self):
        if self.controller not in ("milp", "ppo"):
            raise ValueError("GRIDMIND_CONTROLLER must be milp or ppo")
        if self.env == "production":
            keys = [self.operator_key.get_secret_value(), self.viewer_key.get_secret_value()]
            if any(len(k) < 24 for k in keys) or keys[0] == keys[1]:
                raise ValueError("production needs two different API keys of at least 24 characters")
            if "@" not in self.contact_email:
                raise ValueError("production needs GRIDMIND_CONTACT_EMAIL so people can ask about their data")
            if self.database_url.startswith("sqlite"):
                raise ValueError("production needs PostgreSQL, not SQLite")
        return self


@lru_cache
def settings() -> Settings:
    return Settings()
