"""Environment-backed application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {name} must be positive, got {value}.")
    return value


_IS_VERCEL = os.getenv("VERCEL") == "1" or bool(os.getenv("VERCEL_ENV"))
_DEFAULT_UPLOAD_DIR = "/tmp/titanic_uploads" if _IS_VERCEL else str(BASE_DIR / ".runtime_uploads")
_DEFAULT_MAX_UPLOAD_MB = 4 if _IS_VERCEL else 5


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    app_name: str = "Titanic Data Cleaning Studio"
    app_env: str = os.getenv("APP_ENV", "production")
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = _parse_int("PORT", 8000)
    max_upload_mb: int = _parse_int("MAX_UPLOAD_MB", _DEFAULT_MAX_UPLOAD_MB)
    session_ttl_seconds: int = _parse_int("SESSION_TTL_SECONDS", 3600)
    default_dataset_path: Path = Path(
        os.getenv("DEFAULT_DATASET_PATH", str(BASE_DIR / "Titanic-Dataset.csv"))
    )
    upload_dir: Path = Path(
        os.getenv("UPLOAD_DIR", _DEFAULT_UPLOAD_DIR)
    )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def get_settings() -> Settings:
    """Return a fresh Settings instance based on current environment."""
    return Settings()
