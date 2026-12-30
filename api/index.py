"""Vercel Serverless Function entrypoint for FastAPI."""

from __future__ import annotations

import os
from pathlib import Path

# Vercel's deployment filesystem is read-only outside /tmp.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("UPLOAD_DIR", "/tmp/titanic_uploads")
Path("/tmp/matplotlib").mkdir(parents=True, exist_ok=True)
Path("/tmp/titanic_uploads").mkdir(parents=True, exist_ok=True)

from app.main import app  # noqa: E402, F401
