FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=8000 \
    LOG_LEVEL=INFO \
    MAX_UPLOAD_MB=5 \
    SESSION_TTL_SECONDS=3600 \
    DEFAULT_DATASET_PATH=/app/Titanic-Dataset.csv \
    UPLOAD_DIR=/tmp/titanic_uploads

WORKDIR /app

# Create non-root user and writable runtime directories
RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home appuser \
    && mkdir -p /tmp/titanic_uploads /tmp/matplotlib \
    && chown -R appuser:appgroup /app /tmp/titanic_uploads /tmp/matplotlib

# Install pinned Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Copy application code and bundled Titanic dataset
COPY --chown=appuser:appgroup app/ ./app/
COPY --chown=appuser:appgroup Titanic-Dataset.csv ./Titanic-Dataset.csv

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.getenv('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
