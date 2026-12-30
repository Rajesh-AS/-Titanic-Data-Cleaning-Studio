"""FastAPI web layer for the Titanic Data Cleaning application."""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.cleaning import (
    CABIN_STRATEGIES,
    NUMERIC_IMPUTE_STRATEGIES,
    DataValidationError,
    clean_titanic_dataset,
    dataframe_to_csv_bytes,
    load_csv_bytes,
    load_csv_path,
    validate_titanic_dataframe,
)
from app.config import Settings, get_settings
from app.logging_config import configure_logging

logger = logging.getLogger("titanic_cleaner.web")

APP_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"

_UUID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_SAFE_STEM_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")
_ALLOWED_MIME_TYPES = {
    "",
    "text/csv",
    "text/plain",
    "application/csv",
    "application/vnd.ms-excel",
    "application/octet-stream",
}


def _sanitize_stem(filename: str | None) -> str:
    """Derive a safe download filename stem from an uploaded filename."""
    if not filename:
        return "titanic"
    stem = Path(filename).stem
    cleaned = _SAFE_STEM_PATTERN.sub("_", stem).strip("_")
    return cleaned[:60] or "titanic"


def _cleanup_expired_uploads(upload_dir: Path, ttl_seconds: int) -> None:
    """Remove temporary uploaded CSV files older than ttl_seconds."""
    if not upload_dir.exists():
        return
    now = time.time()
    for path in upload_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix not in {".csv", ".meta"}:
            continue
        try:
            age = now - path.stat().st_mtime
            if age > ttl_seconds:
                path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Failed to clean up expired file: %s", path.name)


def _save_upload(upload_dir: Path, data: bytes, original_filename: str, ttl_seconds: int) -> str:
    """Persist validated CSV bytes under a random UUID and return its dataset_id."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_expired_uploads(upload_dir, ttl_seconds)
    dataset_id = uuid.uuid4().hex
    csv_path = upload_dir / f"{dataset_id}.csv"
    meta_path = upload_dir / f"{dataset_id}.meta"
    csv_path.write_bytes(data)
    meta_path.write_text(Path(original_filename).name[:120], encoding="utf-8")
    return dataset_id


def _resolve_dataset(
    dataset_id: str,
    settings: Settings,
) -> tuple[Path, str]:
    """Resolve a dataset_id safely to an on-disk CSV path and display name."""
    if dataset_id == "sample":
        if not settings.default_dataset_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Default Kaggle Titanic dataset is not available on the server.",
            )
        return settings.default_dataset_path, settings.default_dataset_path.name

    if not _UUID_PATTERN.match(dataset_id):
        raise HTTPException(status_code=400, detail="Invalid dataset identifier.")

    csv_path = (settings.upload_dir / f"{dataset_id}.csv").resolve()
    upload_root = settings.upload_dir.resolve()
    if upload_root not in csv_path.parents or not csv_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Uploaded dataset was not found or has expired. Please upload it again.",
        )

    meta_path = settings.upload_dir / f"{dataset_id}.meta"
    display_name = (
        meta_path.read_text(encoding="utf-8").strip()
        if meta_path.exists()
        else "uploaded.csv"
    )
    return csv_path, display_name


async def _read_upload_with_limit(upload_file: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file in chunks and reject payloads exceeding max_bytes."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 64 * 1024
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_mb = max_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds the maximum allowed size of {limit_mb:.1f} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_upload_metadata(upload_file: UploadFile) -> None:
    """Reject non-CSV filenames and obviously invalid MIME types."""
    filename = (upload_file.filename or "").strip()
    if not filename:
        raise DataValidationError("Please select a CSV file to upload.")
    if Path(filename).suffix.lower() != ".csv":
        raise DataValidationError(
            f"Unsupported file type '{Path(filename).suffix or 'unknown'}'. "
            "Only .csv files are accepted."
        )
    content_type = (upload_file.content_type or "").split(";")[0].strip().lower()
    if content_type not in _ALLOWED_MIME_TYPES:
        raise DataValidationError(
            f"Unsupported content type '{content_type}'. Please upload a valid CSV file."
        )


def _validate_options(strategy: str, cabin_strategy: str) -> tuple[str, str]:
    """Validate cleaning query/form options."""
    norm_strategy = strategy.strip().lower()
    norm_cabin = cabin_strategy.strip().lower()
    if norm_strategy not in NUMERIC_IMPUTE_STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid imputation strategy '{strategy}'. Expected 'median' or 'mean'.",
        )
    if norm_cabin not in CABIN_STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid cabin strategy '{cabin_strategy}'. Expected 'drop', 'fill_unknown', or 'keep'.",
        )
    return norm_strategy, norm_cabin


def _build_base_context(
    request: Request,
    settings: Settings,
    *,
    dataset_id: str = "sample",
    dataset_name: str = "Titanic-Dataset.csv",
    strategy: str = "median",
    cabin_strategy: str = "drop",
    drop_originals: bool = False,
    error_message: str | None = None,
    result: Any | None = None,
) -> dict[str, Any]:
    """Build Jinja2 template context shared across index renders."""
    return {
        "request": request,
        "app_name": settings.app_name,
        "version": __version__,
        "max_upload_mb": settings.max_upload_mb,
        "default_dataset_available": settings.default_dataset_path.exists(),
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "strategy": strategy,
        "cabin_strategy": cabin_strategy,
        "drop_originals": drop_originals,
        "error_message": error_message,
        "result": result,
    }


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Application factory creating a configured FastAPI instance."""
    settings = custom_settings or get_settings()
    configure_logging(settings.log_level)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        _cleanup_expired_uploads(settings.upload_dir, settings.session_ttl_seconds)
        logger.info(
            "Starting %s v%s (env=%s, max_upload_mb=%d, default_dataset=%s)",
            settings.app_name,
            __version__,
            settings.app_env,
            settings.max_upload_mb,
            settings.default_dataset_path.exists(),
        )
        yield
        logger.info("Shutting down %s", settings.app_name)

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "Deployment-grade web application for the Kaggle Titanic Survival Prediction "
            "data-cleaning workflow: summary stats, missing-value imputation, "
            "categorical encoding, age visualization, and cleaned CSV export."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def request_logging_and_headers(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.url.path != "/static/styles.css":
            logger.info(
                "%s %s -> %d (%.1f ms)",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
            )
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        if request.url.path.startswith("/api/") or request.url.path == "/health":
            return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})
        return templates.TemplateResponse(
            request,
            "error.html",
            {
                "app_name": settings.app_name,
                "version": __version__,
                "status_code": exc.status_code,
                "title": "Request Error",
                "message": str(exc.detail),
            },
            status_code=exc.status_code,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.warning("Request validation error on %s: %s", request.url.path, exc.errors())
        message = "Invalid request parameters. Please verify your inputs and try again."
        if request.url.path.startswith("/api/"):
            return JSONResponse(status_code=422, content={"error": message, "details": exc.errors()})
        return templates.TemplateResponse(
            request,
            "error.html",
            {
                "app_name": settings.app_name,
                "version": __version__,
                "status_code": 422,
                "title": "Invalid Parameters",
                "message": message,
            },
            status_code=422,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error while serving %s %s", request.method, request.url.path)
        message = "An unexpected server error occurred. Please try again later."
        if request.url.path.startswith("/api/") or request.url.path == "/health":
            return JSONResponse(status_code=500, content={"error": message})
        return templates.TemplateResponse(
            request,
            "error.html",
            {
                "app_name": settings.app_name,
                "version": __version__,
                "status_code": 500,
                "title": "Internal Server Error",
                "message": message,
            },
            status_code=500,
        )

    @app.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        """Service health endpoint for container orchestrators and load balancers."""
        return {
            "status": "ok",
            "version": __version__,
            "app_env": settings.app_env,
            "default_dataset_available": settings.default_dataset_path.exists(),
            "max_upload_mb": settings.max_upload_mb,
        }

    @app.get("/", response_class=HTMLResponse, tags=["ui"])
    def index(
        request: Request,
        dataset_id: str = Query(default="sample"),
        strategy: str = Query(default="median"),
        cabin_strategy: str = Query(default="drop"),
        drop_originals: bool = Query(default=False),
    ):
        """Render the complete Titanic data-cleaning workflow dashboard."""
        norm_strategy, norm_cabin = _validate_options(strategy, cabin_strategy)

        try:
            csv_path, display_name = _resolve_dataset(dataset_id, settings)
            df = load_csv_path(csv_path, max_bytes=settings.max_upload_bytes)
            result = clean_titanic_dataset(
                df,
                strategy=norm_strategy,
                cabin_strategy=norm_cabin,
                drop_original_categoricals=drop_originals,
            )
        except DataValidationError as exc:
            logger.warning("Dataset validation failed on /: %s", exc)
            ctx = _build_base_context(
                request,
                settings,
                dataset_id="sample",
                dataset_name="—",
                strategy=norm_strategy,
                cabin_strategy=norm_cabin,
                drop_originals=drop_originals,
                error_message=str(exc),
                result=None,
            )
            return templates.TemplateResponse(request, "index.html", ctx, status_code=400)
        except HTTPException as exc:
            if dataset_id == "sample" and exc.status_code == 503:
                ctx = _build_base_context(
                    request,
                    settings,
                    dataset_id="sample",
                    dataset_name="Not loaded",
                    strategy=norm_strategy,
                    cabin_strategy=norm_cabin,
                    drop_originals=drop_originals,
                    error_message=str(exc.detail),
                    result=None,
                )
                return templates.TemplateResponse(request, "index.html", ctx, status_code=503)
            raise

        ctx = _build_base_context(
            request,
            settings,
            dataset_id=dataset_id,
            dataset_name=display_name,
            strategy=norm_strategy,
            cabin_strategy=norm_cabin,
            drop_originals=drop_originals,
            result=result,
        )
        return templates.TemplateResponse(request, "index.html", ctx)

    @app.post("/process", response_class=HTMLResponse, tags=["ui"])
    async def process_dataset(
        request: Request,
        file: UploadFile | None = File(default=None),
        source: str = Form(default="sample"),
        dataset_id: str = Form(default="sample"),
        strategy: str = Form(default="median"),
        cabin_strategy: str = Form(default="drop"),
        drop_originals: str | None = Form(default=None),
    ):
        """Process either an uploaded CSV file, the sample dataset, or updated options."""
        norm_strategy, norm_cabin = _validate_options(strategy, cabin_strategy)
        drop_flag = drop_originals in {"true", "on", "1", "yes"}
        active_dataset_id = dataset_id or "sample"
        active_name = "Titanic-Dataset.csv"

        try:
            has_upload = file is not None and bool((file.filename or "").strip())
            if has_upload and file is not None:
                _validate_upload_metadata(file)
                raw_bytes = await _read_upload_with_limit(file, settings.max_upload_bytes)
                df = load_csv_bytes(raw_bytes, max_bytes=settings.max_upload_bytes)
                validate_titanic_dataframe(df)
                active_dataset_id = _save_upload(
                    settings.upload_dir,
                    raw_bytes,
                    file.filename or "uploaded.csv",
                    settings.session_ttl_seconds,
                )
                logger.info(
                    "Accepted uploaded CSV '%s' (%d bytes, %d rows) as id=%s",
                    file.filename,
                    len(raw_bytes),
                    len(df),
                    active_dataset_id,
                )
            elif source == "sample":
                active_dataset_id = "sample"
                _resolve_dataset(active_dataset_id, settings)
            else:
                _, active_name = _resolve_dataset(active_dataset_id, settings)
        except DataValidationError as exc:
            logger.warning("Upload validation error: %s", exc)
            ctx = _build_base_context(
                request,
                settings,
                dataset_id=active_dataset_id,
                dataset_name=active_name,
                strategy=norm_strategy,
                cabin_strategy=norm_cabin,
                drop_originals=drop_flag,
                error_message=str(exc),
                result=None,
            )
            return templates.TemplateResponse(request, "index.html", ctx, status_code=400)
        except HTTPException as exc:
            if exc.status_code == 413:
                ctx = _build_base_context(
                    request,
                    settings,
                    dataset_id=active_dataset_id,
                    dataset_name=active_name,
                    strategy=norm_strategy,
                    cabin_strategy=norm_cabin,
                    drop_originals=drop_flag,
                    error_message=str(exc.detail),
                    result=None,
                )
                return templates.TemplateResponse(request, "index.html", ctx, status_code=413)
            raise

        query = urlencode(
            {
                "dataset_id": active_dataset_id,
                "strategy": norm_strategy,
                "cabin_strategy": norm_cabin,
                "drop_originals": "true" if drop_flag else "false",
            }
        )
        return RedirectResponse(url=f"/?{query}", status_code=303)

    @app.get("/download", tags=["export"])
    def download_cleaned_csv(
        dataset_id: str = Query(default="sample"),
        strategy: str = Query(default="median"),
        cabin_strategy: str = Query(default="drop"),
        drop_originals: bool = Query(default=False),
    ):
        """Export and stream the cleaned dataset as a downloadable CSV file."""
        norm_strategy, norm_cabin = _validate_options(strategy, cabin_strategy)
        csv_path, display_name = _resolve_dataset(dataset_id, settings)

        try:
            df = load_csv_path(csv_path, max_bytes=settings.max_upload_bytes)
            result = clean_titanic_dataset(
                df,
                strategy=norm_strategy,
                cabin_strategy=norm_cabin,
                drop_original_categoricals=drop_originals,
            )
        except DataValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        csv_bytes = dataframe_to_csv_bytes(result.cleaned_df)
        download_name = f"{_sanitize_stem(display_name)}_cleaned.csv"
        logger.info(
            "Exported cleaned CSV '%s' (rows=%d, cols=%d, strategy=%s)",
            download_name,
            len(result.cleaned_df),
            len(result.cleaned_df.columns),
            norm_strategy,
        )
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
        )

    @app.get("/chart", tags=["export"])
    def download_age_chart(
        dataset_id: str = Query(default="sample"),
        strategy: str = Query(default="median"),
        cabin_strategy: str = Query(default="drop"),
        drop_originals: bool = Query(default=False),
    ):
        """Serve the Matplotlib/Seaborn age distribution PNG chart."""
        norm_strategy, norm_cabin = _validate_options(strategy, cabin_strategy)
        csv_path, _ = _resolve_dataset(dataset_id, settings)

        try:
            df = load_csv_path(csv_path, max_bytes=settings.max_upload_bytes)
            result = clean_titanic_dataset(
                df,
                strategy=norm_strategy,
                cabin_strategy=norm_cabin,
                drop_original_categoricals=drop_originals,
            )
        except DataValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return Response(
            content=result.chart_png_bytes,
            media_type="image/png",
            headers={"Content-Disposition": 'inline; filename="titanic_age_distribution.png"'},
        )

    return app


app = create_app()
