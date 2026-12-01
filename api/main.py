"""FastAPI app implementing docs/api.md.

Run locally:  uvicorn api.main:app --port 8000 --no-access-log
Configure with VEIL_MODEL_PATH and VEIL_DB_PATH (defaults are relative to the repo root).

Privacy: review text is never logged. The access log below records method,
path (no query string), status and duration. Validation errors are returned
without the offending input values, so a rejected 20,000-character review is
not echoed back or written anywhere.
"""

import hmac
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api import db
from api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictBatchRequest,
    PredictBatchResponse,
    PredictResult,
    VersionResponse,
)
from veil.preprocess import TOKENIZER_VERSION
from veil.scoring import MODEL_FORMAT, LinearModel

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "champion" / "model.json"
DEFAULT_DB_PATH = REPO_ROOT / "data" / "feedback.db"
CHROME_EXTENSION_ORIGIN_REGEX = r"^chrome-extension://[a-p]{32}$"

logger = logging.getLogger("veil.api")


def _configure_logging() -> None:
    # uvicorn only configures its own loggers; give ours a handler so access lines
    # reach stdout in the container. propagate stays on so pytest's caplog sees them.
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _resolve_path(explicit: Path | None, env_var: str, default: Path) -> Path:
    if explicit is not None:
        return Path(explicit)
    value = os.environ.get(env_var)
    return Path(value) if value else default


class AccessLogMiddleware:
    """Logs `METHOD path status duration` per HTTP request. Never reads the body."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()
        status_code = 500  # reported if the app raises before sending a response

        async def send_with_status(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_with_status)
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            logger.info("%s %s %d %.1fms", scope["method"], scope["path"], status_code, duration_ms)


async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """422 with field locations and messages only; FastAPI's default echoes `input`."""
    errors = exc.errors() if isinstance(exc, RequestValidationError) else []
    detail = [
        {"loc": list(err.get("loc", ())), "msg": str(err.get("msg", "")), "type": str(err.get("type", ""))}
        for err in errors
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


def _model(request: Request) -> LinearModel:
    model: LinearModel = request.app.state.model
    return model


def _db_path(request: Request) -> Path:
    path: Path = request.app.state.db_path
    return path


def create_app(model_path: Path | None = None, db_path: Path | None = None) -> FastAPI:
    """Build the app. Paths default to $VEIL_MODEL_PATH / $VEIL_DB_PATH, then repo defaults."""
    resolved_model_path = _resolve_path(model_path, "VEIL_MODEL_PATH", DEFAULT_MODEL_PATH)
    resolved_db_path = _resolve_path(db_path, "VEIL_DB_PATH", DEFAULT_DB_PATH)
    _configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Fail fast: a missing or wrong-format model stops startup instead of 500s later.
        model = LinearModel.load(resolved_model_path)
        db.init_db(resolved_db_path)
        app.state.model = model
        app.state.db_path = resolved_db_path
        logger.info(
            "loaded model %s (%d features, threshold %.4f)",
            model.model_version,
            model.n_features,
            model.threshold,
        )
        yield

    app = FastAPI(title="Veil API", version="0.1.0", lifespan=lifespan)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=CHROME_EXTENSION_ORIGIN_REGEX,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
    )
    # Added last, so it is the outermost middleware and also times CORS preflights.
    app.add_middleware(AccessLogMiddleware)

    @app.get("/health")
    def health() -> HealthResponse:
        return HealthResponse()

    @app.get("/version")
    def version(request: Request) -> VersionResponse:
        model = _model(request)
        return VersionResponse(
            model_version=model.model_version,
            format=MODEL_FORMAT,
            tokenizer=TOKENIZER_VERSION,
            n_features=model.n_features,
            threshold=model.threshold,
        )

    # Plain `def` endpoints: scoring and sqlite are blocking, so FastAPI runs them in
    # its threadpool instead of on the event loop.
    @app.post("/predict_batch")
    def predict_batch(payload: PredictBatchRequest, request: Request) -> PredictBatchResponse:
        model = _model(request)
        results: list[PredictResult] = []
        for review in payload.reviews:
            score = model.score(review.text)
            results.append(
                PredictResult(
                    id=review.id,
                    spoiler_probability=score.probability,
                    is_spoiler=score.probability >= model.threshold,
                    top_phrases=score.top_phrases,
                )
            )
        return PredictBatchResponse(
            model_version=model.model_version, threshold=model.threshold, results=results
        )

    @app.post("/feedback", status_code=201)
    def feedback(payload: FeedbackRequest, request: Request) -> FeedbackResponse:
        row_id = db.insert_feedback(
            _db_path(request),
            text=payload.text,
            predicted_probability=payload.predicted_probability,
            user_label=payload.user_label,
            model_version=payload.model_version,
            source=payload.source,
        )
        return FeedbackResponse(id=row_id)

    @app.get("/feedback/export")
    def feedback_export(request: Request, since_id: int = 0) -> JSONResponse:
        """Owner-only export for the retraining job. Disabled (404) unless VEIL_EXPORT_TOKEN is set."""
        token = os.environ.get("VEIL_EXPORT_TOKEN", "")
        if not token:
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        supplied = request.headers.get("authorization", "")
        if not hmac.compare_digest(supplied.encode(), f"Bearer {token}".encode()):
            return JSONResponse(status_code=401, content={"detail": "unauthorized"})
        rows = [r for r in db.export_feedback(_db_path(request)) if r["id"] > since_id]
        return JSONResponse(content={"rows": rows, "count": len(rows)})

    return app


app = create_app()
