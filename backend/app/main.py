"""FastAPI application factory and entrypoint (separated Backend REST API)."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import datetime as dt
import platform
from typing import Any, AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.api.routes import router as api_v1_router
from app.db.snapshot import bootstrap_database, sqlite_dbpage_available
from app.rag.service import RagService
from app.rag.briefing import BriefingService
from app.rag.embedder import GeminiEmbedder
from app.search.repository import SearchRepository
from app.api.scheduler_auth import verify_google_oidc_token
from app.rag.briefing_summary import BriefingSummarizer
from app.ingestion.sync_service import SyncPlanStore
from app.ingestion.sync_notifier import NoticeStateStore, make_sender

logger = logging.getLogger(__name__)

_APP_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def configure_app_logging(level: int = logging.INFO) -> None:
    """Print `app.*` INFO logs (e.g. per-request RAG summaries) to stderr under uvicorn / Cloud Run.

    uvicorn only configures its own loggers, so without a handler `app.*` INFO records were dropped
    (only WARNING+ reached stderr via logging.lastResort). Idempotent; records still propagate to
    the root logger so pytest's caplog keeps working.
    """
    app_logger = logging.getLogger("app")
    if not any(getattr(h, "_tech_news_app_handler", False) for h in app_logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_APP_LOG_FORMAT))
        handler._tech_news_app_handler = True  # type: ignore[attr-defined]
        app_logger.addHandler(handler)
    if app_logger.level == logging.NOTSET or app_logger.level > level:
        app_logger.setLevel(level)


def create_app(
    settings: Settings | None = None,
    *,
    storage_client: Any | None = None,
    embedder: GeminiEmbedder | None = None,
    rag_service: RagService | None = None,
) -> FastAPI:
    """Build and configure the FastAPI REST API application."""
    cfg = settings or get_settings()
    configure_app_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        status = bootstrap_database(cfg, storage_client=storage_client)
        logger.info(
            "Database bootstrapped (action=%s, mode=%s, db=%s)",
            status.action,
            status.storage_mode,
            status.db_path,
        )
        # I5-4: whether snapshot uploads can skip the staging copy (probed on an in-memory connection).
        logger.info(
            "Python %s, SQLite %s, sqlite_dbpage=%s",
            platform.python_version(),
            sqlite3.sqlite_version,
            sqlite_dbpage_available(),
        )
        yield

    application = FastAPI(
        title="Tech News · X · Telegram Search & RAG API",
        description="Unified Korean/English search and hybrid RAG API for tech news, X(Twitter), and Telegram.",
        version="0.4.0",
        lifespan=lifespan,
    )

    resolved_embedder = embedder or GeminiEmbedder(settings=cfg)
    resolved_rag = rag_service or RagService(settings=cfg, embedder=resolved_embedder)

    application.state.settings = cfg
    application.state.storage_client = storage_client
    application.state.repository = SearchRepository(settings=cfg)
    application.state.embedder = resolved_embedder
    application.state.rag_service = resolved_rag
    application.state.sync_lock = asyncio.Lock()
    application.state.sync_plan_store = SyncPlanStore()
    # F4-1 scheduled sync: token verifier and clock, replaceable in tests.
    application.state.oidc_verifier = verify_google_oidc_token
    application.state.utcnow = lambda: dt.datetime.now(dt.timezone.utc)
    # F4-1 notices: the state file needs the snapshot bucket; no webhook means notices are only stored.
    application.state.notice_store = (
        NoticeStateStore(cfg, storage_client=storage_client) if cfg.is_cloud_run_snapshot_mode else None
    )
    application.state.notice_sender = make_sender(cfg.mattermost_webhook_url)

    # F1-3: the briefing reads the RAG vector cache. None for test doubles without one (the API says `unavailable`).
    retriever = getattr(resolved_rag, "retriever", None)
    vector_cache = getattr(retriever, "vector_cache", None)
    application.state.briefing_service = (
        BriefingService(vector_cache, retriever.db_path, cfg) if vector_cache is not None else None
    )
    application.state.briefing_summarizer = (
        BriefingSummarizer(cfg, retriever.db_path, client_provider=getattr(resolved_rag, "genai_client", None))
        if vector_cache is not None
        else None
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/", tags=["meta"])
    async def root() -> dict[str, str]:
        return {
            "service": "tech_news_search_api",
            "docs": "/docs",
            "health": "/api/v1/health",
        }

    application.include_router(api_v1_router)
    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    runtime_cfg = get_settings()
    uvicorn.run(
        "app.main:app",
        host=runtime_cfg.api_host,
        port=runtime_cfg.api_port,
        reload=False,
    )
