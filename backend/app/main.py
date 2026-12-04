"""FastAPI application factory and entrypoint (separated Backend REST API)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
from typing import Any, AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_v1_router
from app.config import Settings, get_settings
from app.db.snapshot import bootstrap_database
from app.rag.embedder import GeminiEmbedder
from app.rag.service import RagService
from app.search.repository import SearchRepository

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    storage_client: Any | None = None,
    embedder: GeminiEmbedder | None = None,
    rag_service: RagService | None = None,
) -> FastAPI:
    """Build and configure the FastAPI REST API application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        status = bootstrap_database(cfg, storage_client=storage_client)
        logger.info(
            "Database bootstrapped (action=%s, mode=%s, db=%s)",
            status.action,
            status.storage_mode,
            status.db_path,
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
