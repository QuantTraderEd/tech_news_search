"""FastAPI /api/v1 route definitions for health, search, detail, stats, and sync."""

from __future__ import annotations

import hmac
import json
import asyncio
import logging
import pathlib
import datetime as dt
from typing import Literal, Iterator, Annotated
from dataclasses import asdict

from fastapi import Body, Path, Query, Header, Depends, Request, APIRouter, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.db import retention
from app.config import Settings
from app.api.schemas import (
    SyncRequest,
    SyncResponse,
    ContentDetail,
    RagAskRequest,
    StatsResponse,
    HealthResponse,
    RagAskResponse,
    SearchResponse,
    BriefingResponse,
    RetentionRollRequest,
    ScheduledSyncRequest,
    RetentionRollResponse,
    ScheduledSyncResponse,
    BriefingSummaryRequest,
    BriefingSummaryResponse,
    SimilarContentsResponse,
    RagAskComparisonResponse,
    RagAskConversationResponse,
    RagAskConversationComparisonResponse,
)
from app.db.snapshot import SnapshotConflictError
from app.rag.compare import CompareInput
from app.rag.service import RagService, RagConversationAnswer, RagNotConfiguredError
from app.rag.similar import find_similar
from app.rag.briefing import MAX_LIMIT, DEFAULT_LIMIT, BriefingService, briefing_without_issues
from app.rag.followup import ConversationError, validate_conversation
from app.search.repository import SearchFilters, SearchRepository
from app.api.scheduler_auth import SchedulerAuthError, looks_like_jwt, authorize_scheduler_token
from app.rag.briefing_summary import SummaryResult, BriefingSummarizer
from app.ingestion.sync_service import SyncResult, SyncService, SyncPlanStore
from app.ingestion.sync_notifier import RunReport, finish_scheduled_run
from app.ingestion.scheduled_sync import classify, clean_job_name, resolve_window, render_log_line

logger = logging.getLogger(__name__)

# Integers outside SQLite's signed 64-bit INTEGER raise OverflowError when bound, so they are rejected with 422 here.
_SQLITE_INT_MIN = -(2**63)
_SQLITE_INT_MAX = 2**63 - 1
_MAX_PAGE_SIZE = 100
_MAX_PAGE = _SQLITE_INT_MAX // _MAX_PAGE_SIZE  # keeps OFFSET = (page - 1) * size inside SQLite INTEGER
# No ge=1: an in-range id that does not exist (0 and negatives included) stays a 404.
ContentId = Annotated[int, Path(ge=_SQLITE_INT_MIN, le=_SQLITE_INT_MAX)]

router = APIRouter(prefix="/api/v1", tags=["search"])


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_repository(request: Request) -> SearchRepository:
    return request.app.state.repository


def _get_rag_service(request: Request) -> RagService:
    return request.app.state.rag_service


def _release_db_handles(request: Request) -> None:
    """Drop caches and close long-lived DB handles around a snapshot reload (I5-8, SyncService hook).

    The RAG vector cache keeps a read-only watcher connection open; after os.replace() it would pin the old DB
    file's tmpfs memory until the next RAG query. Test doubles without release_db_handles fall back to
    invalidate_cache().
    """
    _get_repository(request).invalidate_cache()
    rag_service = _get_rag_service(request)
    release = getattr(rag_service, "release_db_handles", None)
    if callable(release):
        release()
    else:
        rag_service.invalidate_cache()


def verify_app_access(
    request: Request,
    x_access_token: str | None = Header(default=None, alias="X-Access-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce optional APP_ACCESS_TOKEN on read/write API endpoints when configured."""
    expected = _get_settings(request).app_access_token
    if not expected:
        return
    provided = x_access_token or _extract_bearer(authorization) or ""
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing access token.",
        )


def verify_sync_token(
    request: Request,
    x_sync_token: str | None = Header(default=None, alias="X-Sync-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce optional SYNC_API_TOKEN on POST /api/v1/sync when configured."""
    expected = _get_settings(request).sync_api_token
    if not expected:
        return
    provided = x_sync_token or _extract_bearer(authorization) or ""
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing sync token.",
        )


def verify_scheduled_sync_caller(
    request: Request,
    x_access_token: str | None = Header(default=None, alias="X-Access-Token"),
    x_sync_token: str | None = Header(default=None, alias="X-Sync-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> Literal["oidc", "token"]:
    """Accept the configured Cloud Scheduler account (OIDC) or, failing that, the same two tokens as /sync.

    A sync def on purpose: FastAPI runs it in the threadpool, and the real verifier fetches Google's certs.
    """
    settings = _get_settings(request)
    bearer = _extract_bearer(authorization)
    if settings.scheduled_sync_oidc_enabled and bearer and looks_like_jwt(bearer):
        try:
            authorize_scheduler_token(
                bearer,
                audience=settings.scheduled_sync_oidc_audience,
                service_account=settings.scheduled_sync_oidc_service_account,
                verifier=request.app.state.oidc_verifier,
            )
            return "oidc"
        except SchedulerAuthError as exc:
            logger.warning("Scheduled sync OIDC rejected: %s", exc)
    verify_app_access(request, x_access_token=x_access_token, authorization=authorization)
    verify_sync_token(request, x_sync_token=x_sync_token, authorization=authorization)
    return "token"


def _validate_iso_date(value: str | None, field_name: str) -> str | None:
    if value is None or not value.strip():
        return None
    cleaned = value.strip()
    try:
        dt.datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid {field_name} '{cleaned}'. Expected YYYY-MM-DD.",
        ) from exc
    return cleaned


def _parse_anchor(value: str | None) -> dt.date | None:
    """The optional ``date`` of the briefing endpoints (422 when malformed)."""
    cleaned = _validate_iso_date(value, "date")
    # strptime also takes unpadded values such as 2026-12-3, which date.fromisoformat() rejects.
    return dt.datetime.strptime(cleaned, "%Y-%m-%d").date() if cleaned else None


@router.get("/health", response_model=HealthResponse)
async def get_health(repo: SearchRepository = Depends(_get_repository)) -> HealthResponse:
    """Return service status, 3-source counts, and last sync timestamp."""
    payload = await run_in_threadpool(repo.get_health)
    return HealthResponse(**payload)


@router.get(
    "/search",
    response_model=SearchResponse,
    dependencies=[Depends(verify_app_access)],
)
async def search_contents(
    q: str = Query(default="", description="Search keywords (Korean/English)"),
    source_type: str = Query(default="all", description="all | news | twitter | telegram (comma-separated)"),
    media: str = Query(default="all", description="News media filter: all | zdnet,thelec,etnews"),
    twitter_user: str = Query(default="all", description="Twitter handle filter (comma-separated, @ optional)"),
    telegram_channel: str = Query(
        default="all", description="Telegram channel filter (comma-separated, @ optional)"
    ),
    category: str = Query(default="all", description="News section category filter (comma-separated)"),
    date_from: str | None = Query(default=None, description="Start published_date (YYYY-MM-DD)"),
    date_to: str | None = Query(default=None, description="End published_date (YYYY-MM-DD)"),
    has_summary: bool = Query(default=False, description="Only items with AI summary"),
    has_images: bool = Query(
        default=False, description="Only X posts with attached images (other source types are not narrowed)"
    ),
    expand_synonyms: bool = Query(default=True, description="Enable Korean/English synonym expansion"),
    sort: Literal["relevance", "latest", "oldest", "views", "forwards"] | None = Query(
        default=None,
        description="Sort order: relevance | latest | oldest | views | forwards (views/forwards apply to Telegram-only scope)",
    ),
    page: int = Query(default=1, ge=1, le=_MAX_PAGE),
    size: int = Query(default=20, ge=1, le=_MAX_PAGE_SIZE),
    repo: SearchRepository = Depends(_get_repository),
) -> SearchResponse:
    """Search across News, X(Twitter), and Telegram with 2-tier source filters and facet counts."""
    valid_from = _validate_iso_date(date_from, "date_from")
    valid_to = _validate_iso_date(date_to, "date_to")
    if valid_from and valid_to and valid_from > valid_to:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"date_from ({valid_from}) must be <= date_to ({valid_to}).",
        )

    filters = SearchFilters(
        q=q,
        source_type=source_type,
        media=media,
        twitter_user=twitter_user,
        telegram_channel=telegram_channel,
        category=category,
        date_from=valid_from,
        date_to=valid_to,
        has_summary=has_summary,
        has_images=has_images,
        expand_synonyms=expand_synonyms,
        sort=sort,
        page=page,
        size=size,
    )
    result = await run_in_threadpool(repo.search, filters)
    return SearchResponse(**result)


@router.get(
    "/contents/{content_id}",
    response_model=ContentDetail,
    dependencies=[Depends(verify_app_access)],
)
async def get_content_detail(
    content_id: ContentId,
    repo: SearchRepository = Depends(_get_repository),
) -> ContentDetail:
    """Fetch full normalized content detail for a News, X, or Telegram item."""
    item = await run_in_threadpool(repo.get_content_by_id, content_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Content {content_id} not found.",
        )
    return ContentDetail(**item)


@router.get(
    "/contents/{content_id}/similar",
    response_model=SimilarContentsResponse,
    dependencies=[Depends(verify_app_access)],
)
async def get_similar_contents(
    content_id: ContentId,
    request: Request,
    limit: int = Query(6, ge=1, le=10),
    cross_source: bool = Query(True),
    settings: Settings = Depends(_get_settings),
) -> SimilarContentsResponse:
    """F2-1: related posts from other sources by stored-embedding cosine (never calls the embedding API).

    ``disabled`` (SIMILAR_CONTENTS_ENABLED=false) and ``unavailable`` during a sync answer without touching the
    shared RAG vector cache: while sync_lock is held the DB keeps changing, so every lookup would reload the index.
    """
    if not settings.similar_contents_enabled:
        return SimilarContentsResponse(content_id=content_id, status="disabled")
    if request.app.state.sync_lock.locked():
        return SimilarContentsResponse(content_id=content_id, status="unavailable")
    retriever = getattr(_get_rag_service(request), "retriever", None)
    cache = getattr(retriever, "vector_cache", None)
    if cache is None:  # test doubles without a retriever
        return SimilarContentsResponse(content_id=content_id, status="unavailable")
    result = await run_in_threadpool(
        find_similar,
        cache,
        retriever.db_path,
        settings,
        content_id,
        limit=limit,
        cross_source=cross_source,
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Content {content_id} not found.",
        )
    return SimilarContentsResponse(
        content_id=result.content_id,
        status=result.status,
        items=[asdict(item) for item in result.items],
    )


@router.get(
    "/briefing",
    response_model=BriefingResponse,
    dependencies=[Depends(verify_app_access)],
)
async def get_briefing(
    request: Request,
    period: Literal["daily", "weekly"] = Query("daily", description="daily (2 calendar days) | weekly (7)"),
    date: str | None = Query(default=None, description="Last day of the window (YYYY-MM-DD, default: latest)"),
    limit: int = Query(DEFAULT_LIMIT, ge=1, le=MAX_LIMIT),
    settings: Settings = Depends(_get_settings),
) -> BriefingResponse:
    """F1-3: issues that several sources covered in the period, from stored embeddings (never calls Gemini).

    Like the similar-posts endpoint, ``disabled`` and ``unavailable`` during a sync do not touch the vector cache.
    """
    anchor = _parse_anchor(date)
    service: BriefingService | None = request.app.state.briefing_service
    if not settings.briefing_enabled:
        briefing = briefing_without_issues("disabled", period, anchor)
    elif service is None or request.app.state.sync_lock.locked():
        briefing = briefing_without_issues("unavailable", period, anchor)
    else:
        briefing = await run_in_threadpool(service.get, period, anchor, limit)
    return BriefingResponse(**asdict(briefing), summary_enabled=settings.briefing_summary_enabled)


def _summarize_issue(
    service: BriefingService, summarizer: BriefingSummarizer, period: str, anchor: dt.date | None, key: str
) -> SummaryResult:
    # One lookup answers both questions: a second one could see another index and call a valid key stale.
    briefing = service.get(period, anchor, MAX_LIMIT)
    if briefing.status == "unavailable":
        return SummaryResult(key, "unavailable")
    issue = briefing.find_issue(key)
    return summarizer.summarize(issue) if issue is not None else SummaryResult(key, "stale")


@router.post(
    "/briefing/summary",
    response_model=BriefingSummaryResponse,
    dependencies=[Depends(verify_app_access)],
)
async def summarize_briefing_issue(
    payload: BriefingSummaryRequest,
    request: Request,
    settings: Settings = Depends(_get_settings),
) -> BriefingSummaryResponse:
    """F1-3: Gemini summary of one issue of the current briefing (at most one generation, cached by issue key)."""
    anchor = _parse_anchor(payload.date)
    service: BriefingService | None = request.app.state.briefing_service
    summarizer: BriefingSummarizer | None = request.app.state.briefing_summarizer
    if not (settings.briefing_enabled and settings.briefing_summary_enabled):
        result = SummaryResult(payload.key, "disabled")
    elif service is None or summarizer is None or request.app.state.sync_lock.locked():
        result = SummaryResult(payload.key, "unavailable")
    else:
        result = await run_in_threadpool(_summarize_issue, service, summarizer, payload.period, anchor, payload.key)
    return BriefingSummaryResponse(
        key=result.key,
        status=result.status,
        **(asdict(result.summary) if result.summary is not None else {}),
        model=result.model,
        cached=result.cached,
        elapsed_ms=result.elapsed_ms,
    )


@router.get(
    "/stats",
    response_model=StatsResponse,
    dependencies=[Depends(verify_app_access)],
)
async def get_stats(repo: SearchRepository = Depends(_get_repository)) -> StatsResponse:
    """Return dynamic filter metadata: totals, news media, Twitter handles, Telegram channels, categories."""
    stats = await run_in_threadpool(repo.get_stats)
    return StatsResponse(**stats)


@router.post(
    "/rag/ask",
    response_model=RagAskResponse,
    dependencies=[Depends(verify_app_access)],
)
async def ask_rag(
    payload: RagAskRequest,
    rag_service: RagService = Depends(_get_rag_service),
    settings: Settings = Depends(_get_settings),
):
    """Run hybrid RAG synthesis returning grounded analysis + DB-verified texts & real URLs.

    F1-1: with `conversation` (and RAG_FOLLOWUP_ENABLED) the request is a turn of a multi-turn conversation. The
    conversation is validated here, before any stream is opened, so SSE requests also get HTTP 422 on bad input.
    Without it the service is called exactly as before (no `conversation=` keyword).

    F1-2: `compare` is passed on the same way. The service decides whether the feature is on, so the response model
    follows the answer (does it carry a `comparison` echo?), not the request.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="question must not be empty.",
        )

    valid_from = _validate_iso_date(payload.date_from, "date_from")
    valid_to = _validate_iso_date(payload.date_to, "date_to")
    if valid_from and valid_to and valid_from > valid_to:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"date_from ({valid_from}) must be <= date_to ({valid_to}).",
        )

    filters = SearchFilters(
        source_type=payload.source_type,
        media=payload.media,
        twitter_user=payload.twitter_user,
        telegram_channel=payload.telegram_channel,
        category=payload.category,
        date_from=valid_from,
        date_to=valid_to,
        has_summary=payload.has_summary,
    )

    conversation_kwargs: dict[str, object] = {}
    # The service decides whether follow-ups are on (it is the one that answers them): one source of truth.
    followup_settings = getattr(rag_service, "settings", settings)
    if payload.conversation is not None and followup_settings.rag_followup_enabled:
        try:
            conversation_kwargs["conversation"] = validate_conversation(
                payload.conversation, max_turns=followup_settings.rag_followup_max_turns
            )
        except ConversationError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    compare_kwargs: dict[str, object] = {"compare": CompareInput()} if payload.compare is not None else {}

    if payload.stream:
        def _sse_iter() -> Iterator[str]:
            try:
                for event_name, data in rag_service.ask_stream(
                    question,
                    filters=filters,
                    top_k=payload.top_k,
                    **conversation_kwargs,
                    **compare_kwargs,
                ):
                    encoded = json.dumps(data, ensure_ascii=False)
                    yield f"event: {event_name}\ndata: {encoded}\n\n"
            except RagNotConfiguredError as exc:
                err_json = json.dumps({"detail": str(exc)}, ensure_ascii=False)
                yield f"event: error\ndata: {err_json}\n\n"
            except Exception as exc:
                err_json = json.dumps({"detail": f"RAG 생성 오류: {exc}"}, ensure_ascii=False)
                yield f"event: error\ndata: {err_json}\n\n"

        return StreamingResponse(
            _sse_iter(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        answer = await run_in_threadpool(
            rag_service.ask,
            question,
            filters=filters,
            top_k=payload.top_k,
            **conversation_kwargs,
            **compare_kwargs,
        )
    except RagNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"RAG 응답 생성 중 오류가 발생했습니다: {exc}",
        ) from exc

    # Explicit responses so answers without a conversation or comparison echo keep the exact RagAskResponse bytes (no
    # null keys).
    compared = getattr(answer, "comparison", None) is not None
    if isinstance(answer, RagConversationAnswer):
        conversation_model = RagAskConversationComparisonResponse if compared else RagAskConversationResponse
        return JSONResponse(conversation_model(**answer.to_dict()).model_dump(mode="json"))
    if compared:
        return JSONResponse(RagAskComparisonResponse(**answer.to_dict()).model_dump(mode="json"))
    return RagAskResponse(**answer.to_dict())


def _to_sync_response(result: SyncResult) -> SyncResponse:
    return SyncResponse(
        sync_source=result.sync_source,
        date_range=result.date_range,
        content_scope=result.content_scope,
        scanned_files=result.scanned_files,
        skipped_files=result.skipped_files,
        processed_files=result.processed_files,
        inserted_count=result.inserted_count,
        updated_count=result.updated_count,
        upserted_count=result.upserted_count,
        unchanged_count=result.unchanged_count,
        skipped_records=result.skipped_records,
        embedded_count=result.embedded_count,
        by_source_type=result.by_source_type,
        snapshot_action=result.snapshot_action,
        snapshot_generation=result.snapshot_generation,
        snapshot_reload=result.snapshot_reload,
        elapsed_ms=result.elapsed_ms,
        errors=result.errors,
        dry_run=result.dry_run,
        pending_files=result.pending_files,
        new_files=result.new_files,
        changed_files=result.changed_files,
        forced_files=result.forced_files,
        pending_by_source_type=result.pending_by_source_type,
        pending_embeds=result.pending_embeds,
        plan_id=result.plan_id,
        next_cursor=result.next_cursor,
        has_more_files=result.has_more_files,
        remaining_files=result.remaining_files,
        has_more_embeds=result.has_more_embeds,
        remaining_embeds=result.remaining_embeds,
        has_more=result.has_more,
        retry_after_sec=result.retry_after_sec,
        finalized=result.finalized,
        chunk_embedded_count=result.chunk_embedded_count,
        remaining_chunk_docs=result.remaining_chunk_docs,
        skipped_retention=result.skipped_retention,
        retention_floor=result.retention_floor,
    )


@router.post(
    "/sync",
    response_model=SyncResponse,
    dependencies=[Depends(verify_app_access), Depends(verify_sync_token)],
)
async def trigger_sync(
    payload: SyncRequest,
    request: Request,
) -> SyncResponse:
    """Trigger incremental sync from local directories or GCS (with optional embedding & snapshot upload).

    With ``dry_run=true`` only file metadata is compared against synced_files (read-only preview).
    It still takes sync_lock: during a running sync synced_files (or the whole snapshot DB) changes
    underneath, so a preview would be meaningless; previews finish in seconds anyway.
    """
    sync_lock: asyncio.Lock = request.app.state.sync_lock
    if sync_lock.locked():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another sync operation is already in progress.",
        )

    settings = _get_settings(request)
    storage_client = getattr(request.app.state, "storage_client", None)
    embedder = getattr(request.app.state, "embedder", None)
    plan_store = getattr(request.app.state, "sync_plan_store", None)

    async with sync_lock:
        service = SyncService(
            settings=settings,
            storage_client=storage_client,
            embedder=embedder,
            plan_store=plan_store,
            release_db_handles=lambda: _release_db_handles(request),
        )
        try:
            if payload.source == "gcs":
                result = await run_in_threadpool(
                    service.sync_gcs,
                    date_from=payload.date_from,
                    date_to=payload.date_to,
                    scope=payload.scope,
                    force=payload.force,
                    upload_snapshot=payload.upload_snapshot,
                    embed=payload.embed,
                    max_embed=payload.max_embed,
                    dry_run=payload.dry_run,
                    max_files=payload.max_files,
                    cursor=payload.cursor,
                    plan_id=payload.plan_id,
                    time_budget_sec=payload.time_budget_sec,
                    finalize=payload.finalize,
                )
            else:
                result = await run_in_threadpool(
                    service.sync_local,
                    date_from=payload.date_from,
                    date_to=payload.date_to,
                    scope=payload.scope,
                    force=payload.force,
                    upload_snapshot=payload.upload_snapshot,
                    embed=payload.embed,
                    max_embed=payload.max_embed,
                    dry_run=payload.dry_run,
                    max_files=payload.max_files,
                    cursor=payload.cursor,
                    plan_id=payload.plan_id,
                    time_budget_sec=payload.time_budget_sec,
                    finalize=payload.finalize,
                )
        except SnapshotConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "동기화 도중 GCS 스냅샷이 다른 곳(로컬 업로드 또는 다른 인스턴스)에서 갱신되어 "
                    f"스냅샷 업로드를 중단했습니다 (기준 generation {exc.expected_generation}, {exc.gcs_uri}). "
                    "최신 스냅샷은 그대로 보존되었습니다. "
                    "다시 동기화하면 최신 스냅샷을 먼저 내려받은 뒤 이어서 처리합니다."
                ),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        finally:
            # File fingerprints / PRAGMA data_version already catch the writes; this just drops the
            # stats and vector caches immediately. A dry run never writes, so keep both caches.
            if not payload.dry_run:
                _get_repository(request).invalidate_cache()
                _get_rag_service(request).invalidate_cache()

    return _to_sync_response(result)


_SCHEDULED_SYNC_LOG_LEVELS = {
    "ok": logging.INFO,
    "preview": logging.INFO,
    "partial": logging.WARNING,
    "busy": logging.WARNING,
    "conflict": logging.WARNING,
    "error": logging.ERROR,
    "failed": logging.ERROR,
}


def db_files_state(db_path: pathlib.Path) -> tuple[tuple[int, int, int] | None, ...] | None:
    """(inode, size, mtime) of the DB file and its ``-wal`` (None = no such file); None when a stat fails otherwise.

    ``-shm`` is left out because readers change it too.
    """

    def one(path: pathlib.Path) -> tuple[int, int, int] | None:
        try:
            st = path.stat()
        except FileNotFoundError:
            return None
        return st.st_ino, st.st_size, st.st_mtime_ns

    try:
        return one(db_path), one(db_path.with_name(f"{db_path.name}-wal"))
    except OSError:
        return None


def mark_changes_not_uploaded(
    plan_store: SyncPlanStore, db_path: pathlib.Path, before: tuple[tuple[int, int, int] | None, ...] | None
) -> None:
    """After a run that ended with an unexpected error, make the next run upload what this one wrote to the DB.

    SyncService uploads only when a run processed or embedded something. When everything but the upload succeeded, the
    retry finds nothing to do, skips the upload, and reports ``ok`` although the new rows exist only on this instance.
    An unfinalized session makes the next finalize upload. ``chunk_embedded_count`` is the one counter that does so
    without inflating the sync_history row.

    Side effects while the mark exists: the next run does not reload a newer snapshot first (if there is one, that run
    ends in a 409 and the one after it recovers), and /retention/roll refuses to run. So a run that left the DB files
    as they were (``before``, from db_files_state) gets no mark; a state that could not be read counts as a change.
    """
    if before is not None and before == db_files_state(db_path):
        return
    marker = SyncResult(sync_source="gcs", date_range="", content_scope="all", chunk_embedded_count=1)
    plan_store.record_unfinalized(str(db_path.resolve()), marker)  # same key as SyncService


@router.post("/sync/scheduled", response_model=ScheduledSyncResponse)
async def trigger_scheduled_sync(
    request: Request,
    payload: ScheduledSyncRequest | None = Body(default=None),
    caller: Literal["oidc", "token"] = Depends(verify_scheduled_sync_caller),
    job_name: str | None = Header(default=None, alias="X-CloudScheduler-JobName"),
) -> ScheduledSyncResponse:
    """Unattended GCS sync for Cloud Scheduler (F4-1): recent folders, embeddings, and snapshot upload in one call.

    The dates come from the server clock (Korean date) because a scheduler body is a fixed string. A finished run
    is always 200, even with ``status=error``: the scheduler retries any other status. Each run logs one line.
    Failures, leftover work, recoveries, and gaps become Mattermost notices; they never change the HTTP status.
    """
    options = payload or ScheduledSyncRequest()
    started_at = request.app.state.utcnow()
    window = resolve_window(started_at, options.lookback_days)
    job = clean_job_name(job_name)

    def log_run(run_status: str, result: SyncResult | None = None, notify: str = "off") -> None:
        line = render_log_line(status=run_status, caller=caller, window=window, result=result, notify=notify, job=job)
        logger.log(_SCHEDULED_SYNC_LOG_LEVELS[run_status], "%s", line)

    async def send_notices(
        run_status: Literal["ok", "partial", "error"],
        reasons: tuple[str, ...],
        *,
        result: SyncResult | None = None,
        failure: str | None = None,
    ) -> Literal["sent", "stored", "none", "failed", "off"]:
        """Record the run and deliver its notices. Call with sync_lock held: the state file has no other guard."""
        store, send = request.app.state.notice_store, request.app.state.notice_sender
        if options.dry_run or not options.notify or (store is None and send is None):
            return "off"
        report = RunReport(
            started_at=started_at,
            status=run_status,
            reasons=reasons,
            date_range=f"{window[0]}..{window[1]}",
            result=result,
            failure=failure,
            job=job,
        )
        return await run_in_threadpool(
            finish_scheduled_run,
            store,
            report,
            send=send,
            max_gap_hours=options.max_gap_hours,
            now=request.app.state.utcnow(),
        )

    sync_lock: asyncio.Lock = request.app.state.sync_lock
    if sync_lock.locked():
        log_run("busy")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another sync operation is already in progress.",
        )

    settings = _get_settings(request)
    async with sync_lock:
        service = SyncService(
            settings=settings,
            storage_client=request.app.state.storage_client,
            embedder=request.app.state.embedder,
            plan_store=request.app.state.sync_plan_store,
            release_db_handles=lambda: _release_db_handles(request),
        )
        db_files_before = db_files_state(settings.db_path)
        try:
            result = await run_in_threadpool(
                service.sync_gcs,
                date_from=window[0],
                date_to=window[1],
                scope=options.scope,
                embed=options.embed,
                max_embed=options.max_embed,
                time_budget_sec=options.time_budget_sec,
                dry_run=options.dry_run,
                finalize=True,
            )
        except SnapshotConflictError as exc:
            log_run("conflict")
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "동기화 도중 GCS 스냅샷이 다른 곳에서 갱신되어 스냅샷 업로드를 중단했습니다 "
                    f"(기준 generation {exc.expected_generation}, {exc.gcs_uri}). "
                    "다시 실행하면 최신 스냅샷을 먼저 내려받은 뒤 이어서 처리합니다."
                ),
            ) from exc
        except ValueError as exc:
            failure = f"{type(exc).__name__}: {exc}"
            log_run("failed", notify=await send_notices("error", ("errors",), failure=failure))
            # A 422 leaves no traceback, so log the cause (one line: the text can repeat request input).
            logger.error("Scheduled sync rejected: %s", " ".join(failure.split()))
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            if not options.dry_run:
                mark_changes_not_uploaded(request.app.state.sync_plan_store, settings.db_path, db_files_before)
            failure = f"{type(exc).__name__}: {exc}"
            log_run("failed", notify=await send_notices("error", ("errors",), failure=failure))
            raise
        finally:
            # Same as trigger_sync: a dry run never writes, so it keeps the stats and vector caches.
            if not options.dry_run:
                _get_repository(request).invalidate_cache()
                _get_rag_service(request).invalidate_cache()

        if options.dry_run:
            run_status, reasons, notify = "preview", (), "off"
        else:
            verdict = classify(result)
            run_status, reasons = verdict.status, verdict.reasons
            notify = await send_notices(run_status, reasons, result=result)

    log_run(run_status, result, notify)
    return ScheduledSyncResponse(
        status=run_status,
        reasons=list(reasons),
        date_from=window[0],
        date_to=window[1],
        caller=caller,
        notify=notify,
        sync=_to_sync_response(result),
    )


@router.post(
    "/retention/roll",
    response_model=RetentionRollResponse,
    dependencies=[Depends(verify_app_access), Depends(verify_sync_token)],
)
async def roll_retention(payload: RetentionRollRequest, request: Request) -> RetentionRollResponse:
    """Retention roll (I5-6): archive the months before the floor, verify, then delete them from the snapshot DB.

    ``dry_run`` defaults to true (a delete API). Execution needs the preview's ``expected_floor`` and
    ``expected_rows`` (422 without them, 409 ``plan_changed`` when the plan differs). It shares sync_lock with
    /sync; a preview takes it too, like the sync preview.
    """
    if not payload.dry_run and (payload.expected_floor is None or payload.expected_rows is None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="dry_run=false 에는 미리보기의 expected_floor·expected_rows 가 필요합니다.",
        )
    sync_lock: asyncio.Lock = request.app.state.sync_lock
    if sync_lock.locked():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another sync operation is already in progress.",
        )
    settings = _get_settings(request)
    storage_client = getattr(request.app.state, "storage_client", None)
    plan_store = getattr(request.app.state, "sync_plan_store", None)
    committed = False

    def on_commit() -> None:
        nonlocal committed
        committed = True

    req = retention.RollRequest(
        dry_run=payload.dry_run,
        floor=payload.floor,
        expected_floor=payload.expected_floor,
        expected_rows=payload.expected_rows,
        max_months=payload.max_months,
        time_budget_sec=payload.time_budget_sec,
        force_snapshot_upload=payload.force_snapshot_upload,
    )
    async with sync_lock:
        try:
            body = await run_in_threadpool(
                retention.run_roll_request,
                settings,
                storage_client,
                req,
                plan_store=plan_store,
                release_db_handles=lambda: _release_db_handles(request),
                on_commit=on_commit,
            )
        except (retention.RetentionDisabledError, retention.RetentionUnavailableError) as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except retention.RetentionPlanChangedError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": "plan_changed", "message": str(exc), "expected": exc.expected, "actual": exc.actual},
            ) from exc
        except (retention.RetentionBusyError, retention.RetentionConflictError) as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except SnapshotConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "롤링 도중 GCS 스냅샷이 다른 곳에서 갱신되어 스냅샷 업로드를 중단했습니다 "
                    f"(기준 generation {exc.expected_generation}). 지운 글은 모두 검증된 보관 객체에 있습니다. "
                    "다음 요청이 최신 스냅샷을 다시 받으며, 다시 롤링하면 남은 달을 처리합니다."
                ),
            ) from exc
        except retention.RetentionMonthError as exc:
            failure = exc.report.stopped_exception
            if retention.is_storage_error(failure):
                code = status.HTTP_502_BAD_GATEWAY
            elif retention.is_content_failure(failure):
                code = status.HTTP_409_CONFLICT
            else:
                code = status.HTTP_500_INTERNAL_SERVER_ERROR
            raise HTTPException(status_code=code, detail={"message": str(exc), "stopped": exc.report.stopped}) from exc
        except ValueError as exc:  # floor rules, missing preview values
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
        except Exception as exc:
            if retention.is_storage_error(exc) and not committed:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"GCS 오류로 롤링을 하지 못했습니다 (지운 것 없음): {type(exc).__name__}: {exc}",
                ) from exc
            raise
        finally:
            # Only a committed change invalidates the caches; a preview never does.
            if committed:
                _get_repository(request).invalidate_cache()
                _get_rag_service(request).invalidate_cache()
                if plan_store is not None:
                    plan_store.invalidate_db(str(settings.db_path.resolve()))
    return RetentionRollResponse(**body)
