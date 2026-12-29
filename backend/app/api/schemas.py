"""Pydantic v2 request and response schemas for /api/v1 endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, BaseModel


class TotalsModel(BaseModel):
    all: int
    news: int
    twitter: int
    telegram: int
    embedded: int = 0


class HealthResponse(BaseModel):
    status: str = "ok"
    storage_mode: str
    totals: TotalsModel
    last_synced_at: str | None = None


class SearchFacets(BaseModel):
    all: int
    news: int
    twitter: int
    telegram: int


class SearchQueryEcho(BaseModel):
    q: str
    expanded_terms: list[str]
    source_type: str
    media: str
    twitter_user: str
    telegram_channel: str
    category: str
    date_from: str | None = None
    date_to: str | None = None
    has_summary: bool
    has_images: bool = False
    expand_synonyms: bool
    sort: Literal["relevance", "latest", "oldest", "views", "forwards"]


class SearchItem(BaseModel):
    id: int
    source_type: Literal["news", "twitter", "telegram"]
    source: str
    source_label: str
    source_group: str = ""
    categories: list[str] = Field(default_factory=list)
    author: str = ""
    published_date: str
    published_at: str
    title: str
    url: str
    snippet: str
    has_summary: bool
    summary: str | None = None
    image_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    total: int
    facets: SearchFacets
    page: int
    size: int
    total_pages: int
    query: SearchQueryEcho
    elapsed_ms: float
    items: list[SearchItem]


class ContentDetail(BaseModel):
    id: int
    canonical_url: str
    url: str
    external_id: str | None = None
    source_type: Literal["news", "twitter", "telegram"]
    source: str
    source_label: str
    source_group: str = ""
    categories: list[str] = Field(default_factory=list)
    author: str = ""
    published_date: str
    published_at: str
    title: str
    has_summary: bool
    summary: str | None = None
    clean_content: str
    original_text: str = ""
    image_urls: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    collected_ymd: str
    created_at: str
    updated_at: str


class SimilarContentItem(BaseModel):
    """One related post of GET /contents/{id}/similar (F2-1). ``score`` is the stored-embedding cosine (4 decimals)."""

    id: int
    source_type: Literal["news", "twitter", "telegram"]
    source: str
    source_label: str
    published_date: str
    published_at: str
    title: str
    url: str
    score: float


class SimilarContentsResponse(BaseModel):
    content_id: int
    status: Literal["ok", "too_short", "no_embedding", "unavailable", "disabled"]
    items: list[SimilarContentItem] = Field(default_factory=list)


class BriefingDocModel(BaseModel):
    """A representative post of an issue (F1-3). ``number`` is what the issue summary cites as ``[n]``."""

    number: int
    id: int
    source_type: Literal["news", "twitter", "telegram"]
    source: str
    source_label: str
    published_date: str
    published_at: str
    title: str
    url: str
    score: float


class BriefingIssueModel(BaseModel):
    key: str
    rank: int
    title: str
    source_count: int
    doc_count: int
    type_counts: dict[str, int]  # only the source types the issue has
    first_date: str
    last_date: str
    docs: list[BriefingDocModel]


class BriefingResponse(BaseModel):
    """GET /briefing (F1-3). Every status is HTTP 200; the dates are null when no window could be determined."""

    status: Literal["ok", "empty", "unavailable", "disabled"]
    period: Literal["daily", "weekly"]
    date: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    doc_count: int = 0
    eligible_count: int = 0
    truncated: bool = False
    summary_enabled: bool
    issues: list[BriefingIssueModel] = Field(default_factory=list)


class BriefingSummaryRequest(BaseModel):
    """POST /briefing/summary: an issue of the current briefing by ``key`` (documents are never named by the client)."""

    period: Literal["daily", "weekly"] = "daily"
    date: str | None = None
    key: str = Field(..., pattern=r"^[0-9a-f]{12}$")


class BriefingViewsModel(BaseModel):
    news: str | None = None
    twitter: str | None = None
    telegram: str | None = None


class BriefingSummaryResponse(BaseModel):
    """Every status is HTTP 200; the texts are null and ``cited`` is empty unless ``status`` is ``ok``."""

    key: str
    status: Literal["ok", "stale", "disabled", "unavailable", "failed"]
    title: str | None = None
    overview: str | None = None
    views: BriefingViewsModel = Field(default_factory=BriefingViewsModel)
    cited: list[int] = Field(default_factory=list)
    model: str | None = None
    cached: bool = False
    elapsed_ms: float = 0.0


class NewsSourceStat(BaseModel):
    source: str
    label: str
    count: int


class TwitterUserStat(BaseModel):
    source: str
    label: str
    group: str = ""
    count: int


class TelegramChannelStat(BaseModel):
    source: str
    label: str
    count: int


class CategoryStat(BaseModel):
    category: str
    count: int


class DateRangeModel(BaseModel):
    min_date: str | None = None
    max_date: str | None = None


class RetentionInfo(BaseModel):
    """Retention floor (I5-6): documents published before floor_date were rolled into monthly archives."""

    floor_date: str
    retention_months: int
    last_roll_at: str | None = None


class StatsResponse(BaseModel):
    totals: TotalsModel
    news_sources: list[NewsSourceStat]
    twitter_users: list[TwitterUserStat]
    telegram_channels: list[TelegramChannelStat]
    categories: list[CategoryStat]
    date_range: DateRangeModel
    last_synced_at: str | None = None
    # None: no floor yet (before the first roll) or RETENTION_ENABLED=false.
    retention: RetentionInfo | None = None


class SyncRequest(BaseModel):
    source: Literal["local", "gcs"] = "local"
    scope: str = "all"
    date_from: str | None = None
    date_to: str | None = None
    force: bool = False
    upload_snapshot: bool = True
    embed: bool = False
    max_embed: int | None = Field(default=None, ge=1, le=20000)
    # Preview only: list file metadata and compare with synced_files; no download/DB write/embed/upload.
    dry_run: bool = False
    # Client-driven paging options (I4-2 2·3단계). All optional so existing callers stay compatible.
    max_files: int | None = Field(default=None, ge=0, le=5000)
    cursor: str | None = None
    plan_id: str | None = None
    time_budget_sec: float | None = Field(default=None, ge=1.0, le=540.0)
    finalize: bool = True


class SyncResponse(BaseModel):
    sync_source: Literal["local", "gcs"]
    date_range: str
    content_scope: str
    scanned_files: int
    skipped_files: int
    processed_files: int
    inserted_count: int
    updated_count: int
    upserted_count: int
    unchanged_count: int
    skipped_records: int
    embedded_count: int = 0
    by_source_type: dict[str, int]
    snapshot_action: str | None = None
    snapshot_generation: int | None = None
    snapshot_reload: str | None = None
    elapsed_ms: float
    errors: list[str] = Field(default_factory=list)
    # File plan (scanned = skipped + pending, pending = new + changed + forced) and dry-run preview fields.
    dry_run: bool = False
    pending_files: int = 0
    new_files: int = 0
    changed_files: int = 0
    forced_files: int = 0
    pending_by_source_type: dict[str, int] = Field(default_factory=dict)
    pending_embeds: int = 0
    # Client-driven paging progress fields (I4-2 2·3단계).
    plan_id: str | None = None
    next_cursor: str | None = None
    has_more_files: bool = False
    remaining_files: int = 0
    has_more_embeds: bool = False
    remaining_embeds: int = 0
    has_more: bool = False
    retry_after_sec: float | None = None
    finalized: bool = False
    # I1-1 phase 2 chunk embeddings (non-zero only with RAG_CHUNK_EMBED_ON_SYNC=true and embed=true).
    chunk_embedded_count: int = 0
    remaining_chunk_docs: int = 0
    # I5-6: new documents published before the retention floor that were not inserted, and that floor (null = none).
    skipped_retention: int = 0
    retention_floor: str | None = None


class ScheduledSyncRequest(BaseModel):
    """Body of POST /api/v1/sync/scheduled (F4-1); the server picks the dates, so a fixed scheduler body works."""

    lookback_days: int = Field(default=3, ge=0, le=14)
    scope: str = "all"
    embed: bool = True
    max_embed: int = Field(default=1000, ge=1, le=20000)
    time_budget_sec: float = Field(default=420.0, ge=60.0, le=540.0)
    dry_run: bool = False
    notify: bool = True
    max_gap_hours: float = Field(default=12.0, ge=0.0, le=168.0)


class ScheduledSyncResponse(BaseModel):
    status: Literal["ok", "partial", "error", "preview"]
    reasons: list[str] = Field(default_factory=list)
    date_from: str
    date_to: str
    caller: Literal["oidc", "token"]
    notify: Literal["sent", "stored", "none", "failed", "off"]
    sync: SyncResponse


class RagConversationRef(BaseModel):
    """One entry of the conversation's reference table: citation number -> contents.id (client-held)."""

    ref_index: int = Field(..., ge=1, le=200)
    id: int = Field(..., ge=1, le=2**63 - 1)  # SQLite INTEGER range: larger ids would overflow the IN query


class RagConversationTurn(BaseModel):
    """A finished earlier turn as the client saw it. `answer` is untrusted text used only as context."""

    question: str = Field(..., min_length=1, max_length=500)
    answer: str = Field(default="", max_length=4000)
    ref_indices: list[int] = Field(default_factory=list, max_length=40)  # numbers of the docs shown in that turn
    cited: list[int] = Field(default_factory=list, max_length=40)  # numbers cited by that turn's answer


class RagConversation(BaseModel):
    """F1-1 follow-up context. `turns=[]` marks the first turn of a conversation (the server echoes it back)."""

    turns: list[RagConversationTurn] = Field(default_factory=list, max_length=7)  # earlier turns, oldest first
    references: list[RagConversationRef] = Field(default_factory=list, max_length=200)
    mode: Literal["auto", "reanalyze", "search"] = "auto"
    suggest: bool = True


class RagCompare(BaseModel):
    """F1-2 comparison switch: the object's presence turns the detection on. No fields yet; unknown keys are ignored."""


class RagAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    source_type: str = "all"
    media: str = "all"
    twitter_user: str = "all"
    telegram_channel: str = "all"
    category: str = "all"
    date_from: str | None = None
    date_to: str | None = None
    has_summary: bool = False
    # An applied comparison returns more documents than this: RAG_COMPARE_JOINT_EXTRA_DOCS (default 4) come on top.
    top_k: int = Field(default=12, ge=1, le=25)
    stream: bool = False
    # F1-1: absent = single question exactly as before.
    conversation: RagConversation | None = None
    # F1-2: absent = no comparison detection, exactly as before.
    compare: RagCompare | None = None


class RagReference(BaseModel):
    ref_index: int
    id: int
    cited: bool
    source_type: Literal["news", "twitter", "telegram"]
    source: str
    source_label: str
    published_date: str
    published_at: str
    title: str
    relevant_text: str
    url: str
    categories: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector_score: float | None = None
    rrf_score: float = 0.0


class RagAskResponse(BaseModel):
    question: str
    answer: str
    references: list[RagReference]
    expanded_keywords: list[str] = Field(default_factory=list)
    retrieved_count: int
    cited_count: int
    model: str
    elapsed_ms: float
    # Gemini finish reason ("STOP", "MAX_TOKENS", ...); null when unknown.
    finish_reason: str | None = None
    # True when generation ended abnormally and the answer may be cut off.
    truncated: bool = False


class RagConversationEcho(BaseModel):
    """How the server handled a `conversation` request (also the client's feature detection)."""

    turn: int
    mode: Literal["reanalyze", "search"]
    mode_reason: str
    requested_mode: Literal["auto", "reanalyze", "search"]
    ref_indices: list[int]
    new_ref_indices: list[int]
    missing_ref_indices: list[int]
    dropped_ref_indices: list[int]
    max_turns: int
    suggest: bool


class RagAskConversationResponse(RagAskResponse):
    """JSON answer of a `conversation` request (requests without it keep the plain RagAskResponse bytes)."""

    conversation: RagConversationEcho
    suggested_questions: list[str] = Field(default_factory=list)


class RagComparisonGroup(BaseModel):
    """One search group of an applied comparison and the documents it contributed."""

    key: Literal["A", "B", "C", "joint"]
    name: str
    query: str
    ref_indices: list[int]
    found: int  # documents the group's search returned, before the merge


class RagComparisonEcho(BaseModel):
    """How the server handled a `compare` request: the rule that fired, or why no comparison was applied."""

    applied: bool
    kind: Literal["subject"] | None
    reason: str
    groups: list[RagComparisonGroup]


class RagAskComparisonResponse(RagAskResponse):
    """JSON answer that carries the comparison echo (answers without one keep the plain RagAskResponse bytes)."""

    comparison: RagComparisonEcho


class RagAskConversationComparisonResponse(RagAskConversationResponse):
    """JSON answer of a `conversation` request that carries the comparison echo."""

    comparison: RagComparisonEcho


class RetentionRollRequest(BaseModel):
    """POST /api/v1/retention/roll (I5-6). A delete API, so the default is a preview."""

    dry_run: bool = True
    floor: str | None = Field(default=None, description="하한일 직접 지정 (YYYY-MM-01, 계산값 이하·저장값 이상)")
    expected_floor: str | None = Field(default=None, description="실행 때 필수: 미리보기의 floor_after")
    expected_rows: int | None = Field(default=None, ge=0, description="실행 때 필수: 미리보기의 total_rows")
    max_months: int = Field(default=12, ge=1, le=24)
    time_budget_sec: float = Field(default=300.0, ge=60.0, le=480.0)
    force_snapshot_upload: bool = False


class RetentionMonthModel(BaseModel):
    month: str
    contents: int
    embeddings: int
    chunks: int
    selection: Literal["month", "subset"]
    action: Literal["verify_existing", "upload_new", "conflict"]
    object: str = Field(description="보관 객체 이름 (GCS_ARCHIVE_PREFIX 아래 상대 경로)")
    existing_objects: int
    estimated_bytes: int | None = Field(
        default=None, description="새로 올릴 달의 압축 크기 추정 (글 수 × 2.4KB, 실측 비율에서 나온 추정값)"
    )
    content_sha256: str
    deleted: int | None = None
    seconds: float | None = None
    upload_action: str | None = None


class RetentionRollResponse(BaseModel):
    dry_run: bool
    status: Literal["preview", "completed", "partial", "stopped", "noop"]
    roll_id: str | None = None
    today_utc: str
    retention_months: int
    stored_floor: str | None = None
    computed_floor: str
    target_floor: str
    floor_after: str | None = None
    snapshot_generation_before: int | None = None
    snapshot_reload: str | None = None
    snapshot_reload_pending: bool = False
    months: list[RetentionMonthModel] = Field(default_factory=list)
    total_rows: int = 0
    deleted_count: int = 0
    uploaded_objects: int = 0
    verified_objects: int = 0
    has_more_months: bool = False
    remaining_months: list[str] = Field(default_factory=list)
    stopped: dict[str, str] | None = None
    fts_optimized: bool = False
    snapshot_action: str | None = None
    snapshot_generation: int | None = None
    malformed_dates: int = 0
    warnings: list[str] = Field(default_factory=list)
    elapsed_ms: float = 0.0
