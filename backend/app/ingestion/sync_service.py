"""3-source incremental sync orchestrator (News, X/Twitter, Telegram) with CLI entrypoint."""

from __future__ import annotations

import sys
import json
import time
import uuid
import logging
import sqlite3
import argparse
import datetime as dt
import threading
import collections
from typing import Any, Literal, Callable
from dataclasses import field, dataclass

from app.config import NEWS_MEDIA_LABELS, TELEGRAM_CHANNEL_META, Settings, get_settings
from app.db.snapshot import SnapshotManager, SnapshotConflictError
from app.db.retention import read_floor
from app.db.connection import init_db, db_session, maintain_fts_for_sync
from app.ingestion.gcs_loader import load_gcs_json, discover_gcs_files
from app.ingestion.normalizer import (
    NormalizedContent,
    is_cjk_text,
    is_korean_text,
    derive_short_title,
    has_korean_letters,
    normalize_news_article,
    normalize_twitter_post,
    normalize_telegram_message,
    normalize_news_summary_record,
)
from app.ingestion.local_loader import (
    SourceFileItem,
    parse_scope,
    normalize_ymd,
    load_local_json,
    encode_file_cursor,
    discover_local_files,
    slice_items_after_cursor,
)
from app.ingestion.telegram_archive import is_archive_channel, normalize_archive_channel_messages

logger = logging.getLogger(__name__)


@dataclass
class SyncResult:
    """Summary metrics returned after a local or GCS sync run."""

    sync_source: Literal["local", "gcs"]
    date_range: str
    content_scope: str
    scanned_files: int = 0
    skipped_files: int = 0
    processed_files: int = 0
    inserted_count: int = 0
    updated_count: int = 0
    unchanged_count: int = 0
    skipped_records: int = 0
    embedded_count: int = 0
    by_source_type: dict[str, int] = field(
        default_factory=lambda: {"news": 0, "twitter": 0, "telegram": 0}
    )
    snapshot_action: str | None = None
    snapshot_generation: int | None = None  # GCS snapshot generation the DB is based on after this run
    snapshot_reload: str | None = None  # "<old>-><new>" when a newer snapshot was reloaded before syncing
    elapsed_ms: float = 0.0
    errors: list[str] = field(default_factory=list)
    # File plan (filled for both real and dry runs; see _plan_items):
    #   scanned_files = skipped_files + pending_files
    #   pending_files = new_files + changed_files + forced_files
    dry_run: bool = False
    pending_files: int = 0
    new_files: int = 0  # file_key not in synced_files
    changed_files: int = 0  # file_key in synced_files with a different fingerprint
    forced_files: int = 0  # same fingerprint but re-ingested because force=True
    pending_by_source_type: dict[str, int] = field(
        default_factory=lambda: {"news": 0, "twitter": 0, "telegram": 0}
    )
    pending_embeds: int = 0  # dry run only: documents in the DB that still have no embedding
    # Client-driven paging state (I4-2 2·3단계)
    plan_id: str | None = None
    next_cursor: str | None = None
    has_more_files: bool = False
    remaining_files: int = 0
    has_more_embeds: bool = False
    remaining_embeds: int = 0
    has_more: bool = False
    retry_after_sec: float | None = None
    finalized: bool = False
    # I1-1 phase 2 (only with RAG_CHUNK_EMBED_ON_SYNC=true): chunk vectors embedded in this call and long documents
    # still waiting for chunk embeddings (pending chunks also set has_more_embeds).
    chunk_embedded_count: int = 0
    remaining_chunk_docs: int = 0
    # I5-6: new documents published before the retention floor that were not inserted (R8), and that floor
    # (None = no floor or RETENTION_ENABLED=false: nothing is filtered, R9).
    skipped_retention: int = 0
    retention_floor: str | None = None

    @property
    def upserted_count(self) -> int:
        return self.inserted_count + self.updated_count


@dataclass
class CachedSyncPlan:
    """Short-TTL in-memory cache of discovered pending files so paged sync skips repeat GCS listings."""

    plan_id: str
    sync_source: Literal["local", "gcs"]
    scope_key: str
    ymd_from: str | None
    ymd_to: str | None
    force: bool
    db_key: str
    snapshot_generation: int | None
    scanned_files: int
    skipped_files: int
    new_files: int
    changed_files: int
    forced_files: int
    pending_by_source_type: dict[str, int]
    pending_items: list[SourceFileItem]
    created_at: float
    last_used_at: float


@dataclass
class UnfinalizedSession:
    """Tracks uncommitted-to-snapshot writes from intermediate (finalize=False) pages on a DB."""

    scanned_files: int = 0
    processed_files: int = 0
    inserted_count: int = 0
    updated_count: int = 0
    embedded_count: int = 0
    chunk_embedded_count: int = 0

    @property
    def upserted_count(self) -> int:
        return self.inserted_count + self.updated_count


class SyncPlanStore:
    """Thread-safe short-TTL cache for paged file discovery plans and unfinalized session totals."""

    def __init__(self, *, ttl_seconds: float = 600.0, max_plans: int = 16) -> None:
        self._ttl_seconds = max(ttl_seconds, 1.0)
        self._max_plans = max(max_plans, 1)
        self._lock = threading.Lock()
        self._plans: dict[str, CachedSyncPlan] = {}
        self._unfinalized: dict[str, UnfinalizedSession] = {}

    def _evict_expired_locked(self, now: float) -> None:
        expired = [
            pid
            for pid, plan in self._plans.items()
            if (now - plan.last_used_at) > self._ttl_seconds
        ]
        for pid in expired:
            self._plans.pop(pid, None)
        while len(self._plans) > self._max_plans:
            oldest_pid = min(self._plans, key=lambda pid: self._plans[pid].last_used_at)
            self._plans.pop(oldest_pid, None)

    def save_plan(
        self,
        *,
        sync_source: Literal["local", "gcs"],
        scope_key: str,
        ymd_from: str | None,
        ymd_to: str | None,
        force: bool,
        db_key: str,
        snapshot_generation: int | None,
        result: SyncResult,
        pending_items: list[SourceFileItem],
    ) -> str:
        now = time.monotonic()
        plan_id = uuid.uuid4().hex
        plan = CachedSyncPlan(
            plan_id=plan_id,
            sync_source=sync_source,
            scope_key=scope_key,
            ymd_from=ymd_from,
            ymd_to=ymd_to,
            force=force,
            db_key=db_key,
            snapshot_generation=snapshot_generation,
            scanned_files=result.scanned_files,
            skipped_files=result.skipped_files,
            new_files=result.new_files,
            changed_files=result.changed_files,
            forced_files=result.forced_files,
            pending_by_source_type=dict(result.pending_by_source_type),
            pending_items=list(pending_items),
            created_at=now,
            last_used_at=now,
        )
        with self._lock:
            self._plans[plan_id] = plan
            self._evict_expired_locked(now)
        return plan_id

    def get_plan(
        self,
        plan_id: str | None,
        *,
        sync_source: Literal["local", "gcs"],
        scope_key: str,
        ymd_from: str | None,
        ymd_to: str | None,
        force: bool,
        db_key: str,
        snapshot_generation: int | None,
    ) -> CachedSyncPlan | None:
        if not plan_id:
            return None
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            plan = self._plans.get(plan_id)
            if plan is None:
                return None
            if (
                plan.sync_source != sync_source
                or plan.scope_key != scope_key
                or plan.ymd_from != ymd_from
                or plan.ymd_to != ymd_to
                or plan.force != force
                or plan.db_key != db_key
            ):
                return None
            if (
                plan.snapshot_generation is not None
                and snapshot_generation is not None
                and plan.snapshot_generation != snapshot_generation
            ):
                self._plans.pop(plan_id, None)
                return None
            plan.last_used_at = now
            return plan

    def delete_plan(self, plan_id: str | None) -> None:
        if not plan_id:
            return
        with self._lock:
            self._plans.pop(plan_id, None)

    def invalidate_db(self, db_key: str) -> None:
        with self._lock:
            stale = [pid for pid, p in self._plans.items() if p.db_key == db_key]
            for pid in stale:
                self._plans.pop(pid, None)
            self._unfinalized.pop(db_key, None)

    def record_unfinalized(self, db_key: str, result: SyncResult) -> None:
        with self._lock:
            sess = self._unfinalized.get(db_key)
            if sess is None:
                sess = UnfinalizedSession()
                self._unfinalized[db_key] = sess
            sess.scanned_files = max(sess.scanned_files, result.scanned_files)
            sess.processed_files += result.processed_files
            sess.inserted_count += result.inserted_count
            sess.updated_count += result.updated_count
            sess.embedded_count += result.embedded_count
            sess.chunk_embedded_count += result.chunk_embedded_count

    def has_unfinalized(self, db_key: str) -> bool:
        with self._lock:
            sess = self._unfinalized.get(db_key)
            return sess is not None and (
                sess.processed_files > 0 or sess.embedded_count > 0 or sess.chunk_embedded_count > 0
            )

    def peek_unfinalized(self, db_key: str) -> UnfinalizedSession | None:
        with self._lock:
            sess = self._unfinalized.get(db_key)
            if sess is None:
                return None
            return UnfinalizedSession(
                scanned_files=sess.scanned_files,
                processed_files=sess.processed_files,
                inserted_count=sess.inserted_count,
                updated_count=sess.updated_count,
                embedded_count=sess.embedded_count,
                chunk_embedded_count=sess.chunk_embedded_count,
            )

    def clear_unfinalized(self, db_key: str) -> None:
        with self._lock:
            self._unfinalized.pop(db_key, None)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed if x is not None and str(x).strip()]
    except ValueError:
        pass
    return []


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    return {}


def _merge_ordered_unique(existing: list[str], incoming: list[str]) -> list[str]:
    merged = list(existing)
    seen = set(existing)
    for item in incoming:
        if item and item not in seen:
            merged.append(item)
            seen.add(item)
    return merged


def _extract_records_from_payload(item: SourceFileItem, payload: Any) -> tuple[list[NormalizedContent], int]:
    """Convert raw parsed JSON payload for a SourceFileItem into normalized records."""
    records: list[NormalizedContent] = []
    skipped = 0

    if item.file_role == "news_articles":
        if not isinstance(payload, list):
            raise ValueError(f"Expected list in {item.file_name}, got {type(payload).__name__}")
        for raw in payload:
            if not isinstance(raw, dict):
                skipped += 1
                continue
            rec = normalize_news_article(
                raw,
                media_code=item.media_code or "",
                category=item.category or "",
                collected_ymd=item.base_ymd,
            )
            if rec is None:
                skipped += 1
            else:
                records.append(rec)

    elif item.file_role == "news_summary":
        if not isinstance(payload, list):
            raise ValueError(f"Expected list in {item.file_name}, got {type(payload).__name__}")
        for raw in payload:
            if not isinstance(raw, dict):
                skipped += 1
                continue
            rec = normalize_news_summary_record(raw, collected_ymd=item.base_ymd)
            if rec is None:
                skipped += 1
            else:
                records.append(rec)

    elif item.file_role == "twitter_posts":
        if isinstance(payload, dict):
            posts = payload.get("data", [])
        elif isinstance(payload, list):
            posts = payload
        else:
            raise ValueError(f"Expected dict/list in {item.file_name}, got {type(payload).__name__}")
        if not isinstance(posts, list):
            raise ValueError(f"Expected list under 'data' in {item.file_name}")
        for raw in posts:
            if not isinstance(raw, dict):
                skipped += 1
                continue
            rec = normalize_twitter_post(
                raw,
                collected_ymd=item.base_ymd,
                file_username=item.channel_or_user,
            )
            if rec is None:
                skipped += 1
            else:
                records.append(rec)

    elif item.file_role in ("twitter_summary_agg", "twitter_summary"):
        if not isinstance(payload, list):
            raise ValueError(f"Expected list in {item.file_name}, got {type(payload).__name__}")
        for raw in payload:
            if not isinstance(raw, dict):
                skipped += 1
                continue
            rec = normalize_twitter_post(
                raw,
                collected_ymd=item.base_ymd,
                file_username=None,
            )
            if rec is None:
                skipped += 1
            else:
                records.append(rec)

    elif item.file_role == "telegram_messages":
        if not isinstance(payload, list):
            raise ValueError(f"Expected list in {item.file_name}, got {type(payload).__name__}")
        if is_archive_channel(item.channel_or_user):
            # Migrated channel: restore original dates of re-posted archive messages.
            return normalize_archive_channel_messages(
                payload,
                channel_name=item.channel_or_user or "",
                collected_ymd=item.base_ymd,
            )
        for raw in payload:
            if not isinstance(raw, dict):
                skipped += 1
                continue
            rec = normalize_telegram_message(
                raw,
                channel_name=item.channel_or_user or "",
                collected_ymd=item.base_ymd,
            )
            if rec is None:
                skipped += 1
            else:
                records.append(rec)

    return records, skipped


def _prefers_incoming_original(existing: str, incoming: str) -> bool:
    """Whether an X record's original text replaces the stored one.

    The collector's browser used to show Japanese posts auto-translated into English, so one post can have an English
    ``text`` in one file and its real, shorter original in another. An original written in Japanese, Chinese or
    Korean therefore beats a Latin-script one, in either direction. Two originals in the same script keep the older
    rule: the longer one wins, so a truncated copy never replaces the full text. Together the variants are ranked by
    (is CJK, length), which makes the stored original independent of the order the files are read in: an old
    ``summarized_posts.json`` that still has the English text is read after the corrected files of its folder.
    """
    return (is_cjk_text(incoming), len(incoming)) > (is_cjk_text(existing), len(existing))


def _upsert_content(
    conn: sqlite3.Connection,
    rec: NormalizedContent,
    *,
    file_role: str,
    now_iso: str,
    retention_floor: str | None = None,
    x_later_day_wins: bool = True,
    kept: collections.Counter[str] | None = None,
) -> Literal["inserted", "updated", "unchanged", "skipped_retention"]:
    """Insert or smartly merge a normalized content record by canonical_url.

    I5-6 (R8): with a ``retention_floor``, a NEW document published before it is not inserted
    ("skipped_retention"); updates of existing documents are never blocked.

    I3-3 follow-up: with ``x_later_day_wins``, a translated X record from a day before the last day the row was
    collected in does not replace the stored translation, title or summary. ``kept`` counts the records whose
    different translation was held back that way.
    """
    existing = conn.execute(
        """
        SELECT
            id, url, external_id, source_type, source, source_label, source_group,
            categories, author, published_date, published_at, title, summary,
            clean_content, original_text, image_urls, metadata, collected_ymd
        FROM contents
        WHERE canonical_url = ?
        """,
        (rec.canonical_url,),
    ).fetchone()

    if existing is None:
        if retention_floor is not None and rec.published_date < retention_floor:
            return "skipped_retention"
        conn.execute(
            """
            INSERT INTO contents (
                canonical_url, url, external_id, source_type, source, source_label,
                source_group, categories, author, published_date, published_at,
                title, summary, clean_content, original_text, image_urls, metadata,
                collected_ymd, created_at, updated_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?
            )
            """,
            (
                rec.canonical_url,
                rec.url,
                rec.external_id,
                rec.source_type,
                rec.source,
                rec.source_label,
                rec.source_group,
                json.dumps(rec.categories, ensure_ascii=False),
                rec.author,
                rec.published_date,
                rec.published_at,
                rec.title,
                rec.summary,
                rec.clean_content,
                rec.original_text,
                json.dumps(rec.image_urls, ensure_ascii=False),
                json.dumps(rec.metadata, ensure_ascii=False),
                rec.collected_ymd,
                now_iso,
                now_iso,
            ),
        )
        return "inserted"

    # Merge incoming fields with existing row without losing richer data.
    existing_categories = _parse_json_list(existing["categories"])
    merged_categories = _merge_ordered_unique(existing_categories, rec.categories)

    existing_images = _parse_json_list(existing["image_urls"])
    merged_images = _merge_ordered_unique(existing_images, rec.image_urls)

    existing_meta = _parse_json_dict(existing["metadata"])
    merged_meta = dict(existing_meta)
    for k, v in rec.metadata.items():
        if v is not None:
            merged_meta[k] = v

    merged_summary = rec.summary if rec.summary else existing["summary"]
    merged_author = existing["author"] or rec.author
    merged_external_id = existing["external_id"] or rec.external_id
    merged_url = existing["url"] or rec.url
    merged_source = existing["source"]
    merged_source_label = existing["source_label"]
    merged_source_group = existing["source_group"]
    merged_title = existing["title"]
    merged_clean_content = existing["clean_content"]
    merged_original_text = existing["original_text"]
    merged_published_date = existing["published_date"] or rec.published_date
    merged_published_at = existing["published_at"] or rec.published_at
    merged_collected_ymd = max(existing["collected_ymd"] or "", rec.collected_ymd or "")

    if rec.source_type == "news":
        if rec.source_label:
            merged_source_label = rec.source_label
        if file_role == "news_summary":
            # Keep full article content if already stored; only upgrade if existing was placeholder.
            if not existing["clean_content"] or existing["clean_content"] == existing["summary"]:
                merged_clean_content = rec.clean_content
            if not existing["title"]:
                merged_title = rec.title
        else:
            # Full news_articles record overrides summary-only stub or old network-error content.
            if (
                len(rec.clean_content) >= len(existing["clean_content"])
                or existing["clean_content"] == existing["summary"]
                or existing["clean_content"].startswith("네트워크 오류:")
            ):
                merged_clean_content = rec.clean_content
            if rec.title:
                merged_title = rec.title
            if rec.author:
                merged_author = rec.author

    elif rec.source_type == "twitter":
        # Preserve tracked account ownership from {username}_posts.json over 'extra'.
        if existing["source_group"] == "extra" and rec.source_group in ("1st", "2nd"):
            merged_source = rec.source
            merged_source_label = rec.source_label
            merged_source_group = rec.source_group
            merged_url = rec.url

        if _prefers_incoming_original(existing["original_text"], rec.original_text):
            merged_original_text = rec.original_text

        existing_is_translated = bool(
            existing["clean_content"]
            and existing["original_text"]
            and existing["clean_content"] != existing["original_text"]
        )
        # F2-1 follow-up: a post written in Korean is its own body, so a stored "translation" (English text, refusal,
        # rewrite from the old collector) is replaced even when the incoming record has no translation. Korean means:
        # this record says so (our rule or the collector's "" marker), our rule on the merged original, or the row
        # already holds its original for a post with Hangul (so a later old-format file with a translation cannot undo
        # what a "" record decided; the final state does not depend on file order).
        korean_original = (
            rec.korean_original
            or is_korean_text(merged_original_text)
            or (not existing_is_translated and has_korean_letters(merged_original_text))
        )
        if korean_original:
            merged_clean_content = merged_original_text
            # Titles: a stored title is kept (also one derived from the old body: the first line of the original is
            # often just "$SKHY"), except that a summarized record's title wins as before and an explicit file title
            # replaces a title derived from the body. A record title derived from its own body counts as derived and
            # is re-derived from the merged body, so the result does not depend on which record came first.
            rec_title_is_derived = rec.title == derive_short_title(rec.clean_content)
            rec_title = derive_short_title(merged_clean_content) if rec_title_is_derived else rec.title
            title_is_derived = existing["title"] == derive_short_title(existing["clean_content"] or "")
            if rec_title and (
                rec.summary or not existing["title"] or (title_is_derived and not rec_title_is_derived)
            ):
                merged_title = rec_title
        elif (
            x_later_day_wins
            and rec.is_translated
            and existing_is_translated
            and bool(rec.collected_ymd)
            and rec.collected_ymd < (existing["collected_ymd"] or "")
        ):
            # I3-3 follow-up: the collector reads a timeline again the next day, so one post can be in the files of
            # two days, each with its own translation, title and summary. A record from a day before the last day the
            # row was collected in is treated as the older copy: the stored translation, title and summary stay, so
            # reading a corrected old file alone no longer puts the older translation back. The row does not record
            # which day gave its translation, so a correction of that day's file is held back too when a later day
            # only raised collected_ymd (it held the post without a translation). Such a record only adds a summary
            # (with its file title) to a row that has none, as reading the files in date order does. Otherwise the
            # title of a row without a summary is the first line of its stored translation (I3-3), which also repairs
            # a title left over from an earlier translation.
            if kept is not None and rec.clean_content != existing["clean_content"]:
                kept[rec.source_type] += 1
            if existing["summary"]:
                merged_summary = existing["summary"]
            elif rec.summary and rec.title != derive_short_title(rec.clean_content):
                merged_title = rec.title
            else:
                merged_title = derive_short_title(existing["clean_content"])
        elif rec.is_translated:
            merged_clean_content = rec.clean_content
            # Prefer explicit/translated title over an auto-derived English stub title. I3-3: the collector makes a
            # title only for the long posts it also summarizes, so a row without a summary is normally a short post
            # whose title was made from a translation. Its title follows the incoming record, like the body does;
            # this also repairs a title left over from an earlier translation. A file title that arrives without a
            # summary (the summary request failed) is used as it is. A summarized row's title follows only when it
            # is the first line of the stored body.
            title_is_derived = existing["title"] == derive_short_title(existing["clean_content"] or "")
            if rec.title and (
                not existing_is_translated
                or rec.summary
                or not existing["title"]
                or not existing["summary"]
                or title_is_derived
            ):
                merged_title = rec.title
        elif not existing_is_translated:
            if len(rec.clean_content) > len(existing["clean_content"]):
                merged_clean_content = rec.clean_content
            if not existing["title"] and rec.title:
                merged_title = rec.title

    elif rec.source_type == "telegram":
        if rec.source_label:
            merged_source_label = rec.source_label
        if rec.published_at:
            # Message dates are immutable, so the incoming value is authoritative; this lets a re-sync
            # apply restored archive dates (app/ingestion/telegram_archive.py) to existing rows.
            merged_published_date = rec.published_date
            merged_published_at = rec.published_at
        if rec.clean_content:
            merged_clean_content = rec.clean_content
        if rec.title:
            merged_title = rec.title
        if rec.url:
            merged_url = rec.url
        # The collector's AI summary follows the file as-is: a missing/null value clears a stale summary.
        merged_summary = rec.summary

    merged_categories_json = json.dumps(merged_categories, ensure_ascii=False)
    merged_images_json = json.dumps(merged_images, ensure_ascii=False)
    merged_meta_json = json.dumps(merged_meta, ensure_ascii=False)

    # Skip UPDATE if nothing actually changed to avoid redundant FTS5 delete+insert trigger work.
    is_unchanged = (
        merged_url == existing["url"]
        and merged_external_id == existing["external_id"]
        and merged_source == existing["source"]
        and merged_source_label == existing["source_label"]
        and merged_source_group == existing["source_group"]
        and merged_categories_json == existing["categories"]
        and merged_author == existing["author"]
        and merged_published_date == existing["published_date"]
        and merged_published_at == existing["published_at"]
        and merged_title == existing["title"]
        and merged_summary == existing["summary"]
        and merged_clean_content == existing["clean_content"]
        and merged_original_text == existing["original_text"]
        and merged_images_json == existing["image_urls"]
        and merged_meta_json == existing["metadata"]
        and merged_collected_ymd == existing["collected_ymd"]
    )
    if is_unchanged:
        return "unchanged"

    conn.execute(
        """
        UPDATE contents
        SET
            url = ?,
            external_id = ?,
            source = ?,
            source_label = ?,
            source_group = ?,
            categories = ?,
            author = ?,
            published_date = ?,
            published_at = ?,
            title = ?,
            summary = ?,
            clean_content = ?,
            original_text = ?,
            image_urls = ?,
            metadata = ?,
            collected_ymd = ?,
            updated_at = ?
        WHERE id = ?
        """,
        (
            merged_url,
            merged_external_id,
            merged_source,
            merged_source_label,
            merged_source_group,
            merged_categories_json,
            merged_author,
            merged_published_date,
            merged_published_at,
            merged_title,
            merged_summary,
            merged_clean_content,
            merged_original_text,
            merged_images_json,
            merged_meta_json,
            merged_collected_ymd,
            now_iso,
            existing["id"],
        ),
    )
    return "updated"


def refresh_source_labels(
    conn: sqlite3.Connection,
    *,
    scope: str | None = "all",
    now_iso: str | None = None,
) -> dict[str, int]:
    """Synchronize stored news/telegram source_label values with current config.py metadata."""
    allowed_scopes = parse_scope(scope)
    ts = now_iso or _utc_now_iso()
    updated: dict[str, int] = {"news": 0, "telegram": 0}

    if "news" in allowed_scopes:
        for media_code, label in NEWS_MEDIA_LABELS.items():
            cur = conn.execute(
                """
                UPDATE contents
                SET source_label = ?, updated_at = ?
                WHERE source_type = 'news' AND source = ? AND source_label != ?
                """,
                (label, ts, media_code, label),
            )
            updated["news"] += cur.rowcount

    if "telegram" in allowed_scopes:
        for channel_key, (_canonical, label) in TELEGRAM_CHANNEL_META.items():
            cur = conn.execute(
                """
                UPDATE contents
                SET source_label = ?, updated_at = ?
                WHERE source_type = 'telegram' AND source = ? AND source_label != ?
                """,
                (label, ts, channel_key, label),
            )
            updated["telegram"] += cur.rowcount

    return updated


def _plan_items(
    items: list[SourceFileItem],
    existing_fingerprints: dict[str, str],
    *,
    force: bool,
    result: SyncResult,
) -> list[SourceFileItem]:
    """Classify scanned files against synced_files and return the ones a sync run would ingest.

    Shared by real and dry runs so the preview uses exactly the same skip decision:
    new (unknown file_key), changed (fingerprint differs), forced (same fingerprint, force=True),
    otherwise skipped.
    """
    pending: list[SourceFileItem] = []
    for item in items:
        previous = existing_fingerprints.get(item.file_key)
        if previous is None:
            result.new_files += 1
        elif previous != item.fingerprint:
            result.changed_files += 1
        elif force:
            result.forced_files += 1
        else:
            result.skipped_files += 1
            continue
        pending.append(item)
        by_type = result.pending_by_source_type
        by_type[item.source_type] = by_type.get(item.source_type, 0) + 1
    result.pending_files = len(pending)
    return pending


class SyncService:
    """Orchestrates fingerprint-based incremental ingestion from local dirs or GCS."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        storage_client: Any | None = None,
        embedder: Any | None = None,
        plan_store: SyncPlanStore | None = None,
        release_db_handles: Callable[[], None] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._storage_client = storage_client
        self._embedder = embedder
        self._plan_store = plan_store if plan_store is not None else SyncPlanStore()
        # I5-8: closes long-lived DB handles of the serving process (the RAG vector cache watcher) right before and
        # after a snapshot reload, so the replaced DB file's tmpfs memory is returned within this sync.
        self._release_db_handles_hook = release_db_handles

    def sync_local(
        self,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        scope: str = "all",
        force: bool = False,
        upload_snapshot: bool = True,
        embed: bool = False,
        max_embed: int | None = None,
        embed_batch_size: int = 50,
        dry_run: bool = False,
        max_files: int | None = None,
        cursor: str | None = None,
        plan_id: str | None = None,
        time_budget_sec: float | None = None,
        finalize: bool = True,
    ) -> SyncResult:
        """Sync data from local tech_news_summary_mcp/data and tech_news_telegram/data.

        With dry_run=True only file metadata is scanned and compared against synced_files (read-only);
        nothing is loaded, written, embedded, or uploaded. Supports client-driven paging via
        max_files, cursor, plan_id, time_budget_sec, and finalize.
        """
        started = time.perf_counter()

        def _discover() -> list[SourceFileItem]:
            return discover_local_files(
                self.settings,
                date_from=date_from,
                date_to=date_to,
                scope=scope,
            )

        return self._run_sync(
            sync_source="local",
            discover_fn=_discover,
            loader=load_local_json,
            date_from=date_from,
            date_to=date_to,
            scope=scope,
            force=force,
            upload_snapshot=upload_snapshot,
            embed=embed,
            max_embed=max_embed,
            embed_batch_size=embed_batch_size,
            dry_run=dry_run,
            max_files=max_files,
            cursor=cursor,
            plan_id=plan_id,
            time_budget_sec=time_budget_sec,
            finalize=finalize,
            started=started,
        )

    def sync_gcs(
        self,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        scope: str = "all",
        force: bool = False,
        upload_snapshot: bool = True,
        embed: bool = False,
        max_embed: int | None = None,
        embed_batch_size: int = 50,
        dry_run: bool = False,
        max_files: int | None = None,
        cursor: str | None = None,
        plan_id: str | None = None,
        time_budget_sec: float | None = None,
        finalize: bool = True,
    ) -> SyncResult:
        """Sync data incrementally from GCS news_data/{YYYYMMDD}/ using blob fingerprints.

        With dry_run=True only blob metadata is listed (no download_as_bytes) and compared against
        synced_files (read-only); no snapshot reload/upload, DB write, or embedding happens. Supports
        client-driven paging via max_files, cursor, plan_id, time_budget_sec, and finalize.
        """
        started = time.perf_counter()

        def _discover() -> list[SourceFileItem]:
            return discover_gcs_files(
                self.settings,
                date_from=date_from,
                date_to=date_to,
                scope=scope,
                storage_client=self._storage_client,
            )

        return self._run_sync(
            sync_source="gcs",
            discover_fn=_discover,
            loader=load_gcs_json,
            date_from=date_from,
            date_to=date_to,
            scope=scope,
            force=force,
            upload_snapshot=upload_snapshot,
            embed=embed,
            max_embed=max_embed,
            embed_batch_size=embed_batch_size,
            dry_run=dry_run,
            max_files=max_files,
            cursor=cursor,
            plan_id=plan_id,
            time_budget_sec=time_budget_sec,
            finalize=finalize,
            started=started,
        )

    def _refresh_snapshot_before_sync(self, result: SyncResult) -> None:
        """In cloud_run_snapshot mode, reload the GCS snapshot first if it moved past this DB's base.

        A warm Cloud Run instance may still hold /tmp DB restored from an older snapshot generation
        while a newer snapshot was uploaded elsewhere (local bulk sync, another instance). Syncing on
        top of the stale DB would be rejected at upload time (if_generation_match), so reload first.
        If the GCS metadata check itself fails, continue: the conditional upload still prevents loss.
        """
        if not self.settings.is_cloud_run_snapshot_mode:
            return
        manager = SnapshotManager(self.settings, storage_client=self._storage_client)
        try:
            local_gen = manager.local_generation()
            remote_gen = manager.remote_generation()
        except Exception as exc:
            msg = f"snapshot_check: {type(exc).__name__}: {exc}"
            logger.warning("Could not check GCS snapshot generation before sync (%s); continuing.", msg)
            result.errors.append(msg)
            return

        if local_gen == remote_gen and self.settings.db_path.is_file():
            result.snapshot_generation = local_gen
            return

        # Before: the vector index (~0.3 GB) is not held while the new snapshot is restored. After a reload:
        # the watcher on the replaced file is closed, which is what actually frees the old DB's /tmp memory.
        self._release_db_handles("before")
        status = manager.refresh_if_stale()
        result.snapshot_generation = status.generation
        if status.action == "reloaded":
            self._release_db_handles("after")
            result.snapshot_reload = f"{status.previous_generation}->{status.generation}"
            result.snapshot_action = "reloaded"
            logger.warning(
                "Reloaded newer GCS snapshot before sync: generation %s -> %s (%s).",
                status.previous_generation,
                status.generation,
                status.gcs_uri,
            )
        elif status.action not in ("up_to_date", "skipped_local_mode"):
            logger.info("Snapshot pre-sync check: %s (generation %s).", status.action, status.generation)

    def _release_db_handles(self, when: str) -> None:
        """Run the optional release hook around a snapshot reload; a failing hook never fails the sync."""
        hook = self._release_db_handles_hook
        if hook is None:
            return
        try:
            hook()
        except Exception as exc:
            logger.warning(
                "Could not release DB handles %s snapshot reload: %s: %s", when, type(exc).__name__, exc
            )
            return
        logger.info("Released DB handles %s snapshot reload.", when)

    def _check_snapshot_for_dry_run(self, result: SyncResult) -> None:
        """Dry-run counterpart of _refresh_snapshot_before_sync: report, never reload.

        Only the local marker file and the remote object metadata are read. When a real sync would
        reload a newer snapshot first, the preview counts reflect the current (stale) DB, so flag it.
        """
        if not self.settings.is_cloud_run_snapshot_mode:
            return
        manager = SnapshotManager(self.settings, storage_client=self._storage_client)
        try:
            local_gen = manager.local_generation()
            remote_gen = manager.remote_generation()
        except Exception as exc:
            msg = f"snapshot_check: {type(exc).__name__}: {exc}"
            logger.warning("Could not check GCS snapshot generation for dry run (%s).", msg)
            result.errors.append(msg)
            return

        result.snapshot_generation = local_gen
        # Mirrors SnapshotManager.refresh_if_stale(): a missing remote snapshot never triggers a reload.
        if remote_gen != 0 and (local_gen != remote_gen or not self.settings.db_path.is_file()):
            result.snapshot_action = "reload_pending"
            result.snapshot_reload = f"{local_gen}->{remote_gen}"

    def _read_state_read_only(self, result: SyncResult) -> dict[str, str]:
        """Read synced_files fingerprints and the pending-embedding count without writing anything.

        A missing DB file (or a DB whose schema was never initialized) counts as empty; the file is
        not created. The connection is opened with SQLite ``mode=ro``.
        """
        db_path = self.settings.db_path
        if not db_path.is_file():
            return {}
        try:
            with db_session(db_path, settings=self.settings, read_only=True) as conn:
                tables = {
                    row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
                }
                existing: dict[str, str] = {}
                if "retention_state" in tables:
                    result.retention_floor = read_floor(conn, enabled=self.settings.retention_enabled)
                if "synced_files" in tables:
                    existing = {
                        row["file_key"]: row["fingerprint"]
                        for row in conn.execute("SELECT file_key, fingerprint FROM synced_files")
                    }
                if {"contents", "content_embeddings"} <= tables:
                    result.pending_embeds = int(
                        conn.execute(
                            """
                            SELECT COUNT(*) FROM contents c
                            LEFT JOIN content_embeddings e ON e.content_id = c.id
                            WHERE e.content_id IS NULL
                            """
                        ).fetchone()[0]
                    )
                return existing
        except sqlite3.Error as exc:
            msg = f"dry_run_db: {type(exc).__name__}: {exc}"
            logger.warning("Could not read %s for dry run (%s).", db_path, msg)
            result.errors.append(msg)
            return {}

    def _embed_chunks(
        self,
        embedder: Any,
        result: SyncResult,
        *,
        started: float,
        time_budget_sec: float | None,
        max_chunks: int | None,
        batch_size: int,
    ) -> None:
        """I1-1 phase 2 (RAG_CHUNK_EMBED_ON_SYNC=true only): embed chunks of long documents after the doc embeddings.

        Uses the remaining page time budget (skipped when none is left) and ``max_embed`` as the chunk cap. Pending
        chunks keep ``has_more_embeds`` on so paging clients come back for them.
        """
        from app.rag.chunks import embed_pending_chunks

        remaining_budget: float | None = None
        if time_budget_sec is not None:
            remaining_budget = time_budget_sec - (time.perf_counter() - started)
            if remaining_budget < 1.0:
                return
        stats = embed_pending_chunks(
            embedder,
            self.settings,
            self.settings.db_path,
            batch_size=batch_size,
            max_chunks=max_chunks,
            time_budget_sec=remaining_budget,
            fail_fast_on_rate_limit=time_budget_sec is not None,
        )
        result.chunk_embedded_count = stats.embedded_chunks
        result.remaining_chunk_docs = stats.remaining_docs
        if stats.has_more:
            result.has_more_embeds = True
        if stats.retry_after_sec is not None:
            result.retry_after_sec = stats.retry_after_sec
        if stats.error:
            result.errors.append(f"chunk embedder: {stats.error}")

    def _run_sync(
        self,
        *,
        sync_source: Literal["local", "gcs"],
        discover_fn: Callable[[], list[SourceFileItem]],
        loader: Callable[[SourceFileItem], Any],
        date_from: str | None,
        date_to: str | None,
        scope: str,
        force: bool,
        upload_snapshot: bool,
        embed: bool,
        max_embed: int | None,
        embed_batch_size: int,
        dry_run: bool = False,
        max_files: int | None = None,
        cursor: str | None = None,
        plan_id: str | None = None,
        time_budget_sec: float | None = None,
        finalize: bool = True,
        started: float | None = None,
    ) -> SyncResult:
        # elapsed_ms includes file discovery (GCS listing can dominate a dry run).
        started = time.perf_counter() if started is None else started
        ymd_from = normalize_ymd(date_from)
        ymd_to = normalize_ymd(date_to)
        if ymd_from and ymd_to and ymd_from > ymd_to:
            raise ValueError(f"date_from ({ymd_from}) must be <= date_to ({ymd_to}).")
        allowed_scopes = parse_scope(scope)
        scope_key = ",".join(sorted(allowed_scopes))
        date_range = f"{ymd_from or '*'}..{ymd_to or '*'}"
        db_key = str(self.settings.db_path.resolve())

        result = SyncResult(
            sync_source=sync_source,
            date_range=date_range,
            content_scope=scope or "all",
            dry_run=dry_run,
        )

        if dry_run:
            items = discover_fn()
            result.scanned_files = len(items)
            self._check_snapshot_for_dry_run(result)
            existing = self._read_state_read_only(result)
            pending = _plan_items(items, existing, force=force, result=result)
            if result.snapshot_action != "reload_pending":
                result.plan_id = self._plan_store.save_plan(
                    sync_source=sync_source,
                    scope_key=scope_key,
                    ymd_from=ymd_from,
                    ymd_to=ymd_to,
                    force=force,
                    db_key=db_key,
                    snapshot_generation=result.snapshot_generation,
                    result=result,
                    pending_items=pending,
                )
            result.remaining_files = result.pending_files
            result.has_more_files = result.pending_files > 0
            result.remaining_embeds = result.pending_embeds
            result.has_more_embeds = result.pending_embeds > 0
            result.has_more = result.has_more_files or result.has_more_embeds
            result.finalized = False
            result.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return result

        is_paged = (max_files is not None) or (time_budget_sec is not None) or (not finalize)

        # Must run before synced_files is read so incremental decisions use the latest snapshot,
        # unless we are mid-way through a paged session that already wrote unfinalized data to /tmp DB.
        if not self._plan_store.has_unfinalized(db_key) and cursor is None:
            self._refresh_snapshot_before_sync(result)
            if result.snapshot_reload is not None:
                self._plan_store.invalidate_db(db_key)
        elif self.settings.is_cloud_run_snapshot_mode:
            manager = SnapshotManager(self.settings, storage_client=self._storage_client)
            result.snapshot_generation = manager.local_generation()

        init_db(self.settings.db_path, settings=self.settings)
        # I5-6: read once per call; a paged session keeps it (the roll refuses to run while a session is open).
        with db_session(self.settings.db_path, settings=self.settings) as conn:
            result.retention_floor = read_floor(conn, enabled=self.settings.retention_enabled)

        # Stage 2: File ingestion (skipped completely when max_files == 0).
        if max_files == 0:
            result.plan_id = plan_id
        else:
            cached_plan = self._plan_store.get_plan(
                plan_id,
                sync_source=sync_source,
                scope_key=scope_key,
                ymd_from=ymd_from,
                ymd_to=ymd_to,
                force=force,
                db_key=db_key,
                snapshot_generation=result.snapshot_generation,
            )

            with db_session(self.settings.db_path, settings=self.settings, commit=False) as conn:
                if cached_plan is not None:
                    result.scanned_files = cached_plan.scanned_files
                    result.skipped_files = cached_plan.skipped_files
                    result.new_files = cached_plan.new_files
                    result.changed_files = cached_plan.changed_files
                    result.forced_files = cached_plan.forced_files
                    result.pending_files = len(cached_plan.pending_items)
                    result.pending_by_source_type = dict(cached_plan.pending_by_source_type)
                    result.plan_id = cached_plan.plan_id
                    all_pending = cached_plan.pending_items
                else:
                    items = discover_fn()
                    result.scanned_files = len(items)
                    existing_fingerprints: dict[str, str] = {
                        row["file_key"]: row["fingerprint"]
                        for row in conn.execute("SELECT file_key, fingerprint FROM synced_files").fetchall()
                    }
                    all_pending = _plan_items(items, existing_fingerprints, force=force, result=result)
                    if is_paged:
                        result.plan_id = self._plan_store.save_plan(
                            sync_source=sync_source,
                            scope_key=scope_key,
                            ymd_from=ymd_from,
                            ymd_to=ymd_to,
                            force=force,
                            db_key=db_key,
                            snapshot_generation=result.snapshot_generation,
                            result=result,
                            pending_items=all_pending,
                        )

                pending_after_cursor = slice_items_after_cursor(all_pending, cursor)
                attempted = 0
                kept_later_day: collections.Counter[str] = collections.Counter()
                last_item: SourceFileItem | None = None

                for item in pending_after_cursor:
                    if max_files is not None and attempted >= max_files:
                        break
                    if (
                        attempted > 0
                        and time_budget_sec is not None
                        and (time.perf_counter() - started) >= time_budget_sec
                    ):
                        break

                    attempted += 1
                    last_item = item
                    try:
                        payload = loader(item)
                        records, skipped = _extract_records_from_payload(item, payload)
                    except Exception as exc:
                        msg = f"{item.file_key}: {type(exc).__name__}: {exc}"
                        logger.warning("Failed to ingest file %s", msg)
                        result.errors.append(msg)
                        continue

                    now_iso = _utc_now_iso()
                    file_upserted = 0
                    kept_before = kept_later_day.total()
                    try:
                        with conn:
                            for rec in records:
                                outcome = _upsert_content(
                                    conn,
                                    rec,
                                    file_role=item.file_role,
                                    now_iso=now_iso,
                                    retention_floor=result.retention_floor,
                                    x_later_day_wins=self.settings.sync_x_later_day_wins_enabled,
                                    kept=kept_later_day,
                                )
                                if outcome == "inserted":
                                    result.inserted_count += 1
                                    result.by_source_type[rec.source_type] += 1
                                    file_upserted += 1
                                elif outcome == "updated":
                                    result.updated_count += 1
                                    result.by_source_type[rec.source_type] += 1
                                    file_upserted += 1
                                elif outcome == "skipped_retention":
                                    result.skipped_retention += 1
                                else:
                                    result.unchanged_count += 1

                            conn.execute(
                                """
                                INSERT INTO synced_files (
                                    file_key, source_type, base_ymd, fingerprint, record_count, synced_at
                                ) VALUES (?, ?, ?, ?, ?, ?)
                                ON CONFLICT(file_key) DO UPDATE SET
                                    source_type = excluded.source_type,
                                    base_ymd = excluded.base_ymd,
                                    fingerprint = excluded.fingerprint,
                                    record_count = excluded.record_count,
                                    synced_at = excluded.synced_at
                                """,
                                (
                                    item.file_key,
                                    item.source_type,
                                    item.base_ymd,
                                    item.fingerprint,
                                    len(records),
                                    now_iso,
                                ),
                            )
                        result.processed_files += 1
                        result.skipped_records += skipped
                        logger.debug(
                            "Synced %s (%d records, %d upserted, %d skipped)",
                            item.file_key,
                            len(records),
                            file_upserted,
                            skipped,
                        )
                        if kept_later_day.total() > kept_before:
                            logger.info(
                                "X later day wins: file=%s day=%s kept=%d",
                                item.file_key,
                                item.base_ymd,
                                kept_later_day.total() - kept_before,
                            )
                    except Exception as exc:
                        msg = f"{item.file_key}: DB error: {type(exc).__name__}: {exc}"
                        logger.error("Database failure ingesting %s", msg)
                        result.errors.append(msg)

                result.remaining_files = max(len(pending_after_cursor) - attempted, 0)
                result.has_more_files = result.remaining_files > 0
                if result.has_more_files and last_item is not None:
                    result.next_cursor = encode_file_cursor(last_item)

        # Stage 3: Incremental embedding.
        if embed:
            elapsed_so_far = time.perf_counter() - started
            if result.has_more_files and time_budget_sec is not None and elapsed_so_far >= time_budget_sec:
                result.has_more_embeds = True
            else:
                from app.rag.embedder import GeminiEmbedder

                embedder = self._embedder or GeminiEmbedder(settings=self.settings)
                embed_kwargs: dict[str, Any] = {
                    "db_path": self.settings.db_path,
                    "batch_size": embed_batch_size,
                    "max_items": max_embed,
                }
                if is_paged:
                    remaining_budget = (
                        max(1.0, time_budget_sec - elapsed_so_far) if time_budget_sec is not None else None
                    )
                    embed_kwargs["time_budget_sec"] = remaining_budget
                    embed_kwargs["fail_fast_on_rate_limit"] = time_budget_sec is not None
                    embed_kwargs["fast_scan"] = True

                embed_stats = embedder.embed_pending(**embed_kwargs)
                result.embedded_count = embed_stats.embedded_count
                result.has_more_embeds = bool(getattr(embed_stats, "has_more", False))
                result.remaining_embeds = int(getattr(embed_stats, "remaining_candidates", 0))
                result.retry_after_sec = getattr(embed_stats, "retry_after_sec", None)
                if embed_stats.error:
                    result.errors.append(f"embedder: {embed_stats.error}")
                elif self.settings.rag_chunk_embed_on_sync and not result.has_more_embeds:
                    self._embed_chunks(
                        embedder,
                        result,
                        started=started,
                        time_budget_sec=time_budget_sec if is_paged else None,
                        max_chunks=max_embed,
                        batch_size=embed_batch_size,
                    )

        result.has_more = result.has_more_files or result.has_more_embeds

        if not finalize:
            self._plan_store.record_unfinalized(db_key, result)
            result.finalized = False
            result.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return result

        # Finalize: label refresh, bounded FTS maintenance, consolidated sync_history row, single snapshot upload.
        prior = self._plan_store.peek_unfinalized(db_key)
        content_upserted = result.upserted_count + (prior.upserted_count if prior else 0)
        fts_action = "skipped"
        fts_elapsed_sec = 0.0
        with db_session(self.settings.db_path, settings=self.settings, commit=False) as conn:
            with conn:
                label_updates = refresh_source_labels(conn, scope=scope)
                for st, cnt in label_updates.items():
                    if cnt > 0:
                        result.updated_count += cnt
                        result.by_source_type[st] += cnt
                if content_upserted > 0:
                    fts_started = time.perf_counter()
                    fts_action = maintain_fts_for_sync(
                        conn,
                        mode=self.settings.sync_fts_maintenance_mode,
                        merge_pages=self.settings.sync_fts_merge_pages,
                    )
                    fts_elapsed_sec = time.perf_counter() - fts_started
        if content_upserted > 0:
            if fts_action == "merge":
                logger.info(
                    "Sync FTS maintenance: mode=%s, pages=%d, upserted=%d, elapsed=%.3fs",
                    fts_action,
                    self.settings.sync_fts_merge_pages,
                    content_upserted,
                    fts_elapsed_sec,
                )
            else:
                logger.info(
                    "Sync FTS maintenance: mode=%s, upserted=%d, elapsed=%.3fs",
                    fts_action,
                    content_upserted,
                    fts_elapsed_sec,
                )

        total_scanned = max(result.scanned_files, prior.scanned_files if prior else 0)
        total_processed = result.processed_files + (prior.processed_files if prior else 0)
        total_upserted = result.upserted_count + (prior.upserted_count if prior else 0)
        total_embedded = result.embedded_count + (prior.embedded_count if prior else 0)
        total_chunk_embedded = result.chunk_embedded_count + (prior.chunk_embedded_count if prior else 0)

        with db_session(self.settings.db_path, settings=self.settings, commit=True) as conn:
            conn.execute(
                """
                INSERT INTO sync_history (
                    sync_source, date_range, content_scope,
                    scanned_files, processed_files, upserted_count, embedded_count, synced_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.sync_source,
                    result.date_range,
                    result.content_scope,
                    total_scanned,
                    total_processed,
                    total_upserted,
                    total_embedded,
                    _utc_now_iso(),
                ),
            )

        should_upload_snap = (
            upload_snapshot
            and self.settings.is_cloud_run_snapshot_mode
            and (total_processed > 0 or total_embedded > 0 or total_chunk_embedded > 0)
        )
        if should_upload_snap:
            snap_manager = SnapshotManager(self.settings, storage_client=self._storage_client)
            try:
                # Uploads with if_generation_match=<base generation>; raises SnapshotConflictError when the
                # snapshot was replaced elsewhere while this sync was running.
                snap_status = snap_manager.upload_snapshot(run_optimize=False)
            except SnapshotConflictError:
                self._plan_store.invalidate_db(db_key)
                raise
            result.snapshot_action = (
                f"reloaded+{snap_status.action}" if result.snapshot_reload else snap_status.action
            )
            result.snapshot_generation = snap_status.generation

        self._plan_store.clear_unfinalized(db_key)
        if result.plan_id and not result.has_more:
            self._plan_store.delete_plan(result.plan_id)
        result.finalized = True
        result.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return result


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running local or GCS incremental data sync."""
    try:
        return _main(argv)
    except SnapshotConflictError as exc:
        logger.error("Snapshot conflict: %s Re-run the sync to reload the latest snapshot first.", exc)
        return 3


def _main(argv: list[str] | None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Sync News, X(Twitter), and Telegram JSON files into the SQLite search index."
    )
    parser.add_argument(
        "--source",
        choices=("local", "gcs"),
        default="local",
        help="Data source to sync from (default: local)",
    )
    parser.add_argument(
        "--scope",
        default="all",
        help="Content scope: all or comma-separated news,twitter,telegram (default: all)",
    )
    parser.add_argument(
        "--date-from",
        default=None,
        help="Optional start date filter (YYYYMMDD or YYYY-MM-DD)",
    )
    parser.add_argument(
        "--date-to",
        default=None,
        help="Optional end date filter (YYYYMMDD or YYYY-MM-DD)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-process files even if their fingerprint is already in synced_files",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help=(
            "Preview only: scan file metadata and compare with synced_files (read-only). "
            "No file download, DB write, embedding, or snapshot reload/upload."
        ),
    )
    parser.add_argument(
        "--no-snapshot",
        action="store_true",
        help="Skip GCS DB snapshot upload even when STORAGE_MODE=cloud_run_snapshot",
    )
    parser.add_argument(
        "--embed",
        action="store_true",
        help="Also run incremental Gemini 768d embedding generation after sync",
    )
    parser.add_argument(
        "--max-embed",
        type=int,
        default=None,
        help="Maximum pending documents to embed in this sync run",
    )
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=50,
        help="Batch size per Gemini embedding API call (default: 50)",
    )
    args = parser.parse_args(argv)

    service = SyncService()
    if args.source == "gcs":
        res = service.sync_gcs(
            date_from=args.date_from,
            date_to=args.date_to,
            scope=args.scope,
            force=args.force,
            upload_snapshot=not args.no_snapshot,
            embed=args.embed,
            max_embed=args.max_embed,
            embed_batch_size=args.embed_batch_size,
            dry_run=args.dry_run,
        )
    else:
        res = service.sync_local(
            date_from=args.date_from,
            date_to=args.date_to,
            scope=args.scope,
            force=args.force,
            upload_snapshot=not args.no_snapshot,
            embed=args.embed,
            max_embed=args.max_embed,
            embed_batch_size=args.embed_batch_size,
            dry_run=args.dry_run,
        )

    summary = {
        "dry_run": res.dry_run,
        "sync_source": res.sync_source,
        "date_range": res.date_range,
        "content_scope": res.content_scope,
        "scanned_files": res.scanned_files,
        "skipped_files": res.skipped_files,
        "pending_files": res.pending_files,
        "new_files": res.new_files,
        "changed_files": res.changed_files,
        "forced_files": res.forced_files,
        "pending_by_source_type": res.pending_by_source_type,
        "pending_embeds": res.pending_embeds,
        "processed_files": res.processed_files,
        "inserted_count": res.inserted_count,
        "updated_count": res.updated_count,
        "unchanged_count": res.unchanged_count,
        "skipped_records": res.skipped_records,
        "embedded_count": res.embedded_count,
        "by_source_type": res.by_source_type,
        "snapshot_action": res.snapshot_action,
        "snapshot_generation": res.snapshot_generation,
        "snapshot_reload": res.snapshot_reload,
        "skipped_retention": res.skipped_retention,
        "retention_floor": res.retention_floor,
        "elapsed_ms": res.elapsed_ms,
        "error_count": len(res.errors),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if res.dry_run:
        logger.info(
            "Dry run: %d of %d scanned files would be processed (new %d, changed %d, forced %d); "
            "%d documents pending embedding. No changes were made.",
            res.pending_files,
            res.scanned_files,
            res.new_files,
            res.changed_files,
            res.forced_files,
            res.pending_embeds,
        )
    if res.errors:
        for err in res.errors:
            logger.error("Sync error: %s", err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
