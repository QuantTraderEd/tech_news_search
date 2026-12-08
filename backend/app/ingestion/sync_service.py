"""3-source incremental sync orchestrator (News, X/Twitter, Telegram) with CLI entrypoint."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from app.config import NEWS_MEDIA_LABELS, TELEGRAM_CHANNEL_META, Settings, get_settings
from app.db.connection import db_session, init_db, optimize_fts
from app.db.snapshot import SnapshotConflictError, SnapshotManager
from app.ingestion.gcs_loader import discover_gcs_files, load_gcs_json
from app.ingestion.local_loader import (
    SourceFileItem,
    discover_local_files,
    load_local_json,
    normalize_ymd,
    parse_scope,
)
from app.ingestion.normalizer import (
    NormalizedContent,
    normalize_news_article,
    normalize_news_summary_record,
    normalize_telegram_message,
    normalize_twitter_post,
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

    @property
    def upserted_count(self) -> int:
        return self.inserted_count + self.updated_count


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


def _upsert_content(
    conn: sqlite3.Connection,
    rec: NormalizedContent,
    *,
    file_role: str,
    now_iso: str,
) -> Literal["inserted", "updated", "unchanged"]:
    """Insert or smartly merge a normalized content record by canonical_url."""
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

        if len(rec.original_text) > len(existing["original_text"]):
            merged_original_text = rec.original_text

        existing_is_translated = bool(
            existing["clean_content"]
            and existing["original_text"]
            and existing["clean_content"] != existing["original_text"]
        )
        if rec.is_translated:
            merged_clean_content = rec.clean_content
            # Prefer explicit/translated title over an auto-derived English stub title.
            if rec.title and (not existing_is_translated or rec.summary or not existing["title"]):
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
    ) -> None:
        self.settings = settings or get_settings()
        self._storage_client = storage_client
        self._embedder = embedder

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
    ) -> SyncResult:
        """Sync data from local tech_news_summary_mcp/data and tech_news_telegram/data.

        With dry_run=True only file metadata is scanned and compared against synced_files (read-only);
        nothing is loaded, written, embedded, or uploaded.
        """
        started = time.perf_counter()
        items = discover_local_files(
            self.settings,
            date_from=date_from,
            date_to=date_to,
            scope=scope,
        )
        return self._run_sync(
            sync_source="local",
            items=items,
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
    ) -> SyncResult:
        """Sync data incrementally from GCS news_data/{YYYYMMDD}/ using blob fingerprints.

        With dry_run=True only blob metadata is listed (no download_as_bytes) and compared against
        synced_files (read-only); no snapshot reload/upload, DB write, or embedding happens.
        """
        started = time.perf_counter()
        items = discover_gcs_files(
            self.settings,
            date_from=date_from,
            date_to=date_to,
            scope=scope,
            storage_client=self._storage_client,
        )
        return self._run_sync(
            sync_source="gcs",
            items=items,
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

        status = manager.refresh_if_stale()
        result.snapshot_generation = status.generation
        if status.action == "reloaded":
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

    def _run_sync(
        self,
        *,
        sync_source: Literal["local", "gcs"],
        items: list[SourceFileItem],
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
        started: float | None = None,
    ) -> SyncResult:
        # elapsed_ms includes file discovery (GCS listing can dominate a dry run).
        started = time.perf_counter() if started is None else started
        ymd_from = normalize_ymd(date_from)
        ymd_to = normalize_ymd(date_to)
        date_range = f"{ymd_from or '*'}..{ymd_to or '*'}"

        result = SyncResult(
            sync_source=sync_source,
            date_range=date_range,
            content_scope=scope or "all",
            scanned_files=len(items),
            dry_run=dry_run,
        )

        if dry_run:
            self._check_snapshot_for_dry_run(result)
            existing = self._read_state_read_only(result)
            _plan_items(items, existing, force=force, result=result)
            result.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return result

        # Must run before synced_files is read so incremental decisions use the latest snapshot.
        self._refresh_snapshot_before_sync(result)
        init_db(self.settings.db_path, settings=self.settings)

        with db_session(self.settings.db_path, settings=self.settings, commit=False) as conn:
            existing_fingerprints: dict[str, str] = {
                row["file_key"]: row["fingerprint"]
                for row in conn.execute("SELECT file_key, fingerprint FROM synced_files").fetchall()
            }

            for item in _plan_items(items, existing_fingerprints, force=force, result=result):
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
                try:
                    with conn:
                        for rec in records:
                            outcome = _upsert_content(
                                conn,
                                rec,
                                file_role=item.file_role,
                                now_iso=now_iso,
                            )
                            if outcome == "inserted":
                                result.inserted_count += 1
                                result.by_source_type[rec.source_type] += 1
                                file_upserted += 1
                            elif outcome == "updated":
                                result.updated_count += 1
                                result.by_source_type[rec.source_type] += 1
                                file_upserted += 1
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
                except Exception as exc:
                    msg = f"{item.file_key}: DB error: {type(exc).__name__}: {exc}"
                    logger.error("Database failure ingesting %s", msg)
                    result.errors.append(msg)

            with conn:
                label_updates = refresh_source_labels(conn, scope=scope)
                for st, cnt in label_updates.items():
                    if cnt > 0:
                        result.updated_count += cnt
                        result.by_source_type[st] += cnt
                if result.upserted_count > 0:
                    optimize_fts(conn)

        if embed:
            from app.rag.embedder import GeminiEmbedder

            embedder = self._embedder or GeminiEmbedder(settings=self.settings)
            embed_stats = embedder.embed_pending(
                db_path=self.settings.db_path,
                batch_size=embed_batch_size,
                max_items=max_embed,
            )
            result.embedded_count = embed_stats.embedded_count
            if embed_stats.error:
                result.errors.append(f"embedder: {embed_stats.error}")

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
                    result.scanned_files,
                    result.processed_files,
                    result.upserted_count,
                    result.embedded_count,
                    _utc_now_iso(),
                ),
            )

        should_upload_snap = (
            upload_snapshot
            and self.settings.is_cloud_run_snapshot_mode
            and (result.processed_files > 0 or result.embedded_count > 0)
        )
        if should_upload_snap:
            snap_manager = SnapshotManager(self.settings, storage_client=self._storage_client)
            # Uploads with if_generation_match=<base generation>; raises SnapshotConflictError when the
            # snapshot was replaced elsewhere while this sync was running.
            snap_status = snap_manager.upload_snapshot(run_optimize=False)
            result.snapshot_action = (
                f"reloaded+{snap_status.action}" if result.snapshot_reload else snap_status.action
            )
            result.snapshot_generation = snap_status.generation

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
