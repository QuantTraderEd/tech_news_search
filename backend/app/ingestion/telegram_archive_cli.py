"""CLI tools for Telegram channels that re-posted a previous channel's archive after a migration.

Workflow for a newly migrated channel (see README "텔레그램 채널 이관 아카이브 일자 보정"):

1. ``scan``            Check that the channel's files carry archive date headers and are in chronological order.
2. (config.py)         Add ``new_channel -> previous_channel`` to ``TELEGRAM_ARCHIVE_MIGRATIONS``.
3. ``build-overrides`` Match archive posts with the previous channel / source channels to get exact times.
4. ``reindex``         Delete the channel's rows (and the previous channel's) and re-ingest its files.

Usage: ``python -m app.ingestion.telegram_archive_cli <command> --channel <name> [...]``
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from app.config import TELEGRAM_ARCHIVE_MIGRATIONS, Settings, get_settings
from app.db.connection import db_session, init_db
from app.ingestion.local_loader import TELEGRAM_FILENAME_RE
from app.ingestion.sync_service import SyncService
from app.ingestion.telegram_archive import (
    KST,
    AnchorMatchReport,
    ArchivePost,
    ReferenceMessage,
    is_archive_channel,
    load_archive_anchors,
    match_archive_anchors,
    normalize_channel_key,
    overrides_path,
    reference_messages_from_payload,
    restore_archive_posts,
    split_archive_messages,
)

logger = logging.getLogger(__name__)

PRIORITY_EXPLICIT = 0  # previous channel (GCS) and --reference files
PRIORITY_LOCAL = 1  # other tracked channels in the local telegram data dir


def channel_of_filename(file_name: str) -> str | None:
    match = TELEGRAM_FILENAME_RE.match(file_name)
    return match.group(1).lower() if match else None


def _channel_of_file_key(file_key: str) -> str | None:
    return channel_of_filename(re.split(r"[/:]", file_key)[-1])


def find_channel_files(settings: Settings, channel: str) -> list[Path]:
    """All local telegram_{channel}_{YYYYMMDD}.json files of a channel (case-insensitive)."""
    key = normalize_channel_key(channel)
    root = settings.telegram_local_data_dir
    if not root.is_dir():
        return []
    return sorted(
        path for path in root.rglob("telegram_*.json") if path.is_file() and channel_of_filename(path.name) == key
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_archive_payload(payload: list[Any], channel: str) -> dict[str, Any]:
    """Describe how a channel file would be restored (headers, chunks, date range and sources)."""
    split, dated = restore_archive_posts(payload, load_archive_anchors(normalize_channel_key(channel)))
    header_types = Counter(post.header.header_type for post in split.posts)
    dates = [post.header.archive_date for post in split.posts]
    inversions = sum(1 for earlier, later in zip(dates, dates[1:]) if later < earlier)
    by_month = Counter(post.header.archive_date.strftime("%Y-%m") for post in dated)
    return {
        "messages": len(payload),
        "empty_messages": split.empty_count,
        "archive_posts": len(split.posts),
        "header_original": header_types.get("original", 0),
        "header_forward": header_types.get("forward", 0),
        "continuation_chunks_merged": split.continuation_count,
        "header_only_posts_skipped": len(split.posts) - len(dated),
        "regular_messages": len(split.regular),
        "records_after_restore": len(dated) + len(split.regular),
        "archive_date_range": [min(dates).isoformat(), max(dates).isoformat()] if dates else None,
        "date_order_inversions": inversions,
        "date_source": dict(Counter(post.date_source for post in dated)),
        "posts_by_month": dict(sorted(by_month.items())),
    }


def collect_archive_posts(files: list[Path]) -> list[ArchivePost]:
    posts: list[ArchivePost] = []
    for path in files:
        payload = _load_json(path)
        if isinstance(payload, list):
            posts.extend(post for post in split_archive_messages(payload).posts if post.body)
    posts.sort(key=lambda post: (post.message_id is None, post.message_id or 0))
    return posts


def load_gcs_channel_payloads(
    settings: Settings,
    channel: str,
    *,
    storage_client: Any | None = None,
) -> list[tuple[str, Any]]:
    """Download every news_data/{YYYYMMDD}/telegram_{channel}_*.json payload from GCS."""
    client = storage_client
    if client is None:
        from google.cloud import storage

        client = storage.Client()
    bucket = client.bucket(settings.gcs_bucket_name)
    prefix = f"{settings.gcs_news_data_prefix.strip('/')}/"
    key = normalize_channel_key(channel)
    payloads: list[tuple[str, Any]] = []
    for blob in bucket.list_blobs(prefix=prefix):
        name = getattr(blob, "name", "") or ""
        if channel_of_filename(name.rsplit("/", 1)[-1]) != key:
            continue
        raw = blob.download_as_bytes()
        text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        payloads.append((name, json.loads(text)))
    return payloads


def _reference_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("telegram_*.json") if p.is_file())
    raise FileNotFoundError(f"Reference path not found: {path}")


def gather_references(
    settings: Settings,
    channel: str,
    *,
    gcs_channels: list[str],
    reference_paths: list[Path],
    include_local: bool,
    storage_client: Any | None = None,
) -> tuple[list[ReferenceMessage], list[str]]:
    """Collect reference messages (excluding the archive channel itself) and a description of their sources."""
    key = normalize_channel_key(channel)
    refs: list[ReferenceMessage] = []
    described: list[str] = []

    for gcs_channel in gcs_channels:
        payloads = load_gcs_channel_payloads(settings, gcs_channel, storage_client=storage_client)
        for _, payload in payloads:
            refs.extend(reference_messages_from_payload(payload, priority=PRIORITY_EXPLICIT))
        described.append(f"gcs:telegram_{normalize_channel_key(gcs_channel)}_*.json ({len(payloads)} files)")

    for path in reference_paths:
        files = [p for p in _reference_files(path) if channel_of_filename(p.name) != key]
        for file_path in files:
            refs.extend(reference_messages_from_payload(_load_json(file_path), priority=PRIORITY_EXPLICIT))
        described.append(f"path:{path.name} ({len(files)} files)")

    if include_local and settings.telegram_local_data_dir.is_dir():
        files = [
            p
            for p in _reference_files(settings.telegram_local_data_dir)
            if channel_of_filename(p.name) not in (None, key)
        ]
        for file_path in files:
            refs.extend(reference_messages_from_payload(_load_json(file_path), priority=PRIORITY_LOCAL))
        described.append(f"local:TELEGRAM_LOCAL_DATA_DIR ({len(files)} files)")

    return refs, described


def write_overrides_file(
    path: Path,
    *,
    channel: str,
    references: list[str],
    report: AnchorMatchReport,
) -> None:
    """Write anchors one per line so regenerated files diff cleanly."""
    header = {
        "channel": normalize_channel_key(channel),
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": "Exact original posting times of re-posted archive messages (message id -> time).",
        "references": references,
        "anchor_count": report.matched,
    }
    lines = ["{"]
    lines.extend(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}," for k, v in header.items())
    lines.append('  "anchors": {')
    entries = [
        f'    "{msg_id}": '
        + json.dumps(
            {"published_at": anchor.published_at.isoformat(), "origin_url": anchor.origin_url},
            ensure_ascii=False,
        )
        for msg_id, anchor in sorted(report.anchors.items())
    ]
    if entries:
        lines.append(",\n".join(entries))
    lines.append("  }")
    lines.append("}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_overrides(
    settings: Settings,
    channel: str,
    *,
    files: list[Path] | None = None,
    gcs_channels: list[str] | None = None,
    reference_paths: list[Path] | None = None,
    include_local: bool = True,
    output: Path | None = None,
    dry_run: bool = False,
    storage_client: Any | None = None,
) -> dict[str, Any]:
    archive_files = files or find_channel_files(settings, channel)
    if not archive_files:
        raise FileNotFoundError(f"No local files found for channel '{channel}'.")
    posts = collect_archive_posts(archive_files)
    refs, described = gather_references(
        settings,
        channel,
        gcs_channels=gcs_channels or [],
        reference_paths=reference_paths or [],
        include_local=include_local,
        storage_client=storage_client,
    )
    report = match_archive_anchors(posts, refs)
    target = output or overrides_path(channel)
    if not dry_run:
        write_overrides_file(target, channel=channel, references=described, report=report)
        load_archive_anchors.cache_clear()

    anchor_days = Counter(a.published_at.astimezone(KST).strftime("%Y-%m") for a in report.anchors.values())
    return {
        "channel": normalize_channel_key(channel),
        "archive_files": [str(p) for p in archive_files],
        "archive_posts_with_body": report.posts,
        "reference_messages": len(refs),
        "references": described,
        "matched": report.matched,
        "short_body": report.short_body,
        "unmatched": report.unmatched,
        "date_mismatch": report.date_mismatch,
        "ambiguous": report.ambiguous,
        "out_of_order_dropped": report.out_of_order,
        "matched_by_month": dict(sorted(anchor_days.items())),
        "output": None if dry_run else str(target),
    }


def reindex_channel(
    settings: Settings,
    channel: str,
    *,
    source: str = "local",
    embed: bool = False,
    max_embed: int | None = None,
    dry_run: bool = False,
    storage_client: Any | None = None,
    embedder: Any | None = None,
) -> dict[str, Any]:
    """Delete the channel's rows (and its previous channel's) and re-ingest the channel's files."""
    key = normalize_channel_key(channel)
    targets = {key}
    previous = TELEGRAM_ARCHIVE_MIGRATIONS.get(key)
    if previous:
        targets.add(previous)
    ordered = tuple(sorted(targets))
    placeholders = ",".join("?" * len(ordered))

    init_db(settings.db_path, settings=settings)
    with db_session(settings.db_path, settings=settings, commit=not dry_run) as conn:
        rows_before = {
            row["source"]: row["n"]
            for row in conn.execute(
                f"SELECT source, COUNT(*) AS n FROM contents "
                f"WHERE source_type = 'telegram' AND source IN ({placeholders}) GROUP BY source",
                ordered,
            )
        }
        file_keys = [
            row["file_key"]
            for row in conn.execute("SELECT file_key FROM synced_files WHERE source_type = 'telegram'")
            if _channel_of_file_key(row["file_key"]) in targets
        ]
        if not dry_run:
            conn.execute(
                f"DELETE FROM contents WHERE source_type = 'telegram' AND source IN ({placeholders})",
                ordered,
            )
            conn.executemany("DELETE FROM synced_files WHERE file_key = ?", [(fk,) for fk in file_keys])

    summary: dict[str, Any] = {
        "channel": key,
        "archive_channel_configured": is_archive_channel(key),
        "target_sources": list(ordered),
        "rows_before": rows_before,
        "synced_files_reset": file_keys,
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    service = SyncService(settings, storage_client=storage_client, embedder=embedder)
    sync_kwargs: dict[str, Any] = {
        "scope": "telegram",
        "upload_snapshot": False,
        "embed": embed,
        "max_embed": max_embed,
    }
    result = service.sync_gcs(**sync_kwargs) if source == "gcs" else service.sync_local(**sync_kwargs)

    with db_session(settings.db_path, settings=settings) as conn:
        rows_after = {
            row["source"]: row["n"]
            for row in conn.execute(
                f"SELECT source, COUNT(*) AS n FROM contents "
                f"WHERE source_type = 'telegram' AND source IN ({placeholders}) GROUP BY source",
                ordered,
            )
        }
    summary.update(
        {
            "sync_source": result.sync_source,
            "processed_files": result.processed_files,
            "inserted_count": result.inserted_count,
            "skipped_records": result.skipped_records,
            "embedded_count": result.embedded_count,
            "rows_after": rows_after,
            "errors": result.errors,
        }
    )
    return summary


def _print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Tools for Telegram channels that re-posted a previous channel's archive (channel migration)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="Report archive headers, merged chunks and restorable dates per file")
    scan.add_argument("--channel", required=True)
    scan.add_argument("--file", action="append", type=Path, help="Specific JSON file (default: all local files)")

    build = sub.add_parser("build-overrides", help="Match archive posts with original messages for exact times")
    build.add_argument("--channel", required=True)
    build.add_argument("--file", action="append", type=Path, help="Archive JSON file (default: all local files)")
    build.add_argument(
        "--gcs-channel",
        action="append",
        default=[],
        help="Channel whose GCS files are references, e.g. the previous channel (repeatable)",
    )
    build.add_argument(
        "--reference",
        action="append",
        type=Path,
        default=[],
        help="Reference JSON file or directory of telegram_*.json files (repeatable)",
    )
    build.add_argument(
        "--no-local-reference",
        action="store_true",
        help="Do not use other channels in TELEGRAM_LOCAL_DATA_DIR as references",
    )
    build.add_argument("--output", type=Path, default=None, help="Output path (default: overrides dir)")
    build.add_argument("--dry-run", action="store_true", help="Report matches without writing the file")

    reindex = sub.add_parser("reindex", help="Delete and re-ingest a channel (and its previous channel)")
    reindex.add_argument("--channel", required=True)
    reindex.add_argument("--source", choices=("local", "gcs"), default="local")
    reindex.add_argument("--embed", action="store_true", help="Generate embeddings after re-ingesting")
    reindex.add_argument("--max-embed", type=int, default=None)
    reindex.add_argument("--dry-run", action="store_true", help="Show what would be deleted")

    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "scan":
        files = args.file or find_channel_files(settings, args.channel)
        if not files:
            logger.error("No local files found for channel '%s'.", args.channel)
            return 1
        report = {
            "channel": normalize_channel_key(args.channel),
            "archive_channel_configured": is_archive_channel(args.channel),
            "files": {str(path): summarize_archive_payload(_load_json(path), args.channel) for path in files},
        }
        _print(report)
        return 0

    if args.command == "build-overrides":
        _print(
            build_overrides(
                settings,
                args.channel,
                files=args.file,
                gcs_channels=args.gcs_channel,
                reference_paths=args.reference,
                include_local=not args.no_local_reference,
                output=args.output,
                dry_run=args.dry_run,
            )
        )
        return 0

    if not is_archive_channel(args.channel):
        logger.warning(
            "'%s' is not in TELEGRAM_ARCHIVE_MIGRATIONS; it will be re-ingested without date restoration.",
            args.channel,
        )
    summary = reindex_channel(
        settings,
        args.channel,
        source=args.source,
        embed=args.embed,
        max_embed=args.max_embed,
        dry_run=args.dry_run,
    )
    _print(summary)
    return 1 if summary.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
