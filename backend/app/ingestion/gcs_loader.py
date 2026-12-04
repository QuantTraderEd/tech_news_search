"""GCS blob discovery and fingerprint-based incremental JSON loader."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

from app.config import Settings, get_settings
from app.ingestion.local_loader import (
    YMD_DIR_RE,
    SourceFileItem,
    classify_data_filename,
    normalize_ymd,
    parse_scope,
)

_MAX_PER_DAY_LIST_CALLS = 31


def compute_gcs_fingerprint(blob: Any) -> str:
    """Compute a stable fingerprint from GCS blob metadata without downloading content."""
    md5_hash = getattr(blob, "md5_hash", None)
    if md5_hash:
        return f"md5:{md5_hash}"
    etag = getattr(blob, "etag", None)
    if etag:
        return f"etag:{etag}"
    generation = getattr(blob, "generation", None)
    if generation is not None:
        return f"gen:{generation}"
    updated = getattr(blob, "updated", None)
    size = getattr(blob, "size", 0)
    return f"meta:{updated}:{size}"


def _iter_date_range(ymd_from: str, ymd_to: str) -> list[str]:
    start = dt.datetime.strptime(ymd_from, "%Y%m%d").date()
    end = dt.datetime.strptime(ymd_to, "%Y%m%d").date()
    if start > end:
        raise ValueError(f"date_from ({ymd_from}) must be <= date_to ({ymd_to}).")
    days = (end - start).days + 1
    return [(start + dt.timedelta(days=offset)).strftime("%Y%m%d") for offset in range(days)]


def discover_gcs_files(
    settings: Settings | None = None,
    *,
    date_from: str | None = None,
    date_to: str | None = None,
    scope: str = "all",
    storage_client: Any | None = None,
) -> list[SourceFileItem]:
    """List GCS JSON blobs under news_data/{YYYYMMDD}/ with fingerprints for incremental sync."""
    cfg = settings or get_settings()
    ymd_from = normalize_ymd(date_from)
    ymd_to = normalize_ymd(date_to)
    if ymd_from and ymd_to and ymd_from > ymd_to:
        raise ValueError(f"date_from ({ymd_from}) must be <= date_to ({ymd_to}).")

    allowed_scopes = parse_scope(scope)

    client = storage_client
    if client is None:
        from google.cloud import storage

        client = storage.Client()
    bucket = client.bucket(cfg.gcs_bucket_name)
    base_prefix = cfg.gcs_news_data_prefix.strip("/")

    # Use per-day prefix queries for short bounded ranges, or a single scan for wider/full ranges.
    blobs: list[Any] = []
    if ymd_from and ymd_to:
        day_list = _iter_date_range(ymd_from, ymd_to)
        if len(day_list) <= _MAX_PER_DAY_LIST_CALLS:
            for ymd in day_list:
                blobs.extend(bucket.list_blobs(prefix=f"{base_prefix}/{ymd}/"))
        else:
            blobs.extend(bucket.list_blobs(prefix=f"{base_prefix}/"))
    else:
        blobs.extend(bucket.list_blobs(prefix=f"{base_prefix}/"))

    items: list[SourceFileItem] = []
    prefix_with_slash = f"{base_prefix}/" if base_prefix else ""

    for blob in blobs:
        blob_name: str = getattr(blob, "name", "") or ""
        if prefix_with_slash:
            if not blob_name.startswith(prefix_with_slash):
                continue
            rel_path = blob_name[len(prefix_with_slash) :]
        else:
            rel_path = blob_name

        parts = rel_path.split("/")
        if len(parts) != 2:
            continue
        folder_ymd, file_name = parts
        if not YMD_DIR_RE.match(folder_ymd):
            continue
        if ymd_from and folder_ymd < ymd_from:
            continue
        if ymd_to and folder_ymd > ymd_to:
            continue

        classified = classify_data_filename(file_name, default_ymd=folder_ymd)
        if classified is None:
            continue
        source_type, role, priority, base_ymd, media_code, category, user_or_ch = classified
        if source_type not in allowed_scopes:
            continue

        items.append(
            SourceFileItem(
                file_key=f"gcs:{blob_name}",
                file_name=file_name,
                source_type=source_type,
                file_role=role,
                base_ymd=base_ymd,
                fingerprint=compute_gcs_fingerprint(blob),
                priority=priority,
                media_code=media_code,
                category=category,
                channel_or_user=user_or_ch,
                gcs_blob=blob,
            )
        )

    items.sort(key=lambda item: (item.base_ymd, item.priority, item.file_name))
    return items


def load_gcs_json(item: SourceFileItem) -> Any:
    """Download and parse JSON payload from a GCS SourceFileItem."""
    if item.gcs_blob is None:
        raise ValueError(f"SourceFileItem '{item.file_key}' does not have a gcs_blob.")
    raw_bytes = item.gcs_blob.download_as_bytes()
    if isinstance(raw_bytes, bytes):
        text = raw_bytes.decode("utf-8")
    else:
        text = str(raw_bytes)
    return json.loads(text)
