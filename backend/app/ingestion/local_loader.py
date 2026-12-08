"""Local filesystem discovery and JSON loading for MCP (News/Twitter) and Telegram data."""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from app.config import NEWS_FILE_METADATA, TELEGRAM_EXCLUDED_CHANNELS, Settings, get_settings

FileRole = Literal[
    "news_articles",
    "news_summary",
    "twitter_posts",
    "twitter_summary_agg",
    "twitter_summary",
    "telegram_messages",
]

SourceType = Literal["news", "twitter", "telegram"]

TELEGRAM_FILENAME_RE = re.compile(r"^telegram_(.+)_(\d{8})\.json$")
YMD_DIR_RE = re.compile(r"^\d{8}$")

_VALID_SCOPES = {"news", "twitter", "telegram"}


@dataclass(frozen=True)
class SourceFileItem:
    """Metadata descriptor for a single local or GCS JSON source file."""

    file_key: str
    file_name: str
    source_type: SourceType
    file_role: FileRole
    base_ymd: str
    fingerprint: str
    priority: int
    media_code: str | None = None
    category: str | None = None
    channel_or_user: str | None = None
    local_path: Path | None = None
    gcs_blob: Any | None = None


def source_file_sort_key(item: SourceFileItem) -> tuple[str, int, str, str]:
    """Strict total-order key for deterministic paging across local and GCS runs."""
    return (item.base_ymd, item.priority, item.file_name, item.file_key)


def encode_file_cursor(item: SourceFileItem) -> str:
    """Serialize a SourceFileItem's sort position into an opaque, deterministic cursor token."""
    return f"{item.base_ymd}|{item.priority:04d}|{item.file_name}|{item.file_key}"


def slice_items_after_cursor(items: list[SourceFileItem], cursor: str | None) -> list[SourceFileItem]:
    """Return only items strictly after ``cursor`` in deterministic ``source_file_sort_key`` order.

    Accepts either an encoded ``base_ymd|priority|file_name|file_key`` token (works even if the
    cursor item disappeared on a re-scan) or a raw ``file_key`` string.
    """
    if not cursor:
        return list(items)
    parts = cursor.split("|", 3)
    if len(parts) == 4:
        try:
            cursor_key = (parts[0], int(parts[1]), parts[2], parts[3])
            return [item for item in items if source_file_sort_key(item) > cursor_key]
        except ValueError:
            pass
    for idx, item in enumerate(items):
        if item.file_key == cursor:
            return list(items[idx + 1 :])
    return list(items)


def normalize_ymd(raw_date: str | None) -> str | None:
    """Normalize 'YYYY-MM-DD' or 'YYYYMMDD' to 'YYYYMMDD', validating calendar date."""
    if raw_date is None or not raw_date.strip():
        return None
    compact = raw_date.strip().replace("-", "")
    if not YMD_DIR_RE.match(compact):
        raise ValueError(f"Invalid date '{raw_date}'. Expected YYYYMMDD or YYYY-MM-DD.")
    dt.datetime.strptime(compact, "%Y%m%d")
    return compact


def parse_scope(scope: str | None) -> set[SourceType]:
    """Parse scope string ('all' or comma-separated 'news,twitter,telegram')."""
    raw = (scope or "all").strip().lower()
    if not raw or raw == "all":
        return {"news", "twitter", "telegram"}
    parsed: set[SourceType] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if token not in _VALID_SCOPES:
            raise ValueError(f"Unsupported content scope '{token}'. Expected all/news/twitter/telegram.")
        parsed.add(token)  # type: ignore[arg-type]
    return parsed or {"news", "twitter", "telegram"}


def classify_data_filename(
    file_name: str,
    *,
    default_ymd: str,
) -> tuple[SourceType, FileRole, int, str, str | None, str | None, str | None] | None:
    """Classify a collector JSON filename into (source_type, role, priority, base_ymd, media, category, user_or_channel)."""
    if not file_name.endswith(".json"):
        return None

    if file_name in NEWS_FILE_METADATA:
        media_code, category = NEWS_FILE_METADATA[file_name]
        return ("news", "news_articles", 10, default_ymd, media_code, category, None)

    if file_name == "summarized_news.json":
        return ("news", "news_summary", 20, default_ymd, None, None, None)

    if file_name == "summarized_posts_agg.json":
        return ("twitter", "twitter_summary_agg", 20, default_ymd, None, None, None)

    if file_name == "summarized_posts.json":
        return ("twitter", "twitter_summary", 30, default_ymd, None, None, None)

    if file_name.endswith("_posts.json") and not file_name.startswith("summarized"):
        username = file_name[: -len("_posts.json")]
        if username:
            return ("twitter", "twitter_posts", 10, default_ymd, None, None, username)

    tele_match = TELEGRAM_FILENAME_RE.match(file_name)
    if tele_match:
        channel = tele_match.group(1)
        ymd = tele_match.group(2)
        if channel.lower() in TELEGRAM_EXCLUDED_CHANNELS:
            # Superseded by a migrated channel's archive; indexing it would duplicate posts.
            return None
        return ("telegram", "telegram_messages", 10, ymd, None, None, channel)

    return None


def compute_local_fingerprint(path: Path) -> str:
    """Build a fast fingerprint from mtime_ns and byte size."""
    st = path.stat()
    return f"mtime:{st.st_mtime_ns}:{st.st_size}"


def _within_date_range(ymd: str, date_from: str | None, date_to: str | None) -> bool:
    if date_from and ymd < date_from:
        return False
    if date_to and ymd > date_to:
        return False
    return True


def discover_local_files(
    settings: Settings | None = None,
    *,
    date_from: str | None = None,
    date_to: str | None = None,
    scope: str = "all",
) -> list[SourceFileItem]:
    """Discover local JSON files from both tech_news_summary_mcp/data and tech_news_telegram/data."""
    cfg = settings or get_settings()
    ymd_from = normalize_ymd(date_from)
    ymd_to = normalize_ymd(date_to)
    allowed_scopes = parse_scope(scope)

    items: list[SourceFileItem] = []

    # 1. tech_news_summary_mcp/data (flat directory holding latest News & X batch files)
    mcp_dir = cfg.mcp_local_data_dir
    if mcp_dir.is_dir():
        for entry in sorted(mcp_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_file():
                continue
            mtime_ymd = dt.datetime.fromtimestamp(entry.stat().st_mtime, tz=dt.timezone.utc).strftime(
                "%Y%m%d"
            )
            classified = classify_data_filename(entry.name, default_ymd=mtime_ymd)
            if classified is None:
                continue
            source_type, role, priority, base_ymd, media_code, category, user_or_ch = classified
            if source_type not in allowed_scopes:
                continue
            items.append(
                SourceFileItem(
                    file_key=f"local:mcp:{entry.name}",
                    file_name=entry.name,
                    source_type=source_type,
                    file_role=role,
                    base_ymd=base_ymd,
                    fingerprint=compute_local_fingerprint(entry),
                    priority=priority,
                    media_code=media_code,
                    category=category,
                    channel_or_user=user_or_ch,
                    local_path=entry,
                )
            )

    # 2. tech_news_telegram/data/{YYYYMMDD}/telegram_{channel}_{YYYYMMDD}.json
    tele_dir = cfg.telegram_local_data_dir
    if "telegram" in allowed_scopes and tele_dir.is_dir():
        for child in sorted(tele_dir.iterdir(), key=lambda p: p.name):
            if child.is_dir() and YMD_DIR_RE.match(child.name):
                folder_ymd = child.name
                if not _within_date_range(folder_ymd, ymd_from, ymd_to):
                    continue
                for entry in sorted(child.iterdir(), key=lambda p: p.name):
                    if not entry.is_file():
                        continue
                    classified = classify_data_filename(entry.name, default_ymd=folder_ymd)
                    if classified is None:
                        continue
                    source_type, role, priority, base_ymd, media_code, category, user_or_ch = classified
                    if source_type not in allowed_scopes:
                        continue
                    if not _within_date_range(base_ymd, ymd_from, ymd_to):
                        continue
                    items.append(
                        SourceFileItem(
                            file_key=f"local:telegram:{folder_ymd}/{entry.name}",
                            file_name=entry.name,
                            source_type=source_type,
                            file_role=role,
                            base_ymd=base_ymd,
                            fingerprint=compute_local_fingerprint(entry),
                            priority=priority,
                            media_code=media_code,
                            category=category,
                            channel_or_user=user_or_ch,
                            local_path=entry,
                        )
                    )
            elif child.is_file():
                classified = classify_data_filename(child.name, default_ymd="")
                if classified is None:
                    continue
                source_type, role, priority, base_ymd, media_code, category, user_or_ch = classified
                if source_type not in allowed_scopes:
                    continue
                if base_ymd and not _within_date_range(base_ymd, ymd_from, ymd_to):
                    continue
                items.append(
                    SourceFileItem(
                        file_key=f"local:telegram:{child.name}",
                        file_name=child.name,
                        source_type=source_type,
                        file_role=role,
                        base_ymd=base_ymd,
                        fingerprint=compute_local_fingerprint(child),
                        priority=priority,
                        media_code=media_code,
                        category=category,
                        channel_or_user=user_or_ch,
                        local_path=child,
                    )
                )

    items.sort(key=source_file_sort_key)
    return items


def load_local_json(item: SourceFileItem) -> Any:
    """Read and parse JSON payload from a local SourceFileItem."""
    if item.local_path is None:
        raise ValueError(f"SourceFileItem '{item.file_key}' does not have a local_path.")
    return json.loads(item.local_path.read_text(encoding="utf-8"))
