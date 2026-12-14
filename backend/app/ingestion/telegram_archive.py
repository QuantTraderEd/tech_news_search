"""Restore original posting dates for Telegram channels that re-posted a previous channel's archive.

After a channel migration the owner re-posted months of history into the new channel within a few hours,
so the collector stored every re-posted message under the re-post day. Each re-posted message starts
with the original date (KST) in its first line:

    🗓 2026.01.13 원문                              (the owner's own post)
    ↪️ 딘스티커 Dean's Ticker 에서 전달 · 2026.11.03   (a forwarded post)

Rules applied to channels listed in ``TELEGRAM_ARCHIVE_MIGRATIONS``
(analysis: doc/analysis/ANALYSIS_TELEGRAM_AETHER_ARCHIVE_DATE_20261205.md):

1. Messages are processed in id order; the migration kept the original chronological order.
2. A message whose first line is an archive header starts a new archive post dated by that header.
3. Header-less messages sent within ``CONTINUATION_MAX_GAP`` of the open post are chunks of a long post
   split by Telegram length limits, and are merged into it. Empty album sub-messages only extend it.
4. The header line is removed from the body and kept in metadata; header-only posts are skipped.
5. Time of day: the exact original time from the channel's overrides file when matched, otherwise
   interpolated between exact times of the same KST day, otherwise KST noon + sequence seconds.
6. Every other message (e.g. regular posts after the migration) keeps its own date.
"""

from __future__ import annotations

import bisect
import datetime as dt
import itertools
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Literal

from app.config import TELEGRAM_ARCHIVE_MIGRATIONS
from app.ingestion.normalizer import NormalizedContent, normalize_telegram_message

KST = dt.timezone(dt.timedelta(hours=9))
CONTINUATION_MAX_GAP = dt.timedelta(seconds=60)
OVERRIDES_DIR = Path(__file__).resolve().with_name("telegram_archive_overrides")

MATCH_KEY_LENGTH = 60
MIN_MATCH_KEY_LENGTH = 10

_ORIGINAL_HEADER_RE = re.compile(
    r"^\U0001F5D3️?\s*(?P<y>\d{4})\.(?P<m>\d{1,2})\.(?P<d>\d{1,2})\s*원문$"
)
_FORWARD_HEADER_RE = re.compile(
    r"^↪️?\s*(?P<src>.+?)\s*에서 전달\s*·\s*(?P<y>\d{4})\.(?P<m>\d{1,2})\.(?P<d>\d{1,2})$"
)
_MATCH_KEY_STRIP_RE = re.compile(r"\W+")

HeaderType = Literal["original", "forward"]
DateSource = Literal["origin_match", "archive_interpolated", "archive_header"]


@dataclass(frozen=True)
class ArchiveHeader:
    """Archive date header parsed from the first line of a re-posted message."""

    header_type: HeaderType
    archive_date: dt.date
    raw_line: str
    forwarded_from: str | None
    body: str


@dataclass(frozen=True)
class ArchiveAnchor:
    """Exact original posting time of an archive post, found in the previous channel or a source channel."""

    published_at: dt.datetime
    origin_url: str | None = None


@dataclass
class ArchivePost:
    """One original post rebuilt from its header message and any split continuation chunks."""

    header: ArchiveHeader
    primary: dict[str, Any]
    parts: list[str]
    message_ids: list[int | None]
    last_time: dt.datetime | None
    published_at: dt.datetime | None = None
    date_source: DateSource | None = None
    origin_url: str | None = None

    @property
    def message_id(self) -> int | None:
        return self.message_ids[0]

    @property
    def body(self) -> str:
        return "\n".join(part for part in self.parts if part)


@dataclass
class ArchiveSplitResult:
    """Messages of one channel file separated into archive posts and regular messages."""

    posts: list[ArchivePost] = field(default_factory=list)
    regular: list[dict[str, Any]] = field(default_factory=list)
    empty_count: int = 0
    continuation_count: int = 0
    invalid_count: int = 0


def normalize_channel_key(channel: str | None) -> str:
    return (channel or "").strip().lstrip("@").lower()


def is_archive_channel(channel: str | None) -> bool:
    """Return True when the channel re-posted a previous channel's archive (config-driven)."""
    return normalize_channel_key(channel) in TELEGRAM_ARCHIVE_MIGRATIONS


def parse_archive_header(text: str | None) -> ArchiveHeader | None:
    """Parse a '🗓 YYYY.MM.DD 원문' or '↪️ {source} 에서 전달 · YYYY.MM.DD' first line."""
    stripped = (text or "").replace("\xa0", " ").strip()
    if not stripped:
        return None
    first_line, _, rest = stripped.partition("\n")
    first_line = first_line.strip()

    header_type: HeaderType = "original"
    forwarded_from: str | None = None
    match = _ORIGINAL_HEADER_RE.match(first_line)
    if match is None:
        match = _FORWARD_HEADER_RE.match(first_line)
        if match is None:
            return None
        header_type = "forward"
        forwarded_from = match.group("src").strip()

    try:
        archive_date = dt.date(int(match.group("y")), int(match.group("m")), int(match.group("d")))
    except ValueError:
        return None
    return ArchiveHeader(
        header_type=header_type,
        archive_date=archive_date,
        raw_line=first_line,
        forwarded_from=forwarded_from,
        body=rest.strip(),
    )


def parse_utc_datetime(raw: Any) -> dt.datetime | None:
    """Parse an ISO-8601 timestamp into an aware UTC datetime (naive values are treated as UTC)."""
    value = str(raw or "").strip()
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _message_id(raw: dict[str, Any]) -> int | None:
    try:
        return int(raw.get("id"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _within_gap(previous: dt.datetime | None, current: dt.datetime | None) -> bool:
    if previous is None or current is None:
        return False
    return dt.timedelta(0) <= current - previous <= CONTINUATION_MAX_GAP


def split_archive_messages(messages: Iterable[Any]) -> ArchiveSplitResult:
    """Group one channel file's messages into archive posts (header + chunks) and regular messages."""
    result = ArchiveSplitResult()
    indexed: list[tuple[int, dict[str, Any]]] = []
    for position, raw in enumerate(messages):
        if isinstance(raw, dict):
            indexed.append((position, raw))
        else:
            result.invalid_count += 1

    # Collector files are newest-first; the archive must be read oldest-first.
    def sort_key(item: tuple[int, dict[str, Any]]) -> tuple[int, int]:
        msg_id = _message_id(item[1])
        return (0, msg_id) if msg_id is not None else (1, item[0])

    current: ArchivePost | None = None
    for _, raw in sorted(indexed, key=sort_key):
        text = str(raw.get("text") or "").replace("\xa0", " ").strip()
        msg_time = parse_utc_datetime(raw.get("date"))
        msg_id = _message_id(raw)

        header = parse_archive_header(text)
        if header is not None:
            current = ArchivePost(
                header=header,
                primary=raw,
                parts=[header.body] if header.body else [],
                message_ids=[msg_id],
                last_time=msg_time,
            )
            result.posts.append(current)
            continue

        in_open_post = current is not None and _within_gap(current.last_time, msg_time)
        if not text:
            result.empty_count += 1
            if in_open_post:
                current.last_time = msg_time  # type: ignore[union-attr]
            else:
                current = None
            continue

        if in_open_post:
            current.parts.append(text)  # type: ignore[union-attr]
            current.message_ids.append(msg_id)  # type: ignore[union-attr]
            current.last_time = msg_time  # type: ignore[union-attr]
            result.continuation_count += 1
            continue

        current = None
        result.regular.append(raw)

    return result


def assign_archive_times(posts: list[ArchivePost], anchors: dict[int, ArchiveAnchor]) -> None:
    """Set published_at/date_source on posts (in id order) from exact anchors and header dates."""
    for archive_date, group_iter in itertools.groupby(posts, key=lambda post: post.header.archive_date):
        group = list(group_iter)
        day_start = dt.datetime.combine(archive_date, dt.time(0, 0), tzinfo=KST)
        day_end = day_start + dt.timedelta(days=1) - dt.timedelta(seconds=1)

        anchored: list[int] = []
        last_anchor_time: dt.datetime | None = None
        for index, post in enumerate(group):
            anchor = anchors.get(post.message_id) if post.message_id is not None else None
            if anchor is None or anchor.published_at.astimezone(KST).date() != archive_date:
                continue
            if last_anchor_time is not None and anchor.published_at < last_anchor_time:
                continue
            post.published_at = anchor.published_at
            post.date_source = "origin_match"
            post.origin_url = anchor.origin_url
            anchored.append(index)
            last_anchor_time = anchor.published_at

        if not anchored:
            noon = dt.datetime.combine(archive_date, dt.time(12, 0), tzinfo=KST)
            for seq, post in enumerate(group):
                post.published_at = noon + dt.timedelta(seconds=seq)
                post.date_source = "archive_header"
            continue

        bounds = [(-1, day_start)] + [(i, group[i].published_at) for i in anchored] + [(len(group), day_end)]
        for (lo_index, lo_time), (hi_index, hi_time) in zip(bounds, bounds[1:]):
            span = hi_index - lo_index
            for step in range(1, span):
                post = group[lo_index + step]
                post.published_at = (lo_time + (hi_time - lo_time) * (step / span)).replace(microsecond=0)  # type: ignore[operator]
                post.date_source = "archive_interpolated"

    for post in posts:
        if post.published_at is not None:
            post.published_at = post.published_at.astimezone(dt.timezone.utc)


def overrides_path(channel: str) -> Path:
    return OVERRIDES_DIR / f"{normalize_channel_key(channel)}.json"


def parse_anchor_payload(payload: Any) -> dict[int, ArchiveAnchor]:
    """Parse the 'anchors' map of an overrides file: {message_id: {published_at, origin_url}}."""
    anchors: dict[int, ArchiveAnchor] = {}
    raw_anchors = payload.get("anchors") if isinstance(payload, dict) else None
    if not isinstance(raw_anchors, dict):
        return anchors
    for key, value in raw_anchors.items():
        if not isinstance(value, dict):
            continue
        try:
            msg_id = int(key)
        except ValueError:
            continue
        published_at = parse_utc_datetime(value.get("published_at"))
        if published_at is None:
            continue
        origin_url = value.get("origin_url")
        anchors[msg_id] = ArchiveAnchor(published_at, str(origin_url) if origin_url else None)
    return anchors


@lru_cache(maxsize=None)
def load_archive_anchors(channel: str) -> dict[int, ArchiveAnchor]:
    """Load exact original times for a channel's archive posts (empty when no overrides file exists)."""
    path = overrides_path(channel)
    if not path.is_file():
        return {}
    return parse_anchor_payload(json.loads(path.read_text(encoding="utf-8")))


def archive_metadata(post: ArchivePost) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "date_source": post.date_source,
        "archive_header_type": post.header.header_type,
        "archive_header_date": post.header.archive_date.isoformat(),
        "archive_header_raw": post.header.raw_line,
        "migrated_at": str(post.primary.get("date") or ""),
    }
    if post.header.forwarded_from:
        meta["forwarded_from"] = post.header.forwarded_from
    merged_ids = [msg_id for msg_id in post.message_ids[1:] if msg_id is not None]
    if merged_ids:
        meta["merged_message_ids"] = merged_ids
    if post.origin_url:
        meta["origin_url"] = post.origin_url
    return meta


def restore_archive_posts(
    messages: Iterable[Any],
    anchors: dict[int, ArchiveAnchor],
) -> tuple[ArchiveSplitResult, list[ArchivePost]]:
    """Split a channel file and date every archive post that has a body; returns (split, dated_posts)."""
    split = split_archive_messages(messages)
    dated = [post for post in split.posts if post.body]
    assign_archive_times(dated, anchors)
    return split, dated


def normalize_archive_channel_messages(
    messages: Iterable[Any],
    *,
    channel_name: str,
    collected_ymd: str,
    anchors: dict[int, ArchiveAnchor] | None = None,
) -> tuple[list[NormalizedContent], int]:
    """Normalize a migrated channel's file with restored dates; returns (records, skipped_count)."""
    if anchors is None:
        anchors = load_archive_anchors(normalize_channel_key(channel_name))
    split, dated = restore_archive_posts(messages, anchors)

    records: list[NormalizedContent] = []
    header_only = len(split.posts) - len(dated)
    skipped = split.invalid_count + split.empty_count + header_only

    for post in dated:
        raw = dict(post.primary)
        raw["text"] = post.body
        raw["date"] = post.published_at.isoformat()  # type: ignore[union-attr]
        # The joined body differs from the first message's text, so its AI summary does not apply.
        raw.pop("summary", None)
        rec = normalize_telegram_message(raw, channel_name=channel_name, collected_ymd=collected_ymd)
        if rec is None:
            skipped += 1
            continue
        records.append(replace(rec, metadata={**rec.metadata, **archive_metadata(post)}))

    for raw in split.regular:
        rec = normalize_telegram_message(raw, channel_name=channel_name, collected_ymd=collected_ymd)
        if rec is None:
            skipped += 1
        else:
            records.append(rec)

    return records, skipped


# --- Exact-time matching against the previous channel / source channels (used by the CLI) ---


def match_key(text: str | None) -> str:
    """Comparable key: first characters of the text with punctuation, spaces and emoji removed."""
    return _MATCH_KEY_STRIP_RE.sub("", text or "")[:MATCH_KEY_LENGTH]


@dataclass(frozen=True)
class ReferenceMessage:
    """A message from the previous channel or a source channel, used to find exact posting times."""

    key: str
    published_at: dt.datetime
    url: str
    priority: int = 0


@dataclass
class AnchorMatchReport:
    anchors: dict[int, ArchiveAnchor] = field(default_factory=dict)
    posts: int = 0
    short_body: int = 0
    unmatched: int = 0
    date_mismatch: int = 0
    ambiguous: int = 0
    out_of_order: int = 0

    @property
    def matched(self) -> int:
        return len(self.anchors)


def reference_messages_from_payload(payload: Any, *, priority: int) -> list[ReferenceMessage]:
    """Build ReferenceMessage entries from a telegram_{channel}_{YYYYMMDD}.json payload."""
    refs: list[ReferenceMessage] = []
    if not isinstance(payload, list):
        return refs
    for raw in payload:
        if not isinstance(raw, dict):
            continue
        key = match_key(str(raw.get("text") or ""))
        published_at = parse_utc_datetime(raw.get("date"))
        if len(key) < MIN_MATCH_KEY_LENGTH or published_at is None:
            continue
        refs.append(ReferenceMessage(key, published_at, str(raw.get("url") or ""), priority))
    return refs


def _longest_non_decreasing(items: list[tuple[int, ArchiveAnchor]]) -> list[tuple[int, ArchiveAnchor]]:
    """Keep the longest subsequence (in message order) whose times never go backwards."""
    tail_times: list[float] = []
    tail_positions: list[int] = []
    previous = [-1] * len(items)
    for position, (_, anchor) in enumerate(items):
        value = anchor.published_at.timestamp()
        slot = bisect.bisect_right(tail_times, value)
        if slot > 0:
            previous[position] = tail_positions[slot - 1]
        if slot == len(tail_times):
            tail_times.append(value)
            tail_positions.append(position)
        else:
            tail_times[slot] = value
            tail_positions[slot] = position

    kept: list[tuple[int, ArchiveAnchor]] = []
    cursor = tail_positions[-1] if tail_positions else -1
    while cursor != -1:
        kept.append(items[cursor])
        cursor = previous[cursor]
    kept.reverse()
    return kept


def match_archive_anchors(posts: list[ArchivePost], references: Iterable[ReferenceMessage]) -> AnchorMatchReport:
    """Find exact original times for archive posts whose body matches a reference message of the same KST day.

    Lower ``priority`` wins (previous channel before source channels); ties with different messages are
    treated as ambiguous and skipped. Matches that would break chronological order are dropped.
    """
    index: dict[str, list[ReferenceMessage]] = defaultdict(list)
    for ref in references:
        index[ref.key].append(ref)

    report = AnchorMatchReport()
    matched: list[tuple[int, ArchiveAnchor]] = []
    for post in posts:
        if not post.body or post.message_id is None:
            continue
        report.posts += 1
        key = match_key(post.body)
        if len(key) < MIN_MATCH_KEY_LENGTH:
            report.short_body += 1
            continue
        same_key = index.get(key, [])
        candidates = [
            ref for ref in same_key if ref.published_at.astimezone(KST).date() == post.header.archive_date
        ]
        if not candidates:
            if same_key:
                report.date_mismatch += 1
            else:
                report.unmatched += 1
            continue
        best = min(ref.priority for ref in candidates)
        top = {(ref.published_at, ref.url) for ref in candidates if ref.priority == best}
        if len(top) > 1:
            report.ambiguous += 1
            continue
        published_at, url = top.pop()
        matched.append((post.message_id, ArchiveAnchor(published_at, url or None)))

    kept = _longest_non_decreasing(matched)
    report.out_of_order = len(matched) - len(kept)
    report.anchors = dict(kept)
    return report
