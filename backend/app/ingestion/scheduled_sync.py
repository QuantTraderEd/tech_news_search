"""Pure helpers for the scheduled sync endpoint: date window, run verdict, and the one-line run log (F4-1)."""

from __future__ import annotations

import re
import datetime as dt
from typing import Literal, Callable
from dataclasses import dataclass

from app.ingestion.sync_service import SyncResult

# Fixed offset: Korea has no DST, so this does not depend on zoneinfo/tzdata.
KST = dt.timezone(dt.timedelta(hours=9))

_JOB_NAME_MAX_LEN = 80
_JOB_NAME_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_.-]")

# Log field name -> how to read it from the sync result, in output order.
_LOG_METRICS: dict[str, Callable[[SyncResult], int | str]] = {
    "scanned": lambda r: r.scanned_files,
    "processed": lambda r: r.processed_files,
    "inserted": lambda r: r.inserted_count,
    "updated": lambda r: r.updated_count,
    "embedded": lambda r: r.embedded_count,
    "chunk_embedded": lambda r: r.chunk_embedded_count,
    "remaining_files": lambda r: r.remaining_files,
    "remaining_embeds": lambda r: r.remaining_embeds,
    "remaining_chunk_docs": lambda r: r.remaining_chunk_docs,
    "errors": lambda r: len(r.errors),
    "snapshot": lambda r: r.snapshot_action or "-",
    "elapsed_ms": lambda r: int(r.elapsed_ms),
}


@dataclass(frozen=True)
class RunVerdict:
    """Outcome of a finished scheduled run and the reasons behind it."""

    status: Literal["ok", "partial", "error"]
    reasons: tuple[str, ...]


def resolve_window(now_utc: dt.datetime, lookback_days: int) -> tuple[str, str]:
    """Return the (date_from, date_to) YYYYMMDD folders ending on today's date in Korea."""
    if now_utc.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware")
    today = now_utc.astimezone(KST).date()
    return (today - dt.timedelta(days=lookback_days)).strftime("%Y%m%d"), today.strftime("%Y%m%d")


def classify(result: SyncResult) -> RunVerdict:
    """Judge a finished (non dry-run) sync: any error wins, then any leftover work, otherwise ok."""
    checks = (
        ("errors", bool(result.errors)),
        ("remaining_files", result.has_more_files),
        ("remaining_embeds", result.has_more_embeds),
        ("remaining_chunk_docs", result.remaining_chunk_docs > 0),
        ("rate_limited", result.retry_after_sec is not None),
    )
    reasons = tuple(name for name, hit in checks if hit)
    if result.errors:
        return RunVerdict("error", reasons)
    return RunVerdict("partial" if reasons else "ok", reasons)


def clean_job_name(raw: str | None) -> str:
    """Make the X-CloudScheduler-JobName header safe to log as a single token ("-" when absent)."""
    name = (raw or "").strip()
    return _JOB_NAME_UNSAFE_RE.sub("_", name)[:_JOB_NAME_MAX_LEN] or "-"


def render_log_line(
    *,
    status: str,
    caller: str,
    window: tuple[str, str],
    result: SyncResult | None,
    notify: str,
    job: str,
) -> str:
    """Render the per-run log line; runs without a result (busy, conflict, failed) show "-" for every metric."""
    fields = {
        "status": status,
        "caller": caller,
        "window": f"{window[0]}..{window[1]}",
        **{name: "-" if result is None else read(result) for name, read in _LOG_METRICS.items()},
        "notify": notify,
        "job": job,
    }
    return "Scheduled sync: " + " ".join(f"{name}={value}" for name, value in fields.items())
