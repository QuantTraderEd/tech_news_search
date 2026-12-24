"""Mattermost notices for the scheduled sync: text, when to notify, and store-and-forward through GCS (F4-1).

The Mattermost server is off at night and on weekends, so a notice that cannot be sent waits in a small GCS state
file and goes out, oldest first, after a later run. The webhook URL is a secret: no log line, exception text, or
return value here may contain it.
"""

from __future__ import annotations

import json
import time
import logging
import datetime as dt
import urllib.error
import urllib.request
from typing import Any, Literal, Callable
from dataclasses import dataclass

from app.config import Settings
from app.ingestion.sync_service import SyncResult
from app.ingestion.scheduled_sync import KST

logger = logging.getLogger(__name__)

MAX_PENDING = 50
MAX_AGE_DAYS = 7
MAX_ERROR_LINES = 5
MAX_ERROR_CHARS = 200
# The route holds sync_lock while notices are handled, so every step below has a time limit.
MAX_DELIVERY_SECONDS = 30.0
# State file requests: (connect, read) seconds of one attempt, and how long failed attempts are retried. The limit is
# checked only before an attempt starts, so one read or write takes at most about the sum of the three (30 s).
STATE_REQUEST_TIMEOUT = (5.0, 10.0)
STATE_RETRY_SECONDS = 15.0

_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class NotifyError(Exception):
    """A notice could not be sent. The text never contains the webhook URL."""


@dataclass(frozen=True)
class RunReport:
    """One scheduled run as the notices see it.

    A run that ended with an exception has ``status="error"``, ``reasons=("errors",)``, ``result=None``, and
    ``failure="RuntimeError: ..."``.
    """

    started_at: dt.datetime
    status: Literal["ok", "partial", "error"]
    reasons: tuple[str, ...]
    date_range: str
    result: SyncResult | None
    failure: str | None
    job: str


def _exception_class(report: RunReport) -> str:
    if report.failure is not None:
        return report.failure.split(": ", 1)[0]
    if report.result is None or not report.result.errors:
        return "-"
    pieces = report.result.errors[0].split(": ")
    return next((piece for piece in pieces if piece.endswith(("Error", "Exception"))), "-")


def signature(report: RunReport) -> str:
    """Identity of an outcome: consecutive runs with the same signature are notified once."""
    return f"{report.status}|{','.join(report.reasons)}|{_exception_class(report)}"


# -- text --


def _kst(moment: dt.datetime) -> str:
    return moment.astimezone(KST).strftime("%Y-%m-%d %H:%M KST")


def _code(text: str) -> str:
    """One-line Markdown code span; a backtick inside the text would end the span early."""
    return "`" + " ".join(text.split())[:MAX_ERROR_CHARS].replace("`", "'") + "`"


def _render(title: str, report: RunReport, details: list[str]) -> str:
    """Title, run metrics, details, leftover work, job; a raised run has no metrics or leftover work to show."""
    lines = [f"#### {title} ({_kst(report.started_at)})"]
    if report.failure is not None:
        lines += details
    else:
        r = report.result
        lines += [
            f"- 기간 `{report.date_range}`: 파일 {r.scanned_files}개 중 {r.processed_files}개 처리, "
            f"신규 {r.inserted_count} · 갱신 {r.updated_count} · 임베딩 {r.embedded_count}",
            *details,
            f"- 남은 작업: 파일 {r.remaining_files} · 임베딩 {r.remaining_embeds} "
            f"· 청크 대기 장문 {r.remaining_chunk_docs}",
        ]
    return "\n".join([*lines, f"- 실행: `{report.job}`"])


def failure_text(report: RunReport) -> str:
    if report.failure is not None:
        details = [f"- 실행 중 예외: {_code(report.failure)}"]
    else:
        errors = report.result.errors
        details = [f"- 오류 {len(errors)}건", *(f"  - {_code(error)}" for error in errors[:MAX_ERROR_LINES])]
        if len(errors) > MAX_ERROR_LINES:
            details.append(f"  - 그 밖 {len(errors) - MAX_ERROR_LINES}건")
    return _render("❌ 검색 DB 예약 동기화 실패", report, details)


def partial_text(report: RunReport) -> str:
    details = ["- 다음 예약 실행이 이어서 처리합니다."]
    if "rate_limited" in report.reasons:
        details.append("- 임베딩 요청 한도(429)로 멈췄습니다.")
    return _render("⚠️ 검색 DB 예약 동기화에 남은 작업이 있습니다", report, details)


def recovery_text(report: RunReport) -> str:
    return _render("✅ 검색 DB 예약 동기화 복구", report, [])


def gap_text(report: RunReport, last_started: dt.datetime, max_gap_hours: float) -> str:
    hours = int((report.started_at - last_started) / dt.timedelta(hours=1))
    return (
        f"#### ⏰ 검색 DB 예약 동기화 실행 공백 ({_kst(report.started_at)})\n"
        f"- 지난 실행 {_kst(last_started)} 이후 {hours}시간 동안 실행이 없었습니다 (기준 {max_gap_hours:g}시간)."
    )


# -- state: {"version": 1, "last_run": {...} | None, "pending": [notice, ...]} --


def empty_state() -> dict:
    return {"version": 1, "last_run": None, "pending": []}


def _format_utc(moment: dt.datetime) -> str:
    return moment.astimezone(dt.timezone.utc).strftime(_UTC_FORMAT)


def _parse_time(raw: str) -> dt.datetime:
    moment = dt.datetime.fromisoformat(raw)
    if moment.utcoffset() is None:
        raise ValueError("timestamp without a UTC offset")
    return moment


def record_run(state: dict, report: RunReport, *, max_gap_hours: float, now: dt.datetime) -> list[dict]:
    """Append this run's notices to ``pending``, make it the last run, and return the added notices."""
    last_run = state["last_run"]
    last_status = last_run.get("status") if last_run else None
    current = signature(report)
    texts: list[tuple[str, str]] = []

    if last_run and max_gap_hours > 0:
        last_started = _parse_time(last_run["started_at"])
        # Compare at the precision of the state file, so a gap of exactly max_gap_hours is not a gap.
        if report.started_at.replace(microsecond=0) - last_started > dt.timedelta(hours=max_gap_hours):
            texts.append(("gap", gap_text(report, last_started, max_gap_hours)))

    if report.status == "ok":
        if last_status in ("error", "partial"):
            texts.append(("recovery", recovery_text(report)))
    elif not last_run or current != last_run.get("signature"):
        texts.append(
            ("failure", failure_text(report)) if report.status == "error" else ("partial", partial_text(report))
        )

    notices = [{"kind": kind, "text": text, "created_at": _format_utc(now)} for kind, text in texts]
    state["pending"].extend(notices)
    state["last_run"] = {"started_at": _format_utc(report.started_at), "status": report.status, "signature": current}
    return notices


def prune(state: dict, now: dt.datetime) -> int:
    """Drop notices older than MAX_AGE_DAYS, then the oldest beyond MAX_PENDING; return how many were dropped."""
    before = len(state["pending"])
    oldest = now - dt.timedelta(days=MAX_AGE_DAYS)
    state["pending"] = [n for n in state["pending"] if _parse_time(n["created_at"]) >= oldest][-MAX_PENDING:]
    return before - len(state["pending"])


def deliver(
    state: dict,
    send: Callable[[str], None],
    *,
    max_seconds: float = MAX_DELIVERY_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Send pending notices oldest first, removing each one sent, and return the count sent.

    Stops at the first failure, or before the next notice once ``max_seconds`` have passed; the rest stays pending.
    """
    started = clock()
    sent = 0
    while state["pending"]:
        if clock() - started >= max_seconds:
            logger.warning("Scheduled sync notices hit the %gs limit; %d pending.", max_seconds, len(state["pending"]))
            break
        try:
            send(state["pending"][0]["text"])
        except Exception as exc:
            # Only NotifyError text is known to be free of the webhook URL.
            cause = str(exc) if isinstance(exc, NotifyError) else type(exc).__name__
            logger.warning("Scheduled sync notice not sent (%s); %d pending.", cause, len(state["pending"]))
            break
        state["pending"].pop(0)
        sent += 1
    return sent


# -- Mattermost incoming webhook --


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Turns every 3xx answer into an HTTPError; following it would drop the message body and look like a success."""

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def send_to_mattermost(webhook_url: str, text: str, *, timeout: float = 10.0) -> None:
    """Post one message; only a 2xx answer counts as sent.

    Every failure becomes a NotifyError that does not repeat the original text, which may hold the URL.
    """
    try:
        request = urllib.request.Request(
            webhook_url,
            data=json.dumps({"text": text}, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout):
            pass
    except urllib.error.HTTPError as exc:
        raise NotifyError(f"HTTP {exc.code}") from None
    except Exception as exc:
        raise NotifyError(type(exc).__name__) from None


def make_sender(webhook_url: str | None) -> Callable[[str], None] | None:
    """Bind the webhook, or return None when it is not configured (notices are then only stored)."""
    if not webhook_url:
        return None
    return lambda text: send_to_mattermost(webhook_url, text)


# -- GCS state file --


def _check_state(state: Any) -> dict:
    """Return the state if every field the code reads has the right shape; raise otherwise."""
    if not isinstance(state, dict) or not isinstance(state.get("pending"), list):
        raise ValueError("unexpected shape")
    last_run = state.get("last_run")
    if last_run is not None:
        _parse_time(last_run["started_at"])
    for notice in state["pending"]:
        _parse_time(notice["created_at"])
        if not isinstance(notice["text"], str):
            raise ValueError("unexpected notice text")
    return {**state, "last_run": last_run}


class NoticeStateStore:
    """Reads and writes the notice state object in the search service's own bucket."""

    def __init__(self, settings: Settings, storage_client: Any | None = None) -> None:
        self.settings = settings
        self._storage_client = storage_client

    def _get_blob(self) -> Any:
        if self._storage_client is None:
            from google.cloud import storage

            self._storage_client = storage.Client()
        return self._storage_client.bucket(self.settings.gcs_bucket_name).blob(self.settings.scheduled_sync_state_blob)

    @staticmethod
    def _request_limits() -> dict[str, Any]:
        """Time limits for one read or write; the library defaults (60 s each, retried for 120 s) hold sync_lock."""
        from google.cloud.storage.retry import DEFAULT_RETRY

        return {"timeout": STATE_REQUEST_TIMEOUT, "retry": DEFAULT_RETRY.with_timeout(STATE_RETRY_SECONDS)}

    def load(self) -> dict:
        """Current state; empty when the object is missing or corrupt. Any other GCS error is raised as is."""
        from google.api_core.exceptions import NotFound

        try:
            raw = self._get_blob().download_as_bytes(**self._request_limits())
        except NotFound:
            return empty_state()
        try:
            return _check_state(json.loads(raw))
        except (ValueError, TypeError, KeyError) as exc:
            logger.warning(
                "Scheduled sync state %s is corrupt (%s); starting over.",
                self.settings.scheduled_sync_state_blob,
                type(exc).__name__,
            )
            return empty_state()

    def save(self, state: dict) -> None:
        self._get_blob().upload_from_string(
            json.dumps(state, ensure_ascii=False, indent=1),
            content_type="application/json",
            **self._request_limits(),
        )


def finish_scheduled_run(
    store: NoticeStateStore | None,
    report: RunReport,
    *,
    send: Callable[[str], None] | None,
    max_gap_hours: float,
    now: dt.datetime,
) -> Literal["sent", "stored", "none", "failed"]:
    """Record the run and deliver what is pending. Never raises: a notice problem must not change the sync outcome."""
    try:
        return _finish(store, report, send=send, max_gap_hours=max_gap_hours, now=now)
    except Exception as exc:
        logger.warning("Scheduled sync notice handling failed (%s).", type(exc).__name__)
        return "failed"


def _finish(
    store: NoticeStateStore | None,
    report: RunReport,
    *,
    send: Callable[[str], None] | None,
    max_gap_hours: float,
    now: dt.datetime,
) -> Literal["sent", "stored", "none", "failed"]:
    state, readable = empty_state(), True
    if store is not None:
        try:
            state = store.load()
        except Exception as exc:
            logger.warning("Scheduled sync state could not be read (%s); it is left as is.", type(exc).__name__)
            readable = False

    record_run(state, report, max_gap_hours=max_gap_hours, now=now)
    dropped = prune(state, now)
    if dropped:
        logger.warning("Dropped %d stale scheduled sync notice(s).", dropped)
    sent = deliver(state, send) if send is not None else 0

    if not readable:
        return "failed"
    if store is not None:
        try:
            store.save(state)
        except Exception as exc:
            logger.warning("Scheduled sync state could not be saved (%s).", type(exc).__name__)
            return "failed"
    if state["pending"]:
        return "failed" if store is None else "stored"
    return "sent" if sent else "none"
