"""Unit tests for the scheduled sync window, verdict, and log line (F4-1)."""

from __future__ import annotations

import datetime as dt
import dataclasses

import pytest

from app.ingestion.sync_service import SyncResult
from app.ingestion.scheduled_sync import RunVerdict, classify, clean_job_name, resolve_window, render_log_line


@pytest.mark.parametrize(
    ("now", "lookback", "expected"),
    [
        ("2026-12-23T23:40:00+00:00", 3, ("20261221", "20261224")),
        ("2026-12-24T14:40:00+00:00", 3, ("20261221", "20261224")),
        ("2026-12-24T15:00:00+00:00", 3, ("20261222", "20261225")),
        ("2026-12-31T23:40:00+00:00", 3, ("20261229", "20270101")),
        ("2027-02-28T23:40:00+00:00", 0, ("20270301", "20270301")),
    ],
)
def test_resolve_window_ends_on_kst_today(now, lookback, expected):
    assert resolve_window(dt.datetime.fromisoformat(now), lookback) == expected


def test_resolve_window_rejects_naive_datetime():
    with pytest.raises(ValueError):
        resolve_window(dt.datetime(2026, 12, 24, 0, 0), 3)


def _result(**overrides) -> SyncResult:
    return dataclasses.replace(SyncResult(sync_source="gcs", date_range="20261221..20261224", content_scope="all"), **overrides)


@pytest.mark.parametrize(
    ("overrides", "status", "reasons"),
    [
        ({}, "ok", ()),
        ({"errors": ["a.json: JSONDecodeError: x"]}, "error", ("errors",)),
        ({"errors": ["embedder: boom"], "has_more_embeds": True}, "error", ("errors", "remaining_embeds")),
        ({"has_more_files": True}, "partial", ("remaining_files",)),
        ({"has_more_embeds": True, "retry_after_sec": 30.0}, "partial", ("remaining_embeds", "rate_limited")),
        ({"remaining_chunk_docs": 3}, "partial", ("remaining_chunk_docs",)),
        (
            # The notice signature joins the reasons, so their order must not change.
            {
                "errors": ["embedder: boom"],
                "has_more_files": True,
                "has_more_embeds": True,
                "remaining_chunk_docs": 3,
                "retry_after_sec": 30.0,
            },
            "error",
            ("errors", "remaining_files", "remaining_embeds", "remaining_chunk_docs", "rate_limited"),
        ),
    ],
)
def test_classify(overrides, status, reasons):
    assert classify(_result(**overrides)) == RunVerdict(status, reasons)


def test_clean_job_name():
    assert clean_job_name(None) == "-"
    assert clean_job_name("  ") == "-"
    assert clean_job_name("tech-news-search-scheduler-trigger") == "tech-news-search-scheduler-trigger"
    assert clean_job_name("a b\nc=d") == "a_b_c_d"
    assert len(clean_job_name("x" * 200)) == 80


def test_render_log_line_with_and_without_result():
    result = _result(scanned_files=195, processed_files=37, inserted_count=121, updated_count=58, embedded_count=130,
                     chunk_embedded_count=4, snapshot_action="uploaded", elapsed_ms=58211.4)
    assert render_log_line(status="ok", caller="oidc", window=("20261221", "20261224"), result=result, notify="none",
                           job="tech-news-search-scheduler-trigger") == (
        "Scheduled sync: status=ok caller=oidc window=20261221..20261224 scanned=195 processed=37 inserted=121 "
        "updated=58 embedded=130 chunk_embedded=4 remaining_files=0 remaining_embeds=0 remaining_chunk_docs=0 "
        "errors=0 snapshot=uploaded elapsed_ms=58211 notify=none job=tech-news-search-scheduler-trigger"
    )
    busy = render_log_line(status="busy", caller="token", window=("20261221", "20261224"), result=None, notify="off", job="-")
    assert busy == (
        "Scheduled sync: status=busy caller=token window=20261221..20261224 scanned=- processed=- inserted=- updated=- "
        "embedded=- chunk_embedded=- remaining_files=- remaining_embeds=- remaining_chunk_docs=- errors=- snapshot=- "
        "elapsed_ms=- notify=off job=-"
    )
