"""Unit tests for the scheduled sync notices: text, record, delivery, and the GCS state file (F4-1)."""

from __future__ import annotations

import io
import json
import logging
import datetime as dt
import threading
import dataclasses
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import pytest

from app.config import get_settings
from tests.fake_gcs import FakeGcsBlob, FakeStorageClient
from app.ingestion.sync_service import SyncResult
from app.ingestion.sync_notifier import (
    MAX_PENDING,
    STATE_RETRY_SECONDS,
    MAX_DELIVERY_SECONDS,
    STATE_REQUEST_TIMEOUT,
    RunReport,
    NotifyError,
    NoticeStateStore,
    prune,
    deliver,
    gap_text,
    signature,
    record_run,
    empty_state,
    make_sender,
    failure_text,
    partial_text,
    recovery_text,
    send_to_mattermost,
    finish_scheduled_run,
)

WEBHOOK = "https://mattermost.example.com/hooks/s3cr3t-hook-id"
STATE_BLOB = "batch_state/tech_news_search.json"
JOB = "tech-news-search-scheduler-trigger"
WINDOW = "20261221..20261224"
STARTED = dt.datetime(2026, 12, 23, 23, 40, 3, tzinfo=dt.timezone.utc)
NOW = STARTED + dt.timedelta(minutes=1)
JSON_ERROR = "gcs:news_data/20261224/a.json: JSONDecodeError: Expecting value"
EMBED_ERROR = "embedder: 503 UNAVAILABLE"


def _result(**overrides) -> SyncResult:
    base = SyncResult(sync_source="gcs", date_range=WINDOW, content_scope="all", scanned_files=195, processed_files=37,
                      inserted_count=121, updated_count=58, embedded_count=130)
    return dataclasses.replace(base, **overrides)


def _report(status="ok", reasons=(), *, started_at=STARTED, failure=None, **result_overrides) -> RunReport:
    result = None if failure else _result(**result_overrides)
    return RunReport(started_at=started_at, status=status, reasons=reasons, date_range=WINDOW, result=result,
                     failure=failure, job=JOB)


def _error(errors=(JSON_ERROR,), **kwargs) -> RunReport:
    return _report("error", ("errors",), errors=list(errors), **kwargs)


def _raised(failure="RuntimeError: boom") -> RunReport:
    return _report("error", ("errors",), failure=failure)


def _partial(**kwargs) -> RunReport:
    return _report("partial", ("remaining_embeds",), has_more_embeds=True, remaining_embeds=12, **kwargs)


def _notice(text: str, created_at: dt.datetime = NOW) -> dict:
    return {"kind": "failure", "text": text, "created_at": created_at.strftime("%Y-%m-%dT%H:%M:%SZ")}


# -- text --


def test_failure_text_matches_the_spec():
    report = _report("error", ("errors", "remaining_embeds"), errors=[JSON_ERROR, EMBED_ERROR], has_more_embeds=True,
                     remaining_embeds=12)
    assert failure_text(report) == (
        "#### ❌ 검색 DB 예약 동기화 실패 (2026-12-24 08:40 KST)\n"
        "- 기간 `20261221..20261224`: 파일 195개 중 37개 처리, 신규 121 · 갱신 58 · 임베딩 130\n"
        "- 오류 2건\n"
        "  - `gcs:news_data/20261224/a.json: JSONDecodeError: Expecting value`\n"
        "  - `embedder: 503 UNAVAILABLE`\n"
        "- 남은 작업: 파일 0 · 임베딩 12 · 청크 대기 장문 0\n"
        "- 실행: `tech-news-search-scheduler-trigger`"
    )


def test_failure_text_caps_errors_and_flattens_them():
    long_error = "a\nb\r\n" + "x" * 300
    lines = failure_text(_error([long_error, "has `ticks`", *(f"e{i}" for i in range(5))])).splitlines()
    assert lines[2] == "- 오류 7건"
    shown = lines[3:8]
    assert shown[0] == "  - `" + ("a b " + "x" * 300)[:200] + "`"
    # A backtick inside the error would end the code span early.
    assert shown[1] == "  - `has 'ticks'`"
    assert shown[2:] == ["  - `e0`", "  - `e1`", "  - `e2`"]
    assert lines[8] == "  - 그 밖 2건"
    assert lines[9].startswith("- 남은 작업:")
    assert "그 밖" not in failure_text(_error([f"e{i}" for i in range(5)]))


def test_failure_text_for_a_raised_run():
    assert failure_text(_raised()).splitlines() == [
        "#### ❌ 검색 DB 예약 동기화 실패 (2026-12-24 08:40 KST)",
        "- 실행 중 예외: `RuntimeError: boom`",
        f"- 실행: `{JOB}`",
    ]


def test_signature():
    assert signature(_error()) == "error|errors|JSONDecodeError"
    assert signature(_error([EMBED_ERROR])) == "error|errors|-"
    assert signature(_error(["a.json: DB error: OperationalError: locked"])) == "error|errors|OperationalError"
    assert signature(_raised()) == "error|errors|RuntimeError"
    limited = _report("partial", ("remaining_embeds", "rate_limited"), has_more_embeds=True, retry_after_sec=30.0)
    assert signature(limited) == "partial|remaining_embeds,rate_limited|-"
    assert signature(_report()) == "ok||-"


def test_partial_recovery_and_gap_texts():
    summary = "- 기간 `20261221..20261224`: 파일 195개 중 37개 처리, 신규 121 · 갱신 58 · 임베딩 130"
    assert partial_text(_partial()).splitlines() == [
        "#### ⚠️ 검색 DB 예약 동기화에 남은 작업이 있습니다 (2026-12-24 08:40 KST)",
        summary,
        "- 다음 예약 실행이 이어서 처리합니다.",
        "- 남은 작업: 파일 0 · 임베딩 12 · 청크 대기 장문 0",
        f"- 실행: `{JOB}`",
    ]
    limited = _report("partial", ("remaining_embeds", "rate_limited"), has_more_embeds=True, retry_after_sec=30.0)
    assert partial_text(limited).splitlines()[2:4] == [
        "- 다음 예약 실행이 이어서 처리합니다.",
        "- 임베딩 요청 한도(429)로 멈췄습니다.",
    ]
    assert recovery_text(_report()).splitlines() == [
        "#### ✅ 검색 DB 예약 동기화 복구 (2026-12-24 08:40 KST)",
        summary,
        "- 남은 작업: 파일 0 · 임베딩 0 · 청크 대기 장문 0",
        f"- 실행: `{JOB}`",
    ]
    last = dt.datetime(2026, 12, 23, 14, 40, 5, tzinfo=dt.timezone.utc)
    report = _report(started_at=last + dt.timedelta(hours=33, minutes=20))
    assert gap_text(report, last, 12.0) == (
        "#### ⏰ 검색 DB 예약 동기화 실행 공백 (2026-12-25 09:00 KST)\n"
        "- 지난 실행 2026-12-23 23:40 KST 이후 33시간 동안 실행이 없었습니다 (기준 12시간)."
    )
    assert "(기준 1.5시간)" in gap_text(report, last, 1.5)


# -- record, prune, deliver --


def test_record_run_matrix():
    state = empty_state()
    steps = [
        (_report(), []),
        (_error(), ["failure"]),
        (_error(), []),
        (_raised(), ["failure"]),
        (_report(), ["recovery"]),
        (_report(), []),
        (_partial(), ["partial"]),
        (_partial(), []),
        (_report(), ["recovery"]),
    ]
    expected_pending: list[dict] = []
    for i, (step, kinds) in enumerate(steps):
        report = dataclasses.replace(step, started_at=STARTED + dt.timedelta(hours=i))
        added = record_run(state, report, max_gap_hours=12, now=NOW)
        assert [n["kind"] for n in added] == kinds, i
        assert state["last_run"] == {
            "started_at": report.started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": report.status,
            "signature": signature(report),
        }
        expected_pending += added
        assert state["pending"] == expected_pending
    assert expected_pending[0] == {
        "kind": "failure",
        "text": failure_text(dataclasses.replace(_error(), started_at=STARTED + dt.timedelta(hours=1))),
        "created_at": "2026-12-23T23:41:03Z",
    }


def test_record_run_adds_a_gap_notice():
    def after(hours: float, max_gap_hours: float) -> list[str]:
        state = empty_state()
        record_run(state, _report(started_at=STARTED - dt.timedelta(hours=hours)), max_gap_hours=12, now=NOW)
        return [n["kind"] for n in record_run(state, _error(), max_gap_hours=max_gap_hours, now=NOW)]

    assert after(13, 12) == ["gap", "failure"]
    assert after(13, 0) == ["failure"]
    assert after(12, 12) == ["failure"]


def test_gap_check_ignores_fractions_of_a_second():
    """The state file keeps whole seconds, so exactly 12 hours can look a fraction longer."""
    state = empty_state()
    record_run(state, _report(started_at=STARTED.replace(microsecond=900_000)), max_gap_hours=12, now=NOW)
    later = STARTED.replace(microsecond=900_000) + dt.timedelta(hours=12)
    assert record_run(state, _report(started_at=later), max_gap_hours=12, now=NOW) == []
    late = later + dt.timedelta(hours=12, seconds=1)
    assert [n["kind"] for n in record_run(state, _report(started_at=late), max_gap_hours=12, now=NOW)] == ["gap"]


def test_deliver_sends_oldest_first_and_stops_at_the_first_failure(caplog):
    state = {**empty_state(), "pending": [_notice("1"), _notice("2"), _notice("3")]}
    calls: list[str] = []

    def send(text: str) -> None:
        calls.append(text)
        if text == "2":
            raise NotifyError("HTTP 500")

    assert deliver(state, send) == 1
    assert calls == ["1", "2"]
    assert [n["text"] for n in state["pending"]] == ["2", "3"]
    assert "HTTP 500" in caplog.text


def test_deliver_treats_any_other_exception_as_a_failed_send(caplog):
    state = {**empty_state(), "pending": [_notice("1")]}

    def send(text: str) -> None:
        raise ValueError(f"unknown url type: {WEBHOOK}")

    assert deliver(state, send) == 0
    assert len(state["pending"]) == 1
    assert "ValueError" in caplog.text
    assert WEBHOOK not in caplog.text


class _Clock:
    """Fake monotonic clock: only a send moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_deliver_stops_at_the_time_limit_and_keeps_the_rest_in_order(caplog):
    clock, sent = _Clock(), []

    def slow(text: str) -> None:
        sent.append(text)
        clock.now += 9.0

    state = {**empty_state(), "pending": [_notice(str(i)) for i in range(50)]}
    assert MAX_DELIVERY_SECONDS == 30.0
    assert deliver(state, slow, clock=clock) == 4  # started at 0, 9, 18, and 27 seconds
    assert sent == ["0", "1", "2", "3"]
    assert [n["text"] for n in state["pending"]] == [str(i) for i in range(4, 50)]
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "46 pending" in caplog.text


def test_deliver_sends_everything_within_the_time_limit(caplog):
    clock, sent = _Clock(), []

    def quick(text: str) -> None:
        sent.append(text)
        clock.now += 0.5

    state = {**empty_state(), "pending": [_notice(str(i)) for i in range(50)]}
    assert deliver(state, quick, clock=clock) == 50
    assert (sent, state["pending"]) == ([str(i) for i in range(50)], [])
    assert not caplog.records


def test_prune_drops_old_and_excess_notices():
    old, fresh = _notice("old", NOW - dt.timedelta(days=8)), _notice("fresh", NOW - dt.timedelta(days=6))
    state = {**empty_state(), "pending": [old, fresh]}
    assert prune(state, NOW) == 1
    assert state["pending"] == [fresh]

    state = {**empty_state(), "pending": [_notice(str(i)) for i in range(60)]}
    assert prune(state, NOW) == 10
    assert [n["text"] for n in state["pending"]] == [str(i) for i in range(10, 60)]
    assert len(state["pending"]) == MAX_PENDING


# -- Mattermost --


def test_send_to_mattermost_posts_json_and_scrubs_the_url(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    seen: list[tuple[urllib.request.Request, float]] = []

    def ok(_opener, request, data=None, timeout=None):
        seen.append((request, timeout))
        return io.BytesIO(b"ok")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", ok)
    make_sender(WEBHOOK)("안녕\n- `x`")
    request, timeout = seen[0]
    assert request.full_url == WEBHOOK
    assert request.get_method() == "POST"
    assert json.loads(request.data) == {"text": "안녕\n- `x`"}
    assert request.get_header("Content-type") == "application/json"
    assert timeout == 10.0

    for error, expected in [
        (urllib.error.HTTPError(WEBHOOK, 500, f"boom {WEBHOOK}", {}, None), "HTTP 500"),
        (urllib.error.URLError(f"refused {WEBHOOK}"), "URLError"),
        (TimeoutError(WEBHOOK), "TimeoutError"),
        (ValueError(f"unknown url type: {WEBHOOK}"), "ValueError"),
    ]:
        def fail(_opener, request, data=None, timeout=None, error=error):
            raise error

        monkeypatch.setattr(urllib.request.OpenerDirector, "open", fail)
        with pytest.raises(NotifyError) as caught:
            send_to_mattermost(WEBHOOK, "x")
        assert str(caught.value) == expected
        # The original exception holds the URL, so it must not be chained.
        assert caught.value.__cause__ is None and caught.value.__suppress_context__
        assert deliver({**empty_state(), "pending": [_notice("x")]}, make_sender(WEBHOOK)) == 0
    assert "HTTP 500" in caplog.text
    assert "s3cr3t" not in caplog.text


@pytest.fixture
def webhook_server(monkeypatch):
    """Loopback server: /hooks/... answers with the code in the path and a Location, any other path with 200."""
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    requests: list[tuple[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            requests.append((self.command, self.path))
            code = int(self.path.rsplit("/", 1)[1]) if self.path.startswith("/hooks/") else 200
            self.send_response(code)
            if 300 <= code < 400:
                self.send_header("Location", "/login-s3cr3t")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = _answer

        def log_message(self, *_args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", requests
    server.shutdown()
    thread.join()
    server.server_close()


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_send_to_mattermost_treats_a_redirect_as_a_failed_send(webhook_server, caplog, code):
    caplog.set_level(logging.DEBUG)
    base, requests = webhook_server
    path = f"/hooks/s3cr3t/{code}"
    with pytest.raises(NotifyError) as caught:
        send_to_mattermost(base + path, "x")
    assert str(caught.value) == f"HTTP {code}"
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert requests == [("POST", path)]  # the Location was not followed

    state = {**empty_state(), "pending": [_notice("x")]}
    assert deliver(state, make_sender(base + path)) == 0
    assert len(state["pending"]) == 1
    assert f"HTTP {code}" in caplog.text
    assert "s3cr3t" not in caplog.text and base not in caplog.text


def test_send_to_mattermost_accepts_a_2xx_answer(webhook_server):
    base, requests = webhook_server
    send_to_mattermost(f"{base}/hooks/s3cr3t/200", "x")
    assert requests == [("POST", "/hooks/s3cr3t/200")]


def test_make_sender_without_a_webhook():
    assert make_sender(None) is None
    assert make_sender("") is None


# -- settings --


def test_notice_settings(monkeypatch):
    for key in ("MATTERMOST_WEBHOOK_URL", "SCHEDULED_SYNC_STATE_BLOB"):
        monkeypatch.delenv(key, raising=False)
    cfg = get_settings()
    assert (cfg.mattermost_webhook_url, cfg.scheduled_sync_state_blob) == (None, STATE_BLOB)

    monkeypatch.setenv("MATTERMOST_WEBHOOK_URL", f" {WEBHOOK} ")
    monkeypatch.setenv("SCHEDULED_SYNC_STATE_BLOB", " /other/state.json ")
    cfg = get_settings()
    assert (cfg.mattermost_webhook_url, cfg.scheduled_sync_state_blob) == (WEBHOOK, "other/state.json")
    assert "s3cr3t" not in repr(cfg)

    monkeypatch.setenv("MATTERMOST_WEBHOOK_URL", " ")
    monkeypatch.setenv("SCHEDULED_SYNC_STATE_BLOB", " ")
    cfg = get_settings()
    assert (cfg.mattermost_webhook_url, cfg.scheduled_sync_state_blob) == (None, STATE_BLOB)


# -- state file --


@pytest.fixture
def store_and_bucket(monkeypatch):
    monkeypatch.delenv("SCHEDULED_SYNC_STATE_BLOB", raising=False)
    cfg = dataclasses.replace(get_settings(), gcs_bucket_name="test-bucket")
    client = FakeStorageClient()
    return NoticeStateStore(cfg, client), client.bucket("test-bucket")


def test_store_load_handles_missing_corrupt_and_gcs_errors(store_and_bucket, monkeypatch, caplog):
    store, bucket = store_and_bucket
    assert store.load() == empty_state()
    assert not caplog.records

    good = {"version": 1, "last_run": {"started_at": "2026-12-24T23:40:03Z", "status": "ok", "signature": "ok||-"},
            "pending": [_notice("한글")]}
    store.save(good)
    assert store.load() == good
    assert bucket.objects[STATE_BLOB].content_type == "application/json"
    assert bucket.generation_of(STATE_BLOB) == 1

    edited = {**good, "last_run": {**good["last_run"], "started_at": "2026-12-25T08:40:03.5+09:00"}}
    bucket.put_json(STATE_BLOB, edited)
    assert store.load() == edited
    assert not caplog.records

    for corrupt in [
        b"{not json",
        b"\xff\xfe",
        b"[]",
        b'{"last_run": null}',
        b'{"last_run": null, "pending": {}}',
        b'{"last_run": [], "pending": []}',
        b'{"last_run": {}, "pending": []}',
        b'{"last_run": {"started_at": "yesterday"}, "pending": []}',
        b'{"last_run": {"started_at": "2026-12-24T23:40:03"}, "pending": []}',
        b'{"last_run": null, "pending": ["text"]}',
        b'{"last_run": null, "pending": [{"text": "x", "created_at": "?"}]}',
    ]:
        caplog.clear()
        bucket.put_bytes(STATE_BLOB, corrupt)
        assert store.load() == empty_state(), corrupt
        assert [r.levelname for r in caplog.records] == ["WARNING"], corrupt

    def unavailable(self, **_kwargs):
        raise ConnectionError("gcs down")

    monkeypatch.setattr(FakeGcsBlob, "download_as_bytes", unavailable)
    with pytest.raises(ConnectionError):
        store.load()


def test_store_limits_the_time_of_every_gcs_call(store_and_bucket):
    store, bucket = store_and_bucket
    store.save(empty_state())
    store.load()
    assert [call[:3] for call in bucket.request_options] == [
        ("upload_from_string", STATE_BLOB, STATE_REQUEST_TIMEOUT),
        ("download_as_bytes", STATE_BLOB, STATE_REQUEST_TIMEOUT),
    ]
    assert [call[3].timeout for call in bucket.request_options] == [STATE_RETRY_SECONDS] * 2
    # The last attempt may start right before the retry limit and still use its whole connect and read timeout.
    assert STATE_RETRY_SECONDS + sum(STATE_REQUEST_TIMEOUT) <= 30.0


# -- finish_scheduled_run --


def _finish(store, report, send=None, max_gap_hours=12.0):
    return finish_scheduled_run(store, report, send=send, max_gap_hours=max_gap_hours, now=NOW)


def _reject(text: str) -> None:
    raise NotifyError("HTTP 500")


def test_finish_scheduled_run_outcomes(store_and_bucket, monkeypatch, caplog):
    store, bucket = store_and_bucket
    assert _finish(store, _report()) == "none"
    assert store.load()["last_run"]["status"] == "ok"

    assert _finish(store, _error()) == "stored"
    assert [n["kind"] for n in store.load()["pending"]] == ["failure"]
    assert _finish(store, _error(), send=_reject) == "stored"
    assert len(store.load()["pending"]) == 1

    sent: list[str] = []
    assert _finish(store, _report(), send=sent.append) == "sent"
    assert sent == [failure_text(_error()), recovery_text(_report())]
    assert store.load()["pending"] == []
    assert _finish(store, _report(), send=sent.append) == "none"
    assert len(sent) == 2

    # The state cannot be read: never overwrite it, only try this run's notice once.
    generation = bucket.generation_of(STATE_BLOB)
    with monkeypatch.context() as patch:
        def unavailable(self, **_kwargs):
            raise ConnectionError("gcs down")

        patch.setattr(FakeGcsBlob, "download_as_bytes", unavailable)
        sent.clear()
        assert _finish(store, _error(), send=sent.append) == "failed"
        assert sent == [failure_text(_error())]
        assert _finish(store, _error(), send=_reject) == "failed"
        assert _finish(store, _error()) == "failed"
        assert _finish(store, _report(), send=sent.append) == "failed"
        assert len(sent) == 1
    assert bucket.generation_of(STATE_BLOB) == generation
    assert "ConnectionError" in caplog.text

    with monkeypatch.context() as patch:
        def read_only(self, data, content_type=None, **_kwargs):
            raise PermissionError("403")

        patch.setattr(FakeGcsBlob, "upload_from_string", read_only)
        assert _finish(store, _error(), send=sent.append) == "failed"
    assert "PermissionError" in caplog.text


def test_finish_scheduled_run_stores_what_the_time_limit_left_over(store_and_bucket, monkeypatch):
    store, _ = store_and_bucket
    store.save({**empty_state(), "pending": [_notice("1"), _notice("2"), _notice("3")]})
    clock = _Clock()
    monkeypatch.setattr("app.ingestion.sync_notifier.deliver", partial(deliver, clock=clock))

    def slow(text: str) -> None:
        clock.now += 20.0

    assert _finish(store, _report(), send=slow) == "stored"
    assert [n["text"] for n in store.load()["pending"]] == ["3"]


def test_finish_scheduled_run_without_a_store():
    sent: list[str] = []
    assert _finish(None, _report(), send=sent.append) == "none"
    assert _finish(None, _error(), send=sent.append) == "sent"
    assert sent == [failure_text(_error())]
    assert _finish(None, _error(), send=_reject) == "failed"
    assert _finish(None, _error()) == "failed"


def test_finish_scheduled_run_never_raises(store_and_bucket, caplog):
    store, bucket = store_and_bucket
    broken = dataclasses.replace(_error(), result=None)  # neither a result nor a failure text
    assert _finish(store, broken) == "failed"
    assert bucket.generation_of(STATE_BLOB) == 0
    assert [r.levelname for r in caplog.records] == ["WARNING"]


def test_finish_scheduled_run_drops_stale_notices_instead_of_sending_them(store_and_bucket):
    store, _ = store_and_bucket
    store.save({**empty_state(), "pending": [_notice("old", NOW - dt.timedelta(days=8)), _notice("fresh")]})
    sent: list[str] = []
    assert _finish(store, _report(), send=sent.append) == "sent"
    assert sent == ["fresh"]
