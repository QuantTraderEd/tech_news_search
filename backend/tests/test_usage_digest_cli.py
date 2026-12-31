"""I5-9 usage digest CLI: log parsing, grouping, current counts, md output and saving.

Never calls gcloud (a fake runner is injected, or PATH holds no gcloud) and never reads the wall clock: ``now`` is
passed in. Every query and question here is made up. Files are created under tmp_path only.
"""

from __future__ import annotations

import json
import types
import hashlib
import logging
import sqlite3
import subprocess
from typing import Any
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import replace

import pytest

import app.cli.usage_digest_cli as cli
from app.main import _APP_LOG_FORMAT
from app.config import get_settings
from app.rag.service import FILTER_LOG_MAX_ITEMS, RagService, FollowupLog, RagRequestLog, GenerationOutcome
from app.db.connection import init_db, db_session
from app.search.repository import SearchFilters
from app.cli.usage_digest_cli import KST

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 3, 20, 15, 30, tzinfo=KST)  # 고정 시각 (실행 날짜와 무관)
SECRET_IP = "203.0.113.77"
SECRET_UA = "Mozilla/5.0 (X11; Linux x86_64) SecretAgent/9.9"


def _ts(value: str) -> str:
    """KST 'YYYY-MM-DD HH:MM[:SS]' -> Cloud Logging UTC timestamp with nanoseconds."""
    fmt = "%Y-%m-%d %H:%M:%S" if value.count(":") == 2 else "%Y-%m-%d %H:%M"
    at = datetime.strptime(value, fmt).replace(tzinfo=KST)
    return at.astimezone(cli.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + ".123456789Z"


def req(
    when: str,
    query: str,
    *,
    status: int = 200,
    size: int | None = 1500,
    ua: str = SECRET_UA,
    method: str = "GET",
) -> dict[str, Any]:
    http: dict[str, Any] = {
        "requestMethod": method,
        "requestUrl": f"https://api.example.test/api/v1/search?{query}",
        "status": status,
        "userAgent": ua,
        "remoteIp": SECRET_IP,
        "referer": "https://web.example.test/",
        "latency": "0.01s",
    }
    if size is not None:
        http["responseSize"] = str(size)
    return {"timestamp": _ts(when), "httpRequest": http, "severity": "INFO"}


def rag_line(
    question: str,
    *,
    status: str = "ok",
    cited: int = 3,
    docs: int = 12,
    finish_reason: str = "STOP",
    truncated: bool = False,
    filters: str = "",
    error: str = "",
    followup: str = "",
) -> str:
    return (
        f"2026-03-18 01:00:00,000 [INFO] app.rag.service: RAG request: status={status} mode=stream "
        f"finish_reason={finish_reason} truncated={truncated} docs={docs} cited={cited} answer_chars=100 "
        "prompt_tokens=1 thoughts_tokens=None output_tokens=2 retrieve_ms=1.0 first_delta_ms=2.0 elapsed_ms=3.0 "
        f"model=m thinking_level=low max_output_tokens=8192{filters}{error}{followup} question={question[:120]!r}"
    )


def rag(when: str, text: str) -> dict[str, Any]:
    return {"timestamp": _ts(when), "textPayload": text}


class FakeRunner:
    """Stands in for `gcloud logging read`: returns the given entries as JSON, records the commands."""

    def __init__(
        self,
        searches: list[dict[str, Any]] | None = None,
        questions: list[dict[str, Any]] | None = None,
        *,
        returncode: int = 0,
        stderr: str = "",
        raise_exc: BaseException | None = None,
    ) -> None:
        self.searches = searches or []
        self.questions = questions or []
        self.returncode = returncode
        self.stderr = stderr
        self.raise_exc = raise_exc
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        if self.raise_exc is not None:
            raise self.raise_exc
        entries = self.questions if "RAG request:" in cmd[3] else self.searches
        stdout = json.dumps(entries, ensure_ascii=False) if self.returncode == 0 else ""
        return subprocess.CompletedProcess(cmd, self.returncode, stdout=stdout, stderr=self.stderr)


def _entry_events(entries: list[dict[str, Any]]) -> list[cli.SearchEvent]:
    return [event for event in map(cli.parse_search_entry, entries) if event is not None]


# ---------------------------------------------------------------- 검색어 추출


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("q=%EA%B0%80%EC%83%81+%EB%B0%98%EB%8F%84%EC%B2%B4", "가상 반도체"),  # 한글, + 는 공백
        ("q=%EA%B0%80%EC%83%81%20%EC%B9%A9", "가상 칩"),  # %20 공백
        ("q=$FAKE", "$FAKE"),  # 그대로 둔 $
        ("q=%24FAKE", "$FAKE"),
        ("q=C%2B%2B", "C++"),  # 인코딩된 + 는 + 그대로
        ("q=100%25+%EC%84%B1%EC%9E%A5", "100% 성장"),
        ("size=20&q=%20%EC%95%9E%EB%92%A4%20&page=1", "앞뒤"),  # 앞뒤 공백 정리
    ],
)
def test_search_query_is_decoded_back_to_what_was_typed(raw: str, expected: str) -> None:
    event = cli.parse_search_entry(req("2026-03-18 10:00", raw))
    assert event is not None and event.query == expected


def test_search_entry_keeps_filters_and_drops_ip_and_user_agent() -> None:
    raw = (
        "q=abc&source_type=telegram&telegram_channel=chan_a&media=all&date_from=2026-03-10&date_to=2026-03-12"
        "&has_summary=true&expand_synonyms=false&sort=latest&page=1&size=20"
    )
    event = cli.parse_search_entry(req("2026-03-18 10:00", raw, size=640))
    assert event is not None
    assert event.at == datetime(2026, 3, 18, 10, 0, 0, 123456, tzinfo=KST)
    assert dict(event.filters) == {
        "source_type": "telegram",
        "telegram_channel": "chan_a",
        "date_from": "2026-03-10",
        "date_to": "2026-03-12",
    }
    assert event.has_summary is True and event.expand_synonyms is False and event.has_images is False
    assert event.browser is True and event.response_size == 640 and event.page == 1
    assert SECRET_IP not in repr(event) and "SecretAgent" not in repr(event)
    assert cli.describe_filters(event) == "텔레그램, 텔레그램 채널 chan\\_a, 03-10~03-12 (3일), 요약 있는 글만, 동의어 확장 끔"


def test_non_search_entries_are_ignored() -> None:
    other = req("2026-03-18 10:00", "q=abc")
    other["httpRequest"]["requestUrl"] = "https://api.example.test/api/v1/search/suggest?q=abc"
    no_q = req("2026-03-18 10:00", "source_type=news")
    assert cli.parse_search_entry(other) is None
    assert cli.parse_search_entry(no_q) is None
    assert cli.parse_search_entry({"timestamp": "bad", "httpRequest": {}}) is None


# ---------------------------------------------------------------- 질문 추출


@pytest.mark.parametrize(
    "question",
    [
        "가상 칩의 '수율' 전망은?",
        'He said "fake" twice',
        "따옴표 ' 와 \" 가 모두",
        "첫 줄\n둘째 줄",
        "글자 그대로 question='x' 가 들어간 질문",
        "끝이 question=",
        "역슬래시 \\ 와 탭\t",
    ],
)
def test_question_is_read_back_exactly(question: str) -> None:
    parsed = cli.parse_question_text(rag_line(question))
    assert parsed is not None
    assert parsed[0] == question
    assert parsed[1]["status"] == "ok" and parsed[1]["cited"] == "3"


def test_question_after_an_error_text_and_traceback() -> None:
    error = " error=ValueError: bad question='nope' status=ok cited=9 {'x': \"y\"}"
    text = rag_line("오류 난 가상 질문", status="error", cited=0, error=error)
    text += '\nTraceback (most recent call last):\n  File "x.py", line 1, in f\n    question=\'trace\'\nValueError: bad'
    parsed = cli.parse_question_text(text)
    assert parsed == ("오류 난 가상 질문", {"status": "error", "docs": "12", "cited": "0", "truncated": "False"})


def test_question_with_followup_fields_and_suggest_error() -> None:
    followup = " turn=2 followup_mode=search suggest=error suggest_error=Boom question='fake' turn=7"
    parsed = cli.parse_question_text(rag_line("후속 가상 질문", followup=followup))
    assert parsed is not None and parsed[0] == "후속 가상 질문"
    assert parsed[1]["turn"] == "7"  # 질문 바로 앞의 turn


def test_unreadable_rag_line_returns_none() -> None:
    assert cli.parse_question_text("RAG request: status=ok question=") is None
    assert cli.parse_question_text("something else question='x'") is None
    assert cli.parse_question_text("RAG request: status=error error=Boom: line one") is None  # 질문이 다음 줄로 밀림


def _real_log_text(log: RagRequestLog, caplog: pytest.LogCaptureFixture) -> str:
    """Run the app's own RagService._log_request and format the record like Cloud Run stderr."""
    fake_self = types.SimpleNamespace(
        settings=types.SimpleNamespace(
            gemini_rag_model="gemini-test", gemini_rag_thinking_level="low", gemini_rag_max_output_tokens=8192
        )
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.rag.service"):
        RagService._log_request(fake_self, log)  # type: ignore[arg-type]
    records = [record for record in caplog.records if "RAG request:" in record.getMessage()]
    assert len(records) == 1
    return logging.Formatter(_APP_LOG_FORMAT).format(records[0])


def test_parser_reads_the_apps_real_log_line(caplog: pytest.LogCaptureFixture) -> None:
    """Fails when RagService._log_request changes its wording: update the parser together."""
    ok = RagRequestLog(mode="stream", question="가상 질문 'A' \"B\"\n둘째 줄", started=0.0, status="ok")
    ok.retrieved_count, ok.cited_count = 12, 0
    ok.outcome = GenerationOutcome(finish_reason="MAX_TOKENS")
    event = cli.parse_question_entry({"timestamp": _ts("2026-03-18 10:00"), "textPayload": _real_log_text(ok, caplog)})
    assert event is not None
    assert (event.question, event.status, event.docs, event.cited, event.truncated) == (
        "가상 질문 'A' \"B\"\n둘째 줄",
        "ok",
        12,
        0,
        True,
    )
    assert cli.review_reasons(event) == ["답변 잘림", "인용 0건"]

    try:
        raise RuntimeError("가짜 오류 question='속임수'")
    except RuntimeError as exc:
        failed = RagRequestLog(mode="stream", question="x" * 200, started=0.0, status="error", error=exc)
    failed.followup = FollowupLog(turn=2, requested_mode="auto", suggest_error="Boom question='z'")
    text = _real_log_text(failed, caplog)
    assert "Traceback (most recent call last):" in text  # exc_info 가 같은 글에 이어진다
    event = cli.parse_question_entry({"timestamp": _ts("2026-03-18 10:00"), "textPayload": text})
    assert event is not None
    assert event.question == "x" * cli.QUESTION_LOG_CHARS and event.maybe_cut
    assert (event.status, event.turn) == ("error", 2)
    assert cli.review_reasons(event) == ["오류"]


def test_parser_reads_the_apps_real_log_line_with_filters(caplog: pytest.LogCaptureFixture) -> None:
    hostile = SearchFilters(media="x status=error turn=9 question='가짜'", telegram_channel="a, turn=7 ,b")
    log = RagRequestLog(mode="stream", question="필터 가상 질문", started=0.0, status="ok", filters=hostile)
    log.retrieved_count, log.cited_count = 12, 3
    event = cli.parse_question_entry({"timestamp": _ts("2026-03-18 10:00"), "textPayload": _real_log_text(log, caplog)})
    assert event is not None
    assert (event.question, event.status, event.docs, event.cited, event.turn) == ("필터 가상 질문", "ok", 12, 3, None)
    assert event.filters == "media=x_status=error_turn=9_question='가짜' telegram_channel=a,turn=7,b"


def test_digest_reads_every_filter_field_the_app_writes(caplog: pytest.LogCaptureFixture) -> None:
    """Fails when the app's filter names and the digest's reader drift apart."""
    every = SearchFilters(
        source_type="news", media="etnews", twitter_user="a", telegram_channel="b", category="반도체",
        date_from="2026-12-01", date_to="2026-12-23", has_summary=True,
    )
    log = RagRequestLog(mode="json", question="모든 필터 질문", started=0.0, status="ok", filters=every)
    event = cli.parse_question_entry({"timestamp": _ts("2026-03-18 10:00"), "textPayload": _real_log_text(log, caplog)})
    assert event is not None
    assert event.filters == (
        "source_type=news media=etnews twitter_user=a telegram_channel=b category=반도체 "
        "date_from=2026-12-01 date_to=2026-12-23 has_summary=True"
    )


def test_filters_are_read_only_right_after_max_output_tokens() -> None:
    def fields(text: str) -> dict[str, str]:
        parsed = cli.parse_question_text(text)
        assert parsed is not None
        return parsed[1]

    new = rag_line("필터 가상 질문", filters=" filters=2 telegram_channel=bumgore date_from=2026-12-16")
    assert fields(new)["filters"] == "telegram_channel=bumgore date_from=2026-12-16"
    assert fields(rag_line("필터 없는 질문", filters=" filters=0"))["filters"] == ""
    old = rag_line("옛 형식 질문", status="error", error=" error=Boom: max_output_tokens=1 filters=1 media=fake")
    assert "filters" not in fields(old)
    assert "filters" not in fields(rag_line("실패한 줄", filters=" filters=?"))
    assert "filters" not in fields(rag_line("개수가 다른 줄", filters=" filters=3 media=etnews"))
    assert "filters" not in fields(rag_line("모르는 이름", filters=" filters=1 top_k=12"))
    assert "filters" not in fields(rag_line("필드가 더 많은 줄", filters=" filters=0 media=etnews"))
    followed = rag_line("뒤에 오류가 있는 줄", filters=" filters=1 media=etnews", error=" error=Boom: media=fake")
    assert fields(followed)["filters"] == "media=etnews"


# ---------------------------------------------------------------- 거르기와 묶기


def test_filtering_drops_empty_failed_non_browser_and_later_pages() -> None:
    events = _entry_events(
        [
            req("2026-03-18 10:00", "q=keep"),
            req("2026-03-18 10:01", "q=%20"),
            req("2026-03-18 10:02", "q=x", status=401),
            req("2026-03-18 10:03", "q=x", method="OPTIONS"),
            req("2026-03-18 10:04", "q=x", ua="curl/8.5.0"),
            req("2026-03-18 10:05", "q=x&page=2"),
        ]
    )
    kept, excluded = cli.filter_searches(events)
    assert [event.query for event in kept] == ["keep"]
    assert excluded == {
        cli.EXCLUDE_EMPTY: 1,
        cli.EXCLUDE_FAILED: 2,
        cli.EXCLUDE_NOT_BROWSER: 1,
        cli.EXCLUDE_LATER_PAGE: 1,
    }


def test_grouping_window_boundary_case_and_midnight() -> None:
    events = _entry_events(
        [
            req("2026-03-18 10:00:00", "q=Alpha"),
            req("2026-03-18 10:09:59", "q=alpha"),  # 10분 안: 같은 검색
            req("2026-03-18 10:19:59", "q=ALPHA"),  # 직전 반복에서 10분 0초 뒤: 새 검색
            req("2026-03-18 23:55", "q=beta"),
            req("2026-03-19 00:04", "q=beta"),  # 자정을 넘긴 반복: 같은 검색
            req("2026-03-19 00:30", "q=beta"),
        ]
    )
    stats = {stat.key: stat for stat in cli.group_searches(events)}
    assert (stats["alpha"].searches, len(stats["alpha"].requests), stats["alpha"].display) == (2, 3, "ALPHA")
    assert (stats["beta"].searches, len(stats["beta"].requests)) == (2, 3)


def test_examples_are_marked_and_match_the_frontend_chips() -> None:
    assert cli.is_example("hbm") and cli.is_example(" DRAM 가격 추이 및 분석 ") and not cli.is_example("HBM4")
    sources = PROJECT_ROOT / "frontend" / "src" / "utils" / "sources.ts"
    if not sources.is_file():
        pytest.skip("frontend source not in this image")
    text = sources.read_text(encoding="utf-8")

    def chips(name: str) -> tuple[str, ...]:
        start = text.index(f"export const {name}")
        block = text[start : text.index("];", start)]
        return tuple(part.split("'")[1] for part in block.split("=", 1)[1].split(",") if "'" in part)

    assert chips("KEYWORD_QUICK_CHIPS") == cli.KEYWORD_EXAMPLES
    assert chips("RAG_QUICK_CHIPS") == cli.QUESTION_EXAMPLES


# ---------------------------------------------------------------- 결과 없음 (응답 크기)


def test_zero_result_size_boundary_and_missing_size() -> None:
    def zero(size: int | None, query: str = "q=abc") -> bool | None:
        return cli.zero_result(cli.parse_search_entry(req("2026-03-18 10:00", query, size=size)))  # type: ignore[arg-type]

    assert zero(899) is True
    assert zero(900) is False
    assert zero(None) is None
    assert zero(0) is None
    long_query = "q=" + "%EA%B0%80" * 80  # 한글 80자: 0건이어도 900바이트를 넘을 수 있다
    assert zero(950, long_query) is None
    assert zero(5000, long_query) is False
    assert zero(899, long_query) is True


# ---------------------------------------------------------------- 지금 결과 수 (로컬 DB)


def _seed_db(path: Path) -> Path:
    cfg = replace(get_settings(), storage_mode="local", db_path=path)
    init_db(path, settings=cfg)
    rows = [
        ("telegram", "chan_a", "2026-03-05", "가상칩 양산 시작", "가상칩 본문"),
        ("telegram", "chan_b", "2026-03-06", "가상칩 수율", "가상칩 둘째 본문"),
        ("news", "zdnet", "2026-03-07", "다른 소식", "가상칩 언급"),
    ]
    with db_session(path, settings=cfg, commit=True) as conn:
        for no, (source_type, source, day, title, body) in enumerate(rows):
            conn.execute(
                """
                INSERT INTO contents (
                    canonical_url, url, source_type, source, source_label, published_date, published_at,
                    title, clean_content, collected_ymd, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-03-08T00:00:00Z', '2026-03-08T00:00:00Z')
                """,
                (f"https://e.test/{no}", f"https://e.test/{no}", source_type, source, source, day, day, title, body,
                 day.replace("-", "")),
            )
    assert not Path(f"{path}-wal").exists()  # 마지막 연결이 닫히며 체크포인트하고 -wal 을 지웠다
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _files(folder: Path) -> set[str]:
    return {str(path.relative_to(folder)) for path in folder.rglob("*")}


def test_current_counts_with_and_without_filters_and_outside_period(tmp_path: Path) -> None:
    db = _seed_db(tmp_path / "db" / "news.db")
    before_hash, before_files = _sha(db), _files(tmp_path)
    counts = cli.CurrentCounts(db)
    assert counts.max_date == "2026-03-07"

    filtered = cli.parse_search_entry(
        req("2026-03-18 10:00", "q=%EA%B0%80%EC%83%81%EC%B9%A9&source_type=telegram&telegram_channel=chan_a")
    )
    assert filtered is not None
    assert counts.count(filtered, with_filters=True) == 1
    assert counts.count(filtered, with_filters=False) == 3

    later = cli.parse_search_entry(
        req("2026-03-18 10:00", "q=%EA%B0%80%EC%83%81%EC%B9%A9&date_from=2026-03-15&date_to=2026-03-17")
    )
    partial = cli.parse_search_entry(
        req("2026-03-18 10:00", "q=%EA%B0%80%EC%83%81%EC%B9%A9&date_from=2026-03-06&date_to=2026-03-17")
    )
    assert later is not None and partial is not None
    assert counts.outside(later) and not counts.outside(partial) and counts.partial(partial)

    digest = cli.Digest(
        start=NOW, end=NOW, days=1, search_entries=0, question_entries=0, searches=[], excluded=cli.Counter(),
        questions=[], unparsed_questions=0, counts=counts,
    )
    assert digest._now_cells(later) == ("DB에 없는 기간", "3")
    assert digest._now_cells(partial) == ("2 (DB는 03-07까지)", "3")

    # 읽기만 했다: DB 바이트가 같고 -wal·-shm 같은 새 파일이 없다.
    assert not counts.changed()
    assert _sha(db) == before_hash and _files(tmp_path) == before_files


def test_db_open_by_another_connection_is_read_without_new_files(tmp_path: Path) -> None:
    db = _seed_db(tmp_path / "news.db")
    holder = sqlite3.connect(db)  # 로컬 API 서버처럼 WAL 모드로 열어 둔 연결
    try:
        holder.execute("PRAGMA journal_mode=WAL")
        holder.execute(
            "INSERT INTO contents (canonical_url, url, source_type, source, source_label, published_date, published_at,"
            " title, clean_content, collected_ymd, created_at, updated_at) VALUES ('https://e.test/9', 'https://e.test/9',"
            " 'news', 'etnews', 'etnews', '2026-03-09', '2026-03-09', '가상칩 새 글', 'x', '20260309', 'c', 'u')"
        )
        holder.commit()
        assert Path(f"{db}-wal").is_file() and Path(f"{db}-shm").is_file()
        assert "immutable" not in cli.readonly_uri(db)
        before = _files(tmp_path)
        counts = cli.CurrentCounts(db)
        event = cli.parse_search_entry(req("2026-03-18 10:00", "q=%EA%B0%80%EC%83%81%EC%B9%A9"))
        assert event is not None and counts.count(event, with_filters=False) == 4  # WAL 의 커밋도 보인다
        assert counts.max_date == "2026-03-09"
        assert _files(tmp_path) == before
    finally:
        holder.close()


def test_missing_db_is_not_created(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runner = FakeRunner([req("2026-03-18 10:00", "q=abc")])
    out = tmp_path / "out"
    code = cli.main(["--db", str(tmp_path / "nope.db"), "--output-dir", str(out)], now=NOW, runner=runner)
    assert code == 0
    assert not (tmp_path / "nope.db").exists()
    text = next(out.glob("*.md")).read_text(encoding="utf-8")
    assert "비교에 쓴 로컬 DB: 없음" in text


# ---------------------------------------------------------------- 정리본 (md)


def _sample_runner() -> FakeRunner:
    searches = [
        req("2026-03-18 09:00", "q=%EA%B0%80%EC%83%81%EC%B9%A9", size=2400),
        req("2026-03-18 09:03", "q=%EA%B0%80%EC%83%81%EC%B9%A9&source_type=telegram&telegram_channel=chan_a"),
        req(
            "2026-03-18 11:00",
            "q=%EA%B0%80%EC%83%81%EC%B9%A9&source_type=telegram&telegram_channel=chan_b&date_from=2026-03-15"
            "&date_to=2026-03-17",
            size=560,
        ),
        req("2026-03-18 11:05", "q=nothinghere", size=530),
        req("2026-03-18 11:06", "q=a%7Cb%0Ac", size=600),  # | 와 줄바꿈이 든 검색어
        req("2026-03-18 11:07", "q=HBM", size=3000),
        req("2026-03-18 11:08", "q=probe", ua="curl/8.5.0"),
        req("2026-03-01 08:00", "q=too_old"),  # 기간 밖
    ]
    questions = [
        rag("2026-03-18 12:00", rag_line("가상 질문 하나")),
        rag("2026-03-18 12:30", rag_line("가상 질문 하나", cited=0)),
        rag("2026-03-18 13:00", rag_line("DRAM 가격 추이 및 분석")),
        rag("2026-03-18 13:10", rag_line("문서가 없는 질문", status="no_docs", docs=0, cited=0)),
        rag("2026-03-18 13:20", rag_line("표를 | 깨는\n질문")),
        rag("2026-03-18 13:30", "RAG request: status=error error=Boom: line one"),  # 해석 불가
    ]
    return FakeRunner(searches, questions)


def _table_rows(text: str, heading: str) -> list[list[str]]:
    section = text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| ")]
    split = [[cell for cell in _split_row(line)] for line in rows]
    assert len({len(row) for row in split}) == 1, rows  # 모든 줄의 칸 수가 같다 (표가 깨지지 않음)
    return split[2:]


def _split_row(line: str) -> list[str]:
    cells, current, escaped = [], "", False
    for ch in line.strip()[1:-1]:
        if escaped:
            current += ch
            escaped = False
        elif ch == "\\":
            current += ch
            escaped = True
        elif ch == "|":
            cells.append(current.strip())
            current = ""
        else:
            current += ch
    cells.append(current.strip())
    return cells


def test_digest_markdown_sections_and_counts(tmp_path: Path) -> None:
    db = _seed_db(tmp_path / "news.db")
    out = tmp_path / "out"
    code = cli.main(["--days", "14", "--db", str(db), "--output-dir", str(out)], now=NOW, runner=_sample_runner())
    assert code == 0
    path = out / "usage_digest_20260306_20260320.md"
    text = path.read_text(encoding="utf-8")

    assert text.startswith("# 운영 검색어·AI 질문 정리 2026-03-06 ~ 2026-03-20 (KST)\n")
    assert "검색 5회 · 서로 다른 검색어 4개 | AI 질문 5회 · 서로 다른 질문 4개" in text
    assert "뺀 검색 요청 1건: 브라우저 아님(curl 등) 1" in text
    assert "마지막 글 날짜 2026-03-07" in text
    assert "질문을 읽지 못한 `RAG request:` 줄: 1건" in text
    assert "too\\_old" not in text and "too_old" not in text

    zero = {row[0]: row for row in _table_rows(text, "결과가 없던 검색어")}
    assert set(zero) == {"가상칩", "nothinghere", "a\\|b ⏎ c"}
    assert zero["가상칩"][1:] == [
        "1",
        "2",
        "03-18 11:00",
        "텔레그램, 텔레그램 채널 chan\\_b, 03-15~03-17 (3일)",
        "DB에 없는 기간",
        "3",
        "없음",
    ]
    assert zero["nothinghere"][5:7] == ["0", "0"]

    top = {row[0]: row for row in _table_rows(text, "많이 쓴 검색어")}
    assert top["HBM `예시`"][1:3] == ["1", "1"] and top["HBM `예시`"][6] == "있음"
    assert top["가상칩"][1:3] == ["2", "3"]  # 09:00·09:03 은 묶이고 11:00 은 새 검색

    synonyms = {row[0] for row in _table_rows(text, "동의어 사전에 없는 검색어")}
    assert "가상칩" in synonyms and "HBM `예시`" not in synonyms

    questions = {row[0]: row for row in _table_rows(text, "AI 질문 (많이 쓴 순, 전체 목록)")}
    assert questions["가상 질문 하나"][1] == "2" and questions["가상 질문 하나"][3] == "정상 2"
    assert questions["DRAM 가격 추이 및 분석"][4] == "`예시`"
    assert "표를 \\| 깨는 ⏎ 질문" in questions

    review = _table_rows(text, "확인이 필요한 질문")
    assert [(row[1], row[2]) for row in review] == [("가상 질문 하나", "인용 0건"), ("문서가 없는 질문", "문서 없음")]

    # 개인정보: IP·브라우저 정보 원문이 없다. 원본 로그도 남지 않았다.
    assert SECRET_IP not in text and "SecretAgent" not in text and "curl" not in text.replace("curl 등", "")
    assert _files(tmp_path) == {"news.db", "out", "out/usage_digest_20260306_20260320.md"}


def test_review_table_shows_request_filters(tmp_path: Path) -> None:
    def no_docs(question: str, **kwargs: Any) -> str:
        return rag_line(question, status="no_docs", docs=0, cited=0, **kwargs)

    questions = [
        rag("2026-03-18 13:10", no_docs("필터 건 질문", filters=" filters=2 telegram_channel=chan_b date_from=2026-03-15")),
        rag("2026-03-18 13:20", no_docs("필터 없는 질문", filters=" filters=0")),
        rag("2026-03-18 13:30", no_docs("옛 형식 질문")),
    ]
    out = tmp_path / "out"
    code = cli.main(["--days", "14", "--no-db", "--output-dir", str(out)], now=NOW, runner=FakeRunner([], questions))
    assert code == 0
    text = (out / "usage_digest_20260306_20260320.md").read_text(encoding="utf-8")
    assert "| 시각 | 질문 | 이유 | 문서 | 인용 | 차례 | 필터 |" in text
    rows = _table_rows(text, "확인이 필요한 질문")
    assert [row[-1] for row in rows] == ["텔레그램 채널 chan\\_b, 03-15~", "없음", "-"]


def _digest_text(tmp_path: Path, searches: list[dict[str, Any]], questions: list[dict[str, Any]]) -> str:
    out = tmp_path / "out"
    runner = FakeRunner(searches, questions)
    assert cli.main(["--days", "14", "--no-db", "--output-dir", str(out)], now=NOW, runner=runner) == 0
    return (out / "usage_digest_20260306_20260320.md").read_text(encoding="utf-8")


def test_filter_names_are_listed_up_to_the_cap() -> None:
    names = [f"user{i:02d}" for i in range(12)]
    ten, twelve = _entry_events(
        [req("2026-03-18 10:00", f"q=abc&source_type=twitter&twitter_user={','.join(names[:n])}") for n in (10, 12)]
    )
    assert cli.describe_filters(ten) == "X, X 계정 " + "·".join(names[:10])
    assert cli.describe_filters(twelve) == "X, X 계정 " + "·".join(names[:10]) + " 외 2개"


def test_list_filter_without_any_name_is_left_out() -> None:
    (event,) = _entry_events([req("2026-03-18 10:00", "q=abc&source_type=,&twitter_user=,%20,&date_from=2026-03-10")])
    assert cli.describe_filters(event) == "03-10~"


def test_period_filter_shows_the_year_when_it_is_not_the_request_year() -> None:
    (event,) = _entry_events([req("2026-03-18 10:00", "q=abc&date_from=2025-12-30&date_to=2026-01-02")])
    assert cli.describe_filters(event) == "2025-12-30~01-02 (4일)"


def test_question_filters_from_the_apps_real_log_line_read_like_search_filters(caplog: pytest.LogCaptureFixture) -> None:
    """The same request filters give the same words, whether they come from a URL or from the app's log line."""
    users = [f"user{i:02d}" for i in range(12)]
    log = RagRequestLog(
        mode="json",
        question="필터 가상 질문",
        started=0.0,
        status="ok",
        filters=SearchFilters(
            source_type="twitter,news", media="etnews", twitter_user=",".join(users), telegram_channel="chan_a",
            category="반도체", date_from="2026-03-10", date_to="2026-03-12", has_summary=True,
        ),
    )
    question = cli.parse_question_entry({"timestamp": _ts("2026-03-18 10:00"), "textPayload": _real_log_text(log, caplog)})
    (search,) = _entry_events(
        [
            req(
                "2026-03-18 10:00",
                f"q=abc&source_type=twitter,news&media=etnews&twitter_user={','.join(users)}&telegram_channel=chan_a"
                "&category=%EB%B0%98%EB%8F%84%EC%B2%B4&date_from=2026-03-10&date_to=2026-03-12&has_summary=true",
            )
        ]
    )
    assert question is not None
    assert cli.describe_question_filters(question) == cli.describe_filters(search) == (
        "X·뉴스, 언론사 etnews, X 계정 " + "·".join(users[:10]) + " 외 2개, 텔레그램 채널 chan\\_a, 분야 반도체, "
        "03-10~03-12 (3일), 요약 있는 글만"
    )
    assert cli.FILTER_SHOW_MAX_ITEMS == FILTER_LOG_MAX_ITEMS  # the log line's `+K` comes after exactly this many


def test_mixed_source_types_read_as_both_types() -> None:
    """F2-6: `전체 선택` on two types sends `source_type=twitter,telegram`; the browser writes the comma as %2C."""
    plain, encoded, narrowed, images = _entry_events(
        [
            req("2026-03-18 10:00", "q=abc&source_type=twitter,telegram"),
            req("2026-03-18 10:01", "q=abc&source_type=news%2Ctelegram"),
            req("2026-03-18 10:02", "q=abc&source_type=twitter%2Ctelegram&telegram_channel=chan_a"),
            req("2026-03-18 10:03", "q=abc&source_type=twitter%2Ctelegram&has_images=true"),
        ]
    )
    assert cli.describe_filters(plain) == "X·텔레그램"
    assert cli.describe_filters(encoded) == "뉴스·텔레그램"
    assert cli.describe_filters(narrowed) == "X·텔레그램, 텔레그램 채널 chan\\_a"
    assert cli.describe_filters(images) == "X·텔레그램, 이미지 있는 X 글만"


def test_search_table_counts_requests_per_filter(tmp_path: Path) -> None:
    channel = "q=abc&source_type=telegram&telegram_channel=chan_a&date_from=2026-03-16&date_to=2026-03-18"
    searches = [
        req("2026-03-18 09:00", channel),
        req("2026-03-18 09:01", channel),
        req("2026-03-18 09:02", "q=abc"),
        req("2026-03-18 10:00", "q=single&source_type=twitter&twitter_user=user_a"),
        req("2026-03-18 10:01", "q=single&source_type=twitter&twitter_user=user_a"),
        req("2026-03-18 11:00", "q=plain"),
    ]
    text = _digest_text(tmp_path, searches, [])
    assert "| 검색어 | 횟수 | 요청 | 마지막 | 결과 없던 요청 | 지금(필터 없이) | 동의어 | 필터 |" in text
    cells = {row[0]: row[-1] for row in _table_rows(text, "많이 쓴 검색어")}
    assert cells == {
        "abc": "텔레그램, 텔레그램 채널 chan\\_a, 03-16~03-18 (3일): 2회<br>없음: 1회",
        "single": "X, X 계정 user\\_a",
        "plain": "없음",
    }


def test_question_table_counts_requests_per_filter(tmp_path: Path) -> None:
    users = " filters=4 source_type=twitter twitter_user=user_a,user_b date_from=2026-03-16 date_to=2026-03-18"
    questions = [
        rag("2026-03-18 12:00", rag_line("여러 조건 질문")),
        rag("2026-03-18 12:10", rag_line("여러 조건 질문", filters=users)),
        rag("2026-03-18 12:20", rag_line("여러 조건 질문", filters=users)),
        rag("2026-03-18 12:30", rag_line("필터 없는 질문", filters=" filters=0")),
        rag("2026-03-18 12:40", rag_line("옛 형식 질문")),
    ]
    text = _digest_text(tmp_path, [], questions)
    assert "| 질문 | 횟수 | 마지막 | 결과 | 비고 | 필터 |" in text
    cells = {row[0]: row[-1] for row in _table_rows(text, "AI 질문 (많이 쓴 순, 전체 목록)")}
    assert cells == {
        "여러 조건 질문": "X, X 계정 user\\_a·user\\_b, 03-16~03-18 (3일): 2회<br>-: 1회",
        "필터 없는 질문": "없음",
        "옛 형식 질문": "-",
    }


def test_filter_cell_is_capped_and_its_counts_add_up(tmp_path: Path) -> None:
    searches = [req(f"2026-03-18 09:{i:02d}", f"q=abc&source_type=twitter&twitter_user=user{i}") for i in range(7)]
    searches.append(req("2026-03-18 09:30", "q=abc&source_type=twitter&twitter_user=user0"))
    (row,) = _table_rows(_digest_text(tmp_path, searches, []), "많이 쓴 검색어")
    # most requests first, then the most recent
    assert row[-1].split("<br>") == [
        "X, X 계정 user0: 2회",
        "X, X 계정 user6: 1회",
        "X, X 계정 user5: 1회",
        "X, X 계정 user4: 1회",
        "X, X 계정 user3: 1회",
        "외 2가지: 2회",
    ]
    assert row[2] == "8"


def test_hostile_filter_values_do_not_break_the_tables(tmp_path: Path) -> None:
    value = "a%7Cb%0Ac%3Cbr%3E%3Cscript%3E"  # a|b, newline, <br>, <script>
    searches = [req("2026-03-18 09:00", f"q=abc&twitter_user={value}&date_from=%7Cx")]
    questions = [rag("2026-03-18 12:00", rag_line("질문", filters=" filters=2 twitter_user=a|b<br> date_from=|x"))]
    text = _digest_text(tmp_path, searches, questions)
    assert [row[-1] for row in _table_rows(text, "많이 쓴 검색어")] == ["X 계정 a\\|b ⏎ c&lt;br&gt;&lt;script&gt;, \\|x~"]
    assert [row[-1] for row in _table_rows(text, "AI 질문 (많이 쓴 순, 전체 목록)")] == ["X 계정 a\\|b&lt;br&gt;, \\|x~"]


def test_md_cell_keeps_one_line_and_escapes_markup() -> None:
    assert cli.md_cell("a|b\r\nc\td") == "a\\|b ⏎ c d"
    assert cli.md_cell("<script>*x*_y_`z`[l](u)") == "&lt;script&gt;\\*x\\*\\_y\\_\\`z\\`\\[l\\](u)"
    assert cli.md_cell("   ") == " "


# ---------------------------------------------------------------- 저장과 오류


def test_save_creates_folder_and_overwrites_same_period(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "data" / "usage_digest"
    assert cli.main(["--no-db", "--output-dir", str(out)], now=NOW, runner=_sample_runner()) == 0
    path = out / "usage_digest_20260306_20260320.md"
    assert path.is_file() and "저장: " in capsys.readouterr().out

    later = NOW + timedelta(hours=2)  # 같은 날 다시 실행 -> 같은 기간, 같은 파일
    runner = FakeRunner([req("2026-03-20 16:00", "q=newer")])
    assert cli.main(["--no-db", "--output-dir", str(out)], now=later, runner=runner) == 0
    assert _files(out) == {path.name}
    assert "newer" in path.read_text(encoding="utf-8")

    assert cli.main(["--no-db", "--days", "30", "--output-dir", str(out)], now=later, runner=runner) == 0
    assert (out / "usage_digest_20260218_20260320.md").is_file()


def test_gcloud_command_is_read_only_and_bounded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GCP_PROJECT", "fake-project")
    monkeypatch.setenv("CLOUD_RUN_SERVICE", "fake-service")
    runner = _sample_runner()
    assert cli.main(["--no-db", "--no-save", "--days", "3"], now=NOW, runner=runner) == 0
    assert len(runner.calls) == 2
    for cmd in runner.calls:
        assert cmd[:3] == ["gcloud", "logging", "read"]
        assert 'resource.labels.service_name="fake-service"' in cmd[3]
        assert 'timestamp>="2026-03-16T15:00:00Z"' in cmd[3]  # 03-17 00:00 KST
        assert "--project=fake-project" in cmd and "--format=json" in cmd and "--quiet" in cmd


@pytest.mark.parametrize(
    ("runner", "code", "message"),
    [
        (FakeRunner(returncode=1, stderr="ERROR: (gcloud.logging.read) You do not currently have an active account selected.\nPlease run:\n  $ gcloud auth login"), 1, "gcloud 로그인이 필요합니다"),
        (FakeRunner(returncode=1, stderr="ERROR: PERMISSION_DENIED: Permission denied for logging.logEntries.list"), 1, "로그를 읽을 권한이 없습니다"),
        (FakeRunner(raise_exc=subprocess.TimeoutExpired(["gcloud"], 1)), 1, "끝나지 않았습니다"),
        (FakeRunner(raise_exc=FileNotFoundError("gcloud")), 2, "gcloud 명령을 찾을 수 없습니다"),
        (FakeRunner(), 3, "정리할 검색어와 AI 질문이 없습니다"),
    ],
)
def test_failures_and_empty_logs_keep_the_existing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], runner: FakeRunner, code: int, message: str
) -> None:
    out = tmp_path / "out"
    existing = out / "usage_digest_20260306_20260320.md"
    out.mkdir()
    existing.write_text("이전 정리본\n", encoding="utf-8")
    assert cli.main(["--no-db", "--output-dir", str(out)], now=NOW, runner=runner) == code
    assert message in capsys.readouterr().err
    assert existing.read_text(encoding="utf-8") == "이전 정리본\n"
    assert _files(out) == {existing.name}


def test_missing_gcloud_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))  # gcloud 가 없는 PATH: 실제 gcloud 를 부르지 않는다
    assert cli.main(["--no-db", "--output-dir", str(tmp_path / "out")], now=NOW) == 2
    assert "gcloud 명령을 찾을 수 없습니다" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_no_save_prints_and_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "DEFAULT_OUTPUT_DIR", tmp_path / "data" / "usage_digest")
    assert cli.main(["--no-db", "--no-save"], now=NOW, runner=_sample_runner()) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("# 운영 검색어·AI 질문 정리")
    assert "[1/2] 검색 요청 로그 조회 중" in captured.err
    assert _files(tmp_path) == set()


@pytest.mark.parametrize("days", ["0", "31", "-1"])
def test_days_out_of_range(days: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--days", days], now=NOW, runner=FakeRunner())
    assert exc.value.code == 2


def test_write_atomic_leaves_old_file_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "d" / "x.md"
    cli.write_atomic(path, "old\n")

    def boom(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cli.os, "replace", boom)
    with pytest.raises(OSError):
        cli.write_atomic(path, "new\n")
    assert path.read_text(encoding="utf-8") == "old\n"
    assert _files(tmp_path) == {"d", "d/x.md"}


def test_shell_script_is_executable_and_calls_the_module() -> None:
    script = PROJECT_ROOT / "scripts" / "usage_digest.sh"
    if not script.is_file():
        pytest.skip("scripts/ not in this checkout (backend-only submission)")
    assert script.stat().st_mode & 0o111 == 0o111
    text = script.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in text
    assert '-m app.cli.usage_digest_cli "$@"' in text
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True, timeout=30).returncode == 0


def test_long_query_judged_by_the_local_db_is_listed_as_estimate(tmp_path: Path) -> None:
    db = _seed_db(tmp_path / "news.db")
    long_query = "q=" + "%EA%B0%80" * 80  # 0건이어도 900바이트를 넘는 긴 검색어
    runner = FakeRunner([req("2026-03-18 10:00", long_query, size=950)])
    out = tmp_path / "out"
    assert cli.main(["--db", str(db), "--output-dir", str(out)], now=NOW, runner=runner) == 0
    zero = _table_rows(next(out.glob("*.md")).read_text(encoding="utf-8"), "결과가 없던 검색어")
    assert [row[:3] for row in zero] == [["가" * 80, "1 (추정)", "0"]]

    assert cli.main(["--no-db", "--output-dir", str(out)], now=NOW, runner=runner) == 0  # DB 없이는 판단하지 않는다
    text = next(out.glob("*.md")).read_text(encoding="utf-8")
    assert "## 결과가 없던 검색어" in text and "| 가가" not in text.split("## 많이 쓴 검색어")[0]


def test_search_entry_reads_the_x_image_filter(tmp_path: Path) -> None:  # F2-4
    base = "q=%EA%B0%80%EC%83%81%EC%B9%A9&source_type=twitter"
    on = cli.parse_search_entry(req("2026-03-18 10:00", base + "&has_images=true"))
    off = cli.parse_search_entry(req("2026-03-18 10:01", base))
    odd = cli.parse_search_entry(req("2026-03-18 10:02", base + "&has_images=maybe"))
    assert on is not None and off is not None and odd is not None
    assert (on.has_images, off.has_images, odd.has_images) == (True, False, False)
    assert on.filter_key != off.filter_key == odd.filter_key
    assert cli.describe_filters(on) == "X, 이미지 있는 X 글만" and cli.describe_filters(off) == "X"
    assert on.search_filters(with_filters=True).has_images is True
    assert on.search_filters(with_filters=False).has_images is False

    db = _seed_db(tmp_path / "db" / "news.db")
    cfg = replace(get_settings(), storage_mode="local", db_path=db)
    with db_session(db, settings=cfg, commit=True) as conn:
        for no, images in enumerate(("[]", '["https://pbs.twimg.com/media/a.jpg"]')):
            conn.execute(
                """
                INSERT INTO contents (
                    canonical_url, url, source_type, source, source_label, published_date, published_at,
                    title, clean_content, image_urls, collected_ymd, created_at, updated_at
                ) VALUES (?, ?, 'twitter', 'acct', 'acct', '2026-03-07', '2026-03-07', '가상칩 글', '가상칩 본문', ?, '20260307',
                          '2026-03-08T00:00:00Z', '2026-03-08T00:00:00Z')
                """,
                (f"https://x.test/{no}", f"https://x.test/{no}", images),
            )
    counts = cli.CurrentCounts(db)
    assert counts.count(off, with_filters=True) == 2
    assert counts.count(on, with_filters=True) == 1
    assert counts.count(on, with_filters=False) == 5
