"""운영 검색어·AI 질문 정리 배치 (I5-9).

Cloud Logging 에 이미 있는 운영 로그(최근 N일)에서 검색어와 AI 질문만 뽑아 정리본(md)을 만든다.

    python -m app.cli.usage_digest_cli [--days N] [--no-save] [--no-db] [--db PATH] [--output-dir DIR]

- 운영에는 `gcloud logging read` 로 읽기만 한다. 원본 로그는 메모리에서만 다루고 파일로 남기지 않는다.
- 검색어는 Cloud Run 요청 로그의 주소(`/api/v1/search?q=...`)에서, 질문은 앱 로그 `RAG request:` 줄
  (`RagService._log_request`)에서 읽는다. IP·브라우저 정보 원문은 읽은 자리에서 버린다.
- 로컬 DB 가 있으면 앱과 같은 검색 코드로 검색어별 "지금 결과 수"를 다시 센다. DB 파일은 바꾸지 않는다
  (`open_db_readonly` 참고).
- 정리본은 `data/usage_digest/usage_digest_<시작일>_<종료일>.md` 에 저장한다 (KST, 같은 기간이면 덮어씀).

종료 코드: 0 정리본 저장·출력, 1 로그 조회 실패(로그인·권한·gcloud 오류), 2 인자·환경 오류(gcloud 없음 등),
3 기간 안에 검색과 질문이 모두 0건(저장하지 않음).
"""

from __future__ import annotations

import os
import re
import ast
import sys
import json
import time
import sqlite3
import argparse
import tempfile
import subprocess
from typing import Any, Mapping, Callable, Iterator, Sequence
from pathlib import Path
from datetime import date, datetime, timezone, timedelta
from contextlib import contextmanager
from collections import Counter
from dataclasses import field, dataclass
from urllib.parse import parse_qs, urlsplit

from app.config import PROJECT_ROOT, get_settings
from app.search.synonyms import parse_search_query
from app.search.repository import SearchFilters, SearchRepository

KST = timezone(timedelta(hours=9), "KST")

DEFAULT_DAYS = 14
MAX_DAYS = 30  # Cloud Run 로그(_Default 버킷) 보존 기간. 그보다 오래된 로그는 이미 지워졌다.
DEFAULT_SERVICE = "tech-news-search-api"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "usage_digest"

# 같은 검색어가 이 시간 안에 되풀이되면 1회로 센다. 필터를 바꾸거나 뒤로 가면 같은 검색 요청이 다시 나간다.
REPEAT_WINDOW = timedelta(minutes=10)

# 로그에는 결과 수가 없어 응답 크기로 "결과 없음"을 추정한다 (1페이지 요청이면서 이 값 미만).
# 근거 (2026-12-16 측정): 로컬에서 같은 API 를 불러 잰 본문은 0건 382~630바이트, 1건 이상 최소 924바이트이고,
# 운영 요청 로그의 responseSize 는 본문에 헤더 약 150바이트가 더해져 0건 약 500~800, 1건 이상 약 1,070 이상이다.
# 이 기준에 걸린 실제 요청 10건을 당시 필터로 로컬 DB 에서 다시 검색하니 모두 0건이었다.
ZERO_RESULT_MAX_BYTES = 900
# 0건 응답 크기 어림 (아주 긴 검색어는 0건이어도 900바이트를 넘을 수 있어 그 경우를 가려낸다).
# 0건 본문은 약 360바이트 + 검색어(q, expanded_terms 로 두 번) + 필터 값이고, 운영 헤더가 약 160바이트 붙는다.
ZERO_RESPONSE_BASE_BYTES = 520
ZERO_RESPONSE_MARGIN_BYTES = 100

# RagService._log_request 는 질문을 앞 120자까지만 남긴다 (log.question[:120]).
QUESTION_LOG_CHARS = 120

# 화면의 예시 버튼 문구 (frontend/src/utils/sources.ts 의 KEYWORD_QUICK_CHIPS · RAG_QUICK_CHIPS 와 같아야 한다).
KEYWORD_EXAMPLES = ("엔비디아", "HBM", "SK하이닉스", "삼성전자", "TSMC", "DRAM", "CoWoS")
QUESTION_EXAMPLES = (
    "DRAM 가격 추이 및 분석",
    "최신 AI 모델 성능 평가 분석",
    "엔비디아 HBM 공급망 및 패키징 동향",
    "엔비디아 블랙웰 vs 구글 TPU 비교",
)
_EXAMPLE_KEYS = frozenset(text.casefold() for text in (*KEYWORD_EXAMPLES, *QUESTION_EXAMPLES))

GCLOUD_TIMEOUT_SEC = 600
GCLOUD_LIMIT = 50000
SEARCH_LOG_FILTER = 'httpRequest.requestUrl=~"/api/v1/search[?](.*&)?q=[^&]"'
QUESTION_LOG_FILTER = 'textPayload:"RAG request:"'

EXIT_OK = 0
EXIT_LOG_READ_FAILED = 1
EXIT_USAGE = 2
EXIT_NO_LOGS = 3

# 검색 결과 수에 영향을 주는 주소 인자 (sort·page·size 는 결과 수를 바꾸지 않는다).
_LIST_FILTERS = ("source_type", "media", "twitter_user", "telegram_channel", "category")
_SOURCE_LABELS = {"news": "뉴스", "twitter": "X", "telegram": "텔레그램"}
_LIST_FILTER_LABELS = {"media": "언론사", "twitter_user": "X 계정", "telegram_channel": "텔레그램 채널", "category": "분야"}
_TRUE_VALUES = frozenset({"true", "1", "yes", "on"})
_FALSE_VALUES = frozenset({"false", "0", "no", "off"})

# 정리본의 `필터` 칸에 쓰는 상한. 이름 수는 앱 로그의 상한(rag/service.py 의 FILTER_LOG_MAX_ITEMS)과 같아야 한다:
# 앱은 이름을 그만큼 쓴 뒤 나머지를 `+K` 로 줄인다.
FILTER_SHOW_MAX_ITEMS = 10
FILTER_SHOW_MAX_COMBOS = 5  # 한 검색어·질문에 적는 조건 가짓수, 나머지는 `외 N가지`


class LogReadError(Exception):
    """gcloud logging read failed (login, permission, timeout, bad output)."""


class GcloudMissingError(Exception):
    """The gcloud command is not installed or not on PATH."""


# ---------------------------------------------------------------- 로그 해석


@dataclass(frozen=True)
class SearchEvent:
    """One /api/v1/search request with a q parameter (IP and user agent are not kept)."""

    at: datetime  # KST
    query: str
    status: int | None
    method: str
    browser: bool
    page: int
    response_size: int | None
    filters: tuple[tuple[str, str], ...] = ()  # 결과 수에 영향을 주는 필터 (기본값이 아닌 것만)
    has_summary: bool = False
    expand_synonyms: bool = True
    has_images: bool = False

    @property
    def key(self) -> str:
        return self.query.casefold()

    @property
    def filter_key(self) -> tuple[Any, ...]:
        return (self.filters, self.has_summary, self.has_images, self.expand_synonyms)

    def search_filters(self, *, with_filters: bool) -> SearchFilters:
        if not with_filters:
            return SearchFilters(q=self.query, size=1)
        return SearchFilters(
            q=self.query,
            has_summary=self.has_summary,
            has_images=self.has_images,
            expand_synonyms=self.expand_synonyms,
            size=1,
            **dict(self.filters),
        )


@dataclass(frozen=True)
class QuestionEvent:
    """One `RAG request:` summary line."""

    at: datetime  # KST
    question: str
    status: str
    docs: int | None = None
    cited: int | None = None
    truncated: bool = False
    turn: int | None = None
    filters: str | None = None  # "name=value ..." as logged, "" for no filters, None when not readable

    @property
    def key(self) -> str:
        return self.question.casefold()

    @property
    def maybe_cut(self) -> bool:
        return len(self.question) >= QUESTION_LOG_CHARS


def entry_time(entry: dict[str, Any]) -> datetime | None:
    """Cloud Logging `timestamp` (RFC 3339, UTC, up to nanoseconds) as a KST datetime."""
    raw = str(entry.get("timestamp") or "")
    match = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?(Z|[+-]\d\d:\d\d)", raw)
    if not match:
        return None
    fraction = (match.group(2) or ".0")[1:7].ljust(6, "0")
    offset = "+00:00" if match.group(3) == "Z" else match.group(3)
    return datetime.fromisoformat(f"{match.group(1)}.{fraction}{offset}").astimezone(KST)


def _parse_bool(raw: str | None, default: bool) -> bool:
    value = (raw or "").strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return default


def _parse_int(raw: Any) -> int | None:
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


def parse_search_entry(entry: dict[str, Any]) -> SearchEvent | None:
    """Extract the search request from a Cloud Run request log entry, or None when it is not one."""
    http = entry.get("httpRequest")
    at = entry_time(entry)
    if not isinstance(http, dict) or at is None:
        return None
    parts = urlsplit(str(http.get("requestUrl") or ""))
    if parts.path.rstrip("/") != "/api/v1/search":
        return None
    params = {key: values[0] for key, values in parse_qs(parts.query, keep_blank_values=True).items()}
    if "q" not in params:
        return None
    filters = []
    for name in _LIST_FILTERS:
        value = params.get(name, "").strip()
        if value and value.lower() != "all":
            filters.append((name, value))
    for name in ("date_from", "date_to"):
        value = params.get(name, "").strip()
        if value:
            filters.append((name, value))
    page = _parse_int(params.get("page"))
    return SearchEvent(
        at=at,
        query=params["q"].strip(),
        status=_parse_int(http.get("status")),
        method=str(http.get("requestMethod") or "GET").upper(),
        browser=str(http.get("userAgent") or "").startswith("Mozilla"),
        page=page if page is not None and page >= 1 else 1,
        response_size=_parse_int(http.get("responseSize")),
        filters=tuple(filters),
        has_summary=_parse_bool(params.get("has_summary"), False),
        expand_synonyms=_parse_bool(params.get("expand_synonyms"), True),
        has_images=_parse_bool(params.get("has_images"), False),
    )


_QUESTION_MARK_RE = re.compile(r" question=(?=['\"])")
_FIELD_RE = re.compile(r"(?<!\S)(status|docs|cited|truncated|turn)=(\S+)")
_LOG_FILTER_NAMES = "|".join((*_LIST_FILTERS, "date_from", "date_to", "has_summary"))
_LOG_FILTERS_RE = re.compile(
    rf"(?<!\S)max_output_tokens=\S+(?: filters=(\d+)((?: (?:{_LOG_FILTER_NAMES})=\S+)*)(?!\S))?"
)


def parse_filter_fields(head: str) -> str | None:
    """Request filters (I5-10) of the log text before ``question=``: "name=value ...", "" for none, None if unreadable.

    Only `` filters=N`` right after the first ``max_output_tokens=`` counts, followed by exactly N filter fields. Lines
    logged before I5-10 have no such field, and their ``error=`` text may hold look-alikes further on.
    """
    match = _LOG_FILTERS_RE.search(head)
    if match is None or match.group(1) is None:
        return None
    fields = match.group(2).split()
    return " ".join(fields) if match.group(1) == str(len(fields)) else None


def parse_question_text(text: str) -> tuple[str, dict[str, str]] | None:
    """Split a `RAG request:` log text into (question, fields), or None when the question cannot be read.

    The message ends with ``question=%r`` (one line: repr escapes newlines). ``error=`` and ``suggest_error=`` before
    it may hold any text, and an ERROR line may be followed by a traceback in the same text, so the question is
    the first `` question=`` on the message's last line whose remainder is exactly one Python string literal.
    """
    start = text.find("RAG request:")
    if start < 0:
        return None
    message = text[start:].split("\nTraceback (most recent call last):", 1)[0]
    line_start = message.rfind("\n") + 1
    last_line = message[line_start:].rstrip("\r")
    for match in _QUESTION_MARK_RE.finditer(last_line):
        literal = last_line[match.end() :]
        try:
            value = ast.literal_eval(literal)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
        if not isinstance(value, str):
            continue
        head = message[: line_start + match.start()]
        fields: dict[str, str] = {}
        for name, raw in _FIELD_RE.findall(head):
            # status·docs·cited·truncated come before error= (first wins); turn= comes right before question=.
            if name == "turn" or name not in fields:
                fields[name] = raw
        filters = parse_filter_fields(head)
        if filters is not None:
            fields["filters"] = filters
        return value, fields
    return None


def parse_question_entry(entry: dict[str, Any]) -> QuestionEvent | None:
    at = entry_time(entry)
    text = entry.get("textPayload")
    if at is None or not isinstance(text, str):
        return None
    parsed = parse_question_text(text)
    if parsed is None:
        return None
    question, fields = parsed
    return QuestionEvent(
        at=at,
        question=question.strip(),
        status=fields.get("status", "?"),
        docs=_parse_int(fields.get("docs")),
        cited=_parse_int(fields.get("cited")),
        truncated=fields.get("truncated") == "True",
        turn=_parse_int(fields.get("turn")),
        filters=fields.get("filters"),
    )


# ---------------------------------------------------------------- 거르기와 묶기


EXCLUDE_EMPTY = "검색어 없음"
EXCLUDE_FAILED = "실패 응답(401 등)"
EXCLUDE_NOT_BROWSER = "브라우저 아님(curl 등)"
EXCLUDE_LATER_PAGE = "2페이지 이상"


def exclusion_reason(event: SearchEvent) -> str | None:
    if not event.query:
        return EXCLUDE_EMPTY
    if event.method != "GET" or event.status != 200:
        return EXCLUDE_FAILED
    if not event.browser:
        return EXCLUDE_NOT_BROWSER
    if event.page >= 2:
        return EXCLUDE_LATER_PAGE
    return None


def filter_searches(events: Sequence[SearchEvent]) -> tuple[list[SearchEvent], Counter[str]]:
    kept: list[SearchEvent] = []
    excluded: Counter[str] = Counter()
    for event in events:
        reason = exclusion_reason(event)
        if reason is None:
            kept.append(event)
        else:
            excluded[reason] += 1
    return kept, excluded


def estimated_zero_response_bytes(event: SearchEvent) -> int:
    """Rough responseSize of a 0-result answer to this request (query echoed twice plus its expansions)."""
    parsed = parse_search_query(event.query, expand_synonyms=event.expand_synonyms)
    terms = sum(len(term.encode("utf-8")) + 3 for term in parsed.expanded_terms)
    filters = sum(len(value.encode("utf-8")) for _, value in event.filters)
    return ZERO_RESPONSE_BASE_BYTES + len(event.query.encode("utf-8")) + terms + filters


def zero_result(event: SearchEvent) -> bool | None:
    """True: no results (by response size). False: results. None: cannot tell (no size, or a very long query)."""
    size = event.response_size
    if size is None or size <= 0:
        return None
    if size < ZERO_RESULT_MAX_BYTES:
        return True
    if size <= estimated_zero_response_bytes(event) + ZERO_RESPONSE_MARGIN_BYTES:
        return None
    return False


@dataclass
class QueryStat:
    key: str
    display: str
    searches: int = 0  # 묶은 뒤 횟수
    requests: list[SearchEvent] = field(default_factory=list)

    @property
    def last(self) -> datetime:
        return self.requests[-1].at

    @property
    def zero_requests(self) -> list[SearchEvent]:
        return [event for event in self.requests if zero_result(event) is True]

    @property
    def unknown_requests(self) -> list[SearchEvent]:
        return [event for event in self.requests if zero_result(event) is None]


def group_searches(events: Sequence[SearchEvent], window: timedelta = REPEAT_WINDOW) -> list[QueryStat]:
    """Group kept requests by query (case-insensitive); a repeat within ``window`` of the previous one is not counted."""
    stats: dict[str, QueryStat] = {}
    for event in sorted(events, key=lambda item: item.at):
        stat = stats.get(event.key)
        if stat is None:
            stat = stats[event.key] = QueryStat(key=event.key, display=event.query)
        if not stat.requests or event.at - stat.requests[-1].at >= window:
            stat.searches += 1
        stat.requests.append(event)
        stat.display = event.query  # 가장 최근에 입력한 모양
    return sorted(stats.values(), key=lambda item: (-item.searches, -item.last.timestamp(), item.key))


@dataclass
class QuestionStat:
    key: str
    display: str
    events: list[QuestionEvent] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.events)

    @property
    def last(self) -> datetime:
        return self.events[-1].at


def group_questions(events: Sequence[QuestionEvent]) -> list[QuestionStat]:
    stats: dict[str, QuestionStat] = {}
    for event in sorted(events, key=lambda item: item.at):
        stat = stats.get(event.key)
        if stat is None:
            stat = stats[event.key] = QuestionStat(key=event.key, display=event.question)
        stat.events.append(event)
        stat.display = event.question
    return sorted(stats.values(), key=lambda item: (-item.count, -item.last.timestamp(), item.key))


def is_example(text: str) -> bool:
    return text.strip().casefold() in _EXAMPLE_KEYS


_REVIEW_REASONS = (
    ("error", "오류"),
    ("no_docs", "문서 없음"),
    ("aborted", "중단"),
)


def review_reasons(event: QuestionEvent) -> list[str]:
    """Why a question needs a look: error, no documents, cut-off answer, client abort, or no citations."""
    reasons = [label for status, label in _REVIEW_REASONS if event.status == status]
    if event.truncated:
        reasons.append("답변 잘림")
    if event.status == "ok" and event.cited == 0:
        reasons.append("인용 0건")
    return reasons


def synonym_status(query: str) -> tuple[str, list[str]]:
    """("있음" | "없음" | "일부", tokens without synonyms), judged by the current dictionary via parse_search_query."""
    parsed = parse_search_query(query, expand_synonyms=True)
    missing = [group[0] for group in parsed.token_groups if len(group) <= 1]
    if not parsed.token_groups or len(missing) == len(parsed.token_groups):
        return "없음", missing
    if missing:
        return "일부", missing
    return "있음", []


# ---------------------------------------------------------------- gcloud 로그 조회

Runner = Callable[[list[str], float], "subprocess.CompletedProcess[str]"]


def _default_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "CLOUDSDK_CORE_DISABLE_PROMPTS": "1"}
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False)


def _login_hint(stderr: str) -> str:
    lowered = stderr.lower()
    if any(
        marker in lowered
        for marker in (
            "gcloud auth login",
            "do not currently have an active account",
            "reauthentication",
            "refreshing your current auth tokens",
            "invalid_grant",
        )
    ):
        return "gcloud 로그인이 필요합니다. `gcloud auth login` 후 다시 실행하세요."
    if "permission" in lowered or "forbidden" in lowered or "403" in lowered:
        return "로그를 읽을 권한이 없습니다. 계정에 로그 보기 권한(roles/logging.viewer)이 있는지, GCP_PROJECT 가 맞는지 확인하세요."
    return "gcloud 로그 조회에 실패했습니다."


class LogReader:
    """Reads Cloud Run logs with `gcloud logging read` (read-only). Output stays in memory."""

    def __init__(
        self,
        *,
        project: str | None,
        service: str,
        runner: Runner | None = None,
        limit: int = GCLOUD_LIMIT,
    ) -> None:
        self.project = project
        self.service = service
        self.runner = runner or _default_runner
        self.limit = limit

    def command(self, log_filter: str, since: datetime) -> list[str]:
        since_utc = since.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        full_filter = (
            f'resource.type="cloud_run_revision" AND resource.labels.service_name="{self.service}" '
            f'AND timestamp>="{since_utc}" AND {log_filter}'
        )
        cmd = ["gcloud", "logging", "read", full_filter, f"--limit={self.limit}", "--order=asc", "--format=json"]
        if self.project:
            cmd.append(f"--project={self.project}")
        cmd.append("--quiet")
        return cmd

    def read(self, log_filter: str, since: datetime) -> list[dict[str, Any]]:
        cmd = self.command(log_filter, since)
        try:
            proc = self.runner(cmd, GCLOUD_TIMEOUT_SEC)
        except FileNotFoundError as exc:
            raise GcloudMissingError(
                "gcloud 명령을 찾을 수 없습니다. Google Cloud CLI 를 설치하고 PATH 에 넣은 뒤 다시 실행하세요."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise LogReadError(f"gcloud 로그 조회가 {GCLOUD_TIMEOUT_SEC}초 안에 끝나지 않았습니다.") from exc
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            detail = stderr[-500:] if stderr else f"종료 코드 {proc.returncode}"
            raise LogReadError(f"{_login_hint(stderr)}\n  gcloud: {detail}")
        try:
            data = json.loads(proc.stdout or "[]")
        except json.JSONDecodeError as exc:
            raise LogReadError(f"gcloud 출력이 JSON 이 아닙니다: {exc}") from exc
        if not isinstance(data, list):
            raise LogReadError("gcloud 출력이 로그 목록(JSON 배열)이 아닙니다.")
        return [entry for entry in data if isinstance(entry, dict)]


# ---------------------------------------------------------------- 로컬 DB (지금 결과 수)


def _sidecars(db_path: Path) -> tuple[Path, Path]:
    return Path(f"{db_path}-wal"), Path(f"{db_path}-shm")


def _db_signature(db_path: Path) -> tuple[Any, ...]:
    def sig(path: Path) -> tuple[int, int] | None:
        try:
            st = path.stat()
        except OSError:
            return None
        return (st.st_size, st.st_mtime_ns)

    wal, _ = _sidecars(db_path)
    return (sig(db_path), sig(wal))


def readonly_uri(db_path: Path) -> str:
    """SQLite URI that reads ``db_path`` without creating or changing any file.

    - Another connection has the database open in WAL mode (``-wal`` and ``-shm`` exist): ``mode=ro`` shares them,
      so committed WAL frames are read and no new file appears.
    - Otherwise ``immutable=1``: a plain ``mode=ro`` connection to a WAL database creates ``-wal``/``-shm`` and,
      being read-only, cannot remove them on close. ``immutable`` skips locking and the WAL index; the main file
      holds every committed row because SQLite removes ``-wal`` only after a full checkpoint.
    """
    wal, shm = _sidecars(db_path)
    uri = db_path.resolve().as_uri() + "?mode=ro"
    if not (wal.is_file() and shm.is_file()):
        uri += "&immutable=1"
    return uri


@contextmanager
def open_db_readonly(db_path: Path, *, busy_timeout_ms: int = 5000) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(readonly_uri(db_path), uri=True, timeout=busy_timeout_ms / 1000.0, check_same_thread=False)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
        yield conn
    finally:
        conn.close()


class CurrentCounts:
    """Counts of the local DB for a query, with the request's filters and without, through SearchRepository.search."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._signature = _db_signature(db_path)
        self.repo = SearchRepository(
            db_path=db_path, cache_enabled=False, session_factory=lambda: open_db_readonly(db_path)
        )
        with open_db_readonly(db_path) as conn:
            row = conn.execute("SELECT MAX(published_date) FROM contents").fetchone()
        self.max_date: str | None = row[0] if row else None
        self._cache: dict[Any, int] = {}

    def count(self, event: SearchEvent, *, with_filters: bool) -> int:
        cache_key = (event.query, event.filter_key if with_filters else None)
        if cache_key not in self._cache:
            self._cache[cache_key] = int(self.repo.search(event.search_filters(with_filters=with_filters))["total"])
        return self._cache[cache_key]

    def outside(self, event: SearchEvent) -> bool:
        """True when the request's date filter starts after the newest local article (the DB cannot answer)."""
        date_from = dict(event.filters).get("date_from")
        return bool(self.max_date and date_from and date_from > self.max_date)

    def partial(self, event: SearchEvent) -> bool:
        date_to = dict(event.filters).get("date_to")
        return bool(self.max_date and date_to and date_to > self.max_date)

    def changed(self) -> bool:
        """True when the DB file (or its WAL) changed while counting: the counts may be off."""
        return _db_signature(self.db_path) != self._signature


# ---------------------------------------------------------------- 정리본 만들기


_MD_ESCAPE_RE = re.compile(r"([\\`*_\[\]|~#!])")


def md_cell(text: Any) -> str:
    """Make text safe inside a GFM table cell: one line, `|` and markup escaped, HTML neutralised."""
    value = str(text)
    value = re.sub(r"\r\n|\r|\n", " ⏎ ", value)
    value = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\t]", " ", value)
    value = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    value = _MD_ESCAPE_RE.sub(r"\\\1", value)
    return value.strip() or " "


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]], *, right: Sequence[int] = ()) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---:" if index in right else "---" for index in range(len(headers))) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def _short_date(value: str, year: int | None = None) -> str:
    """MM-DD of an ISO date; the year stays when it is not ``year`` (if given). Other text is returned as is."""
    if not re.fullmatch(r"\d{4}-\d\d-\d\d", value) or (year is not None and value[:4] != f"{year:04d}"):
        return value
    return value[5:]


def _describe_names(items: Sequence[str]) -> str:
    """Names of a list filter, up to ``FILTER_SHOW_MAX_ITEMS`` (a longer list in the app's log line ends in `+K`)."""
    shown, rest = items[:FILTER_SHOW_MAX_ITEMS], items[FILTER_SHOW_MAX_ITEMS:]
    hidden = int(rest[0][1:]) if len(rest) == 1 and re.fullmatch(r"\+[0-9]{1,9}", rest[0]) else len(rest)
    return "·".join(md_cell(item) for item in shown) + (f" 외 {hidden}개" if hidden else "")


def _describe(
    filters: Mapping[str, str], year: int, *, has_summary: bool, expand_synonyms: bool = True, has_images: bool = False
) -> str:
    """Filters in words, already safe for a md table cell (values are escaped)."""
    parts: list[str] = []
    for name in _LIST_FILTERS:
        items = [item.strip() for item in filters.get(name, "").split(",") if item.strip()]
        if not items:
            continue
        if name == "source_type":
            parts.append("·".join(_SOURCE_LABELS.get(item.lower()) or md_cell(item) for item in items))
        else:
            parts.append(f"{_LIST_FILTER_LABELS[name]} {_describe_names(items)}")
    date_from, date_to = filters.get("date_from"), filters.get("date_to")
    if date_from or date_to:
        span = "~".join(md_cell(_short_date(value or "", year)).strip() for value in (date_from, date_to))
        try:
            days = (date.fromisoformat(date_to) - date.fromisoformat(date_from)).days + 1  # type: ignore[arg-type]
            span += f" ({days}일)"
        except (TypeError, ValueError):
            pass
        parts.append(span)
    if has_summary:
        parts.append("요약 있는 글만")
    if has_images:
        parts.append("이미지 있는 X 글만")
    if not expand_synonyms:
        parts.append("동의어 확장 끔")
    return ", ".join(parts) or "없음"


def describe_filters(event: SearchEvent) -> str:
    """Filters of a search request in words, safe for a md table cell."""
    return _describe(
        dict(event.filters),
        event.at.year,
        has_summary=event.has_summary,
        expand_synonyms=event.expand_synonyms,
        has_images=event.has_images,
    )


def describe_question_filters(event: QuestionEvent) -> str:
    """Filters of an AI question in the same words as ``describe_filters``; "-" when the log line has none to read."""
    if event.filters is None:
        return "-"
    filters = dict(item.split("=", 1) for item in event.filters.split())
    return _describe(filters, event.at.year, has_summary=_parse_bool(filters.get("has_summary"), False))


def filter_breakdown(descriptions: Sequence[str]) -> str:
    """Table cell for the filters of several requests (oldest first): requests per filter set, most used first."""
    counted = Counter(reversed(descriptions)).most_common()  # 요청 수가 같으면 최근에 쓴 조건이 먼저
    if len(counted) == 1:
        return counted[0][0]
    lines = [f"{text}: {n}회" for text, n in counted[:FILTER_SHOW_MAX_COMBOS]]
    rest = counted[FILTER_SHOW_MAX_COMBOS:]
    if rest:
        lines.append(f"외 {len(rest)}가지: {sum(n for _, n in rest)}회")
    return "<br>".join(lines)


def _fmt_time(value: datetime) -> str:
    return value.astimezone(KST).strftime("%m-%d %H:%M")


def _fmt_day(value: datetime) -> str:
    return value.astimezone(KST).strftime("%Y-%m-%d")


def _example_mark(text: str) -> str:
    return " `예시`" if is_example(text) else ""


@dataclass
class Digest:
    start: datetime  # KST, 기간 시작 (자정)
    end: datetime  # KST, 실행 시각
    days: int
    search_entries: int
    question_entries: int
    searches: list[QueryStat]
    excluded: Counter[str]
    questions: list[QuestionStat]
    unparsed_questions: int
    first_search: datetime | None = None
    first_question: datetime | None = None
    counts: CurrentCounts | None = None
    db_note: str = ""
    truncated_reads: list[str] = field(default_factory=list)

    @property
    def total_searches(self) -> int:
        return sum(stat.searches for stat in self.searches)

    @property
    def total_questions(self) -> int:
        return sum(stat.count for stat in self.questions)

    @property
    def zero_queries(self) -> list[QueryStat]:
        rows = [stat for stat in self.searches if stat.zero_requests or self._unknown_zero(stat)]
        return sorted(rows, key=lambda stat: (-len(stat.zero_requests), -stat.last.timestamp(), stat.key))

    def _unknown_zero(self, stat: QueryStat) -> list[SearchEvent]:
        """Requests too long to judge by size that the local DB also finds nothing for (listed as "추정")."""
        if self.counts is None:
            return []
        return [
            event
            for event in stat.unknown_requests
            if event.response_size
            and not self.counts.outside(event)
            and self.counts.count(event, with_filters=True) == 0
        ]

    @property
    def review_events(self) -> list[tuple[QuestionEvent, list[str]]]:
        rows = []
        for stat in self.questions:
            for event in stat.events:
                reasons = review_reasons(event)
                if reasons:
                    rows.append((event, reasons))
        return sorted(rows, key=lambda row: row[0].at)

    @property
    def file_name(self) -> str:
        return f"usage_digest_{self.start:%Y%m%d}_{self.end:%Y%m%d}.md"

    @property
    def is_empty(self) -> bool:
        return not self.searches and not self.questions

    def summary_lines(self) -> list[str]:
        return [
            f"운영 검색어·질문 정리  {_fmt_day(self.start)} ~ {_fmt_day(self.end)} (KST)",
            f"검색 {self.total_searches}회 · 서로 다른 검색어 {len(self.searches)}개 | "
            f"AI 질문 {self.total_questions}회 · 서로 다른 질문 {len(self.questions)}개",
            f"결과가 없던 검색어 {len(self.zero_queries)}개 · 확인이 필요한 질문 {len(self.review_events)}건",
        ]

    # ---- md

    def _now_cells(self, event: SearchEvent) -> tuple[str, str]:
        if self.counts is None:
            return "-", "-"
        if self.counts.outside(event):
            same = "DB에 없는 기간"
        else:
            same = f"{self.counts.count(event, with_filters=True):,}"
            if self.counts.partial(event):
                same += f" (DB는 {_short_date(self.counts.max_date or '')}까지)"
        free = f"{self.counts.count(event, with_filters=False):,}"
        return same, free

    def _section_zero(self) -> list[str]:
        lines = ["## 결과가 없던 검색어", ""]
        lines.append(
            f"1페이지 응답이 {ZERO_RESULT_MAX_BYTES}바이트 미만이면 결과 없음으로 본다(응답 크기로 추정, 로그에 결과 수는 없다). "
            "`당시 필터`와 `지금(같은 필터)`는 가장 최근의 0건 요청 기준이다. 같은 필터로도 지금 결과가 있으면 그 사이 글이 "
            "늘었거나 사전이 바뀐 것이고, 필터 없이만 결과가 있으면 필터(기간 등)가 좁았던 것이다."
        )
        lines.append("")
        rows = []
        for stat in self.zero_queries:
            zero = stat.zero_requests or self._unknown_zero(stat)
            basis = zero[-1]
            zero_cell = f"{len(zero)}" if stat.zero_requests else f"{len(zero)} (추정)"
            others = {event.filter_key for event in zero} - {basis.filter_key}
            filters = describe_filters(basis) + (f" 외 {len(others)}가지" if others else "")
            same, free = self._now_cells(basis)
            dictionary, _ = synonym_status(stat.display)
            with_results = sum(1 for event in stat.requests if zero_result(event) is False)
            rows.append(
                [
                    md_cell(stat.display) + _example_mark(stat.display),
                    zero_cell,
                    with_results,
                    _fmt_time(basis.at),
                    filters,
                    same,
                    free,
                    dictionary,
                ]
            )
        if not rows:
            return [*lines, "없음.", ""]
        headers = ["검색어", "0건 요청", "결과 있던 요청", "마지막", "당시 필터", "지금(같은 필터)", "지금(필터 없이)", "동의어"]
        return [*lines, *_table(headers, rows, right=(1, 2, 5, 6)), ""]

    def _section_top(self) -> list[str]:
        lines = ["## 많이 쓴 검색어", ""]
        if not self.searches:
            return [*lines, "없음.", ""]
        rows = []
        for stat in self.searches:
            dictionary, _ = synonym_status(stat.display)
            free = f"{self.counts.count(stat.requests[-1], with_filters=False):,}" if self.counts else "-"
            rows.append(
                [
                    md_cell(stat.display) + _example_mark(stat.display),
                    stat.searches,
                    len(stat.requests),
                    _fmt_time(stat.last),
                    len(stat.zero_requests),
                    free,
                    dictionary,
                    filter_breakdown([describe_filters(event) for event in stat.requests]),
                ]
            )
        headers = ["검색어", "횟수", "요청", "마지막", "결과 없던 요청", "지금(필터 없이)", "동의어", "필터"]
        note = f"`횟수`는 같은 검색어를 {int(REPEAT_WINDOW.total_seconds() // 60)}분 안에 되풀이한 요청을 1회로 묶은 수, `요청`은 묶기 전 수다."
        note += " `필터`는 요청 때 쓴 조건이고, 여러 가지면 조건마다 요청 수를 적는다."
        return [*lines, note, "", *_table(headers, rows, right=(1, 2, 4, 5)), ""]

    def _section_synonyms(self) -> list[str]:
        lines = ["## 동의어 사전에 없는 검색어", ""]
        lines.append("지금 사전(`backend/app/search/synonyms.json`)으로 다시 판단했다. 사전을 고친 뒤 다시 실행하면 이 목록이 바뀐다.")
        lines.append("")
        rows = []
        for stat in self.searches:
            status, missing = synonym_status(stat.display)
            if status == "있음":
                continue
            rows.append(
                [
                    md_cell(stat.display) + _example_mark(stat.display),
                    stat.searches,
                    md_cell(", ".join(missing)),
                ]
            )
        if not rows:
            return [*lines, "없음.", ""]
        return [*lines, *_table(["검색어", "횟수", "사전에 없는 낱말"], rows, right=(1,)), ""]

    def _section_questions(self) -> list[str]:
        lines = ["## AI 질문 (많이 쓴 순, 전체 목록)", ""]
        if not self.questions:
            return [*lines, "없음.", ""]
        lines.append(
            "AI 질문은 어디서 보냈는지 로그에 없어 점검용 호출도 함께 세어진다. "
            f"`잘렸을 수 있음`은 로그에 남는 앞 {QUESTION_LOG_CHARS}자에 닿은 질문이다. "
            f"`필터`는 질문 때 쓴 조건이고, 여러 가지면 조건마다 질문 수를 적는다. {_UNREADABLE_FILTER_NOTE}"
        )
        lines.append("")
        rows = []
        for stat in self.questions:
            outcome = Counter(_QUESTION_STATUS_LABELS.get(event.status, event.status) for event in stat.events)
            notes = []
            if is_example(stat.display):
                notes.append("`예시`")
            if any(event.turn is not None and event.turn >= 2 for event in stat.events):
                notes.append("후속 질문")
            if any(event.maybe_cut for event in stat.events):
                notes.append("잘렸을 수 있음")
            rows.append(
                [
                    md_cell(stat.display),
                    stat.count,
                    _fmt_time(stat.last),
                    " · ".join(f"{label} {n}" for label, n in outcome.most_common()),
                    ", ".join(notes),
                    filter_breakdown([describe_question_filters(event) for event in stat.events]),
                ]
            )
        return [*lines, *_table(["질문", "횟수", "마지막", "결과", "비고", "필터"], rows, right=(1,)), ""]

    def _section_review(self) -> list[str]:
        lines = ["## 확인이 필요한 질문", ""]
        lines.append(
            "오류·문서 없음·답변 잘림·중단(사용자가 멈춤)·인용 0건인 요청. 리트리벌과 프롬프트 개선 후보다. "
            + _UNREADABLE_FILTER_NOTE
        )
        lines.append("")
        rows = [
            [
                _fmt_time(event.at),
                md_cell(event.question),
                ", ".join(reasons),
                "-" if event.docs is None else event.docs,
                "-" if event.cited is None else event.cited,
                "-" if event.turn is None else event.turn,
                describe_question_filters(event),
            ]
            for event, reasons in self.review_events
        ]
        if not rows:
            return [*lines, "없음.", ""]
        return [*lines, *_table(["시각", "질문", "이유", "문서", "인용", "차례", "필터"], rows, right=(3, 4, 5)), ""]

    def render(self) -> str:
        next_run = (self.end + timedelta(days=DEFAULT_DAYS)).strftime("%Y-%m-%d")
        excluded_total = sum(self.excluded.values())
        excluded = ", ".join(f"{reason} {n}" for reason, n in self.excluded.most_common()) or "없음"
        first = []
        if self.first_search:
            first.append(f"검색 {_fmt_time(self.first_search)}")
        if self.first_question:
            first.append(f"질문 {_fmt_time(self.first_question)}")
        lines = [
            f"# 운영 검색어·AI 질문 정리 {_fmt_day(self.start)} ~ {_fmt_day(self.end)} (KST)",
            "",
            f"- 만든 시각: {self.end:%Y-%m-%d %H:%M} KST · 최근 {self.days}일 (`--days {self.days}`)",
            f"- 읽은 로그: 검색 요청 {self.search_entries}건, AI 질문 {self.question_entries}건"
            + (f" (첫 기록 {', '.join(first)})" if first else "")
            + f". 운영 로그는 {MAX_DAYS}일 뒤 지워진다",
            f"- 비교에 쓴 로컬 DB: {self.db_note}",
            f"- **검색 {self.total_searches}회 · 서로 다른 검색어 {len(self.searches)}개 | "
            f"AI 질문 {self.total_questions}회 · 서로 다른 질문 {len(self.questions)}개**",
            f"- 뺀 검색 요청 {excluded_total}건: {excluded}",
        ]
        if self.unparsed_questions:
            lines.append(f"- 질문을 읽지 못한 `RAG request:` 줄: {self.unparsed_questions}건 (로그 형식이 바뀌었는지 확인)")
        if self.counts is not None and self.counts.changed():
            lines.append("- 주의: 결과 수를 세는 동안 로컬 DB 가 바뀌었다. 지금 결과 수가 정확하지 않을 수 있다")
        for warning in self.truncated_reads:
            lines.append(f"- 주의: {warning}")
        lines.append("- `예시` = 화면 예시 버튼과 같은 문구 (로그로는 직접 입력과 구분할 수 없다)")
        lines.append(f"- 다음 실행 권장: {next_run} 무렵 ({MAX_DAYS}일을 넘기면 그 사이 기록은 정리할 수 없다)")
        lines.append("")
        for section in (
            self._section_zero,
            self._section_top,
            self._section_synonyms,
            self._section_questions,
            self._section_review,
        ):
            lines.extend(section())
        return "\n".join(lines).rstrip("\n") + "\n"


_UNREADABLE_FILTER_NOTE = "`필터`의 `-`는 필터를 읽지 못한 줄이다(대부분 필터를 남기기 전의 줄)."
_QUESTION_STATUS_LABELS = {"ok": "정상", "error": "오류", "no_docs": "문서 없음", "aborted": "중단"}


def build_digest(
    search_entries: Sequence[dict[str, Any]],
    question_entries: Sequence[dict[str, Any]],
    *,
    start: datetime,
    end: datetime,
    days: int,
    counts: CurrentCounts | None = None,
    db_note: str = "사용 안 함",
) -> Digest:
    """Turn raw log entries (kept in memory only) into a Digest. IP and user agent never leave parse_search_entry."""
    searches: list[SearchEvent] = []
    for entry in search_entries:
        event = parse_search_entry(entry)
        if event is not None and start <= event.at <= end:
            searches.append(event)
    questions: list[QuestionEvent] = []
    unparsed = 0
    question_total = 0
    for entry in question_entries:
        at = entry_time(entry)
        if at is None or not (start <= at <= end):
            continue
        question_total += 1
        event = parse_question_entry(entry)
        if event is None:
            unparsed += 1
        else:
            questions.append(event)
    kept, excluded = filter_searches(searches)
    return Digest(
        start=start,
        end=end,
        days=days,
        search_entries=len(searches),
        question_entries=question_total,
        searches=group_searches(kept),
        excluded=excluded,
        questions=group_questions(questions),
        unparsed_questions=unparsed,
        first_search=min((event.at for event in searches), default=None),
        first_question=min((event.at for event in questions), default=None),
        counts=counts,
        db_note=db_note,
    )


def period(now: datetime, days: int) -> tuple[datetime, datetime]:
    """(start, end) in KST: from midnight ``days`` days before today up to now."""
    end = now.astimezone(KST)
    start_day = end.date() - timedelta(days=days)
    return datetime(start_day.year, start_day.month, start_day.day, tzinfo=KST), end


def write_atomic(path: Path, text: str) -> None:
    """Write via a temp file in the same folder and rename, so an earlier file survives a failed run intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


# ---------------------------------------------------------------- CLI


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _read_logs(reader: LogReader, label: str, log_filter: str, since: datetime, step: str) -> list[dict[str, Any]]:
    _progress(f"{step} {label} 로그 조회 중 (gcloud logging read, 보통 1분 안쪽)...")
    started = time.monotonic()
    entries = reader.read(log_filter, since)
    _progress(f"      {len(entries):,}건, {time.monotonic() - started:.1f}초")
    return entries


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/usage_digest.sh",
        description="운영 Cloud Logging 로그에서 검색어와 AI 질문만 뽑아 정리본(md)을 만듭니다. 운영은 읽기만 합니다.",
        epilog=(
            "환경 변수: GCP_PROJECT(기본: gcloud 기본 프로젝트), CLOUD_RUN_SERVICE(기본: "
            f"{DEFAULT_SERVICE}), DB_PATH(로컬 DB). "
            "종료 코드: 0 저장·출력, 1 로그 조회 실패, 2 인자·환경 오류(gcloud 없음 등), 3 기간 안에 로그 0건."
        ),
    )
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help=f"최근 N일 (기본 {DEFAULT_DAYS}, 최대 {MAX_DAYS})")
    parser.add_argument("--no-save", action="store_true", help="저장하지 않고 정리본을 화면에만 출력")
    parser.add_argument("--no-db", action="store_true", help="로컬 DB 로 지금 결과 수를 세지 않음")
    parser.add_argument("--db", type=Path, default=None, help="지금 결과 수를 셀 로컬 DB (기본: DB_PATH)")
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="정리본 폴더 (기본: data/usage_digest, 없으면 만듦)"
    )
    return parser


def main(argv: list[str] | None = None, *, now: datetime | None = None, runner: Runner | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not 1 <= args.days <= MAX_DAYS:
        parser.error(f"--days 는 1 이상 {MAX_DAYS} 이하여야 합니다 (운영 로그는 {MAX_DAYS}일 뒤 지워집니다).")

    start, end = period(now or datetime.now(timezone.utc), args.days)
    reader = LogReader(
        project=os.environ.get("GCP_PROJECT", "").strip() or None,
        service=os.environ.get("CLOUD_RUN_SERVICE", "").strip() or DEFAULT_SERVICE,
        runner=runner,
    )
    use_db = not args.no_db
    step_total = 3 if use_db else 2
    try:
        search_entries = _read_logs(reader, "검색 요청", SEARCH_LOG_FILTER, start, f"[1/{step_total}]")
        question_entries = _read_logs(reader, "AI 질문", QUESTION_LOG_FILTER, start, f"[2/{step_total}]")
    except GcloudMissingError as exc:
        _progress(f"오류: {exc}")
        _progress("정리본을 만들거나 바꾸지 않았습니다.")
        return EXIT_USAGE
    except LogReadError as exc:
        _progress(f"오류: {exc}")
        _progress("정리본을 만들거나 바꾸지 않았습니다.")
        return EXIT_LOG_READ_FAILED

    truncated_reads = [
        f"{label} 로그가 조회 한도 {reader.limit:,}건에 닿아 일부만 읽었을 수 있다"
        for label, entries in (("검색 요청", search_entries), ("AI 질문", question_entries))
        if len(entries) >= reader.limit
    ]

    counts: CurrentCounts | None = None
    db_note = "사용 안 함 (`--no-db`)"
    if use_db:
        db_path = (args.db or get_settings().db_path).expanduser()
        if db_path.is_file():
            try:
                counts = CurrentCounts(db_path)
                db_note = f"`{db_path.name}`, 마지막 글 날짜 {counts.max_date or '-'}"
            except sqlite3.Error as exc:
                db_note = f"`{db_path.name}` 를 읽지 못함 ({type(exc).__name__}: {exc}). 지금 결과 수 생략"
        else:
            db_note = f"없음 (`{db_path.name}`). 지금 결과 수 생략. `scripts/pull_prod_db.sh` 로 받을 수 있다"

    digest = build_digest(
        search_entries, question_entries, start=start, end=end, days=args.days, counts=counts, db_note=db_note
    )
    del search_entries, question_entries  # 원본 로그는 여기서 버린다
    digest.truncated_reads = truncated_reads

    if digest.is_empty:
        _progress(
            f"{_fmt_day(start)} ~ {_fmt_day(end)} 에 정리할 검색어와 AI 질문이 없습니다. 정리본을 저장하지 않았습니다. "
            "(GCP_PROJECT·CLOUD_RUN_SERVICE 가 맞는지도 확인하세요)"
        )
        return EXIT_NO_LOGS

    if counts is not None:
        _progress(f"[3/{step_total}] 로컬 DB 로 지금 결과 수 확인 중 (검색어 {len(digest.searches)}개)...")
    try:
        text = digest.render()
    except sqlite3.Error as exc:
        _progress(f"오류: 로컬 DB 검색 실패 ({type(exc).__name__}: {exc}). `--no-db` 로 다시 실행할 수 있습니다.")
        return EXIT_USAGE

    if args.no_save:
        sys.stdout.write(text)
        return EXIT_OK

    output_dir = (args.output_dir or DEFAULT_OUTPUT_DIR).expanduser()
    path = output_dir / digest.file_name
    write_atomic(path, text)
    for line in digest.summary_lines():
        print(line)
    print(f"저장: {path.resolve()}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
