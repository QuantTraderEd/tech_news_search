"""F1-3 trend briefing: one Gemini summary per issue, grounded only in the issue's representative documents.

The model answers with a JSON object: a title, an overview and one view per source type. ``parse_summary`` does not trust
it: views of source types the issue does not show are dropped, texts are cut, and only citation numbers that exist are
reported. ``BriefingSummarizer`` caches successful summaries by issue key. The key stands for the representative documents
and their numbers, so a summary outlives vector index reloads and is shared by periods that show the same numbered list.
"""

from __future__ import annotations

import re
import json
import time
import logging
import sqlite3
import threading
from typing import Any, Literal
from pathlib import Path
from collections import OrderedDict
from dataclasses import replace, dataclass
from collections.abc import Mapping, Callable
from concurrent.futures import Future

from app.config import Settings
from app.rag.service import GenerationOutcome, RagNotConfiguredError, extract_cited_indices
from app.rag.briefing import TYPE_ORDER, BriefingIssue
from app.db.connection import db_session

logger = logging.getLogger(__name__)

SummaryStatus = Literal["ok", "stale", "disabled", "unavailable", "failed"]

PROMPT_VERSION = "v2"  # part of the cache key: raise it whenever SUMMARY_SYSTEM or the prompt layout changes
BODY_CHARS = 700
TITLE_MAX_CHARS = 40
OVERVIEW_MAX_CHARS = 600
VIEW_MAX_CHARS = 500
SUMMARY_TEMPERATURE = 0.2
SUMMARY_MAX_OUTPUT_TOKENS = 4096  # thinking tokens count toward the cap
SUMMARY_TIMEOUT_MS = 30_000  # google-genai HttpOptions.timeout is in milliseconds; Hosting cuts requests at 60s
SUMMARY_CACHE_SIZE = 64

SUMMARY_SYSTEM = """당신은 반도체·AI·글로벌 테크 산업 리서치 브리핑 작성자입니다.
참고 문서([1]~[K])는 같은 이슈를 다룬 뉴스 기사(news), X 글(twitter), 텔레그램 글(telegram)입니다. 이 문서들만 근거로 이슈 하나를 한국어로 정리하세요.

출력은 아래 키를 가진 JSON 객체 하나입니다. 다른 글은 쓰지 마세요.
- "title": 이슈를 가리키는 명사구 제목. 30자 이내. 출처 이름, 이모지, 따옴표를 넣지 않습니다.
- "overview": 무슨 일이 있었고 왜 중요한지 2~3문장.
- "news": 뉴스 기사가 전한 내용 1~2문장. 뉴스 문서가 없으면 null.
- "twitter": X 글의 시각 1~2문장. X 문서가 없으면 null.
- "telegram": 텔레그램 글의 시각 1~2문장. 텔레그램 문서가 없으면 null.

규칙:
1. 참고 문서에 없는 사실·수치·전망·인과를 쓰지 마세요. 문서가 원인과 결과로 잇지 않은 두 사실을 "이에", "때문에", "이유로" 같은 말로 잇지 마세요.
2. 정도를 나타내는 말은 문서의 표현을 그대로 쓰세요. 예: "역대 최대 실적"을 "역대 최대 성장세"로, "둔화"를 "급감"으로 바꾸지 않습니다.
3. 문장 끝에 근거 문서 번호를 [1], [2] 형식으로 붙이세요. "news"·"twitter"·"telegram" 값에는 그 종류의 문서 번호만 인용하세요. 이슈와 관계없는 문서는 인용하지 마세요.
4. "overview"에 쓴 내용을 "news"·"twitter"·"telegram"에서 되풀이하지 마세요. 그 종류에만 있는 수치·해석·논조를 쓰고, 새 내용이 없으면 1문장으로 짧게 쓰세요.
5. 농담·반어·풍자로 쓴 글을 실제 의견이나 사실로 옮기지 마세요.
6. 문서의 "AI 요약"과 "본문"이 서로 어긋나면 본문을 따르세요. 본문이 잘려 보이지 않는 내용은 "AI 요약"을 근거로 써도 됩니다.
7. 문서가 확정되지 않았다고 적은 일(예: 확정 주문 없음, 검토 중)은 그 단서를 함께 쓰세요.
8. 당사자의 발언은 누가 말했는지 밝히고, "평가받습니다"처럼 제삼자의 평가로 바꾸지 마세요.
9. 문서가 내린 결론을 그대로 쓰고, 한 항목에 대한 평가를 다른 항목에 붙이지 마세요.
10. URL을 쓰지 마세요."""

_CODE_FENCE_RE = re.compile(r"^\s*```[\w-]*\s*|\s*```\s*$")


@dataclass(frozen=True)
class IssueSummary:
    title: str
    overview: str
    views: dict[str, str | None]  # always one entry per source type
    cited: tuple[int, ...]


@dataclass(frozen=True)
class SummaryResult:
    key: str
    status: SummaryStatus
    summary: IssueSummary | None = None
    cached: bool = False
    elapsed_ms: float = 0.0
    model: str | None = None


def build_summary_prompt(issue: BriefingIssue, rows: Mapping[int, sqlite3.Row], *, telegram_summary: bool) -> str:
    """User prompt with the issue's documents under their citation numbers; ``rows`` maps contents.id to its row.

    ``telegram_summary=False`` leaves out the ``AI 요약`` line of Telegram documents, as in RAG prompts (I3-2).
    """
    blocks = ["=== 참고 문서 목록 ==="]
    for doc in issue.docs:
        row = rows[doc.id]
        lines = [
            f"[{doc.number}] 출처: {row['source_label']} ({row['source_type']}) | 발행일: {row['published_date']}"
            f" | 제목: {row['title']}"
        ]
        summary = (row["summary"] or "").strip()
        if summary and (telegram_summary or row["source_type"] != "telegram"):
            lines.append(f"AI 요약: {summary}")
        lines.append(f"본문: {(row['clean_content'] or '')[:BODY_CHARS].strip()}")
        blocks.append("\n".join(lines))
    blocks.append("위 문서들만 근거로 JSON 객체 하나를 출력하세요.")
    return "\n\n".join(blocks)


def parse_summary(text: str, issue: BriefingIssue) -> IssueSummary | None:
    """The model's JSON as an ``IssueSummary``, or None when it is unusable.

    Unusable means not a JSON object, no title, no overview, or a text that is not valid Unicode.
    """
    try:
        data = json.loads(_CODE_FENCE_RE.sub("", (text or "").strip()))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None

    def field(name: str, max_chars: int) -> str:
        value = data.get(name)
        return value.strip()[:max_chars] if isinstance(value, str) else ""

    raw_title = data.get("title")
    title = " ".join(raw_title.split())[:TITLE_MAX_CHARS] if isinstance(raw_title, str) else ""
    overview = field("overview", OVERVIEW_MAX_CHARS)
    if not title or not overview:
        return None
    # The model can invent a view for a source type it was not given: only types with a shown document count.
    shown_types = {doc.source_type for doc in issue.docs}
    views = {kind: (field(kind, VIEW_MAX_CHARS) or None) if kind in shown_types else None for kind in TYPE_ORDER}
    cited_texts = "\n".join([overview, *(view for view in views.values() if view)])
    try:
        # A lone surrogate escape survives json.loads, but the response could not be encoded: cached, the summary would
        # answer HTTP 500 again and again.
        f"{title}\n{cited_texts}".encode()
    except UnicodeEncodeError:
        return None
    cited = extract_cited_indices(cited_texts, len(issue.docs))
    return IssueSummary(title=title, overview=overview, views=views, cited=tuple(cited))


@dataclass
class _GenerationLog:
    """What the summary log line says about one generation. Never holds document or summary text."""

    prompt_chars: int = 0
    outcome: GenerationOutcome | None = None
    error: str | None = None


class BriefingSummarizer:
    """Generates issue summaries, each at most once at a time, and keeps the successful ones (LRU)."""

    def __init__(
        self,
        settings: Settings,
        db_path: Path | str,
        *,
        client_provider: Callable[[], Any] | None = None,
        generate_fn: Callable[[str, str], str] | None = None,
    ) -> None:
        self._settings = settings
        self._db_path = db_path
        self._client_provider = client_provider
        self._generate_fn = generate_fn  # injected `(system, prompt) -> text` instead of Gemini (tests)
        # Guards the two dicts only; it is never held while reading the DB or generating.
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str, str], IssueSummary] = OrderedDict()
        self._running: dict[tuple[str, str, str], Future[SummaryResult]] = {}

    def summarize(self, issue: BriefingIssue) -> SummaryResult:
        """The cached summary of the issue, or a new one. Never raises for Gemini or parsing problems (``failed``)."""
        started = time.perf_counter()
        log = _GenerationLog()
        result = replace(
            self._cached_or_generated(issue, log), elapsed_ms=round((time.perf_counter() - started) * 1000.0, 1)
        )
        self._log(result, issue, log)
        return result

    def _cached_or_generated(self, issue: BriefingIssue, log: _GenerationLog) -> SummaryResult:
        model = self._settings.gemini_rag_model
        cache_key = (issue.key, PROMPT_VERSION, model)
        with self._lock:
            summary = self._cache.get(cache_key)
            if summary is not None:
                self._cache.move_to_end(cache_key)
                return SummaryResult(issue.key, "ok", summary, cached=True, model=model)
            running = self._running.get(cache_key)
            if running is None:
                future = self._running[cache_key] = Future()
        if running is not None:
            # Share the outcome of the generation under way, a failure included: trying again right after it could take
            # this request past the 60 seconds Hosting allows.
            result = running.result()
            return replace(result, cached=result.status == "ok")

        result = SummaryResult(issue.key, "failed", model=model)
        try:
            result = self._generate(issue, log)
        finally:
            with self._lock:
                del self._running[cache_key]
                if result.summary is not None:
                    self._cache[cache_key] = result.summary
                    if len(self._cache) > SUMMARY_CACHE_SIZE:
                        self._cache.popitem(last=False)
            future.set_result(result)
        return result

    def _generate(self, issue: BriefingIssue, log: _GenerationLog) -> SummaryResult:
        model = self._settings.gemini_rag_model
        try:
            rows = self._load_rows(issue)
            if len(rows) < len(issue.docs):
                return SummaryResult(issue.key, "stale")
            prompt = build_summary_prompt(
                issue, rows, telegram_summary=self._settings.rag_telegram_summary_enabled
            )
            log.prompt_chars = len(prompt)
            summary = parse_summary(self._generate_text(prompt, log), issue)
        except RagNotConfiguredError:
            return SummaryResult(issue.key, "disabled")
        except Exception as exc:
            # Only the type and HTTP status: an API error message can quote the prompt.
            code = getattr(exc, "code", None)
            log.error = type(exc).__name__ + (f"({code})" if isinstance(code, int) else "")
            return SummaryResult(issue.key, "failed", model=model)
        if summary is None:
            log.error = "unusable_answer"
            return SummaryResult(issue.key, "failed", model=model)
        return SummaryResult(issue.key, "ok", summary, model=model)

    def _load_rows(self, issue: BriefingIssue) -> dict[int, sqlite3.Row]:
        ids = [doc.id for doc in issue.docs]
        marks = ", ".join("?" for _ in ids)
        with db_session(self._db_path, settings=self._settings, read_only=True) as conn:
            rows = conn.execute(
                "SELECT id, title, summary, clean_content, source_label, source_type, published_date"
                f" FROM contents WHERE id IN ({marks})",
                ids,
            ).fetchall()
        return {int(row["id"]): row for row in rows}

    def _generate_text(self, prompt: str, log: _GenerationLog) -> str:
        if self._generate_fn is not None:
            return self._generate_fn(SUMMARY_SYSTEM, prompt)
        if self._client_provider is None:
            raise RagNotConfiguredError("No Gemini client for briefing summaries.")
        response = self._client_provider().models.generate_content(
            model=self._settings.gemini_rag_model, contents=prompt, config=self._config()
        )
        log.outcome = GenerationOutcome()
        log.outcome.update_from(response)
        return getattr(response, "text", None) or ""

    def _config(self) -> Any:
        from google.genai import types

        thinking_config = None
        if self._settings.gemini_rag_thinking_level:
            thinking_config = types.ThinkingConfig(thinking_level=self._settings.gemini_rag_thinking_level.upper())
        return types.GenerateContentConfig(
            system_instruction=SUMMARY_SYSTEM,
            temperature=SUMMARY_TEMPERATURE,
            max_output_tokens=SUMMARY_MAX_OUTPUT_TOKENS,
            thinking_config=thinking_config,
            response_mime_type="application/json",
            http_options=types.HttpOptions(timeout=SUMMARY_TIMEOUT_MS),
        )

    def _log(self, result: SummaryResult, issue: BriefingIssue, log: _GenerationLog) -> None:
        """One line per request: counts, tokens and outcome only, never a title, a summary or the prompt."""
        outcome = log.outcome or GenerationOutcome()
        logger.log(
            logging.WARNING if result.status == "failed" else logging.INFO,
            "Briefing summary: status=%s key=%s docs=%d prompt_chars=%d prompt_tokens=%s thoughts_tokens=%s "
            "output_tokens=%s finish_reason=%s elapsed_ms=%s cached=%s model=%s%s",
            result.status,
            result.key,
            len(issue.docs),
            log.prompt_chars,
            outcome.prompt_tokens,
            outcome.thoughts_tokens,
            outcome.output_tokens,
            outcome.finish_reason,
            result.elapsed_ms,
            result.cached,
            self._settings.gemini_rag_model,
            f" error={log.error}" if log.error else "",
        )
