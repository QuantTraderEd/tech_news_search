"""Grounded RAG synthesis service with strict DB-backed citation/URL mapping and SSE streaming."""

from __future__ import annotations

import re
import time
import logging
import functools
from typing import Any, Callable, Iterator, Sequence
from dataclasses import field, dataclass

from app.config import Settings, get_settings
from app.rag.compare import (
    JOINT_KEY,
    COMPARE_RULES,
    ComparePlan,
    CompareInput,
    merge_groups,
    comparison_echo,
    plan_comparison,
    build_compare_user_prompt,
)
from app.rag.excerpt import (
    EXCERPT_NOTE,
    ORIGINAL_HEAD_CHARS,
    ORIGINAL_EXCERPT_CHARS,
    Excerpt,
    KeywordMatcher,
    span_excerpt,
    query_focused_excerpt,
)
from app.rag.embedder import GeminiEmbedder
from app.rag.followup import (
    MODE_AUTO,
    MODE_SEARCH,
    FOLLOWUP_RULES,
    MODE_REANALYZE,
    SUGGEST_SYSTEM,
    FOLLOWUP_SUGGEST_TIMEOUT_MS,
    FOLLOWUP_SUGGEST_TEMPERATURE,
    FOLLOWUP_SUGGEST_DEADLINE_SEC,
    FOLLOWUP_SUGGEST_MAX_OUTPUT_TOKENS,
    RenderBlock,
    ConversationInput,
    topic_text,
    decide_mode,
    parse_suggestions,
    select_prompt_set,
    carried_candidates,
    build_suggest_prompt,
    build_followup_user_prompt,
)
from app.rag.retriever import RetrievedDoc, HybridRetriever, strip_time_phrases, extract_rag_keywords
from app.search.repository import SearchFilters, _parse_filter_csv

logger = logging.getLogger(__name__)

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

_SYSTEM_INSTRUCTION = """당신은 반도체·AI·글로벌 테크 산업 전문 리서치 어시스턴트입니다.
사용자의 질문에 대해 아래 제공된 참고 문서([1]~[K])만을 근거로 정확하고 밀도 높은 한국어 분석 리포트를 작성하세요.

필수 규칙:
1. 제공된 참고 문서에 없는 사실·수치·전망을 절대 지어내지 마세요.
2. 핵심 주장이나 수치, 시장 반응 서술 끝에는 반드시 근거 문서 번호를 [1], [2] 형식으로 인용하세요.
3. 소제목(###)과 불렛(-)을 활용해 핵심 추이, 주요 근거, 시사점을 읽기 쉽게 정리하고 날짜가 중요하면 (YYYY-MM-DD)로 함께 표기하세요.
4. URL 링크 문자열은 직접 작성하거나 추측하지 마세요. 시스템이 [번호]와 실제 원문 링크를 자동으로 연결합니다.
5. 참고 문서들의 정보가 질문에 완벽히 답하기 부족하면 부족한 범위를 솔직하게 명시하세요."""


_NO_DOCS_MESSAGE = (
    "현재 선택된 출처 및 기간 필터 조건에서 질문과 관련된 수집 문서를 찾지 못했습니다. "
    "기간을 넓히거나 다른 키워드로 다시 질문해 보세요."
)

# F1-1: a `reanalyze` follow-up whose earlier documents were all removed from the DB (re-sync, rolling deletion).
_NO_CARRIED_DOCS_MESSAGE = (
    "이전 근거 문서를 더 이상 찾을 수 없습니다(재동기화로 삭제되었을 수 있습니다). "
    "추가 검색 방식으로 다시 질문하거나 새 분석을 시작해 주세요."
)


class RagNotConfiguredError(RuntimeError):
    """Raised when Gemini generation credentials are missing."""


@dataclass
class RagReferenceItem:
    """Single DB-verified reference backing a RAG answer (guarantees 100% real URLs)."""

    ref_index: int
    id: int
    cited: bool
    source_type: str
    source: str
    source_label: str
    published_date: str
    published_at: str
    title: str
    relevant_text: str
    url: str
    categories: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    vector_score: float | None = None
    rrf_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_index": self.ref_index,
            "id": self.id,
            "cited": self.cited,
            "source_type": self.source_type,
            "source": self.source,
            "source_label": self.source_label,
            "published_date": self.published_date,
            "published_at": self.published_at,
            "title": self.title,
            "relevant_text": self.relevant_text,
            "url": self.url,
            "categories": self.categories,
            "metadata": self.metadata,
            "vector_score": self.vector_score,
            "rrf_score": self.rrf_score,
        }


def _with_comparison(payload: dict[str, Any], comparison: dict[str, Any] | None) -> dict[str, Any]:
    """``payload`` with the F1-2 echo as its last key, or as it is when there is no echo."""
    return payload if comparison is None else {**payload, "comparison": comparison}


@dataclass
class RagAnswer:
    """Complete RAG response payload combining synthesized analysis and DB-verified references."""

    question: str
    answer: str
    references: list[RagReferenceItem]
    expanded_keywords: list[str]
    retrieved_count: int
    cited_count: int
    model: str
    elapsed_ms: float
    # Gemini finish reason (e.g. "STOP", "MAX_TOKENS"); None when unknown (injected generators).
    finish_reason: str | None = None
    # True when generation ended abnormally, i.e. the answer may be cut off.
    truncated: bool = False
    # F1-2: the `comparison` echo; None (and no key in the payload) when the request carried no `compare`.
    comparison: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "question": self.question,
            "answer": self.answer,
            "references": [ref.to_dict() for ref in self.references],
            "expanded_keywords": self.expanded_keywords,
            "retrieved_count": self.retrieved_count,
            "cited_count": self.cited_count,
            "model": self.model,
            "elapsed_ms": self.elapsed_ms,
            "finish_reason": self.finish_reason,
            "truncated": self.truncated,
        }
        return _with_comparison(payload, self.comparison)


@dataclass
class RagConversationAnswer(RagAnswer):
    """F1-1 JSON answer of a `conversation` request: the plain payload + the echo and the suggested questions."""

    conversation: dict[str, Any] = field(default_factory=dict)
    suggested_questions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["conversation"] = self.conversation
        payload["suggested_questions"] = self.suggested_questions
        return payload


# Finish reasons meaning the model completed its answer normally.
_NORMAL_FINISH_REASONS = frozenset({"STOP", "FINISH_REASON_UNSPECIFIED"})


@dataclass
class GenerationOutcome:
    """Finish reason + token usage captured from a Gemini response (filled in while streaming)."""

    finish_reason: str | None = None
    prompt_tokens: int | None = None
    thoughts_tokens: int | None = None
    output_tokens: int | None = None

    @property
    def truncated(self) -> bool:
        return self.finish_reason is not None and self.finish_reason not in _NORMAL_FINISH_REASONS

    def update_from(self, response: Any) -> None:
        """Record finish_reason / usage_metadata from a response or stream chunk when present."""
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            reason = getattr(candidates[0], "finish_reason", None)
            if reason is not None:
                self.finish_reason = getattr(reason, "name", None) or str(reason)
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            self.prompt_tokens = getattr(usage, "prompt_token_count", None)
            self.thoughts_tokens = getattr(usage, "thoughts_token_count", None)
            self.output_tokens = getattr(usage, "candidates_token_count", None)


@dataclass
class FollowupLog:
    """F1-1 fields of the summary line of a `conversation` request: counts and modes only, never history text."""

    turn: int
    requested_mode: str
    mode: str = ""
    mode_reason: str = ""
    history_turns: int = 0
    history_chars: int = 0
    ledger: int = 0
    prompt_docs: int = 0
    carried_docs: int = 0
    new_docs: int = 0
    refound_docs: int = 0
    missing_docs: int = 0
    dropped_docs: int = 0
    # ok | empty | error | aborted | off | skipped_truncated | skipped_last_turn | skipped_deadline | skipped_no_docs
    suggest: str = "off"
    suggest_ms: float | None = None
    suggest_count: int = 0
    suggest_error: str | None = None
    suggest_outcome: GenerationOutcome = field(default_factory=GenerationOutcome)

    def render(self) -> str:
        usage = self.suggest_outcome
        parts = [
            f"turn={self.turn}",
            f"followup_mode={self.mode}",
            f"mode_reason={self.mode_reason}",
            f"requested_mode={self.requested_mode}",
            f"history_turns={self.history_turns}",
            f"history_chars={self.history_chars}",
            f"ledger={self.ledger}",
            f"prompt_docs={self.prompt_docs}",
            f"carried_docs={self.carried_docs}",
            f"new_docs={self.new_docs}",
            f"refound_docs={self.refound_docs}",
            f"missing_docs={self.missing_docs}",
            f"dropped_docs={self.dropped_docs}",
            f"suggest={self.suggest}",
            f"suggest_ms={self.suggest_ms}",
            f"suggest_count={self.suggest_count}",
            f"suggest_prompt_tokens={usage.prompt_tokens}",
            f"suggest_thoughts_tokens={usage.thoughts_tokens}",
            f"suggest_output_tokens={usage.output_tokens}",
        ]
        if self.suggest_error:
            parts.append(f"suggest_error={self.suggest_error}")
        return " " + " ".join(parts)


@dataclass
class CompareLog:
    """F1-2 fields of the summary line of a `compare` request: never the side names or the search texts."""

    kind: str = "none"  # subject | none
    reason: str = ""
    groups: list[tuple[str, int, int]] = field(default_factory=list)  # (key, documents used, documents found)
    embedded: int = 0  # query texts that got a vector (0 = keyword-only comparison)

    def render(self) -> str:
        groups = ",".join(f"{key}:{used}/{found}" for key, used, found in self.groups) or "-"
        return (
            f" compare={self.kind} compare_reason={self.reason} compare_groups={groups} compare_embed={self.embedded}"
        )


# I5-10: caps on the filter fields of the request summary line (the API puts no length limit on filter strings).
FILTER_LOG_MAX_ITEMS = 10  # values shown per list field, the rest becomes `+K`
FILTER_LOG_ITEM_CHARS = 40  # characters shown per value
FILTER_LOG_SCAN_CHARS = FILTER_LOG_ITEM_CHARS * 8  # characters examined per value


def _filter_log_token(value: str) -> str:
    """One filter value cut to ``FILTER_LOG_ITEM_CHARS``, each run of whitespace / unprintable characters as ``_``.

    Unprintable covers control and format (bidi, zero-width) characters and lone surrogates, which UTF-8 log output
    cannot encode.
    """
    head = value[:FILTER_LOG_SCAN_CHARS]  # the API has no length limit: never scan the whole value
    spaced = "".join(" " if ch.isspace() or not ch.isprintable() else ch for ch in head)
    token = re.sub(" +", "_", spaced)
    if len(token) <= FILTER_LOG_ITEM_CHARS and len(value) == len(head):
        return token
    return token[:FILTER_LOG_ITEM_CHARS] + "…"


def render_filter_fields(filters: SearchFilters | None) -> str:
    """`` filters=N`` plus the N non-default request filters as `` name=value`` (API field names, values as sent).

    Runs in the ``finally`` of the answer path, so it never raises: anything unexpected becomes `` filters=?``.
    """
    try:
        filters = SearchFilters() if filters is None else filters
        fields: list[str] = []
        for name in ("source_type", "media", "twitter_user", "telegram_channel", "category"):
            items = _parse_filter_csv(getattr(filters, name))
            if not items:
                continue
            shown = [_filter_log_token(item) for item in items[:FILTER_LOG_MAX_ITEMS]]
            if len(items) > FILTER_LOG_MAX_ITEMS:
                shown.append(f"+{len(items) - FILTER_LOG_MAX_ITEMS}")
            fields.append(f"{name}={','.join(shown)}")
        for name in ("date_from", "date_to"):
            value = (getattr(filters, name) or "").strip()
            if value:
                fields.append(f"{name}={_filter_log_token(value)}")
        if filters.has_summary:
            fields.append("has_summary=True")
        return "".join(f" {part}" for part in (f"filters={len(fields)}", *fields))
    except Exception:
        return " filters=?"


@dataclass
class RagRequestLog:
    """Per-request summary written as one log line when a RAG request finishes (any outcome)."""

    mode: str  # "stream" | "json"
    question: str
    started: float
    status: str = "running"  # ok | no_docs | aborted | error
    retrieve_ms: float | None = None
    retrieved_count: int = 0
    cited_count: int = 0
    answer_chars: int = 0
    first_delta_ms: float | None = None
    outcome: GenerationOutcome = field(default_factory=GenerationOutcome)
    error: BaseException | None = None
    # F1-1: only set for requests that carry `conversation` (the log line of other requests is unchanged).
    followup: FollowupLog | None = None
    # I5-10: the filters the request sent (a `reanalyze` follow-up does not search, so it does not use them).
    filters: SearchFilters | None = None
    # F1-2: only set for requests that carry `compare` (applied or not) while the feature is on.
    compare: CompareLog | None = None

    def ms_since_start(self) -> float:
        return round((time.perf_counter() - self.started) * 1000.0, 1)


def extract_cited_indices(
    answer_text: str, max_index: int, *, allowed: set[int] | frozenset[int] | None = None
) -> list[int]:
    """Parse valid 1-based [n] / [1, 2] citation numbers from generated text preserving first-seen order.

    ``allowed`` (F1-1 follow-up turns) further restricts the result to the numbers of the turn's documents.
    """
    if not answer_text or max_index <= 0:
        return []
    cited: list[int] = []
    seen: set[int] = set()
    for match in _CITATION_GROUP_RE.finditer(answer_text):
        for raw_num in match.group(1).split(","):
            num = int(raw_num.strip())
            if 1 <= num <= max_index and num not in seen and (allowed is None or num in allowed):
                seen.add(num)
                cited.append(num)
    return cited


def _render_doc_block(
    number: int, doc: RetrievedDoc, matcher: KeywordMatcher, head_extra: int, *, telegram_summary: bool = True
) -> tuple[str, bool]:
    """One numbered reference block of the prompt; returns (text, whether the body or original was excerpted).

    ``telegram_summary=False`` (``RAG_TELEGRAM_SUMMARY_ENABLED=false``, I3-2) omits only the ``AI 요약`` line of
    Telegram documents; news / X summaries are always kept.
    """
    lines = [
        f"[{number}] 출처: {doc.source_label} ({doc.source_type}) | 발행일: {doc.published_date} | 제목: {doc.title}",
    ]
    if doc.summary and doc.summary.strip() and (telegram_summary or doc.source_type != "telegram"):
        lines.append(f"AI 요약: {doc.summary.strip()}")
    chunk = doc.matched_chunk
    if chunk is not None:
        body = span_excerpt(doc.clean_content, chunk.char_start, chunk.char_end, head_extra=head_extra)
    else:
        body = query_focused_excerpt(doc.clean_content, matcher, head_extra=head_extra)
    if body.text:
        lines.append(f"{'본문(발췌)' if body.excerpted else '본문'}: {body.text}")
    excerpted = body.excerpted
    if doc.original_text and doc.original_text.strip() and doc.original_text.strip() != doc.clean_content.strip():
        # The English original follows the body: re-focused only when the (translated) body was excerpted.
        if body.excerpted:
            original = query_focused_excerpt(
                doc.original_text, matcher, budget=ORIGINAL_EXCERPT_CHARS, head_chars=ORIGINAL_HEAD_CHARS
            )
        else:
            original = Excerpt(doc.original_text.strip()[:ORIGINAL_EXCERPT_CHARS], False)
        lines.append(f"{'원문(영문, 발췌)' if original.excerpted else '원문(영문)'}: {original.text}")
        excerpted = excerpted or original.excerpted
    return "\n".join(lines), excerpted


def _build_user_prompt(
    question: str,
    docs: list[RetrievedDoc],
    keywords: Sequence[str] = (),
    *,
    head_extra: int = 0,
    telegram_summary: bool = True,
) -> str:
    """Render the numbered reference list; long bodies become query-focused excerpts of ``keywords`` (I1-1).

    Texts within the historical budgets (body 1,100 / English original 450 chars) are rendered exactly as before,
    and so is every document when ``keywords`` is empty. A document that the retriever found through a stored chunk
    (``matched_chunk``, I1-1 phase 2) shows that chunk after its head instead of the keyword window.
    ``head_extra`` lets the head of an excerpted body run on toward its window by up to that many chars (I1 follow-up);
    bodies that are not excerpted, and every body when it is 0, render as before.
    ``telegram_summary=False`` drops the ``AI 요약`` line of Telegram documents only (I3-2).
    """
    matcher = KeywordMatcher.from_keywords(keywords)
    doc_blocks: list[str] = []
    any_excerpted = False
    for idx, doc in enumerate(docs, start=1):
        block, excerpted = _render_doc_block(idx, doc, matcher, head_extra, telegram_summary=telegram_summary)
        any_excerpted = any_excerpted or excerpted
        doc_blocks.append(block)

    blocks: list[str] = [f"질문: {question}", "", "=== 참고 문서 목록 ==="]
    if any_excerpted:
        blocks.append(EXCERPT_NOTE)
    blocks.extend(doc_blocks)
    blocks.append("\n위 참고 문서만을 근거로 [번호]를 인용하여 질문에 답변해 주세요.")
    return "\n\n".join(blocks)


def _docs_to_references(
    docs: list[RetrievedDoc], cited_indices: set[int], numbers: Sequence[int] | None = None
) -> list[RagReferenceItem]:
    """References in prompt order; ``numbers`` are the conversation's pinned numbers (default 1..K)."""
    refs: list[RagReferenceItem] = []
    for idx, doc in zip(numbers if numbers is not None else range(1, len(docs) + 1), docs, strict=True):
        refs.append(
            RagReferenceItem(
                ref_index=idx,
                id=doc.id,
                cited=idx in cited_indices,
                source_type=doc.source_type,
                source=doc.source,
                source_label=doc.source_label,
                published_date=doc.published_date,
                published_at=doc.published_at,
                title=doc.title,
                relevant_text=doc.relevant_text,
                url=doc.url,
                categories=doc.categories,
                metadata=doc.metadata,
                vector_score=doc.vector_score,
                rrf_score=doc.rrf_score,
            )
        )
    return refs


class RagService:
    """Executes HybridRetriever + Gemini grounded synthesis with DB-verified URL citations."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        retriever: HybridRetriever | None = None,
        embedder: GeminiEmbedder | None = None,
        genai_client: Any | None = None,
        generate_fn: Callable[[str, str], str] | None = None,
        stream_fn: Callable[[str, str], Iterator[str]] | None = None,
        suggest_fn: Callable[[str, str], str] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or GeminiEmbedder(settings=self.settings, genai_client=genai_client)
        self.retriever = retriever or HybridRetriever(settings=self.settings, embedder=self.embedder)
        self._genai_client = genai_client
        self._generate_fn = generate_fn
        self._stream_fn = stream_fn
        # F1-1: injected suggestion generator `(system, prompt) -> text` (tests) and the clock of the chip deadline.
        self._suggest_fn = suggest_fn
        self._clock = clock or time.perf_counter

    def invalidate_cache(self) -> None:
        """Drop the retriever's in-memory vector index (e.g. right after a sync wrote to the DB)."""
        self.retriever.invalidate_cache()

    def release_db_handles(self) -> None:
        """Close the retriever's long-lived DB handles (vector cache watcher) around a snapshot reload (I5-8)."""
        release = getattr(self.retriever, "release_db_handles", None)
        if callable(release):
            release()
        else:  # retriever test doubles without the method
            self.retriever.invalidate_cache()

    def _user_prompt(self, question: str, docs: list[RetrievedDoc], keywords: Sequence[str]) -> str:
        """Prompt shared by the JSON and streaming paths (excerpt head extension per ``RAG_EXCERPT_HEAD_EXTRA_*``)."""
        settings = self.settings
        head_extra = settings.rag_excerpt_head_extra_chars if settings.rag_excerpt_head_extra_enabled else 0
        return _build_user_prompt(
            question, docs, keywords, head_extra=head_extra, telegram_summary=settings.rag_telegram_summary_enabled
        )

    def _get_client(self) -> Any:
        if self._genai_client is None:
            api_key = self.settings.resolve_gemini_api_key()
            if not api_key:
                raise RagNotConfiguredError(
                    "GEMINI_API_KEY가 설정되지 않아 AI 분석 질의(RAG)를 실행할 수 없습니다."
                )
            from google import genai

            self._genai_client = genai.Client(api_key=api_key)
        return self._genai_client

    def genai_client(self) -> Any:
        """The shared Gemini client (F1-3 briefing summaries); raises RagNotConfiguredError without an API key."""
        return self._get_client()

    def _generation_config(self, system_instruction: str) -> Any:
        """Gemini config shared by streaming and non-streaming RAG generation."""
        from google.genai import types

        thinking_config = None
        if self.settings.gemini_rag_thinking_level:
            thinking_config = types.ThinkingConfig(thinking_level=self.settings.gemini_rag_thinking_level.upper())
        return types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            # Thinking tokens count toward this cap (2048 used to cut answers off mid-sentence).
            max_output_tokens=self.settings.gemini_rag_max_output_tokens,
            thinking_config=thinking_config,
        )

    def _log_request(self, log: RagRequestLog) -> None:
        """One summary line per RAG request: ERROR on failure, WARNING when cut off, INFO otherwise."""
        outcome = log.outcome
        if log.status == "error":
            level = logging.ERROR
        elif outcome.truncated:
            level = logging.WARNING
        else:
            level = logging.INFO
        logger.log(
            level,
            "RAG request: status=%s mode=%s finish_reason=%s truncated=%s docs=%d cited=%d answer_chars=%d "
            "prompt_tokens=%s thoughts_tokens=%s output_tokens=%s retrieve_ms=%s first_delta_ms=%s elapsed_ms=%s "
            "model=%s thinking_level=%s max_output_tokens=%s%s%s%s%s question=%r",
            log.status,
            log.mode,
            outcome.finish_reason,
            outcome.truncated,
            log.retrieved_count,
            log.cited_count,
            log.answer_chars,
            outcome.prompt_tokens,
            outcome.thoughts_tokens,
            outcome.output_tokens,
            log.retrieve_ms,
            log.first_delta_ms,
            log.ms_since_start(),
            self.settings.gemini_rag_model,
            self.settings.gemini_rag_thinking_level or "model-default",
            self.settings.gemini_rag_max_output_tokens,
            render_filter_fields(log.filters),
            f" error={type(log.error).__name__}: {log.error}" if log.error is not None else "",
            log.followup.render() if log.followup is not None else "",
            log.compare.render() if log.compare is not None else "",
            log.question[:120],
            exc_info=log.error if log.status == "error" else None,
        )

    def _generate_answer(self, system_instruction: str, user_prompt: str, outcome: GenerationOutcome) -> str:
        if self._generate_fn is not None:
            return self._generate_fn(system_instruction, user_prompt)

        client = self._get_client()
        response = client.models.generate_content(
            model=self.settings.gemini_rag_model,
            contents=user_prompt,
            config=self._generation_config(system_instruction),
        )
        outcome.update_from(response)
        text = getattr(response, "text", None)
        if not text:
            reason = f" (finish_reason={outcome.finish_reason})" if outcome.finish_reason else ""
            raise RuntimeError(f"Gemini API returned an empty RAG response{reason}.")
        return text.strip()

    def _stream_answer_chunks(
        self, system_instruction: str, user_prompt: str, outcome: GenerationOutcome
    ) -> Iterator[str]:
        """Yield answer text pieces; `outcome` holds the finish reason once the iterator is exhausted."""
        if self._stream_fn is not None:
            yield from self._stream_fn(system_instruction, user_prompt)
            return

        if self._generate_fn is not None:
            yield self._generate_fn(system_instruction, user_prompt)
            return

        client = self._get_client()
        stream = client.models.generate_content_stream(
            model=self.settings.gemini_rag_model,
            contents=user_prompt,
            config=self._generation_config(system_instruction),
        )
        for chunk in stream:
            # finish_reason / usage arrive on the last chunk: keep the latest values seen.
            outcome.update_from(chunk)
            piece = getattr(chunk, "text", None)
            if piece:
                yield piece

    def ask(
        self,
        question: str,
        *,
        filters: SearchFilters | None = None,
        top_k: int = 12,
        conversation: ConversationInput | None = None,
        compare: CompareInput | None = None,
    ) -> RagAnswer:
        """Retrieve relevant documents and synthesize a grounded answer with real DB URLs.

        ``conversation`` (F1-1, validated by ``followup.validate_conversation``) switches to the conversation path and
        returns a ``RagConversationAnswer``; without it (or with ``RAG_FOLLOWUP_ENABLED=false``) nothing changes.
        ``compare`` (F1-2) searches the sides of an "A vs B" first question separately and adds the ``comparison``
        echo; without it (or with ``RAG_COMPARE_ENABLED=false``) nothing changes.
        """
        if not self.settings.rag_compare_enabled:
            compare = None
        if conversation is not None and self.settings.rag_followup_enabled:
            return self._ask_conversation(
                question, filters=filters, top_k=top_k, conversation=conversation, compare=compare
            )
        started = time.perf_counter()
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise ValueError("질문(question)을 입력해 주세요.")

        log = RagRequestLog(mode="json", question=cleaned_q, started=started, filters=filters)
        try:
            first = self._plan_first_turn(cleaned_q, filters, top_k, compare, log)
            docs, expanded_keywords = first.docs, first.expanded_keywords

            if not docs:
                log.status = "no_docs"
                return RagAnswer(
                    question=cleaned_q,
                    answer=_NO_DOCS_MESSAGE,
                    references=[],
                    expanded_keywords=expanded_keywords,
                    retrieved_count=0,
                    cited_count=0,
                    model=self.settings.gemini_rag_model,
                    elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    comparison=first.comparison,
                )

            answer_text = self._generate_answer(first.system, first.user_prompt, log.outcome)
            cited_list = extract_cited_indices(answer_text, len(docs))
            references = _docs_to_references(docs, set(cited_list))
            log.answer_chars = len(answer_text)
            log.cited_count = len(cited_list)
            log.status = "ok"

            return RagAnswer(
                question=cleaned_q,
                answer=answer_text,
                references=references,
                expanded_keywords=expanded_keywords,
                retrieved_count=len(docs),
                cited_count=len(cited_list),
                model=self.settings.gemini_rag_model,
                elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
                finish_reason=log.outcome.finish_reason,
                truncated=log.outcome.truncated,
                comparison=first.comparison,
            )
        except Exception as exc:
            log.status, log.error = "error", exc
            raise
        finally:
            self._log_request(log)

    def ask_stream(
        self,
        question: str,
        *,
        filters: SearchFilters | None = None,
        top_k: int = 12,
        conversation: ConversationInput | None = None,
        compare: CompareInput | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield SSE events: ('references', ...), ('delta', ...), ('done', ...).

        `done` carries `finish_reason` / `truncated` so the UI can flag an answer that was cut off.
        One summary line is logged per request, including client aborts and mid-stream errors
        (which reach the browser only as an SSE `error` frame after the HTTP 200 was sent).
        With ``conversation`` (F1-1) the `references` event carries the `conversation` echo and a `suggestions`
        event may follow `done`. With ``compare`` (F1-2, see ``ask``) it carries the `comparison` echo as last key.
        """
        if not self.settings.rag_compare_enabled:
            compare = None
        if conversation is not None and self.settings.rag_followup_enabled:
            yield from self._ask_stream_conversation(
                question, filters=filters, top_k=top_k, conversation=conversation, compare=compare
            )
            return
        started = time.perf_counter()
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise ValueError("질문(question)을 입력해 주세요.")

        log = RagRequestLog(mode="stream", question=cleaned_q, started=started, filters=filters)
        collected_chunks: list[str] = []
        try:
            first = self._plan_first_turn(cleaned_q, filters, top_k, compare, log)
            docs, expanded_keywords = first.docs, first.expanded_keywords

            if not docs:
                log.status = "no_docs"
                yield (
                    "references",
                    _with_comparison(
                        {
                            "question": cleaned_q,
                            "expanded_keywords": expanded_keywords,
                            "retrieved_count": 0,
                            "references": [],
                        },
                        first.comparison,
                    ),
                )
                yield ("delta", {"text": _NO_DOCS_MESSAGE})
                yield (
                    "done",
                    {
                        "cited_indices": [],
                        "cited_count": 0,
                        "model": self.settings.gemini_rag_model,
                        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
                        "finish_reason": None,
                        "truncated": False,
                    },
                )
                return

            # Emit DB-verified references first so UI renders related texts & real URLs immediately.
            initial_refs = _docs_to_references(docs, set())
            yield (
                "references",
                _with_comparison(
                    {
                        "question": cleaned_q,
                        "expanded_keywords": expanded_keywords,
                        "retrieved_count": len(docs),
                        "references": [ref.to_dict() for ref in initial_refs],
                    },
                    first.comparison,
                ),
            )

            for chunk_text in self._stream_answer_chunks(first.system, first.user_prompt, log.outcome):
                if log.first_delta_ms is None:
                    log.first_delta_ms = log.ms_since_start()
                collected_chunks.append(chunk_text)
                yield ("delta", {"text": chunk_text})

            full_answer = "".join(collected_chunks)
            cited_list = extract_cited_indices(full_answer, len(docs))
            log.cited_count = len(cited_list)
            log.status = "ok"
            yield (
                "done",
                {
                    "cited_indices": cited_list,
                    "cited_count": len(cited_list),
                    "model": self.settings.gemini_rag_model,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
                    "finish_reason": log.outcome.finish_reason,
                    "truncated": log.outcome.truncated,
                },
            )
        except GeneratorExit:
            # Client disconnected / pressed stop: the response generator is closed mid-stream.
            log.status = "aborted"
            raise
        except Exception as exc:
            log.status, log.error = "error", exc
            raise
        finally:
            if log.status != "no_docs":
                log.answer_chars = sum(len(c) for c in collected_chunks)
            self._log_request(log)

    # -----------------------------------------------------------------------------------------------------------------
    # First turn: plain request, `conversation` without turns, and the F1-2 comparison
    # -----------------------------------------------------------------------------------------------------------------

    def _plan_first_turn(
        self,
        question: str,
        filters: SearchFilters | None,
        top_k: int,
        compare: CompareInput | None,
        log: RagRequestLog,
    ) -> _FirstTurn:
        """Retrieve the documents (numbered 1..K) and build the prompt of a first question (JSON and SSE, any path).

        Without an applied comparison the retrieval call and the prompt are those of a request without ``compare``.
        """
        comparison: dict[str, Any] | None = None
        if compare is not None:
            plan = plan_comparison(question, top_k=top_k, first_turn=True)
            if plan.applied:
                return self._plan_compared_turn(question, filters, top_k, plan, log)
            log.compare = CompareLog(reason=plan.reason)
            comparison = comparison_echo(plan, None, ())
        docs, expanded_keywords = self.retriever.retrieve(question, filters=filters, top_k=top_k)
        log.retrieve_ms = log.ms_since_start()
        log.retrieved_count = len(docs)
        return _FirstTurn(
            docs=docs,
            expanded_keywords=expanded_keywords,
            system=_SYSTEM_INSTRUCTION,
            user_prompt=self._user_prompt(question, docs, expanded_keywords) if docs else "",
            comparison=comparison,
        )

    def _plan_compared_turn(
        self,
        question: str,
        filters: SearchFilters | None,
        top_k: int,
        plan: ComparePlan,
        log: RagRequestLog,
    ) -> _FirstTurn:
        """One search per group of an applied comparison (one embedding call for all), merged into numbers 1..K.

        K is ``top_k`` plus the joint group's extra documents (``RAG_COMPARE_JOINT_EXTRA_DOCS``).
        """
        extra = self.settings.rag_compare_joint_extra_docs
        clog = log.compare = CompareLog(kind=plan.kind or "none", reason=plan.reason)
        texts = list(dict.fromkeys(group.query for group in plan.groups))
        vectors = dict(zip(texts, self.retriever.embed_questions(texts), strict=True))
        clog.embedded = sum(vec is not None for vec in vectors.values())
        # `query_vec` is passed even when it is None: without it every group would embed its text again.
        results = [
            self.retriever.retrieve(group.query, filters=filters, top_k=top_k + extra, query_vec=vectors[group.query])
            for group in plan.groups
        ]
        found = [len(group_docs) for group_docs, _ in results]
        merged = merge_groups([[doc.id for doc in group_docs] for group_docs, _ in results], top_k, joint_extra=extra)
        # Each document is the object found by the group that owns it (its relevant text and chunk fit that side).
        docs_by_id = [{doc.id: doc for doc in group_docs} for group_docs, _ in results]
        grouped_docs: list[list[tuple[int, RetrievedDoc]]] = [[] for _ in plan.groups]
        for number, group_index, doc_id in merged.numbered:
            grouped_docs[group_index].append((number, docs_by_id[group_index][doc_id]))
        docs = [doc for numbered_docs in grouped_docs for _, doc in numbered_docs]
        clog.groups = [
            (group.key, len(used), count) for group, used, count in zip(plan.groups, grouped_docs, found, strict=True)
        ]
        log.retrieve_ms = log.ms_since_start()
        log.retrieved_count = len(docs)

        keywords_by_group = [keywords for _, keywords in results]
        # The whole question's keywords first, then those of the sides.
        ordered = sorted(zip(plan.groups, keywords_by_group, strict=True), key=lambda item: item[0].key != JOINT_KEY)
        expanded_keywords: dict[str, str] = {}
        for _, keywords in ordered:
            for keyword in keywords:
                expanded_keywords.setdefault(keyword.lower(), keyword)
        user_prompt = ""
        if docs:
            user_prompt = build_compare_user_prompt(
                question, plan, grouped_docs, keywords_by_group, self._head_extra(), self._doc_block_renderer()
            )
        return _FirstTurn(
            docs=docs,
            expanded_keywords=list(expanded_keywords.values()),
            system=_SYSTEM_INSTRUCTION + COMPARE_RULES,
            user_prompt=user_prompt,
            comparison=comparison_echo(plan, merged, found),
        )

    # -----------------------------------------------------------------------------------------------------------------
    # F1-1: conversation path (multi-turn follow-up questions + suggested question chips)
    # -----------------------------------------------------------------------------------------------------------------

    def _head_extra(self) -> int:
        settings = self.settings
        return settings.rag_excerpt_head_extra_chars if settings.rag_excerpt_head_extra_enabled else 0

    def _doc_block_renderer(self) -> RenderBlock:
        """Block renderer of the follow-up and comparison prompts, with the plain prompt's Telegram summary switch."""
        return functools.partial(_render_doc_block, telegram_summary=self.settings.rag_telegram_summary_enabled)

    def _plan_turn(
        self,
        question: str,
        filters: SearchFilters | None,
        top_k: int,
        conversation: ConversationInput,
        flog: FollowupLog,
        compare: CompareInput | None,
        log: RagRequestLog,
    ) -> _TurnPlan:
        """Retrieve / reload the documents of this turn, number them and build the prompt (shared by JSON and SSE)."""
        settings = self.settings
        turns = conversation.turns
        if not turns:
            # First turn: the same retrieval and prompt as a request without `conversation` (byte-identical).
            first = self._plan_first_turn(question, filters, top_k, compare, log)
            numbers = list(range(1, len(first.docs) + 1))
            flog.mode, flog.mode_reason = MODE_SEARCH, "first_turn"
            flog.prompt_docs = flog.new_docs = len(first.docs)
            return _TurnPlan(
                system=first.system,
                user_prompt=first.user_prompt,
                docs=first.docs,
                numbers=numbers,
                expanded_keywords=first.expanded_keywords,
                echo=self._echo(conversation, MODE_SEARCH, "first_turn", numbers, numbers, [], []),
                empty_message=_NO_DOCS_MESSAGE,
                questions=[question],
                comparison=first.comparison,
            )

        comparison: dict[str, Any] | None = None
        if compare is not None:  # F1-2 compares first questions only: a follow-up just says so
            compare_plan = plan_comparison(question, top_k=top_k, first_turn=False)
            log.compare = CompareLog(reason=compare_plan.reason)
            comparison = comparison_echo(compare_plan, None, ())
        ledger = conversation.ledger
        previous_questions = [turn.question for turn in turns]
        if conversation.mode == MODE_AUTO:
            mode, reason = decide_mode(question, previous_questions)
        else:
            mode, reason = conversation.mode, "requested"
        topic = topic_text([*previous_questions, question])
        _, expanded_keywords = extract_rag_keywords(strip_time_phrases(topic))
        carried = self.retriever.fetch_docs(list(ledger.values()), expanded_keywords)
        if (
            mode == MODE_REANALYZE
            and conversation.mode == MODE_AUTO
            and not carried_candidates(turns, ledger, carried)
        ):
            mode, reason = MODE_SEARCH, "carried_docs_missing"
        retrieved: list[RetrievedDoc] = []
        if mode == MODE_SEARCH:
            retrieved, expanded_keywords = self.retriever.retrieve(topic, filters=filters, top_k=top_k)
        prompt_set = select_prompt_set(
            mode, turns, ledger, carried.keys(), [doc.id for doc in retrieved], settings.rag_followup_max_docs
        )
        retrieved_by_id = {doc.id: doc for doc in retrieved}
        numbered_docs = [
            (number, retrieved_by_id.get(doc_id) or carried[doc_id]) for number, doc_id in prompt_set.numbered
        ]
        docs = [doc for _, doc in numbered_docs]
        numbers = prompt_set.numbers
        user_prompt, history_chars = (
            build_followup_user_prompt(
                question, turns, numbered_docs, expanded_keywords, self._head_extra(), mode, self._doc_block_renderer()
            )
            if docs
            else ("", 0)
        )
        flog.mode, flog.mode_reason = mode, reason
        flog.history_turns, flog.history_chars = len(turns), history_chars
        flog.ledger = len(ledger)
        flog.prompt_docs = len(docs)
        flog.new_docs = len(prompt_set.new_numbers)
        flog.carried_docs = len(docs) - flog.new_docs
        flog.refound_docs = len(prompt_set.refound_numbers)
        flog.missing_docs = len(prompt_set.missing_numbers)
        flog.dropped_docs = len(prompt_set.dropped_numbers)
        return _TurnPlan(
            system=_SYSTEM_INSTRUCTION + FOLLOWUP_RULES,
            user_prompt=user_prompt,
            docs=docs,
            numbers=numbers,
            expanded_keywords=expanded_keywords,
            echo=self._echo(
                conversation,
                mode,
                reason,
                numbers,
                list(prompt_set.new_numbers),
                list(prompt_set.missing_numbers),
                list(prompt_set.dropped_numbers),
            ),
            empty_message=_NO_DOCS_MESSAGE if mode == MODE_SEARCH else _NO_CARRIED_DOCS_MESSAGE,
            questions=[*previous_questions, question],
            comparison=comparison,
        )

    def _suggestions_wanted(self, conversation: ConversationInput) -> bool:
        """Request value and server setting (the echo's `suggest`)."""
        return conversation.suggest and self.settings.rag_followup_suggestions_enabled

    def _echo(
        self,
        conversation: ConversationInput,
        mode: str,
        reason: str,
        numbers: list[int],
        new_numbers: list[int],
        missing: list[int],
        dropped: list[int],
    ) -> dict[str, Any]:
        return {
            "turn": conversation.turn,
            "mode": mode,
            "mode_reason": reason,
            "requested_mode": conversation.mode,
            "ref_indices": list(numbers),
            "new_ref_indices": new_numbers,
            "missing_ref_indices": missing,
            "dropped_ref_indices": dropped,
            "max_turns": self.settings.rag_followup_max_turns,
            "suggest": self._suggestions_wanted(conversation),
        }

    def _suggest_skip_reason(
        self, conversation: ConversationInput, *, has_docs: bool, truncated: bool, started: float
    ) -> str | None:
        """Why no suggestion call is made for this turn (None = make it)."""
        if not self._suggestions_wanted(conversation):
            return "off"
        if not has_docs:
            return "skipped_no_docs"
        if truncated:
            return "skipped_truncated"
        if conversation.turn >= self.settings.rag_followup_max_turns:
            return "skipped_last_turn"
        if self._clock() - started >= FOLLOWUP_SUGGEST_DEADLINE_SEC:
            return "skipped_deadline"
        return None

    def _suggest_config(self) -> Any:
        """Gemini config of the small suggestion call (JSON output, short timeout; thinking as for answers)."""
        from google.genai import types

        thinking_config = None
        if self.settings.gemini_rag_thinking_level:
            thinking_config = types.ThinkingConfig(thinking_level=self.settings.gemini_rag_thinking_level.upper())
        return types.GenerateContentConfig(
            system_instruction=SUGGEST_SYSTEM,
            temperature=FOLLOWUP_SUGGEST_TEMPERATURE,
            max_output_tokens=FOLLOWUP_SUGGEST_MAX_OUTPUT_TOKENS,
            thinking_config=thinking_config,
            response_mime_type="application/json",
            http_options=types.HttpOptions(timeout=FOLLOWUP_SUGGEST_TIMEOUT_MS),
        )

    def _generate_suggestions(
        self, questions: list[str], answer: str, cited_docs: list[RetrievedDoc], flog: FollowupLog
    ) -> list[str]:
        """Up to 3 suggested follow-up questions; failures only show up in the log (never raised)."""
        t0 = self._clock()
        result: list[str] = []
        try:
            prompt = build_suggest_prompt(questions, answer, cited_docs)
            if self._suggest_fn is not None:
                text = self._suggest_fn(SUGGEST_SYSTEM, prompt)
            else:
                client = self._get_client()
                response = client.models.generate_content(
                    model=self.settings.gemini_rag_model,
                    contents=prompt,
                    config=self._suggest_config(),
                )
                flog.suggest_outcome.update_from(response)
                text = getattr(response, "text", None) or ""
            result = parse_suggestions(text or "", questions)
            flog.suggest = "ok" if result else "empty"
        except Exception as exc:  # the answer is already complete: a chip failure must not surface
            result = []
            flog.suggest, flog.suggest_error = "error", type(exc).__name__
        finally:
            flog.suggest_ms = round((self._clock() - t0) * 1000.0, 1)
            flog.suggest_count = len(result)
        return result

    @staticmethod
    def _cited_docs(plan: _TurnPlan, cited: list[int]) -> list[RetrievedDoc]:
        """Docs cited by this turn's answer in citation order (all turn docs when nothing was cited)."""
        by_number = dict(zip(plan.numbers, plan.docs, strict=True))
        return [by_number[n] for n in cited if n in by_number] or list(plan.docs)

    def _ask_conversation(
        self,
        question: str,
        *,
        filters: SearchFilters | None,
        top_k: int,
        conversation: ConversationInput,
        compare: CompareInput | None,
    ) -> RagConversationAnswer:
        """JSON variant of the conversation path (same plan / prompt / numbering as the stream)."""
        started = time.perf_counter()
        clock_started = self._clock()
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise ValueError("질문(question)을 입력해 주세요.")

        flog = FollowupLog(turn=conversation.turn, requested_mode=conversation.mode)
        log = RagRequestLog(mode="json", question=cleaned_q, started=started, followup=flog, filters=filters)
        try:
            plan = self._plan_turn(cleaned_q, filters, top_k, conversation, flog, compare, log)
            log.retrieve_ms = log.ms_since_start()
            log.retrieved_count = len(plan.docs)

            if not plan.docs:
                log.status = "no_docs"
                flog.suggest = self._suggest_skip_reason(
                    conversation, has_docs=False, truncated=False, started=clock_started
                ) or "skipped_no_docs"
                return RagConversationAnswer(
                    question=cleaned_q,
                    answer=plan.empty_message,
                    references=[],
                    expanded_keywords=plan.expanded_keywords,
                    retrieved_count=0,
                    cited_count=0,
                    model=self.settings.gemini_rag_model,
                    elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    comparison=plan.comparison,
                    conversation=plan.echo,
                    suggested_questions=[],
                )

            answer_text = self._generate_answer(plan.system, plan.user_prompt, log.outcome)
            cited_list = extract_cited_indices(answer_text, max(plan.numbers), allowed=set(plan.numbers))
            references = _docs_to_references(plan.docs, set(cited_list), plan.numbers)
            log.answer_chars = len(answer_text)
            log.cited_count = len(cited_list)
            log.status = "ok"
            skip = self._suggest_skip_reason(
                conversation, has_docs=True, truncated=log.outcome.truncated, started=clock_started
            )
            suggestions: list[str] = []
            if skip is None:
                suggestions = self._generate_suggestions(
                    plan.questions, answer_text, self._cited_docs(plan, cited_list), flog
                )
            else:
                flog.suggest = skip
            return RagConversationAnswer(
                question=cleaned_q,
                answer=answer_text,
                references=references,
                expanded_keywords=plan.expanded_keywords,
                retrieved_count=len(plan.docs),
                cited_count=len(cited_list),
                model=self.settings.gemini_rag_model,
                elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
                finish_reason=log.outcome.finish_reason,
                truncated=log.outcome.truncated,
                comparison=plan.comparison,
                conversation=plan.echo,
                suggested_questions=suggestions,
            )
        except Exception as exc:
            log.status, log.error = "error", exc
            raise
        finally:
            self._log_request(log)

    def _ask_stream_conversation(
        self,
        question: str,
        *,
        filters: SearchFilters | None,
        top_k: int,
        conversation: ConversationInput,
        compare: CompareInput | None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """SSE variant: references(+conversation) -> delta... -> done -> suggestions (only when there are some)."""
        started = time.perf_counter()
        clock_started = self._clock()
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise ValueError("질문(question)을 입력해 주세요.")

        flog = FollowupLog(turn=conversation.turn, requested_mode=conversation.mode)
        log = RagRequestLog(mode="stream", question=cleaned_q, started=started, followup=flog, filters=filters)
        collected_chunks: list[str] = []
        try:
            plan = self._plan_turn(cleaned_q, filters, top_k, conversation, flog, compare, log)
            log.retrieve_ms = log.ms_since_start()
            log.retrieved_count = len(plan.docs)

            if not plan.docs:
                log.status = "no_docs"
                flog.suggest = self._suggest_skip_reason(
                    conversation, has_docs=False, truncated=False, started=clock_started
                ) or "skipped_no_docs"
                yield (
                    "references",
                    _with_comparison(
                        {
                            "question": cleaned_q,
                            "expanded_keywords": plan.expanded_keywords,
                            "retrieved_count": 0,
                            "references": [],
                            "conversation": plan.echo,
                        },
                        plan.comparison,
                    ),
                )
                yield ("delta", {"text": plan.empty_message})
                yield (
                    "done",
                    {
                        "cited_indices": [],
                        "cited_count": 0,
                        "model": self.settings.gemini_rag_model,
                        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
                        "finish_reason": None,
                        "truncated": False,
                    },
                )
                return

            initial_refs = _docs_to_references(plan.docs, set(), plan.numbers)
            yield (
                "references",
                _with_comparison(
                    {
                        "question": cleaned_q,
                        "expanded_keywords": plan.expanded_keywords,
                        "retrieved_count": len(plan.docs),
                        "references": [ref.to_dict() for ref in initial_refs],
                        "conversation": plan.echo,
                    },
                    plan.comparison,
                ),
            )

            for chunk_text in self._stream_answer_chunks(plan.system, plan.user_prompt, log.outcome):
                if log.first_delta_ms is None:
                    log.first_delta_ms = log.ms_since_start()
                collected_chunks.append(chunk_text)
                yield ("delta", {"text": chunk_text})

            full_answer = "".join(collected_chunks)
            cited_list = extract_cited_indices(full_answer, max(plan.numbers), allowed=set(plan.numbers))
            log.cited_count = len(cited_list)
            log.status = "ok"
            skip = self._suggest_skip_reason(
                conversation, has_docs=True, truncated=log.outcome.truncated, started=clock_started
            )
            flog.suggest = skip or "pending"
            yield (
                "done",
                {
                    "cited_indices": cited_list,
                    "cited_count": len(cited_list),
                    "model": self.settings.gemini_rag_model,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
                    "finish_reason": log.outcome.finish_reason,
                    "truncated": log.outcome.truncated,
                },
            )
            if skip is None:
                suggestions = self._generate_suggestions(
                    plan.questions, full_answer, self._cited_docs(plan, cited_list), flog
                )
                if suggestions:
                    yield ("suggestions", {"questions": suggestions})
        except GeneratorExit:
            # Client disconnected / pressed stop. After `done` the answer is complete: only the chips were lost.
            if log.status == "ok":
                if flog.suggest == "pending":
                    flog.suggest = "aborted"
            else:
                log.status = "aborted"
            raise
        except Exception as exc:
            log.status, log.error = "error", exc
            raise
        finally:
            if log.status != "no_docs":
                log.answer_chars = sum(len(c) for c in collected_chunks)
            self._log_request(log)


@dataclass
class _FirstTurn:
    """Documents (numbered 1..K) and prompt of a first question, compared (F1-2) or not."""

    docs: list[RetrievedDoc]
    expanded_keywords: list[str]
    system: str
    user_prompt: str  # "" when there are no documents
    comparison: dict[str, Any] | None  # the response's echo; None when the request carried no `compare`


@dataclass
class _TurnPlan:
    """Documents, numbers and prompt of one conversation turn (F1-1)."""

    system: str
    user_prompt: str
    docs: list[RetrievedDoc]
    numbers: list[int]
    expanded_keywords: list[str]
    echo: dict[str, Any]
    empty_message: str
    questions: list[str]  # the conversation's questions including this one (suggestion prompt)
    comparison: dict[str, Any] | None = None  # F1-2 echo
