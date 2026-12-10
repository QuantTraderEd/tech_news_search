"""Grounded RAG synthesis service with strict DB-backed citation/URL mapping and SSE streaming."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

from app.config import Settings, get_settings
from app.rag.embedder import GeminiEmbedder
from app.rag.excerpt import (
    EXCERPT_NOTE,
    ORIGINAL_EXCERPT_CHARS,
    ORIGINAL_HEAD_CHARS,
    Excerpt,
    KeywordMatcher,
    query_focused_excerpt,
    span_excerpt,
)
from app.rag.retriever import HybridRetriever, RetrievedDoc
from app.search.repository import SearchFilters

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

    def to_dict(self) -> dict[str, Any]:
        return {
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

    def ms_since_start(self) -> float:
        return round((time.perf_counter() - self.started) * 1000.0, 1)


def extract_cited_indices(answer_text: str, max_index: int) -> list[int]:
    """Parse valid 1-based [n] / [1, 2] citation numbers from generated text preserving first-seen order."""
    if not answer_text or max_index <= 0:
        return []
    cited: list[int] = []
    seen: set[int] = set()
    for match in _CITATION_GROUP_RE.finditer(answer_text):
        for raw_num in match.group(1).split(","):
            num = int(raw_num.strip())
            if 1 <= num <= max_index and num not in seen:
                seen.add(num)
                cited.append(num)
    return cited


def _build_user_prompt(
    question: str, docs: list[RetrievedDoc], keywords: Sequence[str] = (), *, head_extra: int = 0
) -> str:
    """Render the numbered reference list; long bodies become query-focused excerpts of ``keywords`` (I1-1).

    Texts within the historical budgets (body 1,100 / English original 450 chars) are rendered exactly as before,
    and so is every document when ``keywords`` is empty. A document that the retriever found through a stored chunk
    (``matched_chunk``, I1-1 phase 2) shows that chunk after its head instead of the keyword window.
    ``head_extra`` lets the head of an excerpted body run on toward its window by up to that many chars (I1 follow-up);
    bodies that are not excerpted, and every body when it is 0, render as before.
    """
    matcher = KeywordMatcher.from_keywords(keywords)
    doc_blocks: list[str] = []
    any_excerpted = False
    for idx, doc in enumerate(docs, start=1):
        lines = [
            f"[{idx}] 출처: {doc.source_label} ({doc.source_type}) | 발행일: {doc.published_date} | 제목: {doc.title}",
        ]
        if doc.summary and doc.summary.strip():
            lines.append(f"AI 요약: {doc.summary.strip()}")
        chunk = doc.matched_chunk
        if chunk is not None:
            body = span_excerpt(doc.clean_content, chunk.char_start, chunk.char_end, head_extra=head_extra)
        else:
            body = query_focused_excerpt(doc.clean_content, matcher, head_extra=head_extra)
        if body.text:
            lines.append(f"{'본문(발췌)' if body.excerpted else '본문'}: {body.text}")
        if doc.original_text and doc.original_text.strip() and doc.original_text.strip() != doc.clean_content.strip():
            # The English original follows the body: re-focused only when the (translated) body was excerpted.
            if body.excerpted:
                original = query_focused_excerpt(
                    doc.original_text, matcher, budget=ORIGINAL_EXCERPT_CHARS, head_chars=ORIGINAL_HEAD_CHARS
                )
            else:
                original = Excerpt(doc.original_text.strip()[:ORIGINAL_EXCERPT_CHARS], False)
            lines.append(f"{'원문(영문, 발췌)' if original.excerpted else '원문(영문)'}: {original.text}")
            any_excerpted = any_excerpted or original.excerpted
        any_excerpted = any_excerpted or body.excerpted
        doc_blocks.append("\n".join(lines))

    blocks: list[str] = [f"질문: {question}", "", "=== 참고 문서 목록 ==="]
    if any_excerpted:
        blocks.append(EXCERPT_NOTE)
    blocks.extend(doc_blocks)
    blocks.append("\n위 참고 문서만을 근거로 [번호]를 인용하여 질문에 답변해 주세요.")
    return "\n\n".join(blocks)


def _docs_to_references(docs: list[RetrievedDoc], cited_indices: set[int]) -> list[RagReferenceItem]:
    refs: list[RagReferenceItem] = []
    for idx, doc in enumerate(docs, start=1):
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
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or GeminiEmbedder(settings=self.settings, genai_client=genai_client)
        self.retriever = retriever or HybridRetriever(settings=self.settings, embedder=self.embedder)
        self._genai_client = genai_client
        self._generate_fn = generate_fn
        self._stream_fn = stream_fn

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
        return _build_user_prompt(question, docs, keywords, head_extra=head_extra)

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
            "model=%s thinking_level=%s max_output_tokens=%s%s question=%r",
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
            f" error={type(log.error).__name__}: {log.error}" if log.error is not None else "",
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
    ) -> RagAnswer:
        """Retrieve relevant documents and synthesize a grounded answer with real DB URLs."""
        started = time.perf_counter()
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise ValueError("질문(question)을 입력해 주세요.")

        log = RagRequestLog(mode="json", question=cleaned_q, started=started)
        try:
            docs, expanded_keywords = self.retriever.retrieve(
                cleaned_q,
                filters=filters,
                top_k=top_k,
            )
            log.retrieve_ms = log.ms_since_start()
            log.retrieved_count = len(docs)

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
                )

            user_prompt = self._user_prompt(cleaned_q, docs, expanded_keywords)
            answer_text = self._generate_answer(_SYSTEM_INSTRUCTION, user_prompt, log.outcome)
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
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield SSE events: ('references', ...), ('delta', ...), ('done', ...).

        `done` carries `finish_reason` / `truncated` so the UI can flag an answer that was cut off.
        One summary line is logged per request, including client aborts and mid-stream errors
        (which reach the browser only as an SSE `error` frame after the HTTP 200 was sent).
        """
        started = time.perf_counter()
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise ValueError("질문(question)을 입력해 주세요.")

        log = RagRequestLog(mode="stream", question=cleaned_q, started=started)
        collected_chunks: list[str] = []
        try:
            docs, expanded_keywords = self.retriever.retrieve(
                cleaned_q,
                filters=filters,
                top_k=top_k,
            )
            log.retrieve_ms = log.ms_since_start()
            log.retrieved_count = len(docs)

            if not docs:
                log.status = "no_docs"
                yield (
                    "references",
                    {
                        "question": cleaned_q,
                        "expanded_keywords": expanded_keywords,
                        "retrieved_count": 0,
                        "references": [],
                    },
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
                {
                    "question": cleaned_q,
                    "expanded_keywords": expanded_keywords,
                    "retrieved_count": len(docs),
                    "references": [ref.to_dict() for ref in initial_refs],
                },
            )

            user_prompt = self._user_prompt(cleaned_q, docs, expanded_keywords)
            for chunk_text in self._stream_answer_chunks(_SYSTEM_INSTRUCTION, user_prompt, log.outcome):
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
