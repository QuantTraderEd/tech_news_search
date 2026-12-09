"""Tests for the excerpt head extension (I1 follow-up): fired excerpts keep more of the lead, nothing else changes."""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

import pytest

from app.config import (
    DEFAULT_RAG_EXCERPT_HEAD_EXTRA_CHARS,
    MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS,
    get_settings,
)
from app.rag.chunks import ChunkMatch
from app.rag.excerpt import (
    BODY_EXCERPT_CHARS,
    GAP_MARKER,
    MIN_GAP_CHARS,
    TAIL_MARKER,
    KeywordMatcher,
    query_focused_excerpt,
    span_excerpt,
)
from app.rag.retriever import RetrievedDoc, extract_rag_keywords
from app.rag.service import RagService, _build_user_prompt

# 50 chars, no query keyword inside, ends on a sentence break.
FILLER = "반도체 업황은 계절적 요인에 따라 변동했고 시장은 차분하게 반응했다. "
# A lead figure without any query keyword: the kind of sentence the fixed budget used to drop.
LEAD_FACT = "현재 수율은 3나노가 약 57%, 2나노가 약 49%이며 가동률은 66%입니다. "


def _filler(chars: int) -> str:
    return (FILLER * (chars // len(FILLER) + 1))[:chars]


def _matcher(question: str) -> KeywordMatcher:
    _, keywords = extract_rag_keywords(question)
    matcher = KeywordMatcher.from_keywords(keywords)
    assert matcher is not None
    return matcher


def _pieces(text: str) -> tuple[list[str], bool]:
    tail = text.endswith(f"\n{TAIL_MARKER}")
    return text.removesuffix(f"\n{TAIL_MARKER}").split(f"\n{GAP_MARKER}\n"), tail


def _doc(doc_id: int, clean_content: str, chunk: tuple[int, int] | None = None) -> RetrievedDoc:
    return RetrievedDoc(
        id=doc_id,
        source_type="news",
        source="zdnet",
        source_label="ZDNet",
        published_date="2026-12-01",
        published_at="2026-12-01T00:00:00+00:00",
        title=f"문서 {doc_id}",
        url=f"https://example.com/{doc_id}",
        summary="요약 문장",
        clean_content=clean_content,
        original_text="",
        relevant_text="",
        matched_chunk=None if chunk is None else ChunkMatch(doc_id, 0, chunk[0], chunk[1], 0.9),
    )


# Lead (head ~350) + keyword-free lead figures at 400~450 + filler + the answer at ~1,120 (window from ~880): the
# default excerpt drops the figures; a 550-char head extension reaches the window and closes the gap.
QUESTION = "삼성전자 파운드리 수주"
ANSWER = "삼성전자 파운드리는 AMD의 MI450 수주를 확정했다."
SHORT_GAP_TEXT = _filler(400) + LEAD_FACT + _filler(675) + ANSWER + " " + _filler(1500)
# Same, but the answer sits far behind (gap > extension): the head grows, the gap stays.
LONG_GAP_TEXT = _filler(400) + LEAD_FACT + _filler(2600) + ANSWER + " " + _filler(1500)


def test_head_extra_zero_is_the_default_layout() -> None:
    matcher = _matcher(QUESTION)
    for text in (SHORT_GAP_TEXT, LONG_GAP_TEXT, _filler(5000), _filler(900)):
        assert query_focused_excerpt(text, matcher, head_extra=0) == query_focused_excerpt(text, matcher)
        assert span_excerpt(text, 2500, 3100, head_extra=0) == span_excerpt(text, 2500, 3100)


def test_texts_that_are_not_excerpted_ignore_head_extra() -> None:
    matcher = _matcher(QUESTION)
    prefix_best = ANSWER + _filler(3000)
    for text in (_filler(900), _filler(5000), prefix_best):
        for extra in (1, 550, MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS):
            result = query_focused_excerpt(text, matcher, head_extra=extra)
            assert result.excerpted is False and result.text == text[:BODY_EXCERPT_CHARS]
            assert span_excerpt(text, 100, 600, head_extra=extra).text == text.strip()[:BODY_EXCERPT_CHARS]


def test_extension_closes_a_short_gap_and_keeps_the_lead_figures() -> None:
    matcher = _matcher(QUESTION)
    base = query_focused_excerpt(SHORT_GAP_TEXT, matcher)
    assert base.excerpted and GAP_MARKER in base.text
    assert "49%" not in base.text and ANSWER in base.text  # the trade-off this follow-up fixes

    result = query_focused_excerpt(SHORT_GAP_TEXT, matcher, head_extra=550)
    pieces, tail = _pieces(result.text)
    assert result.excerpted and tail
    assert len(pieces) == 1 and SHORT_GAP_TEXT.startswith(pieces[0])  # one contiguous span from the start
    assert "49%" in result.text and ANSWER in result.text
    # The window (and so the end of the excerpt) is the one the fixed budget chose.
    base_window = _pieces(base.text)[0][-1]
    assert pieces[0].endswith(base_window)


def test_extension_lengthens_the_head_on_a_sentence_boundary_when_the_gap_stays() -> None:
    matcher = _matcher(QUESTION)
    base = query_focused_excerpt(LONG_GAP_TEXT, matcher)
    result = query_focused_excerpt(LONG_GAP_TEXT, matcher, head_extra=550)
    (base_head, base_window), _ = _pieces(base.text)
    (head, window), tail = _pieces(result.text)
    assert tail and window == base_window and ANSWER in window
    assert LONG_GAP_TEXT.startswith(head) and head.startswith(base_head)
    assert head.endswith(".")  # snapped to a sentence end, no mid-word cut
    assert len(base_head) + 550 - 120 <= len(head) <= len(base_head) + 550
    assert "49%" in head and "49%" not in base.text


def test_extended_head_does_not_end_on_a_bare_list_number() -> None:
    lead = "**1. 3분기 실적**\n* 영업이익 83.3조원으로 컨센서스를 9% 상회했습니다.\n\n"
    numbered = lead + (FILLER * 8).strip() + "\n\n**2. 메모리 업황**\n" + _filler(2500) + ANSWER + " " + _filler(1500)
    cut = numbered.index("**2.") + len("**2. ")
    matcher = _matcher(QUESTION)
    base = query_focused_excerpt(numbered, matcher)
    base_head_len = len(_pieces(base.text)[0][0])
    # An extension whose target lands right after "**2. " would snap there; the bare number line is dropped.
    result = query_focused_excerpt(numbered, matcher, head_extra=cut - base_head_len)
    (head, _), _ = _pieces(result.text)
    assert "83.3조원" in head and not head.endswith("**2.") and head.endswith("반응했다.")


def test_extension_never_runs_past_the_historical_prefix() -> None:
    matcher = _matcher(QUESTION)
    result = query_focused_excerpt(LONG_GAP_TEXT, matcher, head_extra=MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS)
    (head, window), _ = _pieces(result.text)
    assert len(head) <= BODY_EXCERPT_CHARS and head == LONG_GAP_TEXT[: len(head)].strip()
    assert ANSWER in window


def test_span_excerpt_extension_keeps_the_whole_chunk() -> None:
    text = _filler(400) + LEAD_FACT + _filler(2600) + ANSWER + " " + _filler(1500)
    start = text.index(ANSWER)
    end = start + 600
    base = span_excerpt(text, start, end)
    result = span_excerpt(text, start, end, head_extra=550)
    (base_head, base_window), _ = _pieces(base.text)
    (head, window), tail = _pieces(result.text)
    assert tail and window == base_window and window.startswith(ANSWER)
    assert text[start:end].strip() in window
    assert head.startswith(base_head) and len(head) > len(base_head) and "49%" in head


def test_span_excerpt_extension_closes_a_short_gap() -> None:
    text = _filler(1150) + ANSWER + " " + _filler(1500)
    start = text.index(ANSWER)
    assert GAP_MARKER in span_excerpt(text, start, start + 500).text
    # The head stops at the historical prefix end (1,100), which is within MIN_GAP_CHARS of the chunk.
    result = span_excerpt(text, start, start + 500, head_extra=MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS)
    pieces, tail = _pieces(result.text)
    assert tail and len(pieces) == 1 and pieces[0].startswith(text[:300]) and ANSWER in pieces[0]


def test_negative_head_extra_is_rejected() -> None:
    with pytest.raises(ValueError):
        query_focused_excerpt(SHORT_GAP_TEXT, _matcher(QUESTION), head_extra=-1)
    with pytest.raises(ValueError):
        span_excerpt(SHORT_GAP_TEXT, 2000, 2500, head_extra=-1)


def test_randomized_extension_invariants() -> None:
    """Fixed-seed fuzz: same firing decision and window, the head only grows, pieces stay verbatim and ordered."""
    rng = random.Random(20261209)
    snippets = ["HBM 가격", "수급 개선", "SK하이닉스", "에이치비엠", "AI", "HBM4", "가격", "49%"]
    chunks = [FILLER, "공백없는긴문자열" * 12, "\n\n", "Mixed English sentence here. ", "1.6T/800G·CPO→OCS "]
    matcher = _matcher("SK하이닉스 HBM 가격 수급")
    fired = closed = 0
    for _ in range(300):
        parts = [rng.choice(chunks) if rng.random() < 0.88 else rng.choice(snippets) + " " for _ in range(200)]
        text = "".join(parts).strip()
        extra = rng.choice([1, 100, 250, 550, 800, MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS])
        base = query_focused_excerpt(text, matcher)
        result = query_focused_excerpt(text, matcher, head_extra=extra)
        assert result.excerpted == base.excerpted
        if not base.excerpted:
            assert result == base
            continue
        fired += 1
        base_pieces, base_tail = _pieces(base.text)
        pieces, tail = _pieces(result.text)
        assert tail == base_tail and len(pieces) <= len(base_pieces)
        assert text.startswith(pieces[0]) and pieces[0].startswith(base_pieces[0])
        assert all(piece and piece in text for piece in pieces)
        assert pieces[-1].endswith(base_pieces[-1])  # the chosen window is kept whole
        if len(pieces) == 2:
            assert pieces[1] == base_pieces[1]
            # Pieces are stripped; the extension counts from the raw cut, which may sit after trailing whitespace.
            head_len = len(base_pieces[0])
            raw_head_end = head_len + len(text[head_len:]) - len(text[head_len:].lstrip())
            assert len(pieces[0]) <= max(head_len, min(raw_head_end + extra, BODY_EXCERPT_CHARS))
            assert text.index(pieces[1]) - len(pieces[0]) >= MIN_GAP_CHARS - 2  # strip() may eat a newline
        elif len(base_pieces) == 2:
            closed += 1
    assert fired >= 30 and closed >= 5


# --- settings and service wiring ---------------------------------------------------------------------------------


def test_settings_defaults_and_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_EXCERPT_HEAD_EXTRA_ENABLED", raising=False)
    monkeypatch.delenv("RAG_EXCERPT_HEAD_EXTRA_CHARS", raising=False)
    cfg = get_settings()
    assert cfg.rag_excerpt_head_extra_enabled is True
    assert cfg.rag_excerpt_head_extra_chars == DEFAULT_RAG_EXCERPT_HEAD_EXTRA_CHARS == 550

    monkeypatch.setenv("RAG_EXCERPT_HEAD_EXTRA_ENABLED", "false")
    monkeypatch.setenv("RAG_EXCERPT_HEAD_EXTRA_CHARS", "0")
    cfg = get_settings()
    assert cfg.rag_excerpt_head_extra_enabled is False and cfg.rag_excerpt_head_extra_chars == 0

    monkeypatch.setenv("RAG_EXCERPT_HEAD_EXTRA_ENABLED", "on")
    monkeypatch.setenv("RAG_EXCERPT_HEAD_EXTRA_CHARS", str(MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS))
    assert get_settings().rag_excerpt_head_extra_chars == MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS
    for bad in ("-1", str(MAX_RAG_EXCERPT_HEAD_EXTRA_CHARS + 1)):
        monkeypatch.setenv("RAG_EXCERPT_HEAD_EXTRA_CHARS", bad)
        with pytest.raises(ValueError):
            get_settings()
    monkeypatch.setenv("RAG_EXCERPT_HEAD_EXTRA_CHARS", "550")
    monkeypatch.setenv("RAG_EXCERPT_HEAD_EXTRA_ENABLED", "maybe")
    with pytest.raises(ValueError):
        get_settings()


class _FakeRetriever:
    def __init__(self, docs: list[RetrievedDoc], keywords: list[str]) -> None:
        self._docs, self._keywords = docs, keywords

    def retrieve(self, question: str, **_: object) -> tuple[list[RetrievedDoc], list[str]]:
        return self._docs, self._keywords

    def invalidate_cache(self) -> None:
        pass


def _prompts(cfg, docs: list[RetrievedDoc], keywords: list[str]) -> list[str]:
    prompts: list[str] = []

    def generate(system: str, user: str) -> str:
        prompts.append(user)
        return "답변 [1]"

    def stream(system: str, user: str):
        prompts.append(user)
        yield "답변 [1]"

    rag = RagService(settings=cfg, retriever=_FakeRetriever(docs, keywords), generate_fn=generate, stream_fn=stream)
    rag.ask(QUESTION)
    list(rag.ask_stream(QUESTION))
    return prompts


def test_service_json_and_stream_share_the_prompt_and_the_switch_restores_the_fixed_budget(tmp_path: Path) -> None:
    base = replace(
        get_settings(), db_path=tmp_path / "unused.db", gemini_api_key=None, gemini_fallback_config_path=None
    )
    _, keywords = extract_rag_keywords(QUESTION)
    long_doc = SHORT_GAP_TEXT
    chunk_doc = LONG_GAP_TEXT
    start = chunk_doc.index(ANSWER)
    docs = [_doc(1, long_doc), _doc(2, _filler(800)), _doc(3, chunk_doc, chunk=(start, start + 600))]
    fixed = _build_user_prompt(QUESTION, docs, keywords)

    on = replace(base, rag_excerpt_head_extra_enabled=True, rag_excerpt_head_extra_chars=550)
    prompts = _prompts(on, docs, keywords)
    assert len(prompts) == 2 and prompts[0] == prompts[1]
    assert prompts[0] == _build_user_prompt(QUESTION, docs, keywords, head_extra=550) != fixed
    assert prompts[0].count("49%") == 2 and fixed.count("49%") == 0

    # Only the excerpted blocks change: the short document renders the same.
    short_block = f"[2] 출처: ZDNet (news) | 발행일: 2026-12-01 | 제목: 문서 2\nAI 요약: 요약 문장\n본문: {_filler(800).strip()}"
    assert short_block in prompts[0] and short_block in fixed

    for off in (replace(on, rag_excerpt_head_extra_enabled=False), replace(on, rag_excerpt_head_extra_chars=0)):
        assert _prompts(off, docs, keywords) == [fixed, fixed]
