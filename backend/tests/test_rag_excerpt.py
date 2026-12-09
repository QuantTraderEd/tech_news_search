"""Tests for I1-1 query-focused excerpts of long documents in the RAG prompt (app.rag.excerpt + service wiring)."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from app.config import get_settings
from app.rag.excerpt import (
    BODY_EXCERPT_CHARS,
    BODY_HEAD_CHARS,
    EXCERPT_NOTE,
    GAP_MARKER,
    MIN_GAP_CHARS,
    ORIGINAL_EXCERPT_CHARS,
    TAIL_MARKER,
    KeywordMatcher,
    query_focused_excerpt,
)
from app.rag.retriever import RetrievedDoc, extract_rag_keywords
from app.rag.service import RagService, _build_user_prompt

# 50 chars, no query keyword inside; ends on a sentence break so cut points can snap to it.
FILLER = "반도체 업황은 계절적 요인에 따라 변동했고 시장은 차분하게 반응했다. "


def _filler(chars: int) -> str:
    return (FILLER * (chars // len(FILLER) + 1))[:chars]


def _doc(doc_id: int, clean_content: str, *, original_text: str = "", source_type: str = "news") -> RetrievedDoc:
    return RetrievedDoc(
        id=doc_id,
        source_type=source_type,
        source="zdnet",
        source_label="ZDNet",
        published_date="2026-12-01",
        published_at="2026-12-01T00:00:00+00:00",
        title=f"문서 {doc_id}",
        url=f"https://example.com/{doc_id}",
        summary="요약 문장",
        clean_content=clean_content,
        original_text=original_text,
        relevant_text="",
    )


def _legacy_prompt(question: str, docs: list[RetrievedDoc]) -> str:
    """Verbatim copy of the pre-I1-1 `_build_user_prompt` (fixed [:1100] / [:450] prefixes)."""
    blocks: list[str] = [f"질문: {question}", "", "=== 참고 문서 목록 ==="]
    for idx, doc in enumerate(docs, start=1):
        lines = [
            f"[{idx}] 출처: {doc.source_label} ({doc.source_type}) | 발행일: {doc.published_date} | 제목: {doc.title}",
        ]
        if doc.summary and doc.summary.strip():
            lines.append(f"AI 요약: {doc.summary.strip()}")
        body_excerpt = (doc.clean_content or "").strip()[:1100]
        if body_excerpt:
            lines.append(f"본문: {body_excerpt}")
        if doc.original_text and doc.original_text.strip() and doc.original_text.strip() != doc.clean_content.strip():
            lines.append(f"원문(영문): {doc.original_text.strip()[:450]}")
        blocks.append("\n".join(lines))
    blocks.append("\n위 참고 문서만을 근거로 [번호]를 인용하여 질문에 답변해 주세요.")
    return "\n\n".join(blocks)


def _matcher(question: str) -> KeywordMatcher:
    _, keywords = extract_rag_keywords(question)
    matcher = KeywordMatcher.from_keywords(keywords)
    assert matcher is not None
    return matcher


def _source_chars(excerpt_text: str) -> int:
    return len(excerpt_text.replace(f"\n{GAP_MARKER}\n", "").replace(f"\n{TAIL_MARKER}", ""))


def test_short_documents_and_keywordless_calls_render_exactly_like_legacy_prompt() -> None:
    question = "HBM 가격 전망"
    _, keywords = extract_rag_keywords(question)
    tail_hit = _filler(2500) + " HBM 가격은 내년에도 오를 전망이다."
    docs = [
        _doc(1, "  HBM 가격 상승. " + _filler(900) + "  "),  # <= 1100 after strip
        _doc(2, _filler(1100)),  # exactly at the budget
        _doc(3, "짧은 트윗 번역", original_text="Short tweet " + "x" * 900, source_type="twitter"),
        _doc(4, ""),
    ]
    assert _build_user_prompt(question, docs, keywords) == _legacy_prompt(question, docs)

    # Without keywords (old call signature) even long docs keep the historical [:1100] prefix.
    long_docs = [*docs, _doc(5, tail_hit, original_text="HBM " * 400, source_type="twitter")]
    assert _build_user_prompt(question, long_docs) == _legacy_prompt(question, long_docs)
    assert _build_user_prompt(question, long_docs, []) == _legacy_prompt(question, long_docs)


def test_long_document_without_keyword_hits_keeps_prefix() -> None:
    text = _filler(5000)
    result = query_focused_excerpt(text, _matcher("유리기판 양산 일정"))
    assert result.excerpted is False
    assert result.text == text[:BODY_EXCERPT_CHARS]
    assert query_focused_excerpt(text, None).text == text[:BODY_EXCERPT_CHARS]


def test_keyword_only_in_the_tail_yields_head_plus_marked_window() -> None:
    answer = "유리기판 양산 일정은 2027년 하반기로 확정됐다."
    text = _filler(4000) + answer + " " + _filler(2000)
    result = query_focused_excerpt(text, _matcher("유리기판 양산 일정"))

    assert result.excerpted is True
    head, rest = result.text.split(f"\n{GAP_MARKER}\n")
    window, tail = rest.split(f"\n{TAIL_MARKER}")
    assert tail == ""
    assert answer in window
    assert answer not in text[:BODY_EXCERPT_CHARS]
    # Head is the document start cut on a sentence boundary within the snapping range.
    assert text.startswith(head) and head.endswith(".")
    assert BODY_HEAD_CHARS - 120 <= len(head) <= BODY_HEAD_CHARS
    # Window starts at a sentence start and ends at a sentence end (no mid-word cuts).
    assert window.startswith("반도체") and window.endswith(".")
    # Same source-text budget as the old prefix; only the short markers are added.
    assert _source_chars(result.text) <= BODY_EXCERPT_CHARS


def test_prefix_is_kept_when_it_already_covers_the_keywords_best() -> None:
    text = "HBM 가격이 급등했다. " + _filler(600) + "HBM 수급이 빠듯하다. " + _filler(3000)
    text += "HBM 언급. " + _filler(500)
    result = query_focused_excerpt(text, _matcher("HBM 가격 수급"))
    assert result.excerpted is False
    assert result.text == text[:BODY_EXCERPT_CHARS]


def test_window_with_more_distinct_keyword_groups_beats_repeated_single_term() -> None:
    spam = " ".join(["고대역폭메모리 HBM 에이치비엠"] * 8) + ". "  # one synonym group, many hits
    target = "HBM 가격과 수급 전망을 함께 점검했다. "  # HBM + 가격 + 수급 groups
    text = _filler(1500) + spam + _filler(1500) + target + _filler(1500)
    result = query_focused_excerpt(text, _matcher("HBM 가격 수급"))
    assert result.excerpted is True
    assert target.strip() in result.text
    assert spam.strip() not in result.text


def test_window_adjacent_to_head_is_merged_without_gap_marker() -> None:
    # The best run spans from just after the head (CPO) to past the old 1,100-char cut (광트랜시버 수주): the gap
    # between head and window would be shorter than MIN_GAP_CHARS, so the excerpt stays one contiguous span.
    text = _filler(400) + "CPO 수요가 늘었다. " + _filler(700) + "광트랜시버 수주가 늘었다. " + _filler(3000)
    assert text.find("광트랜시버") > BODY_EXCERPT_CHARS
    result = query_focused_excerpt(text, _matcher("CPO 광트랜시버 수주"))
    assert result.excerpted is True
    assert GAP_MARKER not in result.text
    assert result.text.endswith(f"\n{TAIL_MARKER}")
    assert "CPO 수요가 늘었다." in result.text and "광트랜시버 수주가 늘었다." in result.text
    assert text.startswith(result.text.removesuffix(f"\n{TAIL_MARKER}"))
    assert _source_chars(result.text) <= BODY_EXCERPT_CHARS + MIN_GAP_CHARS


def test_matcher_ascii_boundaries_case_and_longest_match() -> None:
    matcher = KeywordMatcher.from_keywords(["AI", "HBM", "하이닉스", "SK하이닉스", "에스케이하이닉스", "a"])
    assert matcher is not None
    text = "He said PAIR AI-driven hbm4 demand. SK하이닉스와 하이닉스."
    hits = [text[m.start : m.end] for m in matcher.find(text)]
    # "said"/"PAIR" are not "AI"; "hbm4" contains "HBM"; "SK하이닉스" is one hit (not also "하이닉스").
    assert hits == ["AI", "hbm", "SK하이닉스", "하이닉스"]
    groups = {text[m.start : m.end]: m.group for m in matcher.find(text)}
    assert groups["SK하이닉스"] == groups["하이닉스"]  # synonyms share a group
    assert groups["AI"] != groups["hbm"]
    # Single-character keywords are ignored; nothing usable -> no matcher.
    assert KeywordMatcher.from_keywords(["a", " ", ""]) is None


def test_prompt_marks_excerpts_and_refocuses_english_original_only_for_excerpted_bodies() -> None:
    question = "유리기판 양산 일정"
    _, keywords = extract_rag_keywords(question)
    body = _filler(3000) + "유리기판 양산 일정이 공개됐다. " + _filler(1000)
    original = ("Filler sentence about the market. " * 40) + "Glass 유리기판 mass production schedule. " + "Tail. " * 50
    docs = [
        _doc(1, body, original_text=original, source_type="twitter"),
        _doc(2, "짧은 본문", original_text=original, source_type="twitter"),
    ]
    prompt = _build_user_prompt(question, docs, keywords)

    assert EXCERPT_NOTE in prompt
    assert prompt.index(EXCERPT_NOTE) < prompt.index("[1] 출처")
    block1, block2 = prompt.split("[2] 출처")
    assert "본문(발췌): " in block1 and "유리기판 양산 일정이 공개됐다." in block1
    assert "원문(영문, 발췌): " in block1 and "Glass 유리기판 mass production schedule." in block1
    # The short doc keeps the legacy rendering, including the [:450] English prefix.
    assert "본문: 짧은 본문" in block2
    assert f"원문(영문): {original.strip()[:ORIGINAL_EXCERPT_CHARS]}\n" in block2 + "\n"

    # No excerpt anywhere -> no note (prompt identical to legacy).
    assert EXCERPT_NOTE not in _build_user_prompt(question, docs[1:], keywords)


def test_excerpt_of_130k_char_document_is_fast() -> None:
    text = (_filler(420) + "AI 데이터센터 투자. ") * 300 + "엔비디아 AI 데이터센터 투자 계획 발표. " + _filler(5000)
    assert len(text) > 130_000
    matcher = _matcher("엔비디아 AI 데이터센터 투자")
    started = time.perf_counter()
    for _ in range(5):
        result = query_focused_excerpt(text, matcher)
    elapsed_ms = (time.perf_counter() - started) * 1000 / 5
    assert result.excerpted is True
    assert "엔비디아 AI 데이터센터 투자 계획 발표." in result.text
    assert elapsed_ms < 100  # ~5ms locally; generous bound for slow CI runners


class _FakeRetriever:
    def __init__(self, docs: list[RetrievedDoc], keywords: list[str]) -> None:
        self._docs, self._keywords = docs, keywords

    def retrieve(self, question: str, **_: object) -> tuple[list[RetrievedDoc], list[str]]:
        return self._docs, self._keywords

    def invalidate_cache(self) -> None:
        pass


def test_rag_service_passes_expanded_keywords_to_prompt_in_json_and_stream_modes(tmp_path: Path) -> None:
    cfg = replace(
        get_settings(), db_path=tmp_path / "unused.db", gemini_api_key=None, gemini_fallback_config_path=None
    )
    question = "CPO 광트랜시버 수주"
    _, keywords = extract_rag_keywords(question)
    docs = [_doc(1, _filler(3000) + "CPO 광트랜시버 수주 잔고가 사상 최대다. " + _filler(500))]
    prompts: list[str] = []

    def generate(system: str, user: str) -> str:
        prompts.append(user)
        return "답변 [1]"

    def stream(system: str, user: str):
        prompts.append(user)
        yield "답변 [1]"

    rag = RagService(settings=cfg, retriever=_FakeRetriever(docs, keywords), generate_fn=generate, stream_fn=stream)
    assert rag.ask(question).cited_count == 1
    list(rag.ask_stream(question))

    assert len(prompts) == 2 and prompts[0] == prompts[1]
    # The service also applies the excerpt head extension setting (I1 follow-up, on by default).
    assert prompts[0] == _build_user_prompt(question, docs, keywords, head_extra=cfg.rag_excerpt_head_extra_chars)
    assert "본문(발췌): " in prompts[0] and "CPO 광트랜시버 수주 잔고가 사상 최대다." in prompts[0]


def test_randomized_excerpts_keep_invariants() -> None:
    """Fixed-seed fuzz: pieces are verbatim spans, budget holds, coverage never drops below the old prefix."""
    import random

    from app.rag.excerpt import _score

    rng = random.Random(1209)
    snippets = ["HBM 가격", "수급 개선", "SK하이닉스", "하이닉스", "에이치비엠", "AI", "said", "HBM4", "가격"]
    chunks = [FILLER, "공백없는긴문자열" * 12, "\n\n", "Mixed English sentence here. ", "1.6T/800G·CPO→OCS "]
    matcher = _matcher("SK하이닉스 HBM 가격 수급")
    excerpted = 0
    for _ in range(300):
        n_parts = rng.randint(5, 200)
        parts = [rng.choice(chunks) if rng.random() < 0.85 else rng.choice(snippets) + " " for _ in range(n_parts)]
        text = "".join(parts).strip()
        result = query_focused_excerpt(text, matcher)
        if not result.excerpted:
            assert result.text == text[:BODY_EXCERPT_CHARS]
            continue
        excerpted += 1
        assert len(text) > BODY_EXCERPT_CHARS
        has_tail = result.text.endswith(f"\n{TAIL_MARKER}")
        pieces = result.text.removesuffix(f"\n{TAIL_MARKER}").split(f"\n{GAP_MARKER}\n")
        assert has_tail == (not text.endswith(pieces[-1]))
        assert 1 <= len(pieces) <= 2 and text.startswith(pieces[0])
        assert all(piece and piece in text for piece in pieces)
        assert sum(map(len, pieces)) <= BODY_EXCERPT_CHARS + MIN_GAP_CHARS
        if len(pieces) == 2:
            assert sum(map(len, pieces)) <= BODY_EXCERPT_CHARS
        kept = [m for piece in pieces for m in matcher.find(piece)]
        assert _score(kept) > _score(m for m in matcher.find(text) if m.end <= BODY_EXCERPT_CHARS)
    assert excerpted >= 30
