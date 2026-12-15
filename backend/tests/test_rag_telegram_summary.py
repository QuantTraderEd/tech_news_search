"""I3-2: the collector's AI summary of long Telegram posts in RAG prompts and its switch RAG_TELEGRAM_SUMMARY_ENABLED.

With the switch on (default) a Telegram reference gets the same ``AI 요약:`` line as news / X. With it off only that
Telegram line disappears, on every path that renders reference blocks (first question JSON / stream, follow-up turns in
reanalyze and search mode). Prompts without Telegram summaries are byte-identical either way. No Gemini call.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import replace

import pytest

from app.config import get_settings
from app.rag.excerpt import KeywordMatcher
from app.rag.service import RagService, _render_doc_block, _build_user_prompt
from app.db.connection import db_session
from app.rag.retriever import RetrievedDoc, extract_rag_keywords
from tests.test_rag_followup import TURN1, DRAM_Q, LEDGER, _conv, _events, _service

# Real collector outputs (tech_news_telegram, 2026-12-12 ~ 12-13), copied as strings.
TG_SUMMARY = (
    "* TSMC, 내년 1분기 성숙 공정 가격 약 10% 인상 예정\n"
    "* 리얼텍 등 IC 설계 업체들, 원가 상승 반영해 고객사 대상 공급가 인상 계획\n"
    "* 한국 파운드리 생산 축소와 주문 이동으로 성숙 공정 수급이 빠듯해진 상황"
)
TG_SUMMARY_2 = (
    "* Citi, 웨스턴디지털에 대해 매수 의견 유지 및 견조한 수요와 마진 확대 전망\n"
    "* 최대 고객들의 CY31까지 이어지는 계획 신호와 EB 수요가 향후 5년간 25% 이상 성장할 것이라는 전망\n"
    "* 향후 2년간 CapEx 지출이 목표 범위를 소폭 상회할 것으로 예상되며 유닛 증설이 아닌 기술 고도화에 투입"
)
NEWS_SUMMARY = "- 마이크론이 HBM4 증설 계획을 발표했습니다.\n- DRAM 계약가 상승이 이어집니다."
X_SUMMARY = "* 구글 TPU 출하량이 매년 두 배로 증가할 전망입니다."
QUESTION = "파운드리 성숙 공정 가격 인상"

# 50 chars, no query keyword inside.
FILLER = "반도체 업황은 계절적 요인에 따라 변동했고 시장은 차분하게 반응했다. "


def _doc(doc_id: int, source_type: str, summary: str | None, body: str = "") -> RetrievedDoc:
    return RetrievedDoc(
        id=doc_id,
        source_type=source_type,
        source=f"src{doc_id}",
        source_label=f"채널 {doc_id}",
        published_date="2026-12-13",
        published_at="2026-12-13T23:26:09+00:00",
        title=f"문서 {doc_id}",
        url=f"https://example.com/{doc_id}",
        summary=summary,
        clean_content=body or f"문서 {doc_id} 본문. 파운드리 가격 인상 소식.",
        original_text="",
        relevant_text="",
    )


def _docs() -> list[RetrievedDoc]:
    long_body = FILLER * 30 + "TSMC는 성숙 공정 가격을 약 10% 인상한다. " + FILLER * 10  # excerpted (> 1,100 chars)
    return [
        _doc(1, "telegram", TG_SUMMARY, long_body),
        _doc(2, "news", NEWS_SUMMARY),
        _doc(3, "twitter", X_SUMMARY),
        _doc(4, "telegram", None),  # short post without a summary
        _doc(5, "telegram", "   "),  # blank summary renders no line either way
        _doc(6, "telegram", f"  {TG_SUMMARY_2}\n"),
    ]


def _strip_telegram_lines(prompt: str, *summaries: str) -> str:
    for summary in summaries:
        line = f"\nAI 요약: {summary.strip()}"
        assert prompt.count(line) == 1
        prompt = prompt.replace(line, "")
    return prompt


# --- settings -----------------------------------------------------------------------------------------------------


def test_settings_default_on_and_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_TELEGRAM_SUMMARY_ENABLED", raising=False)
    assert get_settings().rag_telegram_summary_enabled is True
    for raw, expected in (("false", False), ("0", False), ("off", False), ("true", True), ("on", True)):
        monkeypatch.setenv("RAG_TELEGRAM_SUMMARY_ENABLED", raw)
        assert get_settings().rag_telegram_summary_enabled is expected
    monkeypatch.setenv("RAG_TELEGRAM_SUMMARY_ENABLED", "maybe")
    with pytest.raises(ValueError):
        get_settings()


# --- prompt rendering ---------------------------------------------------------------------------------------------


def test_telegram_reference_gets_summary_line_and_switch_drops_only_telegram_lines() -> None:
    docs = _docs()
    _, keywords = extract_rag_keywords(QUESTION)
    on = _build_user_prompt(QUESTION, docs, keywords, head_extra=550)
    assert on == _build_user_prompt(QUESTION, docs, keywords, head_extra=550, telegram_summary=True)
    assert f"[1] 출처: 채널 1 (telegram) | 발행일: 2026-12-13 | 제목: 문서 1\nAI 요약: {TG_SUMMARY}\n본문(발췌): " in on
    assert f"\nAI 요약: {TG_SUMMARY_2}\n본문: " in on  # stripped like news / X summaries
    assert on.count("AI 요약: ") == 4

    off = _build_user_prompt(QUESTION, docs, keywords, head_extra=550, telegram_summary=False)
    assert off == _strip_telegram_lines(on, TG_SUMMARY, TG_SUMMARY_2)
    assert f"AI 요약: {NEWS_SUMMARY}" in off and f"AI 요약: {X_SUMMARY}" in off
    assert "리얼텍" not in off and "Citi" not in off


def test_prompts_without_telegram_summaries_are_identical_with_the_switch_on_or_off() -> None:
    docs = [doc for doc in _docs() if not (doc.source_type == "telegram" and (doc.summary or "").strip())]
    _, keywords = extract_rag_keywords(QUESTION)
    for head_extra in (0, 550):
        default = _build_user_prompt(QUESTION, docs, keywords, head_extra=head_extra)
        assert _build_user_prompt(QUESTION, docs, keywords, head_extra=head_extra, telegram_summary=False) == default
        assert _build_user_prompt(QUESTION, docs, keywords, head_extra=head_extra, telegram_summary=True) == default

    matcher = KeywordMatcher.from_keywords(keywords)
    for doc in _docs():
        default = _render_doc_block(7, doc, matcher, 550)
        assert _render_doc_block(7, doc, matcher, 550, telegram_summary=True) == default
        off = _render_doc_block(7, doc, matcher, 550, telegram_summary=False)
        if doc.source_type == "telegram" and (doc.summary or "").strip():
            assert off == (_strip_telegram_lines(default[0], doc.summary or ""), default[1])
        else:
            assert off == default
    # The Telegram block without a summary is exactly the header + body, as before I3-2.
    no_summary = _render_doc_block(4, _docs()[3], matcher, 550)[0]
    assert no_summary == (
        "[4] 출처: 채널 4 (telegram) | 발행일: 2026-12-13 | 제목: 문서 4\n본문: 문서 4 본문. 파운드리 가격 인상 소식."
    )


# --- service wiring: first question (JSON + stream) ----------------------------------------------------------------


class _FakeRetriever:
    def __init__(self, docs: list[RetrievedDoc], keywords: list[str]) -> None:
        self._docs, self._keywords = docs, keywords

    def retrieve(self, question: str, **_: object) -> tuple[list[RetrievedDoc], list[str]]:
        return self._docs, self._keywords

    def invalidate_cache(self) -> None:
        pass


def _first_question_prompts(cfg, docs: list[RetrievedDoc], keywords: list[str]) -> list[str]:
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


def test_service_first_question_follows_the_switch_in_json_and_stream(tmp_path: Path) -> None:
    base = replace(
        get_settings(), db_path=tmp_path / "unused.db", gemini_api_key=None, gemini_fallback_config_path=None
    )
    docs = _docs()
    _, keywords = extract_rag_keywords(QUESTION)
    on_cfg = replace(base, rag_telegram_summary_enabled=True)
    head_extra = on_cfg.rag_excerpt_head_extra_chars if on_cfg.rag_excerpt_head_extra_enabled else 0
    on = _first_question_prompts(on_cfg, docs, keywords)
    assert on == [_build_user_prompt(QUESTION, docs, keywords, head_extra=head_extra)] * 2

    off = _first_question_prompts(replace(base, rag_telegram_summary_enabled=False), docs, keywords)
    assert off == [_strip_telegram_lines(on[0], TG_SUMMARY, TG_SUMMARY_2)] * 2

    plain = [doc for doc in docs if doc.source_type != "telegram"]
    assert _first_question_prompts(replace(base, rag_telegram_summary_enabled=False), plain, keywords) == (
        _first_question_prompts(on_cfg, plain, keywords)
    )


# --- service wiring: F1-1 conversation turns ------------------------------------------------------------------------


def _set_summaries(cfg, summaries: dict[int, str | None]) -> None:
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for content_id, summary in summaries.items():
            conn.execute("UPDATE contents SET summary = ? WHERE id = ?", (summary, content_id))


def _conversation_prompts(tmp_path: Path, enabled: bool, summaries: dict[int, str | None]) -> list[str]:
    """User prompts of: first turn, reanalyze follow-up, search follow-up (seeded docs 1, 3 telegram / 4 news)."""
    rag, calls, cfg = _service(tmp_path, rag_telegram_summary_enabled=enabled)
    _set_summaries(cfg, summaries)
    _events(rag, DRAM_Q, _conv())
    _events(rag, "그중 표로 정리해줘", _conv([TURN1], LEDGER))
    _events(rag, "전고체 배터리 증설", _conv([TURN1], LEDGER))
    return [user for _, user in calls.answers]


def test_followup_turns_apply_the_same_switch(tmp_path: Path) -> None:
    summaries = {1: TG_SUMMARY, 3: TG_SUMMARY_2, 4: NEWS_SUMMARY}
    on = _conversation_prompts(tmp_path / "on", True, summaries)
    off = _conversation_prompts(tmp_path / "off", False, summaries)
    assert len(on) == len(off) == 3
    # Turn 1 retrieves docs 1 (telegram) and 4 (news); both follow-ups carry ledger docs 1 and 3 (telegram) and the
    # search follow-up adds news doc 4.
    assert f"AI 요약: {TG_SUMMARY}" in on[0] and f"AI 요약: {NEWS_SUMMARY}" in on[0]
    for prompt in on[1:]:
        assert f"AI 요약: {TG_SUMMARY}" in prompt and f"AI 요약: {TG_SUMMARY_2}" in prompt
    assert f"AI 요약: {NEWS_SUMMARY}" in on[2]
    assert off[0] == _strip_telegram_lines(on[0], TG_SUMMARY)
    assert off[1:] == [_strip_telegram_lines(prompt, TG_SUMMARY, TG_SUMMARY_2) for prompt in on[1:]]
    assert f"AI 요약: {NEWS_SUMMARY}" in off[0] and f"AI 요약: {NEWS_SUMMARY}" in off[2]


def test_followup_turns_without_telegram_summaries_are_identical_with_the_switch_on_or_off(tmp_path: Path) -> None:
    summaries = {4: NEWS_SUMMARY}
    on = _conversation_prompts(tmp_path / "on", True, summaries)
    off = _conversation_prompts(tmp_path / "off", False, summaries)
    assert len(on) == 3 and on == off
    assert f"AI 요약: {NEWS_SUMMARY}" in on[2]
