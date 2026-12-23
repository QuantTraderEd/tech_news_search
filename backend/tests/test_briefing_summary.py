"""F1-3 issue summaries: prompt, parsing of the model output, cache / single generation, Gemini config (no real call)."""

from __future__ import annotations

import json
import time
import logging
import threading
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from dataclasses import replace

import pytest

from app.rag import briefing_summary
from app.rag.service import RagService, RagNotConfiguredError
from app.rag.briefing import BriefingDoc, BriefingIssue, issue_key, build_briefing
from tests.briefing_corpus import TODAY, BriefingCorpus
from app.rag.briefing_summary import (
    SUMMARY_SYSTEM,
    SUMMARY_CACHE_SIZE,
    BriefingSummarizer,
    parse_summary,
    build_summary_prompt,
)


def _issue(*types: str, key: str = "0123456789ab") -> BriefingIssue:
    docs = tuple(
        BriefingDoc(n, 100 + n, kind, f"s{n}", f"출처{n}", "2026-12-23", "2026-12-23T00:00:00Z", f"제목{n}", f"u{n}", 0.9)
        for n, kind in enumerate(types, start=1)
    )
    counts = {kind: types.count(kind) for kind in ("news", "twitter", "telegram") if kind in types}
    return BriefingIssue(key, 1, "임시 제목", len(docs), len(docs), counts, "2026-12-23", "2026-12-23", docs)


def _answer(**patch: Any) -> str:
    data = {
        "title": "마이크론 1분기 실적",
        "overview": "매출이 늘었다. [2][1]",
        "news": "기사는 매출을 전했다. [1]",
        "twitter": "X는 전망을 다뤘다. [2]",
        "telegram": None,
        **patch,
    }
    return json.dumps({k: v for k, v in data.items() if v is not ...}, ensure_ascii=False)


# ----------------------------------------------------------------------------------------------
# B19-B20: parse_summary
# ----------------------------------------------------------------------------------------------


def test_parse_reads_plain_and_fenced_json() -> None:  # B19
    issue = _issue("news", "twitter", "telegram")
    summary = parse_summary(_answer(title="  마이크론\n 1분기   실적 ", telegram="  글 [3] "), issue)
    assert summary is not None
    assert summary.title == "마이크론 1분기 실적"
    assert summary.overview == "매출이 늘었다. [2][1]"
    assert summary.views == {"news": "기사는 매출을 전했다. [1]", "twitter": "X는 전망을 다뤘다. [2]", "telegram": "글 [3]"}
    assert summary.cited == (2, 1, 3)
    assert parse_summary(f"```json\n{_answer()}\n```", issue) == parse_summary(_answer(), issue) is not None


def test_parse_drops_views_of_absent_source_types() -> None:  # B19
    summary = parse_summary(_answer(news="지어낸 뉴스 문장 [3]", telegram=" "), _issue("twitter", "twitter", "telegram"))
    assert summary is not None
    assert summary.views == {"news": None, "twitter": "X는 전망을 다뤘다. [2]", "telegram": None}
    assert summary.cited == (2, 1)  # the dropped sentence does not cite anything
    summary = parse_summary(_answer(news=..., twitter=["목록"]), _issue("news", "twitter"))
    assert summary is not None and summary.views == {"news": None, "twitter": None, "telegram": None}


def test_parse_accepts_surrogates_that_are_not_shown() -> None:  # B19
    paired = parse_summary(r'{"title": "제목 \ud83d\ude80", "overview": "핵심 [1]"}', _issue("twitter"))
    assert paired is not None and paired.title == "제목 🚀"
    dropped = parse_summary(r'{"title": "제목", "overview": "핵심 [1]", "news": "\ud83d"}', _issue("twitter"))
    assert dropped is not None and dropped.views["news"] is None


def test_parse_cuts_long_texts() -> None:  # B19
    raw = _answer(title="가" * 41, overview="나" * 601, news="다" * 501, twitter="라" * 500)
    summary = parse_summary(raw, _issue("news", "twitter"))
    assert summary is not None
    assert (summary.title, summary.overview) == ("가" * 40, "나" * 600)
    assert (summary.views["news"], summary.views["twitter"]) == ("다" * 500, "라" * 500)


def test_parse_keeps_out_of_range_numbers_in_the_text_only() -> None:  # B19
    summary = parse_summary(_answer(overview="본문 [7][2, 9][0]", news=None, twitter=None), _issue("news", "twitter"))
    assert summary is not None
    assert (summary.overview, summary.cited) == ("본문 [7][2, 9][0]", (2,))


BAD_ANSWERS = [
    "",
    "요약을 만들 수 없습니다.",
    '{"title": "잘린 JSON',
    f"[{_answer()}]",
    "null",
    _answer(title=...),
    _answer(title="  "),
    _answer(title=3),
    _answer(overview=""),
    _answer(overview=None),
    # Lone surrogates parse as JSON but cannot be sent as UTF-8.
    r'{"title": "제목 \ud83d", "overview": "핵심 [1]"}',
    r'{"title": "제목", "overview": "핵심 \udc00 [1]"}',
    r'{"title": "제목", "overview": "핵심 [1]", "twitter": "시각 \ud83d"}',
]


@pytest.mark.parametrize("text", BAD_ANSWERS)
def test_parse_rejects_unusable_answers(text: str) -> None:  # B20
    assert parse_summary(text, _issue("news", "twitter")) is None


# ----------------------------------------------------------------------------------------------
# B21: prompt
# ----------------------------------------------------------------------------------------------


def _row(n: int, kind: str, **patch: Any) -> dict[str, Any]:
    return {
        "title": f"제목{n}",
        "summary": f"요약{n}",
        "clean_content": f"본문{n}",
        "original_text": f"original{n}",
        "source_label": f"출처{n}",
        "source_type": kind,
        "published_date": "2026-12-23",
        **patch,
    }


def test_prompt_blocks() -> None:  # B21
    issue = _issue("news", "twitter", "telegram")
    rows = {
        103: _row(3, "telegram"),
        101: _row(1, "news", clean_content="  " + "가" * 697 + " 끝밖"),
        102: _row(2, "twitter", summary="  "),
    }
    prompt = build_summary_prompt(issue, rows, telegram_summary=True)  # type: ignore[arg-type]
    assert prompt == "\n\n".join(
        [
            "=== 참고 문서 목록 ===",
            "[1] 출처: 출처1 (news) | 발행일: 2026-12-23 | 제목: 제목1\nAI 요약: 요약1\n본문: " + "가" * 697,
            "[2] 출처: 출처2 (twitter) | 발행일: 2026-12-23 | 제목: 제목2\n본문: 본문2",
            "[3] 출처: 출처3 (telegram) | 발행일: 2026-12-23 | 제목: 제목3\nAI 요약: 요약3\n본문: 본문3",
            "위 문서들만 근거로 JSON 객체 하나를 출력하세요.",
        ]
    )
    rows[101] = _row(1, "news", clean_content="가" * 700 + "끝밖")
    without = build_summary_prompt(issue, rows, telegram_summary=False)  # type: ignore[arg-type]
    assert "가" * 700 in without and "끝" not in without
    assert "요약3" not in without and "AI 요약: 요약1" in without and "본문: 본문3" in without
    assert "original" not in without


# ----------------------------------------------------------------------------------------------
# B20, B22, B23: BriefingSummarizer
# ----------------------------------------------------------------------------------------------


class _Generator:
    def __init__(self, *answers: Any, delay: float = 0.0) -> None:
        self.answers, self.delay = list(answers) or [_answer()], delay
        self.prompts: list[str] = []

    def __call__(self, system: str, prompt: str) -> str:
        assert system == SUMMARY_SYSTEM
        self.prompts.append(prompt)
        time.sleep(self.delay)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _corpus_issue(tmp_path: Path, **kwargs: Any) -> tuple[BriefingCorpus, BriefingIssue]:
    corpus = BriefingCorpus(tmp_path)
    corpus.issue(0, **kwargs)
    briefing = build_briefing(corpus.cache(), corpus.db_path, corpus.settings, period="daily", today=TODAY)
    return corpus, briefing.issues[0]


def test_summary_is_generated_once_and_then_cached(tmp_path: Path) -> None:  # B22
    corpus, issue = _corpus_issue(tmp_path, summary="수집 요약", original_text="english original")
    generate = _Generator()
    summarizer = BriefingSummarizer(corpus.settings, corpus.db_path, generate_fn=generate)
    first = summarizer.summarize(issue)
    assert (first.key, first.status, first.cached, first.model) == (issue.key, "ok", False, "gemini-3.8-flash")
    assert first.summary is not None and first.summary.title == "마이크론 1분기 실적"
    second = summarizer.summarize(issue)
    assert (second.status, second.cached, second.summary) == ("ok", True, first.summary)
    assert len(generate.prompts) == 1
    assert "AI 요약: 수집 요약" in generate.prompts[0] and "english" not in generate.prompts[0]
    # Same documents with the same numbers in another period: same key, no new generation.
    assert summarizer.summarize(replace(issue, rank=5)).cached is True


@pytest.mark.parametrize("bad", ["JSON이 아닌 글", "", RuntimeError("quota"), TimeoutError()])
def test_failures_are_not_cached(tmp_path: Path, bad: Any) -> None:  # B20
    corpus, issue = _corpus_issue(tmp_path)
    generate = _Generator(bad, _answer())
    summarizer = BriefingSummarizer(corpus.settings, corpus.db_path, generate_fn=generate)
    failed = summarizer.summarize(issue)
    assert (failed.status, failed.summary, failed.cached) == ("failed", None, False)
    again = summarizer.summarize(issue)
    assert (again.status, again.cached, len(generate.prompts)) == ("ok", False, 2)


@pytest.mark.parametrize("enabled", [True, False])
def test_telegram_summary_switch_and_read_only_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:  # B21
    corpus, issue = _corpus_issue(tmp_path, source_type="telegram", summary="채널 요약")
    original = briefing_summary.db_session

    def read_only_session(*args: Any, **kwargs: Any) -> Any:
        assert kwargs.get("read_only") is True
        return original(*args, **kwargs)

    monkeypatch.setattr(briefing_summary, "db_session", read_only_session)
    generate = _Generator()
    settings = replace(corpus.settings, rag_telegram_summary_enabled=enabled)
    assert BriefingSummarizer(settings, corpus.db_path, generate_fn=generate).summarize(issue).status == "ok"
    assert ("AI 요약: 채널 요약" in generate.prompts[0]) is enabled


def test_vanished_document_is_stale(tmp_path: Path) -> None:  # B22
    corpus, issue = _corpus_issue(tmp_path)
    generate = _Generator()
    corpus.execute("DELETE FROM contents WHERE id = ?", (issue.docs[1].id,))
    result = BriefingSummarizer(corpus.settings, corpus.db_path, generate_fn=generate).summarize(issue)
    assert (result.status, result.summary, generate.prompts) == ("stale", None, [])


def test_missing_gemini_key_is_disabled(tmp_path: Path) -> None:  # B22
    corpus, issue = _corpus_issue(tmp_path)

    def no_client() -> Any:
        raise RagNotConfiguredError("no key")

    assert BriefingSummarizer(corpus.settings, corpus.db_path, client_provider=no_client).summarize(issue).status == (
        "disabled"
    )
    assert BriefingSummarizer(corpus.settings, corpus.db_path).summarize(issue).status == "disabled"
    # The provider the app uses: RagService without a key.
    rag = RagService(settings=corpus.settings)
    summarizer = BriefingSummarizer(corpus.settings, corpus.db_path, client_provider=rag.genai_client)
    assert summarizer.summarize(issue).status == "disabled"


def test_cache_keeps_the_most_recently_used_summaries(tmp_path: Path) -> None:  # B22
    corpus, issue = _corpus_issue(tmp_path)
    generate = _Generator()
    summarizer = BriefingSummarizer(corpus.settings, corpus.db_path, generate_fn=generate)
    summarizer.summarize(issue)
    for n in range(SUMMARY_CACHE_SIZE - 1):
        summarizer.summarize(replace(issue, key=f"{n:012x}"))
    assert summarizer.summarize(issue).cached is True  # refreshed: the next eviction takes key 0
    summarizer.summarize(replace(issue, key="f" * 12))
    assert summarizer.summarize(issue).cached is True
    assert summarizer.summarize(replace(issue, key=f"{0:012x}")).cached is False


def test_same_documents_with_other_numbers_get_their_own_summary(tmp_path: Path) -> None:  # B22
    corpus, issue = _corpus_issue(tmp_path)
    first, second, third = issue.docs
    docs = (first, replace(third, number=2), replace(second, number=3))
    reordered = replace(issue, key=issue_key(doc.id for doc in docs), docs=docs)
    prompts: list[str] = []

    def generate(_system: str, prompt: str) -> str:
        prompts.append(prompt)
        # Cites `second` under the number it has in this prompt.
        number = next(line[1] for line in prompt.splitlines() if line.startswith("[") and second.title in line)
        return _answer(overview=f"핵심 [{number}]", twitter=None)

    summarizer = BriefingSummarizer(corpus.settings, corpus.db_path, generate_fn=generate)
    for current in (issue, reordered, issue, reordered):
        summary = summarizer.summarize(current).summary
        assert summary is not None
        assert [current.docs[n - 1].id for n in summary.cited] == [second.id]
    assert len(prompts) == 2


def test_prompt_rules_and_their_version_in_the_cache_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # B22
    rules = SUMMARY_SYSTEM.split("\n규칙:\n")[1].splitlines()
    assert [rule.split(".")[0] for rule in rules] == [str(n) for n in range(1, 11)]
    topics = (
        "인과", "정도를 나타내는", "근거 문서 번호", "되풀이", "반어", "본문을 따르세요", "단서", "누가 말했는지", "결론을 그대로", "URL",
    )
    for rule, words in zip(rules, topics, strict=True):
        assert words in rule
    assert briefing_summary.PROMPT_VERSION == "v2"

    corpus, issue = _corpus_issue(tmp_path)
    generate = _Generator()
    summarizer = BriefingSummarizer(corpus.settings, corpus.db_path, generate_fn=generate)
    summarizer.summarize(issue)
    monkeypatch.setattr(briefing_summary, "PROMPT_VERSION", "v3")
    assert summarizer.summarize(issue).cached is False  # a summary written under other rules is not reused
    assert len(generate.prompts) == 2


def _run_in_threads(calls: list[Any]) -> list[Any]:
    results: list[Any] = [None] * len(calls)
    barrier = threading.Barrier(len(calls))

    def run(n: int) -> None:
        barrier.wait()
        results[n] = calls[n]()

    threads = [threading.Thread(target=run, args=(n,)) for n in range(len(calls))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    return results


def test_simultaneous_requests_for_one_issue_generate_once(tmp_path: Path) -> None:  # B23
    corpus, issue = _corpus_issue(tmp_path)
    generate = _Generator(delay=0.3)
    summarizer = BriefingSummarizer(corpus.settings, corpus.db_path, generate_fn=generate)
    results = _run_in_threads([lambda: summarizer.summarize(issue)] * 3)
    assert [result.status for result in results] == ["ok"] * 3
    assert sorted(result.cached for result in results) == [False, True, True]
    assert len(generate.prompts) == 1


def test_simultaneous_requests_share_a_failure(tmp_path: Path) -> None:  # B23 (no second 30-second wait)
    corpus, issue = _corpus_issue(tmp_path)
    generate = _Generator(RuntimeError("quota"), delay=0.3)
    summarizer = BriefingSummarizer(corpus.settings, corpus.db_path, generate_fn=generate)
    results = _run_in_threads([lambda: summarizer.summarize(issue)] * 2)
    assert [(result.status, result.cached) for result in results] == [("failed", False)] * 2
    assert len(generate.prompts) == 1
    assert summarizer.summarize(issue).status == "failed" and len(generate.prompts) == 2


def test_different_issues_are_generated_in_parallel(tmp_path: Path) -> None:  # B23
    corpus, issue = _corpus_issue(tmp_path)
    together = threading.Barrier(2)

    def generate(_system: str, _prompt: str) -> str:
        together.wait(timeout=10)  # passes only while both generations run
        return _answer()

    summarizer = BriefingSummarizer(corpus.settings, corpus.db_path, generate_fn=generate)
    other = replace(issue, key="f" * 12)
    results = _run_in_threads([lambda: summarizer.summarize(issue), lambda: summarizer.summarize(other)])
    assert [result.status for result in results] == ["ok", "ok"]


def _response(text: str | None) -> Any:
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
        usage_metadata=SimpleNamespace(prompt_token_count=1234, thoughts_token_count=56, candidates_token_count=78),
    )


def test_gemini_call_settings_and_log_line(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:  # B23
    corpus, issue = _corpus_issue(tmp_path, title="비밀 제목 문장입니다")
    settings = replace(corpus.settings, gemini_rag_model="gemini-test", gemini_rag_thinking_level="low")
    calls: list[dict[str, Any]] = []

    def generate_content(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return _response(_answer() if len(calls) == 1 else None)

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    summarizer = BriefingSummarizer(settings, corpus.db_path, client_provider=lambda: client)
    with caplog.at_level(logging.INFO, logger="app"):
        result = summarizer.summarize(issue)
    assert (result.status, result.model) == ("ok", "gemini-test")
    assert calls[0]["model"] == "gemini-test"
    config = calls[0]["config"]
    assert config.response_mime_type == "application/json"
    assert config.max_output_tokens == 4096
    assert config.temperature == 0.2
    assert config.http_options.timeout == 30_000
    assert config.system_instruction == SUMMARY_SYSTEM
    assert config.thinking_config.thinking_level.value == "LOW"

    lines = [record.getMessage() for record in caplog.records if "Briefing summary:" in record.getMessage()]
    assert len(lines) == 1
    for part in (
        "status=ok", f"key={issue.key}", "docs=3", f"prompt_chars={len(calls[0]['contents'])}", "prompt_tokens=1234",
        "output_tokens=78", "finish_reason=STOP", "elapsed_ms=", "cached=False", "model=gemini-test",
    ):
        assert part in lines[0]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app"):
        assert summarizer.summarize(replace(issue, key="f" * 12)).status == "failed"  # empty response
    assert "status=failed" in caplog.text


def test_log_never_contains_texts(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:  # B23
    corpus, issue = _corpus_issue(tmp_path, title="비밀 제목 문장입니다", summary="비밀 요약")
    answers = [_answer(title="비밀 결과"), "비밀 원문", RuntimeError("비밀 오류 내용")]
    summarizer = BriefingSummarizer(corpus.settings, corpus.db_path, generate_fn=_Generator(*answers))
    with caplog.at_level(logging.DEBUG, logger="app"):
        statuses = [summarizer.summarize(replace(issue, key=f"{n:012x}")).status for n in range(3)]
    assert statuses == ["ok", "failed", "failed"]
    assert "비밀" not in caplog.text and "마이크론" not in caplog.text
    assert "error=RuntimeError" in caplog.text
