"""I5-10: the request's source / date filters in the `RAG request:` summary line.

Plan: doc/plans/DEV_PLAN_I5_10_RAG_REQUEST_LOG_FILTERS_20261223.md. No Gemini call: fake embedder and generators.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.test_rag import _seed_rag_db, _topic_embed_fn
from app.rag.service import FILTER_LOG_SCAN_CHARS, RagService, render_filter_fields
from app.rag.embedder import GeminiEmbedder
from app.search.repository import SearchFilters
from tests.test_rag_followup import TURN1, DRAM_Q, LEDGER, _conv, _events, _service, _summaries
from tests.test_rag_followup_api import _app

F = SearchFilters(source_type="telegram", telegram_channel="bumgore")
FIELDS = " filters=2 source_type=telegram telegram_channel=bumgore"


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (None, " filters=0"),
        (SearchFilters(), " filters=0"),
        (SearchFilters(source_type="ALL", media=" ", twitter_user="all", category="All"), " filters=0"),
        (
            SearchFilters(
                source_type="telegram", telegram_channel="bumgore", date_from="2026-12-16", date_to="2026-12-23"
            ),
            " filters=4 source_type=telegram telegram_channel=bumgore date_from=2026-12-16 date_to=2026-12-23",
        ),
        (
            SearchFilters(twitter_user="@DrNHJ, drnhj ,@DrNHJ", telegram_channel="bumgore", has_summary=True),
            " filters=3 twitter_user=@DrNHJ,drnhj telegram_channel=bumgore has_summary=True",
        ),
        (SearchFilters(media="etnews,zdnet", category="반도체,AI"), " filters=2 media=etnews,zdnet category=반도체,AI"),
    ],
)
def test_render_filter_fields(filters, expected) -> None:
    assert render_filter_fields(filters) == expected


def test_long_lists_and_tokens_are_capped() -> None:
    users = [f"user{i:02d}" for i in range(25)]
    assert render_filter_fields(SearchFilters(twitter_user=",".join(users))) == (
        " filters=1 twitter_user=" + ",".join(users[:10]) + ",+15"
    )
    assert render_filter_fields(SearchFilters(media="a" * 40)) == " filters=1 media=" + "a" * 40
    assert render_filter_fields(SearchFilters(media="a" * 41)) == " filters=1 media=" + "a" * 40 + "…"
    huge = ",".join("z" * 60 + str(i) for i in range(30))
    worst = SearchFilters(
        source_type=huge, media=huge, twitter_user=huge, telegram_channel=huge, category=huge,
        date_from="9" * 99, date_to="9" * 99, has_summary=True,
    )
    assert len(render_filter_fields(worst)) < 2500


def test_exactly_ten_items_have_no_rest_marker() -> None:
    users = [f"user{i:02d}" for i in range(11)]
    assert render_filter_fields(SearchFilters(twitter_user=",".join(users[:10]))) == (
        " filters=1 twitter_user=" + ",".join(users[:10])
    )
    assert render_filter_fields(SearchFilters(twitter_user=",".join(users))) == (
        " filters=1 twitter_user=" + ",".join(users[:10]) + ",+1"
    )


def test_long_values_are_scanned_only_at_the_head() -> None:
    assert render_filter_fields(SearchFilters(media="a" * 5_000_000)) == " filters=1 media=" + "a" * 40 + "…"
    # a run of spaces that reaches past the scanned head: the rest is dropped and marked, not read
    past = "ab" + " " * FILTER_LOG_SCAN_CHARS + "cd"
    assert render_filter_fields(SearchFilters(media=past)) == " filters=1 media=ab_…"
    # a value of exactly the scanned length is still read whole
    whole = "ab" + " " * (FILTER_LOG_SCAN_CHARS - 4) + "cd"
    assert render_filter_fields(SearchFilters(media=whole)) == " filters=1 media=ab_cd"


def test_hostile_values_stay_one_token_each() -> None:
    rendered = render_filter_fields(
        SearchFilters(
            media="x status=error turn=9 question='가짜'\nRAG request: status=ok",
            telegram_channel="a, turn=7 ,b",
            date_from="2026-12-01\tturn=5",
        )
    )
    assert "\n" not in rendered and "\t" not in rendered
    pieces = rendered.split(" ")
    assert pieces[:2] == ["", "filters=3"] and len(pieces) == 5 == len(rendered.split()) + 1
    assert pieces[2].startswith("media=x_status=error_turn=9_question=")
    assert pieces[3:] == ["telegram_channel=a,turn=7,b", "date_from=2026-12-01_turn=5"]


def test_unprintable_characters_are_replaced() -> None:
    value = "a\x00b\x1bc\x7fd\x9be\u202ef\u200bg\ud800h\u00a0i"
    rendered = render_filter_fields(SearchFilters(media=value))
    assert rendered == " filters=1 media=a_b_c_d_e_f_g_h_i"
    rendered.encode("utf-8")  # no lone surrogate left
    assert render_filter_fields(SearchFilters(telegram_channel="한글채널,ch\x00\x1b\x9bx", date_from="2026\x9b12")) == (
        " filters=2 telegram_channel=한글채널,ch_x date_from=2026_12"
    )


@pytest.mark.parametrize("bad", [SearchFilters(media=["a", "b"]), object()])  # 문자열이 아닌 값, 필터가 아닌 객체
def test_render_never_raises(bad) -> None:
    assert render_filter_fields(bad) == " filters=?"


def test_all_four_paths_log_the_filters(tmp_path: Path, caplog) -> None:
    rag, _, _ = _service(tmp_path)
    with caplog.at_level("INFO", logger="app.rag.service"):
        _events(rag, DRAM_Q, None, filters=F)  # 스트림
        rag.ask(DRAM_Q, top_k=2, filters=F)  # JSON
        _events(rag, DRAM_Q, _conv(), filters=F)  # 대화 첫 턴 (스트림)
        rag.ask("그중 표로 정리해줘", top_k=2, filters=F, conversation=_conv([TURN1], LEDGER))  # 후속 (JSON)
    plain_stream, plain_json, conv_stream, conv_json = _summaries(caplog)
    for line in (plain_stream, plain_json):
        assert re.search(r" max_output_tokens=\S+" + re.escape(FIELDS) + r" question='", line), line
    for line in (conv_stream, conv_json):
        assert re.search(r" max_output_tokens=\S+" + re.escape(FIELDS) + r" turn=\d", line), line
    assert "followup_mode=reanalyze" in conv_json


def test_default_no_docs_and_aborted_lines(tmp_path: Path, caplog) -> None:
    rag, _, _ = _service(tmp_path)
    with caplog.at_level("INFO", logger="app.rag.service"):
        _events(rag, DRAM_Q, None)
        _events(rag, DRAM_Q, None, filters=SearchFilters(telegram_channel="no_such_channel"))
        gen = rag.ask_stream(DRAM_Q, top_k=2, filters=F)
        assert next(gen)[0] == "references"
        gen.close()  # 사용자가 멈춤
    default_line, no_docs_line, aborted_line = _summaries(caplog)
    assert re.search(r" max_output_tokens=\S+ filters=0 question='", default_line)
    assert "status=no_docs" in no_docs_line
    assert " filters=1 telegram_channel=no_such_channel question='" in no_docs_line
    assert "status=aborted" in aborted_line and FIELDS + " question='" in aborted_line


def test_error_line_puts_filters_before_the_error_text(tmp_path: Path, caplog) -> None:
    def failing_stream(system: str, user: str):
        yield "부분 답변"
        raise RuntimeError("quota exceeded")

    cfg = _seed_rag_db(tmp_path)
    embedder = GeminiEmbedder(settings=cfg, embed_fn=_topic_embed_fn)
    embedder.embed_pending()
    rag = RagService(settings=cfg, embedder=embedder, stream_fn=failing_stream)
    with caplog.at_level("INFO", logger="app.rag.service"), pytest.raises(RuntimeError):
        list(rag.ask_stream(DRAM_Q, top_k=3, filters=SearchFilters(telegram_channel="bumgore")))
    [line] = _summaries(caplog)
    assert " filters=1 telegram_channel=bumgore error=RuntimeError: quota exceeded" in line


def test_api_request_filters_reach_the_log(tmp_path: Path, caplog) -> None:
    app, _, _ = _app(tmp_path)
    body = {"question": DRAM_Q, "telegram_channel": "bumgore", "date_from": "2026-10-01", "top_k": 2}
    with caplog.at_level("INFO", logger="app.rag.service"), TestClient(app) as client:
        assert client.post("/api/v1/rag/ask", json=body).status_code == 200
        assert client.post("/api/v1/rag/ask", json={**body, "stream": True}).status_code == 200
    json_line, stream_line = _summaries(caplog)
    for line in (json_line, stream_line):
        assert " filters=2 telegram_channel=bumgore date_from=2026-10-01 question='" in line, line
