"""Unit & integration tests for bilingual synonym expansion and dual-FTS5 SearchRepository."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

from app.config import get_settings
from app.db.connection import db_session, init_db
from app.search.repository import SearchFilters, SearchRepository
from app.search.synonyms import parse_search_query


def _seed_search_db(tmp_path: Path) -> SearchRepository:
    base = get_settings()
    cfg = replace(base, storage_mode="local", db_path=tmp_path / "search_repo.db")
    init_db(cfg.db_path, settings=cfg)

    rows = [
        (
            "https://zdnet.co.kr/view/?no=1",
            "https://zdnet.co.kr/view/?no=1",
            None,
            "news",
            "zdnet",
            "ZDNet Korea",
            "media",
            json.dumps(["반도체", "컴퓨팅"], ensure_ascii=False),
            "남혁우",
            "2026-11-15",
            "2026-11-15",
            "엔비디아 차세대 AI 가속기 공개",
            "- 엔비디아가 차세대 GPU와 HBM4 패키징 계획을 발표했습니다.",
            "엔비디아는 차세대 AI 가속기와 C++26 컴파일러 최적화 전략을 공개했다.",
            "",
            "[]",
            "{}",
            "20261115",
        ),
        (
            "https://www.thelec.kr/news/articleView.html?idxno=2",
            "https://www.thelec.kr/news/articleView.html?idxno=2",
            None,
            "news",
            "thelec",
            "디일렉",
            "media",
            json.dumps(["배터리"], ensure_ascii=False),
            "이기종",
            "2026-11-13",
            "2026-11-13",
            "삼성SDI 차세대 전고체 배터리 투자",
            None,
            "삼성 계열 배터리 기업이 차세대 라인 증설에 착수했다.",
            "",
            "[]",
            "{}",
            "20261113",
        ),
        (
            "https://x.com/semianalysis_/status/100",
            "https://x.com/SemiAnalysis_/status/100",
            "100",
            "twitter",
            "semianalysis_",
            "@SemiAnalysis_",
            "1st",
            "[]",
            "@SemiAnalysis_",
            "2026-11-23",
            "2026-11-23T20:09:44.000Z",
            "중국의 메모리반도체 수입 급증",
            "* 중국 3분기 메모리 수입이 1,100억 달러를 기록했습니다.",
            "메모리 가격 상승은 중국에 세금과 같으며 한국이 58%를 가져간다.",
            "NVIDIA and memory makers said detail about $NVDA supply chain.",
            "[]",
            "{}",
            "20261124",
        ),
        (
            "https://x.com/pequityresearch/status/200",
            "https://x.com/pequityresearch/status/200",
            "200",
            "twitter",
            "pequityresearch",
            "@pequityresearch",
            "2nd",
            "[]",
            "@pequityresearch",
            "2026-12-02",
            "2026-12-02T15:00:02.000Z",
            "Google TPU shipments forecast",
            None,
            "Google TPU shipments are expected to double each year till 2028. $GOOGL $AVGO",
            "Google TPU shipments are expected to double each year till 2028. $GOOGL $AVGO",
            json.dumps(["https://pbs.twimg.com/media/chart1.jpg"]),
            "{}",
            "20261203",
        ),
        (
            "https://t.me/bumgore/55036",
            "https://t.me/bumgore/55036",
            "55036",
            "telegram",
            "bumgore",
            "시장이야기 by 제이슨 (@bumgore)",
            "telegram",
            "[]",
            "@bumgore",
            "2026-10-01",
            "2026-10-01T23:15:18+00:00",
            "메모리 마켓 업데이트 — DRAM 수급 타이트",
            None,
            "마이크론 4QFY26 리드스루: DRAM 수급은 CY28까지 타이트하며 계약가격 강세가 지속됩니다.",
            "",
            "[]",
            json.dumps({"views": 4360, "forwards": 54}),
            "20261001",
        ),
        (
            "https://t.me/d_ticker/3941",
            "https://t.me/d_ticker/3941",
            "3941",
            "telegram",
            "d_ticker",
            "딘스티커 (@d_ticker)",
            "telegram",
            "[]",
            "@d_ticker",
            "2026-10-05",
            "2026-10-05T15:01:31+00:00",
            "액센츄어 AI 모델 안전성 평가 사업 본격화",
            None,
            "앤스로픽과 협력해 AI 모델 안전성 평가 사업을 확대한다.",
            "",
            "[]",
            json.dumps({"views": 8429, "forwards": 101}),
            "20261005",
        ),
    ]

    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for row in rows:
            conn.execute(
                """
                INSERT INTO contents (
                    canonical_url, url, external_id, source_type, source, source_label,
                    source_group, categories, author, published_date, published_at,
                    title, summary, clean_content, original_text, image_urls, metadata,
                    collected_ymd, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, '2026-12-04T00:00:00Z', '2026-12-04T00:00:00Z'
                )
                """,
                row,
            )

    return SearchRepository(settings=cfg)


def test_synonym_expansion_and_quoted_phrase_parsing() -> None:
    parsed = parse_search_query('"젠슨 황" 엔비디아', expand_synonyms=True)
    assert parsed.tokens == ("젠슨 황", "엔비디아")
    assert "Jensen Huang" in parsed.expanded_terms
    assert "NVIDIA" in parsed.expanded_terms

    no_exp = parse_search_query("엔비디아", expand_synonyms=False)
    assert no_exp.expanded_terms == ("엔비디아",)


def test_bilingual_synonym_search_and_short_token_precision(tmp_path: Path) -> None:
    repo = _seed_search_db(tmp_path)

    # Synonym ON: "엔비디아" matches Korean ZDNet news AND English-original @SemiAnalysis_ tweet ("NVIDIA")
    res_syn = repo.search(SearchFilters(q="엔비디아", expand_synonyms=True))
    assert res_syn["total"] == 2
    assert res_syn["facets"] == {"all": 2, "news": 1, "twitter": 1, "telegram": 0}
    # Title match (ZDNet) should rank first under BM25.
    assert res_syn["items"][0]["source"] == "zdnet"
    # Snippet for @SemiAnalysis_ should extract matching English context containing NVIDIA!
    tw_item = next(item for item in res_syn["items"] if item["source"] == "semianalysis_")
    assert "NVIDIA" in tw_item["snippet"]

    # Synonym OFF: only exact "엔비디아" matches
    res_exact = repo.search(SearchFilters(q="엔비디아", expand_synonyms=False))
    assert res_exact["total"] == 1
    assert res_exact["items"][0]["source"] == "zdnet"

    # 2-char "AI" uses unicode61 word prefix and does NOT false-positive on "said"/"detail"
    res_ai = repo.search(SearchFilters(q="AI"))
    ai_sources = {item["source"] for item in res_ai["items"]}
    assert ai_sources == {"zdnet", "d_ticker"}
    assert "semianalysis_" not in ai_sources

    # Mixed query: 2-char "구글" (expanded with 6-char "Google") + 3-char "TPU"
    res_google_tpu = repo.search(SearchFilters(q="구글 TPU", expand_synonyms=True))
    assert res_google_tpu["total"] == 1
    assert res_google_tpu["items"][0]["source"] == "pequityresearch"

    # Special characters & FTS5 reserved keywords never break query syntax
    res_cpp = repo.search(SearchFilters(q="C++26"))
    assert res_cpp["total"] == 1
    assert repo.search(SearchFilters(q="$NVDA"))["total"] == 1
    assert repo.search(SearchFilters(q="OR NOT (broken)"))["total"] == 0


def test_three_source_two_tier_filters_facets_and_sorting(tmp_path: Path) -> None:
    repo = _seed_search_db(tmp_path)

    # 1. News media + category filter
    news_semi = repo.search(SearchFilters(source_type="news", media="zdnet", category="반도체"))
    assert news_semi["total"] == 1
    assert news_semi["items"][0]["source"] == "zdnet"

    # 2. Twitter user filter (case & @ insensitive, multi-user)
    tw_res = repo.search(SearchFilters(source_type="twitter", twitter_user="@SemiAnalysis_,PEQUITYRESEARCH"))
    assert tw_res["total"] == 2
    # Cross-tab facets still show news & telegram counts for empty query!
    assert tw_res["facets"]["news"] == 2
    assert tw_res["facets"]["telegram"] == 2

    # 3. Telegram channel filter
    tg_res = repo.search(SearchFilters(source_type="telegram", telegram_channel="@BUMGORE"))
    assert tg_res["total"] == 1
    assert tg_res["items"][0]["source_label"] == "시장이야기 by 제이슨 (@bumgore)"
    assert tg_res["items"][0]["metadata"]["views"] == 4360

    # 4. Integrated 'all' tab with cross-type sub-filters (ZDNet + bumgore union)
    union_res = repo.search(SearchFilters(source_type="all", media="zdnet", telegram_channel="bumgore"))
    assert union_res["total"] == 2
    assert {item["source"] for item in union_res["items"]} == {"zdnet", "bumgore"}

    # 5. Date range, has_summary, and oldest sort
    date_res = repo.search(SearchFilters(date_from="2026-11-01", date_to="2026-11-30", sort="oldest"))
    assert [item["published_date"] for item in date_res["items"]] == ["2026-11-13", "2026-11-15", "2026-11-23"]

    summ_res = repo.search(SearchFilters(has_summary=True))
    assert summ_res["total"] == 2


def test_stats_and_detail_queries(tmp_path: Path) -> None:
    repo = _seed_search_db(tmp_path)
    stats = repo.get_stats()

    assert stats["totals"] == {"all": 6, "news": 2, "twitter": 2, "telegram": 2, "embedded": 0}
    assert len(stats["news_sources"]) == 2
    assert len(stats["twitter_users"]) == 2
    assert len(stats["telegram_channels"]) == 2
    assert stats["date_range"] == {"min_date": "2026-10-01", "max_date": "2026-12-02"}

    detail = repo.get_content_by_id(4)
    assert detail is not None
    assert detail["source"] == "pequityresearch"
    assert detail["image_urls"] == ["https://pbs.twimg.com/media/chart1.jpg"]
    assert repo.get_content_by_id(999999) is None
