"""F2-6: two source types in one list (`source_type=twitter,telegram`, `news,telegram`).

The backend already reads a comma-separated `source_type`; these tests pin what the screen relies on when
`전체 선택` is on for two types on the `전체 통합` tab.
Plan: doc/plans/DEV_PLAN_F2_6_MIXED_SOURCE_TYPES_20261231.md. No Gemini call.
"""

from __future__ import annotations

import json
from typing import Any
from pathlib import Path
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.config import get_settings
from app.rag.service import render_filter_fields
from app.db.connection import init_db, db_session
from app.search.repository import SearchFilters, SearchRepository

IMAGE = json.dumps(["https://pbs.twimg.com/media/a.jpg"])

# (source_type, source, published_at, title, clean_content, categories, image_urls, views); ids are 1..10 in this order.
# News has no time of day, as in the real data (`published_at` is the date).
ROWS: list[tuple[str, str, str, str, str, str, str, int | None]] = [
    ("news", "zdnet", "2026-12-01", "HBM4 양산 본격화", "엔비디아 GPU에 HBM4가 탑재된다.", '["반도체"]', "[]", None),
    ("twitter", "wallstengine", "2026-12-02T08:00:00.000Z", "NVIDIA chart", "NVIDIA sees strong AI demand.", "[]", IMAGE, None),
    ("telegram", "bumgore", "2026-12-02T13:00:00+00:00", "HBM 메모", "HBM4 공급 메모와 AI 서버 수요.", "[]", "[]", 900),
    ("twitter", "semianalysis_", "2026-12-03T01:00:00.000Z", "HBM roadmap", "HBM4 roadmap for hyperscalers.", "[]", "[]", None),
    ("telegram", "growth_semi", "2026-12-03T05:00:00+00:00", "DRAM 계약가", "DRAM 계약가와 HBM4 증설.", "[]", "[]", 5000),
    ("news", "thelec", "2026-12-03", "AI 서버 투자", "AI 서버와 NVIDIA 공급망 기사.", '["SW"]', "[]", None),
    ("telegram", "bumgore", "2026-12-04T00:30:00+00:00", "AI 뉴스", "AI 데이터센터 전력 수요.", "[]", "[]", 100),
    ("twitter", "wallstengine", "2026-12-04T09:00:00.000Z", "AI capex", "AI capex keeps growing, HBM4 included.", "[]", "[]", None),
    ("news", "zdnet", "2026-12-04", "전력 반도체", "전력 반도체와 AI 데이터센터.", '["반도체"]', "[]", None),
    ("twitter", "semianalysis_", "2026-11-20T10:00:00.000Z", "Old note", "Older AI note.", "[]", "[]", None),
]
TYPE_OF = {no: row[0] for no, row in enumerate(ROWS, start=1)}
# Newest first: day, then time; on one day the posts with a time come before the news of that day.
LATEST = {
    "twitter,telegram": [8, 7, 5, 4, 3, 2, 10],
    "news,telegram": [7, 9, 5, 6, 3, 1],
    "news,twitter": [8, 9, 4, 6, 2, 1, 10],
}
FACETS = {"all": 10, "news": 3, "twitter": 4, "telegram": 3}
PAIRS = tuple(LATEST)


@pytest.fixture
def repo(tmp_path: Path) -> SearchRepository:
    cfg = replace(get_settings(), storage_mode="local", db_path=tmp_path / "mixed_types.db")
    init_db(cfg.db_path, settings=cfg)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for no, (source_type, source, at, title, body, categories, images, views) in enumerate(ROWS, start=1):
            metadata = json.dumps({"views": views, "forwards": 1} if views is not None else {})
            conn.execute(
                """
                INSERT INTO contents (
                    canonical_url, url, source_type, source, source_label, published_date, published_at,
                    title, clean_content, categories, image_urls, metadata, collected_ymd, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-12-11T00:00:00Z', '2026-12-11T00:00:00Z')
                """,
                (f"https://e.test/{no}", f"https://e.test/{no}", source_type, source, source, at[:10], at,
                 title, body, categories, images, metadata, at[:10].replace("-", "")),
            )
    return SearchRepository(settings=cfg)


def _ids(result: dict[str, Any]) -> list[int]:
    return [item["id"] for item in result["items"]]


@pytest.mark.parametrize("pair", PAIRS)
def test_two_types_are_listed_together_newest_first(repo: SearchRepository, pair: str) -> None:
    first, second = pair.split(",")
    result = repo.search(SearchFilters(source_type=pair))

    assert _ids(result) == LATEST[pair]
    assert result["total"] == FACETS[first] + FACETS[second] == len(LATEST[pair])
    assert {item["source_type"] for item in result["items"]} == {first, second}
    # The tab badges: every type keeps its own count, so the pair's badge is the sum of two of them.
    assert result["facets"] == FACETS == repo.search(SearchFilters(source_type="all"))["facets"]
    assert result["query"]["source_type"] == pair and result["query"]["sort"] == "latest"
    assert _ids(repo.search(SearchFilters(source_type=pair, sort="oldest"))) != _ids(result)
    assert sorted(_ids(repo.search(SearchFilters(source_type=pair, sort="oldest")))) == sorted(LATEST[pair])
    assert _ids(repo.search(SearchFilters(source_type=pair, sort="oldest"))) == LATEST[pair][::-1]


@pytest.mark.parametrize(
    "spelling",
    ["telegram,twitter", "twitter, telegram", " TWITTER,Telegram ", "twitter,twitter,telegram", "twitter,all,telegram", "twitter,bogus,telegram"],
)
def test_the_spelling_of_the_pair_does_not_change_the_list(repo: SearchRepository, spelling: str) -> None:
    result = repo.search(SearchFilters(source_type=spelling))
    assert _ids(result) == LATEST["twitter,telegram"] and result["total"] == 7
    assert result["query"]["source_type"] == spelling  # echoed as sent; the frontend always sends the fixed order


@pytest.mark.parametrize(
    ("source_type", "expected"),
    [("news,twitter,telegram", 10), ("all", 10), ("bogus", 10), (",", 10), ("twitter,bogus", 4), ("all,twitter", 4)],
)
def test_three_types_or_unknown_names(repo: SearchRepository, source_type: str, expected: int) -> None:
    assert repo.search(SearchFilters(source_type=source_type))["total"] == expected


def test_pages_run_over_the_merged_list(repo: SearchRepository) -> None:
    pages = [repo.search(SearchFilters(source_type="twitter,telegram", page=page, size=3)) for page in (1, 2, 3, 4)]
    assert [_ids(page) for page in pages] == [[8, 7, 5], [4, 3, 2], [10], []]
    assert {page["total"] for page in pages} == {7} and {page["total_pages"] for page in pages} == {3}


def test_a_source_filter_narrows_only_its_own_type(repo: SearchRepository) -> None:
    pair = "twitter,telegram"
    channel = repo.search(SearchFilters(source_type=pair, telegram_channel="growth_semi"))
    assert _ids(channel) == [8, 5, 4, 2, 10]  # every X post + that channel
    assert channel["total"] == 5 and channel["facets"] == {"all": 8, "news": 3, "twitter": 4, "telegram": 1}

    account = repo.search(SearchFilters(source_type=pair, twitter_user="@wallstengine"))
    assert _ids(account) == [8, 7, 5, 3, 2]  # that account + every Telegram post
    both = repo.search(SearchFilters(source_type=pair, twitter_user="wallstengine", telegram_channel="growth_semi"))
    assert _ids(both) == [8, 5, 2]

    # A filter of a type outside the pair changes only that type's badge.
    outside = repo.search(SearchFilters(source_type=pair, media="zdnet", category="반도체"))
    assert _ids(outside) == LATEST[pair] and outside["facets"] == {"all": 9, "news": 2, "twitter": 4, "telegram": 3}

    news = repo.search(SearchFilters(source_type="news,telegram", media="thelec", telegram_channel="bumgore"))
    assert _ids(news) == [7, 6, 3]
    assert _ids(repo.search(SearchFilters(source_type="news,telegram", category="반도체"))) == [7, 9, 5, 3, 1]


def test_query_dates_and_summary_filter_apply_to_both_types(repo: SearchRepository) -> None:
    hbm = repo.search(SearchFilters(q="HBM4", source_type="twitter,telegram"))
    assert sorted(_ids(hbm)) == [3, 4, 5, 8] and hbm["query"]["sort"] == "relevance"
    assert hbm["total"] == hbm["facets"]["twitter"] + hbm["facets"]["telegram"] == 4 and hbm["facets"]["news"] == 1

    dated = repo.search(SearchFilters(source_type="twitter,telegram", date_from="2026-12-03", date_to="2026-12-03"))
    assert _ids(dated) == [5, 4]
    assert repo.search(SearchFilters(source_type="news,telegram", has_summary=True))["total"] == 0


@pytest.mark.parametrize("pair", ["twitter,telegram", "news,telegram"])
@pytest.mark.parametrize("sort", ["views", "forwards"])
def test_telegram_sorts_fall_back_when_another_type_is_in_the_list(repo: SearchRepository, pair: str, sort: str) -> None:
    mixed = repo.search(SearchFilters(source_type=pair, sort=sort))
    assert mixed["query"]["sort"] == "latest" and _ids(mixed) == LATEST[pair]
    assert repo.search(SearchFilters(q="AI", source_type=pair, sort=sort))["query"]["sort"] == "relevance"
    # Still in force on the Telegram tab itself.
    assert _ids(repo.search(SearchFilters(source_type="telegram", sort="views"))) == [5, 3, 7]


def test_the_x_image_filter_narrows_only_x_in_a_mixed_list(repo: SearchRepository) -> None:
    mixed = repo.search(SearchFilters(source_type="twitter,telegram", has_images=True))
    assert _ids(mixed) == [7, 5, 3, 2] and mixed["facets"] == {"all": 7, "news": 3, "twitter": 1, "telegram": 3}
    without_x = repo.search(SearchFilters(source_type="news,telegram", has_images=True))
    assert _ids(without_x) == LATEST["news,telegram"] and without_x["total"] == 6


def test_three_types_spelled_out_keep_the_whole_types_next_to_a_picked_source(repo: SearchRepository) -> None:
    # `전체 선택` on X and Telegram + one news medium: the screen spells all three types out.
    spelled = repo.search(SearchFilters(source_type="news,twitter,telegram", media="thelec"))
    assert _ids(spelled) == [8, 7, 5, 4, 6, 3, 2, 10] and spelled["total"] == 8
    assert spelled["facets"] == {"all": 8, "news": 1, "twitter": 4, "telegram": 3}
    # Without the spelling the API keeps only the type that has a picked source.
    assert _ids(repo.search(SearchFilters(source_type="all", media="thelec"))) == [6]


def test_the_all_facet_counts_every_type_even_when_the_list_is_narrower(repo: SearchRepository) -> None:
    # The screen adds up the facets of the listed types for the `전체 통합` badge; `facets.all` is not that number.
    picked = repo.search(SearchFilters(source_type="all", telegram_channel="growth_semi"))
    assert picked["total"] == picked["facets"]["telegram"] == 1
    assert picked["facets"] == {"all": 8, "news": 3, "twitter": 4, "telegram": 1}
    whole = repo.search(SearchFilters(source_type="twitter"))
    assert whole["total"] == whole["facets"]["twitter"] == 4 and whole["facets"]["all"] == 10


def test_search_api_reads_a_pair(repo: SearchRepository) -> None:
    with TestClient(create_app(settings=repo.settings)) as client:
        res = client.get("/api/v1/search", params={"source_type": "twitter,telegram", "telegram_channel": "growth_semi"})
        assert res.status_code == 200, res.text
        body = res.json()
        assert [item["id"] for item in body["items"]] == [8, 5, 4, 2, 10]
        assert body["total"] == 5 and body["query"]["source_type"] == "twitter,telegram"
        assert body["facets"] == {"all": 8, "news": 3, "twitter": 4, "telegram": 1}

        # The address bar writes the comma as %2C; both spellings reach the API as the same value.
        encoded = client.get("/api/v1/search?source_type=news%2Ctelegram&size=2&page=2")
        assert [item["id"] for item in encoded.json()["items"]] == [5, 6] and encoded.json()["total_pages"] == 3
        assert client.get("/api/v1/search", params={"source_type": "telegram,news"}).json()["total"] == 6


def test_the_question_log_names_both_types() -> None:
    assert render_filter_fields(SearchFilters(source_type="twitter,telegram")) == " filters=1 source_type=twitter,telegram"
    assert render_filter_fields(SearchFilters(source_type="news,telegram", telegram_channel="growth_semi")) == (
        " filters=2 source_type=news,telegram telegram_channel=growth_semi"
    )
