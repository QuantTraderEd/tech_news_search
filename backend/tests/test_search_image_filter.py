"""F2-4: the X `이미지 있는 글만` filter (`has_images`) of the keyword search.

Plan: doc/plans/DEV_PLAN_F2_4_X_IMAGE_FILTER_20261229.md. No Gemini call.
"""

from __future__ import annotations

import json
from typing import Any
from pathlib import Path
from dataclasses import fields, replace

import pytest

from app.config import get_settings
from app.rag.service import render_filter_fields
from app.db.connection import init_db, db_session
from app.search.repository import SearchFilters, SearchRepository, _build_search_where, _build_source_where

ONE = json.dumps(["https://pbs.twimg.com/media/a.jpg"])
TWO = json.dumps(["https://pbs.twimg.com/media/b.jpg", "https://pbs.twimg.com/media/c.jpg"])

# (source_type, source, published_date, title, summary, clean_content, image_urls); ids are 1..7 in this order.
ROWS: list[tuple[str, str, str, str, str | None, str, str]] = [
    ("news", "zdnet", "2026-12-01", "HBM4 양산 본격화", None, "엔비디아 차세대 GPU에 HBM4가 탑재된다.", "[]"),
    ("twitter", "wallstengine", "2026-12-02", "NVIDIA chart", "* NVIDIA 매출 차트", "NVIDIA sees strong AI demand.", ONE),
    ("twitter", "wallstengine", "2026-12-03", "NVIDIA text only", None, "NVIDIA guidance raised, AI demand.", "[]"),
    ("twitter", "semianalysis_", "2026-12-10", "HBM roadmap", None, "HBM4 roadmap diagram for hyperscalers.", TWO),
    ("telegram", "bumgore", "2026-12-05", "HBM 메모", None, "HBM4 공급 메모와 AI 서버 수요.", "[]"),
    ("twitter", "semianalysis_", "2026-11-20", "AI capex", "* AI 투자 요약", "AI capex keeps growing, HBM4 included.", "[]"),
    ("news", "thelec", "2026-12-06", "AI 서버 투자", None, "AI 서버와 NVIDIA 공급망 기사.", "[]"),
]
X_WITH_IMAGES = [4, 2]  # newest first
ALL_TYPES = ("all", "news", "twitter", "telegram")


@pytest.fixture
def repo(tmp_path: Path) -> SearchRepository:
    cfg = replace(get_settings(), storage_mode="local", db_path=tmp_path / "image_filter.db")
    init_db(cfg.db_path, settings=cfg)
    with db_session(cfg.db_path, settings=cfg, commit=True) as conn:
        for no, (source_type, source, day, title, summary, body, images) in enumerate(ROWS, start=1):
            conn.execute(
                """
                INSERT INTO contents (
                    canonical_url, url, source_type, source, source_label, published_date, published_at,
                    title, summary, clean_content, image_urls, collected_ymd, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-12-11T00:00:00Z', '2026-12-11T00:00:00Z')
                """,
                (f"https://e.test/{no}", f"https://e.test/{no}", source_type, source, source, day, f"{day}T09:00:00Z",
                 title, summary, body, images, day.replace("-", "")),
            )
    return SearchRepository(settings=cfg)


def _ids(result: dict[str, Any]) -> list[int]:
    return [item["id"] for item in result["items"]]


def test_x_tab_keeps_only_posts_with_images(repo: SearchRepository) -> None:
    off = repo.search(SearchFilters(source_type="twitter"))
    on = repo.search(SearchFilters(source_type="twitter", has_images=True))

    assert _ids(off) == [4, 3, 2, 6] and off["query"]["has_images"] is False
    assert _ids(on) == X_WITH_IMAGES and on["total"] == 2 and on["total_pages"] == 1
    assert [item["image_count"] for item in on["items"]] == [2, 1]
    assert on["query"]["has_images"] is True


@pytest.mark.parametrize("source_type", ALL_TYPES)
def test_other_source_types_are_not_narrowed_and_facets_match_totals(repo: SearchRepository, source_type: str) -> None:
    result = repo.search(SearchFilters(source_type=source_type, has_images=True))

    # Same four numbers on every tab: news and Telegram keep their counts, X drops to the posts with images.
    assert result["facets"] == {"all": 5, "news": 2, "twitter": 2, "telegram": 1}
    assert result["total"] == result["facets"][source_type]
    if source_type in ("news", "telegram"):
        assert _ids(result) == _ids(repo.search(SearchFilters(source_type=source_type)))
    if source_type == "all":
        assert _ids(result) == [4, 7, 5, 2, 1]  # every news / Telegram row, X only with images


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"q": "NVIDIA"}, [2]),  # trigram FTS
        ({"q": "AI"}, [2]),  # unicode61 FTS (2 characters); 3 and 6 match too but have no image
        ({"q": "HBM4 roadmap"}, [4]),
        ({"q": "NVIDIA", "expand_synonyms": False, "sort": "latest"}, [2]),
        ({"twitter_user": "@SemiAnalysis_"}, [4]),
        ({"twitter_user": "wallstengine,semianalysis_"}, [4, 2]),
        ({"date_from": "2026-12-05"}, [4]),
        ({"date_to": "2026-12-05"}, [2]),
        ({"has_summary": True}, [2]),
        ({"sort": "oldest"}, [2, 4]),
        ({"sort": "views"}, [4, 2]),  # Telegram-only sort falls back to latest on the X tab
        ({"q": "배터리"}, []),
    ],
)
def test_combines_with_query_account_dates_summary_and_sort(
    repo: SearchRepository, kwargs: dict[str, Any], expected: list[int]
) -> None:
    result = repo.search(SearchFilters(source_type="twitter", has_images=True, **kwargs))
    assert _ids(result) == expected
    assert result["total"] == result["facets"]["twitter"] == len(expected)


def test_paging_counts_only_the_filtered_posts(repo: SearchRepository) -> None:
    first = repo.search(SearchFilters(source_type="twitter", has_images=True, size=1))
    second = repo.search(SearchFilters(source_type="twitter", has_images=True, size=1, page=2))
    third = repo.search(SearchFilters(source_type="twitter", has_images=True, size=1, page=3))
    assert (first["total"], first["total_pages"]) == (2, 2)
    assert _ids(first) + _ids(second) == X_WITH_IMAGES and _ids(third) == []


def test_all_tab_with_an_account_filter_shows_that_accounts_image_posts(repo: SearchRepository) -> None:
    # An X account on the 전체 tab narrows the scope to X (existing rule); the image condition then applies to it.
    result = repo.search(SearchFilters(twitter_user="wallstengine", has_images=True))
    assert _ids(result) == [2] and result["total"] == 1


def test_the_flag_is_off_by_default_and_changes_nothing_when_off(repo: SearchRepository) -> None:
    assert SearchFilters().has_images is False
    for source_type in ALL_TYPES:
        plain = repo.search(SearchFilters(source_type=source_type))
        explicit = repo.search(SearchFilters(source_type=source_type, has_images=False))
        assert (_ids(plain), plain["total"], plain["facets"]) == (_ids(explicit), explicit["total"], explicit["facets"])
    assert _build_search_where(SearchFilters(source_type="twitter"), apply_source_type_filter=True) == _build_source_where(
        SearchFilters(source_type="twitter"), apply_source_type_filter=True
    )


def test_rag_filter_paths_do_not_read_the_flag() -> None:
    """RAG retrieval shares _build_source_where with the vector cache: the image condition must stay out of it."""
    for kwargs in ({}, {"source_type": "twitter"}, {"twitter_user": "wallstengine", "date_from": "2026-12-01"}):
        for apply_source_type_filter in (True, False):
            assert _build_source_where(
                SearchFilters(has_images=True, **kwargs), apply_source_type_filter=apply_source_type_filter
            ) == _build_source_where(SearchFilters(**kwargs), apply_source_type_filter=apply_source_type_filter)
    assert render_filter_fields(SearchFilters(has_images=True)) == " filters=0"
    assert render_filter_fields(SearchFilters(source_type="twitter", has_images=True)) == " filters=1 source_type=twitter"
    assert "has_images" in {f.name for f in fields(SearchFilters)}
