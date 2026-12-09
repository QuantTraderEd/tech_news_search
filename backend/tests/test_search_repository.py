"""Unit & integration tests for bilingual synonym expansion and dual-FTS5 SearchRepository."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

import pytest

import app.search.repository as repository_module
from app.config import get_settings
from app.db.connection import db_session, get_connection, init_db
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
    assert repo.search(SearchFilters(q="$NVDA", expand_synonyms=False))["total"] == 1
    # I1-4: "$NVDA" resolves to the NVIDIA group ("NVDA" bare term) -> same 2 docs as "엔비디아".
    res_cashtag = repo.search(SearchFilters(q="$NVDA"))
    assert res_cashtag["query"]["expanded_terms"] == ["$NVDA", "엔비디아", "NVIDIA", "NVDA"]
    assert res_cashtag["total"] == 2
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


# ---------------------------------------------------------------------------------------------
# /health lightweight path & DB change-detection cache for get_stats() / get_health()
# ---------------------------------------------------------------------------------------------

_HEALTH_KEYS = {"status", "storage_mode", "totals", "last_synced_at"}


def _age_db_files(db_path: Path, seconds: float = 60.0) -> None:
    """Move DB (and WAL) mtimes out of the racy window so results become cacheable."""
    old_ns = time.time_ns() - int(seconds * 1_000_000_000)
    for suffix in ("", "-wal"):
        target = Path(f"{db_path}{suffix}")
        if target.exists():
            os.utime(target, ns=(old_ns, old_ns))


def _count_sessions(monkeypatch: pytest.MonkeyPatch, statements: list[str] | None = None) -> list[int]:
    """Wrap repository.db_session to count DB opens (and optionally trace executed SQL)."""
    calls = [0]
    original = repository_module.db_session

    @contextmanager
    def counting_session(*args: Any, **kwargs: Any) -> Iterator[Any]:
        calls[0] += 1
        with original(*args, **kwargs) as conn:
            if statements is not None:
                conn.set_trace_callback(statements.append)
            yield conn

    monkeypatch.setattr(repository_module, "db_session", counting_session)
    return calls


def _write(repo: SearchRepository, sql: str, params: tuple[Any, ...] = ()) -> None:
    with db_session(repo.db_path, settings=repo.settings, commit=True) as conn:
        conn.execute(sql, params)


def _insert_news(repo: SearchRepository, no: int, source: str = "etnews", label: str = "전자신문") -> None:
    _write(
        repo,
        """
        INSERT INTO contents (
            canonical_url, url, source_type, source, source_label, categories,
            published_date, published_at, title, clean_content, collected_ymd, created_at, updated_at
        ) VALUES (?, ?, 'news', ?, ?, '["반도체"]', '2026-12-08', '2026-12-08',
                  '신규 기사', '본문', '20261208', '2026-12-08T00:00:00Z', '2026-12-08T00:00:00Z')
        """,
        (f"https://example.com/{no}", f"https://example.com/{no}", source, label),
    )


def _fresh_stats(repo: SearchRepository) -> dict[str, Any]:
    return SearchRepository(settings=repo.settings, cache_enabled=False).get_stats()


def test_health_is_lightweight_and_matches_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _seed_search_db(tmp_path)
    _write(repo, "INSERT INTO sync_history (sync_source, synced_at) VALUES ('local', '2026-12-08T01:02:03Z')")
    expected = _fresh_stats(repo)

    def _no_full_stats() -> dict[str, Any]:
        raise AssertionError("get_health() must not run the full get_stats() aggregation")

    monkeypatch.setattr(repo, "get_stats", _no_full_stats)
    statements: list[str] = []
    calls = _count_sessions(monkeypatch, statements)

    health = repo.get_health()

    assert set(health) == _HEALTH_KEYS
    assert health["status"] == "ok"
    assert health["storage_mode"] == "local"
    assert health["totals"] == expected["totals"] == {
        "all": 6, "news": 2, "twitter": 2, "telegram": 2, "embedded": 0,
    }
    assert health["last_synced_at"] == expected["last_synced_at"] == "2026-12-08T01:02:03Z"
    assert calls[0] == 1
    executed = " ".join(statements)
    assert "SELECT source_type, COUNT(*)" in executed
    for heavy in ("json_each", "source_label", "source_group", "MIN(published_date)"):
        assert heavy not in executed


def test_stats_and_health_cache_hits_skip_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _seed_search_db(tmp_path)
    _age_db_files(repo.db_path)
    calls = _count_sessions(monkeypatch)

    first = repo.get_stats()
    assert calls[0] == 1
    second = repo.get_stats()
    assert calls[0] == 1
    assert second == first

    # A cached stats result also answers /health without touching the DB.
    health = repo.get_health()
    assert calls[0] == 1
    assert health["totals"] == first["totals"]
    assert health["last_synced_at"] == first["last_synced_at"]

    # Callers mutating the returned dicts cannot corrupt the cache.
    second["totals"]["all"] = 999
    second["news_sources"].clear()
    health["totals"]["news"] = -1
    assert repo.get_stats() == first
    assert repo.get_health()["totals"] == first["totals"]
    assert calls[0] == 1

    # Health-only path caches its own lightweight result.
    health_repo = SearchRepository(settings=repo.settings)
    health_repo.get_health()
    health_repo.get_health()
    assert calls[0] == 2


def test_cache_invalidates_on_contents_insert_and_update(tmp_path: Path) -> None:
    repo = _seed_search_db(tmp_path)
    _age_db_files(repo.db_path)
    assert repo.get_stats()["totals"]["news"] == 2
    assert repo.get_health()["totals"]["news"] == 2

    _insert_news(repo, 1)
    assert repo.get_health()["totals"]["news"] == 3
    stats = repo.get_stats()
    assert stats["totals"]["news"] == 3
    assert {s["source"] for s in stats["news_sources"]} == {"zdnet", "thelec", "etnews"}
    assert stats == _fresh_stats(repo)

    # Same-size in-place UPDATE (only a display label changes, row counts stay identical).
    _age_db_files(repo.db_path)
    size_before = repo.db_path.stat().st_size
    assert repo.get_stats() == stats  # cached again
    _write(repo, "UPDATE contents SET source_label = 'ZDNet Kor3a' WHERE source = 'zdnet'")
    assert repo.db_path.stat().st_size == size_before
    labels = {s["source"]: s["label"] for s in repo.get_stats()["news_sources"]}
    assert labels["zdnet"] == "ZDNet Kor3a"


def test_cache_invalidates_on_embeddings_and_sync_history(tmp_path: Path) -> None:
    repo = _seed_search_db(tmp_path)
    _age_db_files(repo.db_path)
    assert repo.get_stats()["totals"]["embedded"] == 0
    assert repo.get_health()["last_synced_at"] is None

    _write(
        repo,
        "INSERT INTO content_embeddings (content_id, model, content_hash, embedding, embedded_at) "
        "VALUES (1, 'gemini-embedding-001', 'h1', ?, '2026-12-08T00:00:00Z')",
        (b"\x00" * 16,),
    )
    assert repo.get_health()["totals"]["embedded"] == 1
    assert repo.get_stats()["totals"]["embedded"] == 1

    _age_db_files(repo.db_path)
    repo.get_stats()
    _write(repo, "INSERT INTO sync_history (sync_source, synced_at) VALUES ('gcs', '2026-12-08T09:00:00Z')")
    assert repo.get_health()["last_synced_at"] == "2026-12-08T09:00:00Z"
    assert repo.get_stats()["last_synced_at"] == "2026-12-08T09:00:00Z"


def test_cache_invalidates_on_db_file_replacement(tmp_path: Path) -> None:
    repo = _seed_search_db(tmp_path)
    other_dir = tmp_path / "restored"
    other_dir.mkdir()
    other = _seed_search_db(other_dir)
    _write(other, "DELETE FROM contents WHERE source_type = 'telegram'")

    # Same (old) mtime on both files: only the inode / ctime tell them apart, as with a snapshot
    # restore that keeps the original file timestamps.
    _age_db_files(repo.db_path)
    _age_db_files(other.db_path)
    os.utime(other.db_path, ns=(repo.db_path.stat().st_atime_ns, repo.db_path.stat().st_mtime_ns))
    assert repo.get_stats()["totals"]["telegram"] == 2
    assert repo.get_health()["totals"]["telegram"] == 2

    os.replace(other.db_path, repo.db_path)

    assert repo.get_health()["totals"] == {"all": 4, "news": 2, "twitter": 2, "telegram": 0, "embedded": 0}
    assert repo.get_stats()["telegram_channels"] == []


def test_racy_fingerprint_is_not_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _seed_search_db(tmp_path)

    # Simulate a filesystem whose coarse timestamp tick hides a write: the stat signature never
    # changes. Because the mtime is recent (inside the racy window) nothing may be cached.
    frozen_mtime = time.time_ns()
    real_stat = repository_module._stat_signature

    def frozen_stat(path: str):
        sig = real_stat(path)
        if sig is None or path.endswith("-wal"):
            return None
        return (0, 1, 4096, frozen_mtime, frozen_mtime), frozen_mtime

    monkeypatch.setattr(repository_module, "_stat_signature", frozen_stat)
    calls = _count_sessions(monkeypatch)

    assert repo.get_stats()["totals"]["news"] == 2
    _insert_news(repo, 2)
    assert repo.get_stats()["totals"]["news"] == 3
    assert repo.get_health()["totals"]["news"] == 3
    assert calls[0] == 3


def test_wal_commits_with_open_connection_and_explicit_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _seed_search_db(tmp_path)
    holder = get_connection(repo.db_path, settings=repo.settings)
    try:
        holder.execute("SELECT COUNT(*) FROM contents").fetchone()
        _age_db_files(repo.db_path)
        calls = _count_sessions(monkeypatch)
        assert repo.get_stats()["totals"]["all"] == 6
        assert repo.get_stats()["totals"]["all"] == 6
        assert calls[0] == 1

        # With another connection open the commit stays in the WAL (no checkpoint into the main file).
        main_mtime = repo.db_path.stat().st_mtime_ns
        _insert_news(repo, 3)
        assert Path(f"{repo.db_path}-wal").stat().st_size > 0
        assert repo.db_path.stat().st_mtime_ns == main_mtime
        assert repo.get_health()["totals"]["all"] == 7
        assert repo.get_stats()["totals"]["all"] == 7

        _age_db_files(repo.db_path)
        before = calls[0]
        repo.get_stats()
        repo.get_stats()
        assert calls[0] == before + 1
        repo.invalidate_cache()
        repo.get_stats()
        assert calls[0] == before + 2
    finally:
        holder.close()


def test_concurrent_stats_calls_aggregate_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _seed_search_db(tmp_path)
    _age_db_files(repo.db_path)
    original = repo._query_stats
    aggregations = [0]

    def slow_query_stats() -> dict[str, Any]:
        aggregations[0] += 1
        time.sleep(0.05)
        return original()

    monkeypatch.setattr(repo, "_query_stats", slow_query_stats)
    barrier = threading.Barrier(8)
    results: list[dict[str, Any]] = []

    def worker() -> None:
        barrier.wait()
        results.append(repo.get_stats())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert aggregations[0] == 1
    assert len(results) == 8
    assert all(r == results[0] for r in results)


def test_memory_db_and_disabled_cache_always_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    memory_repo = SearchRepository(settings=get_settings(), db_path=":memory:")
    assert memory_repo._capture_fingerprint() == (None, False)

    repo = _seed_search_db(tmp_path)
    _age_db_files(repo.db_path)
    uncached = SearchRepository(settings=repo.settings, cache_enabled=False)
    calls = _count_sessions(monkeypatch)
    uncached.get_stats()
    uncached.get_stats()
    uncached.get_health()
    assert calls[0] == 3
